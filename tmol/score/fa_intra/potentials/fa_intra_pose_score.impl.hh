#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/TensorPack.h>
#include <tmol/utility/tensor/TensorStruct.h>
#include <tmol/utility/tensor/TensorUtil.h>

#include <tmol/score/common/accumulate.hh>
#include <tmol/score/common/diamond_macros.hh>
#include <tmol/score/common/launch_box_macros.hh>

#include <tmol/score/fa_intra/potentials/fa_intra.hh>
#include <tmol/score/fa_intra/potentials/fa_intra_pose_score.hh>

// Operator definitions; safe for CPU compilation
#include <moderngpu/operators.hxx>

namespace tmol {
namespace score {
namespace fa_intra {
namespace potentials {

template <typename Real, int N>
using Vec = Eigen::Matrix<Real, N, 1>;

template <
    template <tmol::Device>
    class DeviceOperations,
    tmol::Device D,
    typename Real,
    typename Int>
auto FaIntraPoseScoreDispatch<DeviceOperations, D, Real, Int>::forward(
    TView<Vec<Real, 3>, 1, D> rot_coords,
    TView<Int, 1, D> rot_coord_offset,
    TView<Int, 1, D> pose_ind_for_atom,
    TView<Int, 2, D> first_rot_for_block,
    TView<Int, 2, D> first_rot_block_type,
    TView<Int, 1, D> block_ind_for_rot,
    TView<Int, 1, D> pose_ind_for_rot,
    TView<Int, 1, D> block_type_ind_for_rot,
    TView<Int, 1, D> n_rots_for_pose,
    TView<Int, 1, D> rot_offset_for_pose,
    TView<Int, 2, D> n_rots_for_block,
    TView<Int, 2, D> rot_offset_for_block,
    Int max_n_rots_per_pose,

    TView<Int, 1, D> n_fa_intra_pairs,
    TView<Int, 3, D> fa_intra_pairs,
    TView<Real, 2, D> fa_intra_pair_conn_wts,
    TView<Int, 2, D> block_type_atom_types,
    TView<Real, 2, D> type_params,
    TView<Real, 1, D> global_params,
    bool output_block_pair_energies,
    bool require_gradient)
    -> std::tuple<
        TPack<Real, 4, D>,
        TPack<Vec<Real, 3>, 2, D>,
        TPack<Int, 3, D>> {
  using Real3 = Vec<Real, 3>;

  int const n_atoms = rot_coords.size(0);
  int const n_rots = rot_coord_offset.size(0);
  int const n_poses = first_rot_for_block.size(0);
  int const max_n_blocks = first_rot_for_block.size(1);

  // 2 sub-terms: atr (0) and rep (1)
  TPack<Real, 4, D> output_t;
  if (output_block_pair_energies) {
    output_t =
        TPack<Real, 4, D>::zeros({2, n_poses, max_n_blocks, max_n_blocks});
  } else {
    output_t = TPack<Real, 4, D>::zeros({2, n_poses, 1, 1});
  }
  auto output = output_t.view;

  auto dV_dcoords_t = TPack<Vec<Real, 3>, 2, D>::zeros({2, n_atoms});
  auto dV_dcoords = dV_dcoords_t.view;

  // Empty block_neighbors — not used for one-body terms
  auto block_neighbors_t = TPack<Int, 3, D>::zeros({0, 0, 0});

  LAUNCH_BOX_32;

  auto eval_energies = ([=] TMOL_DEVICE_FUNC(int r) {
    Int const bt = block_type_ind_for_rot[r];
    if (bt < 0) return;  // skip padding rotamers in jagged poses

    Int const coord_offset = rot_coord_offset[r];
    Int const pose = pose_ind_for_rot[r];
    Int const block = block_ind_for_rot[r];
    Int const n_pairs = n_fa_intra_pairs[bt];

    Real score_atr = Real(0);
    Real score_rep = Real(0);

    for (Int p = 0; p < n_pairs; ++p) {
      Int const ai = fa_intra_pairs[bt][p][0];
      Int const aj = fa_intra_pairs[bt][p][1];
      Real3 const ci = rot_coords[coord_offset + ai];
      Real3 const cj = rot_coords[coord_offset + aj];
      Real3 const delta = ci - cj;
      Real const dist = delta.norm();

      if (dist == Real(0)) continue;

      Int const at_i = block_type_atom_types[bt][ai];
      Int const at_j = block_type_atom_types[bt][aj];
      Real const sigma =
          type_params[at_i][0] + type_params[at_j][0];  // lj_radius
      Real const epsilon =
          std::sqrt(type_params[at_i][1] * type_params[at_j][1]);  // lj_wdepth
      Real const conn_wt = fa_intra_pair_conn_wts[bt][p];

      if (require_gradient) {
        auto lj = fa_intra_lj<Real>::V_dV(dist, sigma, epsilon);
        score_atr += conn_wt * lj.Vatr;
        score_rep += conn_wt * lj.Vrep;

        Real3 const unit = delta / dist;
        Real3 const f_atr = (conn_wt * lj.dVatr_ddist) * unit;
        Real3 const f_rep = (conn_wt * lj.dVrep_ddist) * unit;

        accumulate<D, Real3>::add(dV_dcoords[0][coord_offset + ai], f_atr);
        accumulate<D, Real3>::add(dV_dcoords[0][coord_offset + aj], -f_atr);
        accumulate<D, Real3>::add(dV_dcoords[1][coord_offset + ai], f_rep);
        accumulate<D, Real3>::add(dV_dcoords[1][coord_offset + aj], -f_rep);
      } else {
        auto lj = fa_intra_lj<Real>::V(dist, sigma, epsilon);
        score_atr += conn_wt * tmol::score::common::get<0>(lj);
        score_rep += conn_wt * tmol::score::common::get<1>(lj);
      }
    }

    if (output_block_pair_energies) {
      // One-body: store on the diagonal
      output[0][pose][block][block] = score_atr;
      output[1][pose][block][block] = score_rep;
    } else {
      accumulate<D, Real>::add(output[0][pose][0][0], score_atr);
      accumulate<D, Real>::add(output[1][pose][0][0], score_rep);
    }
  });

  DeviceOperations<D>::template forall<launch_t>(n_rots, eval_energies);

  return {output_t, dV_dcoords_t, block_neighbors_t};
}

template <
    template <tmol::Device>
    class DeviceOperations,
    tmol::Device D,
    typename Real,
    typename Int>
auto FaIntraPoseScoreDispatch<DeviceOperations, D, Real, Int>::backward(
    TView<Vec<Real, 3>, 1, D> rot_coords,
    TView<Int, 1, D> rot_coord_offset,
    TView<Int, 1, D> pose_ind_for_atom,
    TView<Int, 2, D> first_rot_for_block,
    TView<Int, 2, D> first_rot_block_type,
    TView<Int, 1, D> block_ind_for_rot,
    TView<Int, 1, D> pose_ind_for_rot,
    TView<Int, 1, D> block_type_ind_for_rot,
    TView<Int, 1, D> n_rots_for_pose,
    TView<Int, 1, D> rot_offset_for_pose,
    TView<Int, 2, D> n_rots_for_block,
    TView<Int, 2, D> rot_offset_for_block,
    Int max_n_rots_per_pose,

    TView<Int, 1, D> n_fa_intra_pairs,
    TView<Int, 3, D> fa_intra_pairs,
    TView<Real, 2, D> fa_intra_pair_conn_wts,
    TView<Int, 2, D> block_type_atom_types,
    TView<Real, 2, D> type_params,
    TView<Real, 1, D> global_params,

    TView<Int, 3, D> block_neighbors,
    TView<Real, 4, D> dTdV) -> TPack<Vec<Real, 3>, 1, D> {
  using Real3 = Vec<Real, 3>;

  int const n_atoms = rot_coords.size(0);
  int const n_rots = rot_coord_offset.size(0);

  auto dV_dcoords_t = TPack<Vec<Real, 3>, 1, D>::zeros({n_atoms});
  auto dV_dcoords = dV_dcoords_t.view;

  LAUNCH_BOX_32;

  auto eval_derivs = ([=] TMOL_DEVICE_FUNC(int r) {
    Int const bt = block_type_ind_for_rot[r];
    if (bt < 0) return;  // skip padding rotamers in jagged poses

    Int const coord_offset = rot_coord_offset[r];
    Int const pose = pose_ind_for_rot[r];
    Int const block = block_ind_for_rot[r];
    Int const n_pairs = n_fa_intra_pairs[bt];

    Real const w_atr = dTdV[0][pose][block][block];
    Real const w_rep = dTdV[1][pose][block][block];

    for (Int p = 0; p < n_pairs; ++p) {
      Int const ai = fa_intra_pairs[bt][p][0];
      Int const aj = fa_intra_pairs[bt][p][1];
      Real3 const ci = rot_coords[coord_offset + ai];
      Real3 const cj = rot_coords[coord_offset + aj];
      Real3 const delta = ci - cj;
      Real const dist = delta.norm();

      if (dist == Real(0)) continue;

      Int const at_i = block_type_atom_types[bt][ai];
      Int const at_j = block_type_atom_types[bt][aj];
      Real const sigma = type_params[at_i][0] + type_params[at_j][0];
      Real const epsilon =
          std::sqrt(type_params[at_i][1] * type_params[at_j][1]);
      Real const conn_wt = fa_intra_pair_conn_wts[bt][p];

      auto lj = fa_intra_lj<Real>::V_dV(dist, sigma, epsilon);

      Real const weighted_d =
          conn_wt * (w_atr * lj.dVatr_ddist + w_rep * lj.dVrep_ddist);
      Real3 const f = weighted_d * (delta / dist);

      accumulate<D, Real3>::add(dV_dcoords[coord_offset + ai], f);
      accumulate<D, Real3>::add(dV_dcoords[coord_offset + aj], -f);
    }
  });

  DeviceOperations<D>::template forall<launch_t>(n_rots, eval_derivs);

  return dV_dcoords_t;
}

template <
    template <tmol::Device>
    class DeviceOperations,
    tmol::Device D,
    typename Real,
    typename Int>
auto FaIntraRotamerScoreDispatch<DeviceOperations, D, Real, Int>::forward(
    TView<Vec<Real, 3>, 1, D> rot_coords,
    TView<Int, 1, D> rot_coord_offset,
    TView<Int, 1, D> pose_ind_for_atom,
    TView<Int, 2, D> first_rot_for_block,
    TView<Int, 2, D> first_rot_block_type,
    TView<Int, 1, D> block_ind_for_rot,
    TView<Int, 1, D> pose_ind_for_rot,
    TView<Int, 1, D> block_type_ind_for_rot,
    TView<Int, 1, D> n_rots_for_pose,
    TView<Int, 1, D> rot_offset_for_pose,
    TView<Int, 2, D> n_rots_for_block,
    TView<Int, 2, D> rot_offset_for_block,
    Int max_n_rots_per_pose,

    TView<Int, 1, D> n_fa_intra_pairs,
    TView<Int, 3, D> fa_intra_pairs,
    TView<Real, 2, D> fa_intra_pair_conn_wts,
    TView<Int, 2, D> block_type_atom_types,
    TView<Real, 2, D> type_params,
    TView<Real, 1, D> global_params,

    bool output_block_pair_energies,
    bool require_gradient)
    -> std::tuple<
        TPack<Real, 2, D>,
        TPack<Vec<Real, 3>, 2, D>,
        TPack<Int, 2, D>> {
  using Real3 = Vec<Real, 3>;

  int const n_atoms = rot_coords.size(0);
  int const n_rots = rot_coord_offset.size(0);
  int const n_poses = n_rots_for_pose.size(0);

  // For a one-body rotamer term, output is [2, n_rots]
  auto output_t = TPack<Real, 2, D>::zeros({2, n_rots});
  auto output = output_t.view;

  auto dV_dcoords_t = TPack<Vec<Real, 3>, 2, D>::zeros({2, n_atoms});
  auto dV_dcoords = dV_dcoords_t.view;

  // Empty dispatch indices for one-body term
  auto dispatch_indices_t = TPack<Int, 2, D>::zeros({0, 0});

  LAUNCH_BOX_32;

  auto eval_energies = ([=] TMOL_DEVICE_FUNC(int r) {
    Int const bt = block_type_ind_for_rot[r];
    if (bt < 0) return;  // skip padding rotamers in jagged poses

    Int const coord_offset = rot_coord_offset[r];
    Int const n_pairs = n_fa_intra_pairs[bt];

    Real score_atr = Real(0);
    Real score_rep = Real(0);

    for (Int p = 0; p < n_pairs; ++p) {
      Int const ai = fa_intra_pairs[bt][p][0];
      Int const aj = fa_intra_pairs[bt][p][1];
      Real3 const ci = rot_coords[coord_offset + ai];
      Real3 const cj = rot_coords[coord_offset + aj];
      Real3 const delta = ci - cj;
      Real const dist = delta.norm();

      if (dist == Real(0)) continue;

      Int const at_i = block_type_atom_types[bt][ai];
      Int const at_j = block_type_atom_types[bt][aj];
      Real const sigma = type_params[at_i][0] + type_params[at_j][0];
      Real const epsilon =
          std::sqrt(type_params[at_i][1] * type_params[at_j][1]);
      Real const conn_wt = fa_intra_pair_conn_wts[bt][p];

      if (require_gradient) {
        auto lj = fa_intra_lj<Real>::V_dV(dist, sigma, epsilon);
        score_atr += conn_wt * lj.Vatr;
        score_rep += conn_wt * lj.Vrep;

        Real3 const unit = delta / dist;
        Real3 const f_atr = (conn_wt * lj.dVatr_ddist) * unit;
        Real3 const f_rep = (conn_wt * lj.dVrep_ddist) * unit;

        accumulate<D, Real3>::add(dV_dcoords[0][coord_offset + ai], f_atr);
        accumulate<D, Real3>::add(dV_dcoords[0][coord_offset + aj], -f_atr);
        accumulate<D, Real3>::add(dV_dcoords[1][coord_offset + ai], f_rep);
        accumulate<D, Real3>::add(dV_dcoords[1][coord_offset + aj], -f_rep);
      } else {
        auto lj = fa_intra_lj<Real>::V(dist, sigma, epsilon);
        score_atr += conn_wt * tmol::score::common::get<0>(lj);
        score_rep += conn_wt * tmol::score::common::get<1>(lj);
      }
    }

    output[0][r] = score_atr;
    output[1][r] = score_rep;
  });

  DeviceOperations<D>::template forall<launch_t>(n_rots, eval_energies);

  return {output_t, dV_dcoords_t, dispatch_indices_t};
}

template <
    template <tmol::Device>
    class DeviceOperations,
    tmol::Device D,
    typename Real,
    typename Int>
auto FaIntraRotamerScoreDispatch<DeviceOperations, D, Real, Int>::backward(
    TView<Vec<Real, 3>, 1, D> rot_coords,
    TView<Int, 1, D> rot_coord_offset,
    TView<Int, 1, D> pose_ind_for_atom,
    TView<Int, 2, D> first_rot_for_block,
    TView<Int, 2, D> first_rot_block_type,
    TView<Int, 1, D> block_ind_for_rot,
    TView<Int, 1, D> pose_ind_for_rot,
    TView<Int, 1, D> block_type_ind_for_rot,
    TView<Int, 1, D> n_rots_for_pose,
    TView<Int, 1, D> rot_offset_for_pose,
    TView<Int, 2, D> n_rots_for_block,
    TView<Int, 2, D> rot_offset_for_block,
    Int max_n_rots_per_pose,

    TView<Int, 1, D> n_fa_intra_pairs,
    TView<Int, 3, D> fa_intra_pairs,
    TView<Real, 2, D> fa_intra_pair_conn_wts,
    TView<Int, 2, D> block_type_atom_types,
    TView<Real, 2, D> type_params,
    TView<Real, 1, D> global_params,

    TView<Int, 2, D> dispatch_indices,
    TView<Real, 2, D> dTdV) -> TPack<Vec<Real, 3>, 1, D> {
  using Real3 = Vec<Real, 3>;

  int const n_atoms = rot_coords.size(0);
  int const n_rots = rot_coord_offset.size(0);

  auto dV_dcoords_t = TPack<Vec<Real, 3>, 1, D>::zeros({n_atoms});
  auto dV_dcoords = dV_dcoords_t.view;

  LAUNCH_BOX_32;

  auto eval_derivs = ([=] TMOL_DEVICE_FUNC(int r) {
    Int const bt = block_type_ind_for_rot[r];
    if (bt < 0) return;  // skip padding rotamers in jagged poses

    Int const coord_offset = rot_coord_offset[r];
    Int const n_pairs = n_fa_intra_pairs[bt];

    Real const w_atr = dTdV[0][r];
    Real const w_rep = dTdV[1][r];

    for (Int p = 0; p < n_pairs; ++p) {
      Int const ai = fa_intra_pairs[bt][p][0];
      Int const aj = fa_intra_pairs[bt][p][1];
      Real3 const ci = rot_coords[coord_offset + ai];
      Real3 const cj = rot_coords[coord_offset + aj];
      Real3 const delta = ci - cj;
      Real const dist = delta.norm();

      if (dist == Real(0)) continue;

      Int const at_i = block_type_atom_types[bt][ai];
      Int const at_j = block_type_atom_types[bt][aj];
      Real const sigma = type_params[at_i][0] + type_params[at_j][0];
      Real const epsilon =
          std::sqrt(type_params[at_i][1] * type_params[at_j][1]);
      Real const conn_wt = fa_intra_pair_conn_wts[bt][p];

      auto lj = fa_intra_lj<Real>::V_dV(dist, sigma, epsilon);

      Real const weighted_d =
          conn_wt * (w_atr * lj.dVatr_ddist + w_rep * lj.dVrep_ddist);
      Real3 const f = weighted_d * (delta / dist);

      accumulate<D, Real3>::add(dV_dcoords[coord_offset + ai], f);
      accumulate<D, Real3>::add(dV_dcoords[coord_offset + aj], -f);
    }
  });

  DeviceOperations<D>::template forall<launch_t>(n_rots, eval_derivs);

  return dV_dcoords_t;
}

}  // namespace potentials
}  // namespace fa_intra
}  // namespace score
}  // namespace tmol
