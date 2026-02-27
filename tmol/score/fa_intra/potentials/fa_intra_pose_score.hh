#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <tmol/utility/tensor/TensorAccessor.h>
#include <tmol/utility/tensor/TensorPack.h>
#include <tmol/utility/tensor/TensorStruct.h>
#include <tmol/utility/tensor/TensorUtil.h>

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
struct FaIntraPoseScoreDispatch {
  static auto forward(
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
          TPack<Int, 3, D>>;

  static auto backward(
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
      TView<Real, 4, D> dTdV) -> TPack<Vec<Real, 3>, 1, D>;
};

template <
    template <tmol::Device>
    class DeviceOperations,
    tmol::Device D,
    typename Real,
    typename Int>
struct FaIntraRotamerScoreDispatch {
  static auto forward(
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
          TPack<Int, 2, D>>;

  static auto backward(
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
      TView<Real, 2, D> dTdV) -> TPack<Vec<Real, 3>, 1, D>;
};

}  // namespace potentials
}  // namespace fa_intra
}  // namespace score
}  // namespace tmol
