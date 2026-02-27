#pragma once

#include <Eigen/Core>
#include <cmath>

#include <tmol/score/common/cubic_hermite_polynomial.hh>
#include <tmol/score/common/tuple.hh>

namespace tmol {
namespace score {
namespace fa_intra {
namespace potentials {

#define def auto EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE

using namespace tmol::score::common;

template <typename Real>
struct FaIntraTypeParams {
  Real lj_radius;
  Real lj_wdepth;
};

// Connectivity weight: 0 for <=3 bonds, 0.2 for 4, 1.0 for >=5
template <typename Real, typename Int>
def connectivity_weight(Int bonded_path_length)->Real {
  if (bonded_path_length > 4) {
    return 1.0;
  } else if (bonded_path_length == 4) {
    return 0.2;
  } else {
    return 0.0;
  }
}

// The base VdW potential (no shift, linearizing, or fading)
template <typename Real>
struct vdw {
  struct dV_t {
    Real V;
    Real dV_ddist;
  };

  static def V(Real dist, Real sigma, Real epsilon)->Real {
    Real sd = (sigma / dist);
    Real sd2 = sd * sd;
    Real sd6 = sd2 * sd2 * sd2;
    Real sd12 = sd6 * sd6;
    return epsilon * (sd12 - 2 * sd6);
  }

  static def V_dV(Real dist, Real sigma, Real epsilon)->dV_t {
    Real sd = (sigma / dist);
    Real sd2 = sd * sd;
    Real sd6 = sd2 * sd2 * sd2;
    Real sd12 = sd6 * sd6;

    return {
        epsilon * (sd12 - Real(2.0) * sd6),
        epsilon * ((Real(-12.0) * sd12 / dist) - (Real(-12.0) * sd6 / dist))};
  }
};

// Intra-residue LJ: sigma = r_i + r_j (no hbond adjustment for intra-res)
template <typename Real>
struct fa_intra_lj {
  struct V_dV_t {
    Real Vatr;
    Real Vrep;
    Real dVatr_ddist;
    Real dVrep_ddist;
  };

  static def V(Real dist, Real sigma, Real epsilon)->tmol::score::common::tuple<Real, Real> {
    Real cpoly_dmax = 6.0;
    Real Vatr, Vrep;

    if (dist > cpoly_dmax) {
      Vatr = 0.0;
      Vrep = 0.0;
    } else {
      Real d_lin = sigma * 0.6;
      Real cpoly_dmin =
          sigma > 4.5 ? (sigma > cpoly_dmax - 0.1 ? cpoly_dmax - 0.1 : sigma)
                      : 4.5;

      if (dist > cpoly_dmin) {
        auto vdw_at_cpoly_dmin = vdw<Real>::V_dV(cpoly_dmin, sigma, epsilon);
        Vatr = interpolate_to_zero(
            dist,
            cpoly_dmin,
            vdw_at_cpoly_dmin.V,
            vdw_at_cpoly_dmin.dV_ddist,
            cpoly_dmax);
      } else if (dist > d_lin) {
        Vatr = vdw<Real>::V(dist, sigma, epsilon);
      } else {
        auto vdw_at_d_lin = vdw<Real>::V_dV(d_lin, sigma, epsilon);
        Vatr = (vdw_at_d_lin.V + vdw_at_d_lin.dV_ddist * (dist - d_lin));
      }

      if (dist < sigma) {
        Vrep = Vatr + epsilon;
        Vatr = -epsilon;
      } else {
        Vrep = 0.0;
      }
    }
    return {Vatr, Vrep};
  }

  static def V_dV(Real dist, Real sigma, Real epsilon)->V_dV_t {
    Real d_lin = sigma * 0.6;
    Real cpoly_dmin = 4.5;
    if (sigma > cpoly_dmin) cpoly_dmin = sigma;

    Real cpoly_dmax = 6.0;
    if (cpoly_dmin > cpoly_dmax - 0.1) cpoly_dmin = cpoly_dmax - 0.1;

    Real lj, d_lj_d_dist;

    if (dist < d_lin) {
      auto vdw_at_d_lin = vdw<Real>::V_dV(d_lin, sigma, epsilon);
      lj = vdw_at_d_lin.V + vdw_at_d_lin.dV_ddist * (dist - d_lin);
      d_lj_d_dist = vdw_at_d_lin.dV_ddist;
    } else if (dist < cpoly_dmin) {
      auto vdw_at_dist = vdw<Real>::V_dV(dist, sigma, epsilon);
      lj = vdw_at_dist.V;
      d_lj_d_dist = vdw_at_dist.dV_ddist;
    } else if (dist < cpoly_dmax) {
      auto vdw_at_cpoly_dmin = vdw<Real>::V_dV(cpoly_dmin, sigma, epsilon);
      tie(lj, d_lj_d_dist) = interpolate_to_zero_V_dV(
          dist,
          cpoly_dmin,
          vdw_at_cpoly_dmin.V,
          vdw_at_cpoly_dmin.dV_ddist,
          cpoly_dmax);
    } else {
      lj = 0.0;
      d_lj_d_dist = 0.0;
    }

    Real Vatr, Vrep, d_Vatr_dd, d_Vrep_dd;
    if (dist < sigma) {
      Vatr = -epsilon;
      Vrep = lj + epsilon;
      d_Vatr_dd = 0.0;
      d_Vrep_dd = d_lj_d_dist;
    } else {
      Vatr = lj;
      Vrep = 0.0;
      d_Vatr_dd = d_lj_d_dist;
      d_Vrep_dd = 0.0;
    }

    return {Vatr, Vrep, d_Vatr_dd, d_Vrep_dd};
  }
};

#undef def

}  // namespace potentials
}  // namespace fa_intra
}  // namespace score
}  // namespace tmol
