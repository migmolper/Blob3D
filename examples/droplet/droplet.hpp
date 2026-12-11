/**
 * @file examples/droplet/droplet.hpp
 * @brief Container and equilibrium interface of the Cahn-Hilliard energy.
 */

#ifndef DROPLET_HPP
#define DROPLET_HPP

#include "Macros.hpp"
#include <cmath>
#include <vector>

/**
 * @brief Container of the drop: V = C/2 (|x| - R)^2 outside the wall |x| = R.
 *
 * |x| is measured in the first @p n_open directions (3: sphere, 2: cylinder,
 * 1: slab). A curved drop has a positive chemical potential, so in free space
 * it evaporates into a dilute halo. The wall closes the system and lets the
 * drop reach equilibrium with its vapour.
 */
class BC_Container : public boundaryCondition {
public:
  BC_Container(PetscScalar radius, int n_open, PetscScalar penalty)
      : radius(radius), n_open(n_open), penalty(penalty) {}

  ~BC_Container() override {}

  PetscErrorCode
  add_barrier_potential(PetscScalar *V,
                        const Eigen::Vector3d x_u_k1) const override {
    const PetscScalar gap = x_u_k1.head(n_open).norm() - radius;
    *V = gap > 0.0 ? 0.5 * penalty * gap * gap : 0.0;
    return PETSC_SUCCESS;
  }

  PetscErrorCode
  add_barrier_forces(Eigen::Vector3d &D_V_Dq_u,
                     const Eigen::Vector3d x_u_k1) const override {
    const PetscScalar r = x_u_k1.head(n_open).norm();
    D_V_Dq_u.setZero();
    if (r > radius)
      D_V_Dq_u.head(n_open) =
          penalty * (r - radius) / r * x_u_k1.head(n_open);
    return PETSC_SUCCESS;
  }

private:
  PetscScalar radius;
  int n_open;
  PetscScalar penalty;
};

/*******************************************************/

/**
 * Flat equilibrium interface of E = int W(rho)/eps + eps/2 |grad rho|^2 with
 * W = rho^2 (rho-1)^2 / 4. Equipartition, eps rho' = -sqrt(2 W), gives
 *   rho(x) = (1 - tanh((x - x0)/l)) / 2,   l = 2 sqrt(2) eps,
 * and the energy per unit area sigma = int_0^1 sqrt(2 W) = 1/(6 sqrt(2)).
 */
inline double EquilibriumWidth(double epsilon) {
  return 2.0 * std::sqrt(2.0) * epsilon;
}
inline double SurfaceTension() { return 1.0 / (6.0 * std::sqrt(2.0)); }

/*******************************************************/

/** @brief rho = B + (A - B) (1 - tanh((r - r0)/l)) / 2, A drop, B vapour. */
struct InterfaceFit {
  double A{1.0}, B{0.0}, r0{0.0}, l{1.0};
  double rms{0.0};

  double operator()(double r) const {
    return B + 0.5 * (A - B) * (1.0 - std::tanh((r - r0) / l));
  }
};

/** @brief Least-squares fit of the tanh profile (Levenberg-Marquardt). */
inline InterfaceFit FitInterface(const std::vector<double> &r,
                                 const std::vector<double> &rho,
                                 InterfaceFit fit) {
  auto cost = [&](const InterfaceFit &f) {
    double c = 0.0;
    for (size_t i = 0; i < r.size(); i++)
      c += (rho[i] - f(r[i])) * (rho[i] - f(r[i]));
    return c;
  };
  double c = cost(fit), lambda = 1e-3;
  for (int it = 0; it < 200 && lambda < 1e12; it++) {
    Eigen::Matrix4d H = Eigen::Matrix4d::Zero();
    Eigen::Vector4d g = Eigen::Vector4d::Zero();
    for (size_t i = 0; i < r.size(); i++) {
      const double t = std::tanh((r[i] - fit.r0) / fit.l);
      const double s = 0.5 * (fit.A - fit.B) * (1.0 - t * t) / fit.l;
      const Eigen::Vector4d J(0.5 * (1.0 - t), s,
                              s * (r[i] - fit.r0) / fit.l, 0.5 * (1.0 + t));
      H += J * J.transpose();
      g += J * (rho[i] - fit(r[i]));
    }
    H.diagonal() *= 1.0 + lambda;
    const Eigen::Vector4d d = H.ldlt().solve(g);
    InterfaceFit trial = fit;
    trial.A += d(0);
    trial.r0 += d(1);
    trial.l += d(2);
    trial.B += d(3);
    const double c_trial = trial.l > 0.0 ? cost(trial) : 2.0 * c + 1.0;
    if (c_trial <= c) {
      const bool done = c - c_trial <= 1e-14 * c;
      fit = trial;
      c = c_trial;
      lambda *= 0.1;
      if (done)
        break;
    } else {
      lambda *= 10.0;
    }
  }
  fit.rms = std::sqrt(c / r.size());
  return fit;
}

#endif /* DROPLET_HPP */
