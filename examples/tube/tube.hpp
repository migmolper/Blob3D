/**
 * @file examples/tube/tube.hpp
 * @author Miguel Molinos ([migmolper](https://github.com/migmolper))
 * @brief Barrier potential confining particles to a circular tube.
 * @version 0.1
 * @date 2026-12-04
 *
 * Penalty barrier of Pandolfi, Romero & Ortiz (2025), Eq. (20):
 *
 *   Psi(x) = C/2 dist^2(x, Omega),
 *
 * for the tube Omega = {r <= R, z_lo <= z <= z_hi}, with r the distance to the
 * axis (parallel to z through (x_c, y_c)). The barrier is one-sided: it vanishes
 * inside Omega. To use the external half of a Dirichlet layer as a particle
 * buffer (Sec. 4.2), place the corresponding end wall a distance b outside the
 * physical boundary.
 *
 * @copyright Copyright (c) 2026
 */

#ifndef BC_TUBE_HPP
#define BC_TUBE_HPP

#include "Macros.hpp"
#include <random>

class BC_Tube : public boundaryCondition {
public:
  /**
   * @param radius Tube radius R
   * @param axis_xy (x, y) coordinates of the tube axis
   * @param z_lo Position of the lower end wall
   * @param z_hi Position of the upper end wall
   * @param penalty Penalty stiffness C (paper: C = 1/dt)
   */
  BC_Tube(PetscScalar radius, const Eigen::Vector2d &axis_xy, PetscScalar z_lo,
          PetscScalar z_hi, PetscScalar penalty)
      : radius(radius), axis_xy(axis_xy), z_lo(z_lo), z_hi(z_hi),
        penalty(penalty) {}

  ~BC_Tube() override {}

  PetscErrorCode add_barrier_potential(PetscScalar *V,
                                       const Eigen::Vector3d x_u_k1) const override;

  PetscErrorCode add_barrier_forces(Eigen::Vector3d &D_V_Dq_u,
                                    const Eigen::Vector3d x_u_k1) const override;

  /** @brief Penetration vector d such that Psi = C/2 |d|^2, dPsi/dx = C d */
  Eigen::Vector3d penetration(const Eigen::Vector3d &x) const;

public:
  PetscScalar radius;
  Eigen::Vector2d axis_xy;
  PetscScalar z_lo;
  PetscScalar z_hi;
  PetscScalar penalty;
};

/*******************************************************/

/**
 * @brief Solid cylinder segment {x : s_min <= (x-o).a <= s_max,
 * |(x-o) - ((x-o).a) a| <= radius}.
 *
 * Used for the inlet/outlet layers of a tube: the base patch A_l is a disc of
 * radius @p radius normal to the axis.
 */
class CylinderSegmentRegion : public ParticleRegion {
public:
  /**
   * @param origin Point on the cylinder axis
   * @param axis Axis direction (normalized internally)
   * @param s_min Lower axial coordinate (measured from origin)
   * @param s_max Upper axial coordinate (measured from origin)
   * @param radius Radius of the disc
   */
  CylinderSegmentRegion(const Eigen::Vector3d &origin,
                        const Eigen::Vector3d &axis, double s_min,
                        double s_max, double radius);

  bool contains(const Eigen::Vector3d &x) const override;
  Eigen::Vector3d sample(std::mt19937_64 &rng) const override;
  double volume() const override;
  double base_area() const override;

private:
  Eigen::Vector3d origin_, axis_, e1_, e2_;
  double s_min_, s_max_, radius_;
};

#endif /* BC_TUBE_HPP */