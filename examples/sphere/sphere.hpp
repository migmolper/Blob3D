/**
 * @file examples/sphere/sphere.hpp
 * @author Miguel Molinos (@migmolper)
 * @brief Sphere boundary condition.
 * @version 0.1
 * @date 2023-05-19
 *
 * @copyright Copyright (c) 2023
 *
 */

#ifndef BC_SPHERE_HPP
#define BC_SPHERE_HPP

#include "Macros.hpp"
#include <string>

class BC_Sphere : public boundaryCondition {
public:
  /**
   * @brief Constructor of the Sphere class
   * @param radius_sphere Radius of the sphere
   * @param center_sphere Center of the sphere
   * @param penalty Penalty stiffness
   */
  BC_Sphere(PetscScalar radius_sphere, const Eigen::Vector3d center_sphere,
            PetscScalar penalty)
      : radius_sphere(radius_sphere), center_sphere(center_sphere),
        penalty(penalty) {}

  /**
   * @brief Destructor
   */
  ~BC_Sphere() override {}

  /**
   * @brief Add the barrier potential to the JKO system
   * @param JKO_system JKO system
   * @param x_k1 Position of the particles at the previous time step
   * @param mass Mass of the particles
   * @return PetscErrorCode
   */
  PetscErrorCode add_barrier_potential(PetscScalar *V,
                                       const Eigen::Vector3d x_u_k1) const override;

  /**
   * @brief Add the barrier forces to the JKO system
   * @param D_JKO_Dq Derivative of the JKO system
   * @param x_k1 Position of the particles at the previous time step
   * @param mass Mass of the particles
   * @return PetscErrorCode
   */
  PetscErrorCode add_barrier_forces(Eigen::Vector3d &D_V_Dq_u,
                                    const Eigen::Vector3d x_u_k1) const override;

public:
  /** @brief Radius of the sphere */
  PetscScalar radius_sphere;
  /** @brief Penalty stiffness */
  PetscScalar penalty;
  /** @brief Center of the sphere */
  const Eigen::Vector3d center_sphere;
};

/*******************************************************/

/**
 * @brief Injection orifice reduced to a single point under the North pole.
 *
 * The paper places every particle at that point, a distance d inside the
 * sphere. Particles sitting on exactly the same coordinate are an unstable
 * equilibrium of the entropy (the density gradient vanishes by symmetry), so
 * each sample is offset by an isotropic jitter of standard deviation
 * @p jitter, small next to d, and rejected if it leaves the sphere.
 */
class InjectionPointRegion : public ParticleRegion {
public:
  InjectionPointRegion(const Eigen::Vector3d &x, double jitter, double radius,
                       const Eigen::Vector3d &center)
      : x_(x), jitter_(jitter), radius_(radius), center_(center) {}

  bool contains(const Eigen::Vector3d &) const override { return false; }
  Eigen::Vector3d sample(std::mt19937_64 &rng) const override;
  double volume() const override { return 0.0; }
  double base_area() const override { return 0.0; }

private:
  Eigen::Vector3d x_;
  double jitter_;
  double radius_;
  Eigen::Vector3d center_;
};

/*******************************************************/

/**
 * @brief Insert n particles of equal mass on [0, T0], one schedule shared by
 * every MPI rank.
 *
 * Particle k is due at t = k T0 / n. Particles already present at t = 0
 * (the first one, placed in the initial dump) count as delivered.
 */
class SphereInjectionBC : public PracticleFactory {
public:
  SphereInjectionBC(const ParticleRegion &layer, ParticleTemplate particle,
                    PetscInt n_total, double inject_time, PetscInt already)
      : PracticleFactory(layer, particle, "north-pole"), n_total_(n_total),
        inject_time_(inject_time), delivered_(already) {}

  PetscInt particle_change(PetscInt n_layer, double time, double dt) override;

private:
  PetscInt n_total_;
  double inject_time_;
  PetscInt delivered_;
};

#endif /* SPHERE_HPP */