/**
 * @file examples/box/box.hpp
 * @brief Axis-aligned box used as a particle-exchange layer.
 */

#ifndef BOX_REGION_HPP
#define BOX_REGION_HPP

#include "Macros.hpp"
#include <random>

/**
 * @brief Axis-aligned box layer [xmin,xmax]x[ymin,ymax]x[zmin,zmax].
 *
 * @p normal_dir (0,1,2) is the direction normal to the boundary patch; the
 * base area is the product of the two remaining edge lengths.
 */
class BoxRegion : public ParticleRegion {
public:
  BoxRegion(const Eigen::Vector3d &lo, const Eigen::Vector3d &hi,
            int normal_dir);

  bool contains(const Eigen::Vector3d &x) const override;
  Eigen::Vector3d sample(std::mt19937_64 &rng) const override;
  double volume() const override;
  double base_area() const override;

private:
  Eigen::Vector3d lo_, hi_;
  int normal_dir_;
};

#endif /* BOX_REGION_HPP */