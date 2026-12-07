#include "box.hpp"

#include <random>

BoxRegion::BoxRegion(const Eigen::Vector3d &lo, const Eigen::Vector3d &hi,
                     int normal_dir)
    : lo_(lo), hi_(hi), normal_dir_(normal_dir) {}

bool BoxRegion::contains(const Eigen::Vector3d &x) const {
  for (int d = 0; d < 3; d++) {
    if (x(d) < lo_(d) || x(d) > hi_(d))
      return false;
  }
  return true;
}

Eigen::Vector3d BoxRegion::sample(std::mt19937_64 &rng) const {
  std::uniform_real_distribution<double> U(0.0, 1.0);
  Eigen::Vector3d x;
  for (int d = 0; d < 3; d++) {
    x(d) = lo_(d) + (hi_(d) - lo_(d)) * U(rng);
  }
  return x;
}

double BoxRegion::volume() const { return (hi_ - lo_).prod(); }

double BoxRegion::base_area() const {
  const Eigen::Vector3d L = hi_ - lo_;
  return L.prod() / L(normal_dir_);
}