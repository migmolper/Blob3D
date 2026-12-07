/**
 * @file Potentials/Advection-Diff-OpenMP.hpp
 * @brief Previous name of the Fokker-Planck blob equations.
 *
 * Kept so existing examples keep compiling. New code should include
 * Potentials/Fokker-Planck.hpp and use FokkerPlanckEquations.
 */

#ifndef ADVEC_DIFF_POTENTIAL_HPP
#define ADVEC_DIFF_POTENTIAL_HPP

#include "Potentials/Fokker-Planck.hpp"

using AdvectionDiffusionEquations = FokkerPlanckEquations;

#endif /* ADVEC_DIFF_POTENTIAL_HPP */
