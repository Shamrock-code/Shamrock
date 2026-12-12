// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#pragma once

/**
 * @file metrics.hpp
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief Fixed space-time metrics for general relativistic SPH (header only, device usable).
 *
 * Follows Liptai & Price (2019, MNRAS 485, 819), eq. (11) and Appendix C. Units are
 * \f$ G = c = 1 \f$; index 0 is \f$ t \f$ and indices 1 to 3 are \f$ x, y, z \f$.
 *
 * \code{.cpp}
 * shamphys::metrics::KerrBLCartesian<f64> kerr{1.0, 0.9}; // M = 1, a = 0.9
 * f64_3 pos = {3., 1., 0.5};
 *
 * auto g    = shamphys::metrics::gcovar(kerr, pos);         // g_{mu nu}
 * auto ginv = shamphys::metrics::gcontra(kerr, pos);         // g^{mu nu}, analytic inverse
 * auto dg   = shamphys::metrics::dgcovar_dx(kerr, pos);     // d g_{mu nu} / d x^i, exact
 * auto adm  = shamphys::metrics::decompose_3p1(kerr, pos); // alpha, beta, gamma (eq. 11)
 * \endcode
 */

#include "shamphys/metrics/KerrBLCartesian.hpp"
#include "shamphys/metrics/Minkowski.hpp"
#include "shamphys/metrics/SchwarzschildCartesian.hpp"
#include "shamphys/metrics/metric_utils.hpp"
