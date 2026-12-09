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
 * @file enum_MHDDensityWeighting.hpp
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief SPMHD density weighting of the magnetic gradient operators enum + string conversion
 */

#include "shambase/exception.hpp"
#include <type_traits>
#include <stdexcept>
#include <string>

namespace shammodels {

    /**
     * @brief Density weighting xi of the SPH gradient operators used by the magnetic terms
     *
     * The magnetic tension, the tensile instability correction, the induction equation (with the
     * divergence cleaning term), the artificial resistivity and the divergence of B are
     * discretised with a free scalar weight xi (Narvaez Coral, Tricco & Lapeyre 2026, sec. II.3).
     * The isotropic part of the stress (gas + magnetic pressure) always uses the standard
     * weighting.
     */
    enum class MHDDensityWeighting {
        /// xi = rho, the pair terms are weighted by 1/rho_a^2 and 1/rho_b^2 (standard SPMHD)
        Standard,
        /// xi = 1, the pair terms are weighted by 1/(rho_a rho_b), i.e. the densities enter
        /// through their geometric mean. Much less dissipative across steep density gradients.
        Geometric,
    };

    /// Convert a MHDDensityWeighting to its string representation (used in JSON & logs)
    inline std::string mhd_density_weighting_to_string(MHDDensityWeighting w) {
        switch (w) {
        case MHDDensityWeighting::Standard : return "standard";
        case MHDDensityWeighting::Geometric: return "geometric";
        }
        shambase::throw_unimplemented();
        return "";
    }

    /// Parse a MHDDensityWeighting from its string representation (used in JSON)
    inline MHDDensityWeighting mhd_density_weighting_from_string(const std::string &s) {
        if (s == "standard") {
            return MHDDensityWeighting::Standard;
        } else if (s == "geometric") {
            return MHDDensityWeighting::Geometric;
        }
        shambase::throw_with_loc<std::invalid_argument>(
            "unknown MHD density weighting '" + s
            + "', valid values are 'standard' and 'geometric'");
        return MHDDensityWeighting::Standard;
    }

    // Compile time tag of a MHDDensityWeighting value (empty, can be captured by a kernel)
    template<MHDDensityWeighting w>
    using MHDDensityWeightingTag = std::integral_constant<MHDDensityWeighting, w>;

    /**
     * @brief Call func with the compile time tag of the runtime weighting w
     */
    template<class Func>
    inline void dispatch_mhd_density_weighting(MHDDensityWeighting w, Func &&func) {
        switch (w) {
        case MHDDensityWeighting::Standard:
            func(MHDDensityWeightingTag<MHDDensityWeighting::Standard>{});
            return;
        case MHDDensityWeighting::Geometric:
            func(MHDDensityWeightingTag<MHDDensityWeighting::Geometric>{});
            return;
        }
        shambase::throw_unimplemented();
    }

} // namespace shammodels
