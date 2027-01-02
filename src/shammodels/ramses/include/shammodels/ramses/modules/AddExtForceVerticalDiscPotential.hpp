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
 * @file AddExtForceVerticalDiscPotential.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Add the thin disc vertical acceleration of a central mass at cylindrical radius R0 at
 * the center of each cell, a_z = -GMz / (R0^2 sqrt(R0^2 + z^2)), which reduces to -Omega_K^2 z
 * for z << R0.
 */

#include "shambackends/vec.hpp"
#include "shamrock/solvergraph/IFieldSpan.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamrock/solvergraph/ScalarEdge.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    /* ------------------- inputs ------------------- */                                           \
    X_RO(shamrock::solvergraph::Indexes<u32>, sizes)                                               \
    X_RO(                                                                                          \
        shamrock::solvergraph::IFieldSpan<Tvec>,                                                   \
        spans_coordinates) /* center coordinates of each cell */                                   \
    X_RO(shamrock::solvergraph::ScalarEdge<Tscal>, constant_G) /* Grav Constant*/                  \
                                                                                                   \
    /* ------------------- outputs ------------------- */                                          \
    X_RW(shamrock::solvergraph::IFieldSpan<Tvec>, spans_a_ext)

namespace shammodels::basegodunov::modules {

    /// Add the thin disc vertical acceleration of a central mass M at cylindrical radius R0,
    /// a_z = -G M z / (R0^2 sqrt(R0^2 + z^2)) (same force as the SPH solver's
    /// `VerticalDiscPotential`, see `shammodels::common::modules::AddForceVerticalDiscPotential`)
    template<class Tvec>
    class AddExtForceVerticalDiscPotential : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        u32 block_size;     ///< number of cells per block
        Tscal central_mass; ///< mass of the central object
        Tscal R0;           ///< cylindrical radius of the local patch of disc

        public:
        AddExtForceVerticalDiscPotential(u32 block_size, Tscal central_mass, Tscal R0)
            : block_size(block_size), central_mass(central_mass), R0(R0) {}

        EXPAND_NODE_EDGES(NODE_EDGES)

        void _impl_evaluate_internal();

        inline virtual std::string _impl_get_label() const {
            return "AddExtForceVerticalDiscPotential";
        }

        virtual std::string _impl_get_tex() const;
    };

} // namespace shammodels::basegodunov::modules

#undef NODE_EDGES
