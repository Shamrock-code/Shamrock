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
 * @file AMRCriterion_Mass.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief AMR refinement criterion based on the mass of each block
 *
 */

#include "shambackends/vec.hpp"
#include "shammodels/common/amr/GridCoordTransform.hpp"
#include "shammodels/ramses/SolverConfig.hpp"
#include "shamrock/solvergraph/DistributedBuffers.hpp"
#include "shamrock/solvergraph/IFieldSpan.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    /* ------------------- inputs ------------------- */                                           \
    X_RO(shamrock::solvergraph::Indexes<u32>, block_counts)                                        \
    X_RO(shamrock::solvergraph::IFieldSpan<TgridVec>, spans_block_min)                             \
    X_RO(shamrock::solvergraph::IFieldSpan<TgridVec>, spans_block_max)                             \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, spans_rho)                                      \
                                                                                                   \
    /* ------------------- outputs ------------------- */                                          \
    X_RW(shamrock::solvergraph::DistributedBuffers<u32>, refine_flags)                             \
    X_RW(shamrock::solvergraph::DistributedBuffers<u32>, derefine_flags)

namespace shammodels::basegodunov::modules {

    /**
     * @brief Flag the blocks to refine or derefine based on their mass
     *
     * A block is flagged for refinement if its mass is larger than 8 times the wanted mass (and it
     * can still be split), and for derefinement if its mass is smaller than the wanted mass.
     * The flags are 1 if set, 0 otherwise, with one entry per block.
     */
    template<class Tvec, class TgridVec>
    class AMRCriterion_Mass : public shamrock::solvergraph::INode {
        using Tscal    = shambase::VecComponent<Tvec>;
        using AMRBlock = typename SolverConfig<Tvec, TgridVec>::AMRBlock;

        GridCoordTransform<Tvec, TgridVec> transform;
        Tscal wanted_mass;

        public:
        AMRCriterion_Mass(GridCoordTransform<Tvec, TgridVec> transform, Tscal wanted_mass)
            : transform(transform), wanted_mass(wanted_mass) {}

        EXPAND_NODE_EDGES(NODE_EDGES)

        void _impl_evaluate_internal();

        inline virtual std::string _impl_get_label() const { return "AMRCriterion_Mass"; }

        virtual std::string _impl_get_tex() const;
    };

} // namespace shammodels::basegodunov::modules

#undef NODE_EDGES
