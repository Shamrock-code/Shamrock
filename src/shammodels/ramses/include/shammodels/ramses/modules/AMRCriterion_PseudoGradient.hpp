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
 * @file AMRCriterion_PseudoGradient.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief AMR refinement criterion based on the pseudo-gradient of the pressure in each block
 *
 */

#include "shambackends/vec.hpp"
#include "shammodels/ramses/SolverConfig.hpp"
#include "shammodels/ramses/solvegraph/OrientedAMRGraphEdge.hpp"
#include "shamrock/solvergraph/DistributedBuffers.hpp"
#include "shamrock/solvergraph/IFieldSpan.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    /* ------------------- inputs ------------------- */                                           \
    X_RO(shamrock::solvergraph::Indexes<u32>, block_counts)                                        \
    X_RO(AMRGraphEdge, cell_neigh_graph)                                                           \
    X_RO(shamrock::solvergraph::IFieldSpan<TgridVec>, spans_block_min)                             \
    X_RO(shamrock::solvergraph::IFieldSpan<TgridVec>, spans_block_max)                             \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, spans_press)                                    \
                                                                                                   \
    /* ------------------- outputs ------------------- */                                          \
    X_RW(shamrock::solvergraph::DistributedBuffers<u32>, refine_flags)                             \
    X_RW(shamrock::solvergraph::DistributedBuffers<u32>, derefine_flags)

namespace shammodels::basegodunov::modules {

    /**
     * @brief Flag the blocks to refine or derefine based on the pseudo-gradient of the pressure
     *
     * The error of a block is the max over its cells of the pressure pseudo-gradient. A block is
     * flagged for refinement if its error is larger than error_max (and it can still be split),
     * and for derefinement if its error is smaller than error_min * error_max.
     * The flags are 1 if set, 0 otherwise, with one entry per block.
     */
    template<class Tvec, class TgridVec>
    class AMRCriterion_PseudoGradient : public shamrock::solvergraph::INode {
        using Tscal    = shambase::VecComponent<Tvec>;
        using AMRBlock = typename SolverConfig<Tvec, TgridVec>::AMRBlock;

        // alias so the template-argument comma does not split the NODE_EDGES macro arguments
        using AMRGraphEdge = solvergraph::OrientedAMRGraphEdge<Tvec, TgridVec>;

        Tscal error_min;
        Tscal error_max;

        public:
        AMRCriterion_PseudoGradient(Tscal error_min, Tscal error_max)
            : error_min(error_min), error_max(error_max) {}

        EXPAND_NODE_EDGES(NODE_EDGES)

        void _impl_evaluate_internal();

        inline virtual std::string _impl_get_label() const { return "AMRCriterion_PseudoGradient"; }

        virtual std::string _impl_get_tex() const;
    };

} // namespace shammodels::basegodunov::modules

#undef NODE_EDGES
