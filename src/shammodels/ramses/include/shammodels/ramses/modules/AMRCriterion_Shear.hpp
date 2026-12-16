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
 * @file AMRCriterion_Shear.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief AMR refinement criterion based on the normalized shear of the velocity in each block
 *
 */

#include "shambackends/vec.hpp"
#include "shammodels/common/amr/GridCoordTransform.hpp"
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
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, spans_rho)                                      \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, spans_press)                                    \
    X_RO(shamrock::solvergraph::IFieldSpan<Tvec>, spans_vel)                                       \
                                                                                                   \
    /* ------------------- outputs ------------------- */                                          \
    X_RW(shamrock::solvergraph::DistributedBuffers<u32>, refine_flags)                             \
    X_RW(shamrock::solvergraph::DistributedBuffers<u32>, derefine_flags)

namespace shammodels::basegodunov::modules {

    /**
     * @brief Flag the blocks to refine or derefine based on the normalized shear of the velocity
     *
     * The shear of a block is the max over its cells of the velocity shear normalized by the
     * sound speed \f$ c_s = \sqrt{\gamma P / \rho} \f$. A block is flagged for refinement if its
     * shear is larger than threshold^2 (and it can still be split), and for derefinement if it is
     * smaller than threshold^2 / 4.
     * The flags are 1 if set, 0 otherwise, with one entry per block.
     */
    template<class Tvec, class TgridVec>
    class AMRCriterion_Shear : public shamrock::solvergraph::INode {
        using Tscal    = shambase::VecComponent<Tvec>;
        using AMRBlock = typename SolverConfig<Tvec, TgridVec>::AMRBlock;

        // alias so the template-argument comma does not split the NODE_EDGES macro arguments
        using AMRGraphEdge = solvergraph::OrientedAMRGraphEdge<Tvec, TgridVec>;

        Tscal threshold;
        Tscal gamma;
        GridCoordTransform<Tvec, TgridVec> transform;

        public:
        AMRCriterion_Shear(
            Tscal threshold, Tscal gamma, GridCoordTransform<Tvec, TgridVec> transform)
            : threshold(threshold), gamma(gamma), transform(transform) {}

        EXPAND_NODE_EDGES(NODE_EDGES)

        void _impl_evaluate_internal();

        inline virtual std::string _impl_get_label() const { return "AMRCriterion_Shear"; }

        virtual std::string _impl_get_tex() const;
    };

} // namespace shammodels::basegodunov::modules

#undef NODE_EDGES
