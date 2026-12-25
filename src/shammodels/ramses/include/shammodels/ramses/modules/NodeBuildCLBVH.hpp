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
 * @file NodeBuildCLBVH.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Solver graph node building one CompressedLeafBVH per merged patch on the AMR blocks.
 *
 */

#include "shammodels/ramses/solvegraph/CLBVHTreeEdge.hpp"
#include "shamrock/solvergraph/FieldRefs.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/node/INode.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    /* ------------------- inputs ------------------- */                                           \
    X_RO(shamrock::solvergraph::Indexes<u32>, sizes)                                               \
    X_RO(shamrock::solvergraph::FieldRefs<TgridVec>, block_min)                                    \
    X_RO(shamrock::solvergraph::FieldRefs<TgridVec>, block_max)                                    \
                                                                                                   \
    /* ------------------- outputs ------------------- */                                          \
    X_RW(CLBVHEdge, trees)

namespace shammodels::basegodunov::modules {

    /**
     * @brief Build the AMR block trees as CompressedLeafBVH
     *
     * Builds one shamtree::CompressedLeafBVH per merged patch from the block ranges
     * [block_min, block_max]. The bounding box is the range covered by the blocks, with its extent
     * rounded up to a power of 2 on each axis.
     *
     * A merged patch with no block is not supported and throws.
     */
    template<class Umorton, class TgridVec>
    class NodeBuildCLBVH : public shamrock::solvergraph::INode {

        u32 reduction_level = 0;

        // alias so the edge type has no comma inside the NODE_EDGES macro
        using CLBVHEdge = solvergraph::CLBVHTreeEdge<Umorton, TgridVec>;
        using RTree     = typename CLBVHEdge::RTree;

        public:
        NodeBuildCLBVH() {}

        EXPAND_NODE_EDGES(NODE_EDGES)

        void _impl_evaluate_internal();

        void _impl_reset_internal() {};

        inline virtual std::string _impl_get_label() const { return "BuildCLBVH"; };

        virtual std::string _impl_get_tex() const;
    };

} // namespace shammodels::basegodunov::modules

#undef NODE_EDGES
