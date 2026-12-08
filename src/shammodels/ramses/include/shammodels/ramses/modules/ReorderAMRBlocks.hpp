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
 * @file ReorderAMRBlocks.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Solver graph node sorting the AMR blocks of patches along the Morton curve
 *
 */

#include "shammath/AABB.hpp"
#include "shamrock/solvergraph/IPatchDataLayerRefs.hpp"
#include "shamrock/solvergraph/ScalarsEdge.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    /* inputs */                                                                                   \
    X_RO(shamrock::solvergraph::ScalarsEdge<bool>, should_reorder_blocks)                          \
    X_RO(shamrock::solvergraph::ScalarsEdge<shammath::AABB<TgridVec>>, patch_boxes)                \
    /* outputs */                                                                                  \
    X_RW(shamrock::solvergraph::IPatchDataLayerRefs, patchdatas)

namespace shammodels::basegodunov::modules {

    /**
     * @brief Solver graph node sorting the AMR blocks of the selected patches along the Morton
     * curve
     *
     * For every patch whose entry in should_reorder_blocks is true, the blocks of the
     * corresponding patchdata are reordered along the Morton curve, with the Morton codes
     * computed relative to the patch box given in patch_boxes.
     */
    template<class TgridVec>
    class ReorderAMRBlocks : public shamrock::solvergraph::INode {
        public:
        ReorderAMRBlocks() = default;

        EXPAND_NODE_EDGES(NODE_EDGES)

        void _impl_evaluate_internal();

        inline virtual std::string _impl_get_label() const { return "ReorderAMRBlocks"; };

        virtual std::string _impl_get_tex() const;
    };

} // namespace shammodels::basegodunov::modules

#undef NODE_EDGES
