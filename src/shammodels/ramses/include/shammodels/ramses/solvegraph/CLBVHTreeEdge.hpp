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
 * @file CLBVHTreeEdge.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Solver graph edge holding one CompressedLeafBVH per merged patch.
 *
 */

#include "shambase/DistributedData.hpp"
#include "shamsolvergraph/edge/IEdgeNamed.hpp"
#include "shamtree/CompressedLeafBVH.hpp"

namespace shammodels::basegodunov::solvergraph {

    /**
     * @brief Edge holding the AMR block trees, one CompressedLeafBVH per merged patch
     *
     * Same role as TreeEdge, using shamtree::CompressedLeafBVH instead of the legacy RadixTree.
     */
    template<class Umorton, class TgridVec>
    class CLBVHTreeEdge : public shamrock::solvergraph::IEdgeNamed {
        public:
        using IEdgeNamed::IEdgeNamed;
        using RTree = shamtree::CompressedLeafBVH<Umorton, TgridVec, 3>;

        shambase::DistributedData<RTree> trees;

        inline auto extract_trees() { return std::move(trees); }

        inline virtual void free_alloc() { trees = {}; }
    };

} // namespace shammodels::basegodunov::solvergraph
