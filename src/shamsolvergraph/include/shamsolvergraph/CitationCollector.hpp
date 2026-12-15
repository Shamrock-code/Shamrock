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
 * @file CitationCollector.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Gather the citations of the nodes of a solver graph
 */

#include "shambase/aliases_int.hpp"
#include "shamsolvergraph/Citation.hpp"
#include "shamsolvergraph/SolverGraph.hpp"
#include "shamsolvergraph/node/INode.hpp"
#include <set>

namespace shamrock::solvergraph {

    /**
     * @brief Walks nodes and graphs, and gathers the citations of every node it reaches
     *
     * A node is visited once even when it is reached several times (e.g. registered in the graph
     * and also nested in a sequence). Results are ordered by key, then by node label and note,
     * so they do not depend on traversal order.
     *
     * @code{.cpp}
     * CitationCollector collector;
     * collector.add_graph(storage.solver_graph);
     * collector.add_node(*storage.solver_sequence);
     * const CitationUses &uses = collector.get_uses();
     * @endcode
     */
    class CitationCollector {
        public:
        /// Add the citations of `node` and of every node nested in it
        void add_node(const INode &node);

        /// Add the citations of every node registered in `graph` (and of their nested nodes)
        void add_graph(const SolverGraph &graph);

        /// Citation key -> uses, as collected so far
        inline const CitationUses &get_uses() const { return uses; }

        private:
        std::set<u64> visited_nodes;
        CitationUses uses;
    };

} // namespace shamrock::solvergraph
