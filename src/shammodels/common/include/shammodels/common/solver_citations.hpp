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
 * @file solver_citations.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Citations of a model's solver, as returned by the models' `get_bibliography()`
 */

#include "shamsolvergraph/Citation.hpp"
#include "shamsolvergraph/CitationCollector.hpp"
#include "shamsolvergraph/SolverGraph.hpp"
#include "shamsolvergraph/node/INode.hpp"

namespace shammodels::common {

    /**
     * @brief Citations of every node in `graph` and nested in `root` (if not null), plus the
     * Shamrock paper
     *
     * A solver may evaluate a root node (e.g. its `solver_sequence`) that is not registered in
     * its graph, hence both.
     */
    inline shamrock::solvergraph::CitationUses get_solver_citations(
        const shamrock::solvergraph::SolverGraph &graph, const shamrock::solvergraph::INode *root) {

        shamrock::solvergraph::CitationCollector collector;
        collector.add_graph(graph);
        if (root != nullptr) {
            collector.add_node(*root);
        }

        shamrock::solvergraph::CitationUses uses = collector.get_uses();
        uses[shamrock::solvergraph::shamrock_paper_key].insert({"Shamrock", "Shamrock code"});
        return uses;
    }

} // namespace shammodels::common
