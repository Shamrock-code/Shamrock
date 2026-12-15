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

#include "shamcomm/logs.hpp"
#include "shamcomm/worldInfo.hpp"
#include "shamsolvergraph/Citation.hpp"
#include "shamsolvergraph/SolverGraph.hpp"
#include <optional>

namespace shammodels::common {

    /// Citations of every node registered in `graph` (and nested in them), plus the Shamrock paper
    inline shamrock::solvergraph::CitationUses get_solver_citations(
        const shamrock::solvergraph::SolverGraph &graph) {

        shamrock::solvergraph::CitationUses uses = graph.get_citations();
        uses[shamrock::solvergraph::shamrock_paper_key].insert({"Shamrock", "Shamrock code"});
        return uses;
    }

    inline void log_solver_citations(
        const shamrock::solvergraph::SolverGraph &graph,
        std::optional<std::string> log_message = "Bibliography in use in current solvergraph:") {

        if (shamcomm::world_rank() == 0) {
            if (log_message) {
                shamcomm::logs::raw_ln(*log_message);
            }
            shamcomm::logs::raw_ln(get_solver_citations(graph).to_string());
        }
    }
} // namespace shammodels::common
