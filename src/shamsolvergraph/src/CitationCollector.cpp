// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file CitationCollector.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 */

#include "shamsolvergraph/CitationCollector.hpp"

namespace shamrock::solvergraph {

    void CitationCollector::add_node(const INode &node) {
        if (!visited_nodes.insert(node.get_uuid()).second) {
            return;
        }

        std::string label = node.get_label();
        for (const auto &citation : node.get_citations()) {
            uses[citation.key].insert({label, citation.note});
        }

        node.for_each_child([&](const INode &child) {
            add_node(child);
        });
    }

    void CitationCollector::add_graph(const SolverGraph &graph) {
        for (const auto &name : graph.get_node_names()) {
            add_node(graph.get_node_ref_base(name));
        }
    }

    CitationUses SolverGraph::get_citations() const {
        CitationCollector collector;
        collector.add_graph(*this);
        return collector.get_uses();
    }

} // namespace shamrock::solvergraph
