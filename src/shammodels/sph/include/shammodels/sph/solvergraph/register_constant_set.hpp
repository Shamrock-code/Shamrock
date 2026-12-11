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
 * @file register_constant_set.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Helper registering an edge holding a value and the node setting it in a solver graph
 *
 */

#include "shamsolvergraph/SolverGraph.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamsolvergraph/node/INode.hpp"
#include "shamsolvergraph/node/NodeSetEdge.hpp"
#include <functional>
#include <memory>
#include <string>

namespace shammodels::sph {

    /**
     * @brief Register in `solver_graph` an `IDataEdge<T>` named `name` and a node `"set_" + name`
     * setting it to the value returned by `getter`
     *
     * @return the registered `"set_" + name` node
     */
    template<class T>
    std::shared_ptr<shamrock::solvergraph::INode> register_constant_set(
        shamrock::solvergraph::SolverGraph &solver_graph,
        std::string name,
        std::function<T()> getter) {
        solver_graph.register_edge(name, shamrock::solvergraph::IDataEdge<T>("", ""));

        solver_graph.register_node(
            "set_" + name,
            shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::IDataEdge<T>>(
                [getter](shamrock::solvergraph::IDataEdge<T> &edge) {
                    edge.data = getter();
                }));

        solver_graph
            .get_node_ref<shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::IDataEdge<T>>>(
                "set_" + name)
            .set_edges(solver_graph.get_edge_ptr_base(name));

        return solver_graph.get_node_ptr_base("set_" + name);
    }

    /**
     * @brief Same as register_constant_set, but if the `"set_" + name` node is already
     * registered, return it instead of registering the constant again
     * @return the `"set_" + name` node
     */
    template<class T>
    std::shared_ptr<shamrock::solvergraph::INode> get_or_register_constant_set(
        shamrock::solvergraph::SolverGraph &solver_graph,
        std::string name,
        std::function<T()> getter) {
        if (solver_graph.has_node("set_" + name)) {
            return solver_graph.get_node_ptr_base("set_" + name);
        }
        return register_constant_set<T>(solver_graph, std::move(name), std::move(getter));
    }

} // namespace shammodels::sph
