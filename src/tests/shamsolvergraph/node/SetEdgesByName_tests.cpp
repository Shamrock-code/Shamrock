// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shamsolvergraph/SolverGraph.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"
#include "shamtest/shamtest.hpp"
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    X_RO(shamrock::solvergraph::IDataEdge<u32>, in_a)                                              \
    X_RO(shamrock::solvergraph::IDataEdge<u32>, in_b)                                              \
    X_RW(shamrock::solvergraph::IDataEdge<u32>, out)

    class SumByNameNode : public shamrock::solvergraph::INode {
        public:
        EXPAND_NODE_EDGES(NODE_EDGES)

        void _impl_evaluate_internal() override {
            auto edges     = get_edges();
            edges.out.data = edges.in_a.data * 10 + edges.in_b.data;
        }

        std::string _impl_get_label() const override { return "SumByName"; }
        std::string _impl_get_tex() const override { return ""; }
    };

#undef NODE_EDGES

#define NODE_EDGES(X_RO, X_RW) X_RW(shamrock::solvergraph::IDataEdge<u32>, single)

    class SingleEdgeByNameNode : public shamrock::solvergraph::INode {
        public:
        EXPAND_NODE_EDGES(NODE_EDGES)

        void _impl_evaluate_internal() override { get_edges().single.data = 7; }

        std::string _impl_get_label() const override { return "SingleEdgeByName"; }
        std::string _impl_get_tex() const override { return ""; }
    };

#undef NODE_EDGES

#define NODE_EDGES(X_RO, X_RW, X_RO_OPTIONAL, X_RW_OPTIONAL)                                       \
    X_RO_OPTIONAL(shamrock::solvergraph::IDataEdge<u32>, opt_in)                                   \
    X_RW(shamrock::solvergraph::IDataEdge<u32>, out)                                               \
    X_RW_OPTIONAL(shamrock::solvergraph::IDataEdge<u32>, opt_out)

    class OptionalByNameNode : public shamrock::solvergraph::INode {
        public:
        EXPAND_NODE_EDGES_OPTIONAL(NODE_EDGES)

        void _impl_evaluate_internal() override {
            auto edges     = get_edges();
            edges.out.data = edges.opt_in.has_value() ? edges.opt_in.value().get().data : 0u;
            if (edges.opt_out.has_value()) {
                edges.opt_out.value().get().data = 99;
            }
        }

        std::string _impl_get_label() const override { return "OptionalByName"; }
        std::string _impl_get_tex() const override { return ""; }
    };

#undef NODE_EDGES

    /// Graph holding u32 data edges "a" (=1), "b" (=2), "out", "out2" and a bool edge "flag"
    shamrock::solvergraph::SolverGraph make_graph() {
        using namespace shamrock::solvergraph;
        SolverGraph graph{};
        graph.register_edge_ptr_base("a", IDataEdge<u32>::make_shared("a", "a"));
        graph.register_edge_ptr_base("b", IDataEdge<u32>::make_shared("b", "b"));
        graph.register_edge_ptr_base("out", IDataEdge<u32>::make_shared("out", "out"));
        graph.register_edge_ptr_base("out2", IDataEdge<u32>::make_shared("out2", "out2"));
        graph.register_edge_ptr_base("flag", IDataEdge<bool>::make_shared("flag", "flag"));
        graph.get_edge_ref<IDataEdge<u32>>("a").data = 1;
        graph.get_edge_ref<IDataEdge<u32>>("b").data = 2;
        return graph;
    }

    /// Return the message of the std::invalid_argument thrown by `f`, or "" if nothing is thrown
    template<class Func>
    std::string invalid_argument_message(Func &&f) {
        try {
            f();
        } catch (const std::invalid_argument &e) {
            return e.what();
        }
        return "";
    }

    bool contains(const std::string &s, const std::string &sub) {
        return s.find(sub) != std::string::npos;
    }

} // namespace

NEW_TEST(Unittest, "shamsolvergraph/node/SetEdgesByName", 1) {
    using namespace shamrock::solvergraph;

    { // set by name resolves the same edges as the shared_ptr overload
        auto graph = make_graph();

        SumByNameNode by_name;
        by_name.set_edges(graph, "a", "b", "out");

        SumByNameNode by_ptr;
        by_ptr.set_edges(
            graph.get_edge_ptr<IDataEdge<u32>>("a"),
            graph.get_edge_ptr<IDataEdge<u32>>("b"),
            graph.get_edge_ptr<IDataEdge<u32>>("out"));

        REQUIRE_EQUAL(by_name.get_ro_edges().size(), by_ptr.get_ro_edges().size());
        REQUIRE_EQUAL(by_name.get_rw_edges().size(), by_ptr.get_rw_edges().size());
        for (size_t i = 0; i < by_ptr.get_ro_edges().size(); i++) {
            REQUIRE(by_name.get_ro_edges()[i] == by_ptr.get_ro_edges()[i]);
        }
        for (size_t i = 0; i < by_ptr.get_rw_edges().size(); i++) {
            REQUIRE(by_name.get_rw_edges()[i] == by_ptr.get_rw_edges()[i]);
        }

        by_name.evaluate();
        REQUIRE_EQUAL(graph.get_edge_ref<IDataEdge<u32>>("out").data, u32{12});
    }

    { // a const graph works too, and the edge order follows NODE_EDGES
        const auto graph = make_graph();
        SumByNameNode node;
        node.set_edges(graph, "b", "a", "out");
        node.evaluate();
        REQUIRE_EQUAL(graph.get_edge_ref<IDataEdge<u32>>("out").data, u32{21});
    }

    { // single edge node
        auto graph = make_graph();
        SingleEdgeByNameNode node;
        node.set_edges(graph, "out"); // string literal, no ambiguity
        node.evaluate();
        REQUIRE_EQUAL(graph.get_edge_ref<IDataEdge<u32>>("out").data, u32{7});
    }

    { // wrong type throws, naming the node, the edge parameter and the graph edge
        auto graph = make_graph();
        SumByNameNode node;
        std::string msg = invalid_argument_message([&]() {
            node.set_edges(graph, "a", "flag", "out");
        });
        REQUIRE(contains(msg, "SumByName"));
        REQUIRE(contains(msg, "`in_b`"));
        REQUIRE(contains(msg, "\"flag\""));
        REQUIRE(contains(msg, "not of the expected type"));
        REQUIRE_EQUAL(node.get_ro_edges().size(), 0);
    }

    { // missing name throws, naming the node, the edge parameter and the graph edge
        auto graph = make_graph();
        SumByNameNode node;
        std::string msg = invalid_argument_message([&]() {
            node.set_edges(graph, "a", "b", "does_not_exist");
        });
        REQUIRE(contains(msg, "SumByName"));
        REQUIRE(contains(msg, "`out`"));
        REQUIRE(contains(msg, "\"does_not_exist\""));
        REQUIRE(contains(msg, "has no edge named"));
        REQUIRE_EQUAL(node.get_rw_edges().size(), 0);
    }
}

NEW_TEST(Unittest, "shamsolvergraph/node/SetEdgesByNameOptional", 1) {
    using namespace shamrock::solvergraph;

    { // nullopt -> null-opt edge
        auto graph = make_graph();
        OptionalByNameNode node;
        node.set_edges(graph, std::nullopt, "out", std::nullopt);
        REQUIRE(is_null_opt_edge(node.get_ro_edges()[0]));
        REQUIRE(is_null_opt_edge(node.get_rw_edges()[1]));
        node.evaluate();
        REQUIRE_EQUAL(graph.get_edge_ref<IDataEdge<u32>>("out").data, u32{0});
    }

    { // optional with a name resolves like the shared_ptr overload
        auto graph = make_graph();
        OptionalByNameNode node;
        node.set_edges(graph, "b", "out", "out2");
        REQUIRE(node.get_ro_edges()[0] == graph.get_edge_ptr_base("b"));
        REQUIRE(node.get_rw_edges()[1] == graph.get_edge_ptr_base("out2"));
        node.evaluate();
        REQUIRE_EQUAL(graph.get_edge_ref<IDataEdge<u32>>("out").data, u32{2});
        REQUIRE_EQUAL(graph.get_edge_ref<IDataEdge<u32>>("out2").data, u32{99});
    }

    { // a named optional edge is still checked
        auto graph = make_graph();
        OptionalByNameNode node;
        std::string msg = invalid_argument_message([&]() {
            node.set_edges(graph, "flag", "out", std::nullopt);
        });
        REQUIRE(contains(msg, "`opt_in`"));
        REQUIRE(contains(msg, "\"flag\""));

        msg = invalid_argument_message([&]() {
            node.set_edges(graph, std::nullopt, "out", std::optional<std::string>{"nope"});
        });
        REQUIRE(contains(msg, "`opt_out`"));
        REQUIRE(contains(msg, "\"nope\""));
    }
}
