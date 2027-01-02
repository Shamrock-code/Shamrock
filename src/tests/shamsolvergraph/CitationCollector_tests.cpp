// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shamsolvergraph/CitationCollector.hpp"
#include "shamsolvergraph/SolverGraph.hpp"
#include "shamsolvergraph/node/INode.hpp"
#include "shamsolvergraph/node/OperationIf.hpp"
#include "shamsolvergraph/node/OperationSequence.hpp"
#include "shamtest/shamtest.hpp"
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

    /// A node citing whatever it is given
    class CitingNode : public shamrock::solvergraph::INode {
        std::string label;
        std::vector<Citation> citations;

        public:
        CitingNode(std::string label, std::vector<Citation> citations)
            : label(std::move(label)), citations(std::move(citations)) {}

        void _impl_evaluate_internal() override {}
        std::string _impl_get_label() const override { return label; }
        std::string _impl_get_tex() const override { return ""; }

        std::vector<Citation> _impl_get_citations() const override { return citations; }
    };

    /// The syntax a node author writes, checked to compile in a class outside the namespace
    class PaperNode : public shamrock::solvergraph::INode {
        public:
        void _impl_evaluate_internal() override {}
        std::string _impl_get_label() const override { return "PaperNode"; }
        std::string _impl_get_tex() const override { return ""; }

        std::vector<Citation> _impl_get_citations() const override {
            return {{"KeyB", "artificial viscosity"}};
        }
    };

} // namespace

NEW_TEST(Unittest, "shamsolvergraph/CitationCollector", 1) {
    using namespace shamrock::solvergraph;

    SolverGraph graph{};

    auto a = graph.register_node(
        "a", CitingNode("NodeA", {{"KeyC", "transport step"}, {"KeyB", "forces"}}));
    auto b = std::make_shared<CitingNode>(
        "NodeB", std::vector<Citation>{{"KeyB", "forces"}, {"KeyA", "orbital"}});
    auto c = std::make_shared<PaperNode>();
    auto d = std::make_shared<CitingNode>("NodeD", std::vector<Citation>{{"KeyD", "branch"}});

    // `a` is both registered and nested, `b`, `c` and `d` are only reachable through nesting
    auto branch = std::make_shared<OperationIf>("if", d);
    graph.register_node(
        "seq", OperationSequence("seq", std::vector<std::shared_ptr<INode>>{a, b, c, branch}));

    CitationUses uses = graph.get_citations();

    REQUIRE_EQUAL(uses.size(), 4);
    REQUIRE_EQUAL(uses.at("KeyA").size(), 1);
    REQUIRE_EQUAL(uses.at("KeyC").size(), 1);
    REQUIRE_EQUAL(uses.at("KeyD").size(), 1);
    // NodeA and NodeB both cite it for "forces", PaperNode for "artificial viscosity"
    REQUIRE_EQUAL(uses.at("KeyB").size(), 3);
    REQUIRE(uses.at("KeyB").count({"NodeA", "forces"}) == 1);
    REQUIRE(uses.at("KeyB").count({"PaperNode", "artificial viscosity"}) == 1);
    REQUIRE(uses.at("KeyD").count({"NodeD", "branch"}) == 1);

    // a node reached twice is collected once
    CitationCollector collector;
    collector.add_graph(graph);
    collector.add_node(*a);
    REQUIRE(collector.get_uses() == uses);

    // empty graph
    SolverGraph empty{};
    REQUIRE(empty.get_citations().empty());
}

NEW_TEST(Unittest, "shamsolvergraph/CitationUses/to_string", 1) {
    using namespace shamrock::solvergraph;

    CitationUses uses{
        {"KeyB", {{"NodeA", "forces"}, {"NodeB", "forces"}}},
        {"KeyA", {{"NodeA", "transport step"}}},
    };

    REQUIRE_EQUAL(
        uses.to_string(),
        std::string("* KeyA (NodeA: transport step)\n* KeyB (NodeA: forces, NodeB: forces)"));
    REQUIRE_EQUAL(CitationUses{}.to_string(), std::string(""));
}
