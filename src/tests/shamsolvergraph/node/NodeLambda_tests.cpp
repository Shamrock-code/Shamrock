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
#include "shamsolvergraph/edge/IEdgeNamed.hpp"
#include "shamsolvergraph/node/NodeLambda.hpp"
#include "shamtest/shamtest.hpp"
#include <type_traits>
#include <array>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

    using shamrock::solvergraph::IDataEdge;
    using shamrock::solvergraph::NodeLambda;
    using shamrock::solvergraph::details::node_lambda_signature_t;
    using shamrock::solvergraph::details::NodeLambdaInvalidSignature;

    void free_function_node(const IDataEdge<u32> &in, IDataEdge<u32> &out) { out.data = in.data; }

    // ---------------------------------------------------------------------------------------
    // Compile time checks: signature deduction
    // ---------------------------------------------------------------------------------------

    using LambdaMixed = decltype([](IDataEdge<f64> &,
                                    const IDataEdge<u32> &,
                                    IDataEdge<u32> &,
                                    const IDataEdge<f64> &) {});
    using mixed_sig_t
        = void(IDataEdge<f64> &, const IDataEdge<u32> &, IDataEdge<u32> &, const IDataEdge<f64> &);
    static_assert(std::is_same_v<node_lambda_signature_t<LambdaMixed>, mixed_sig_t>);

    // mutable lambdas have a non-const operator()
    using LambdaMutable = decltype([count = u32{0}](IDataEdge<u32> &e) mutable {
        e.data = ++count;
    });
    static_assert(std::is_same_v<node_lambda_signature_t<LambdaMutable>, void(IDataEdge<u32> &)>);

    // noexcept lambdas
    using LambdaNoexcept = decltype([](const IDataEdge<u32> &) noexcept {});
    static_assert(
        std::is_same_v<node_lambda_signature_t<LambdaNoexcept>, void(const IDataEdge<u32> &)>);

    // function pointers
    static_assert(std::is_same_v<
                  node_lambda_signature_t<decltype(&free_function_node)>,
                  void(const IDataEdge<u32> &, IDataEdge<u32> &)>);

    // generic lambdas can not be deduced and map to the invalid signature placeholder, which
    // triggers the static_assert of the NodeLambda primary template if used
    using LambdaGeneric = decltype([](auto &) {});
    static_assert(std::is_same_v<
                  node_lambda_signature_t<LambdaGeneric>,
                  NodeLambdaInvalidSignature<LambdaGeneric>>);

    // slot mapping: lambda parameter -> ro / rw slot
    using NodeMixed = NodeLambda<mixed_sig_t>;
    static_assert(NodeMixed::edge_count == 4);
    static_assert(NodeMixed::input_count == 2);
    static_assert(NodeMixed::output_count == 2);
    static_assert(NodeMixed::is_input == std::array<bool, 4>{false, true, false, true});
    static_assert(NodeMixed::slot == std::array<std::size_t, 4>{0, 0, 1, 1});
    static_assert(std::is_same_v<NodeMixed::edge_t<1>, IDataEdge<u32>>);

} // namespace

NEW_TEST(Unittest, "shamsolvergraph/node/NodeLambda/deduction", 1) {
    using namespace shamrock::solvergraph;

    // with a label
    NodeLambda n1("label", [](const IDataEdge<u32> &a, IDataEdge<f64> &b) {
        b.data = a.data;
    });
    static_assert(
        std::is_same_v<decltype(n1), NodeLambda<void(const IDataEdge<u32> &, IDataEdge<f64> &)>>);
    REQUIRE_EQUAL(n1.get_label(), "label");

    // without a label
    NodeLambda n2([](IDataEdge<u32> &a) {
        a.data = 1;
    });
    static_assert(std::is_same_v<decltype(n2), NodeLambda<void(IDataEdge<u32> &)>>);
    REQUIRE_EQUAL(n2.get_label(), "NodeLambda");

    // from a function pointer
    NodeLambda n3("free function", &free_function_node);
    static_assert(
        std::is_same_v<decltype(n3), NodeLambda<void(const IDataEdge<u32> &, IDataEdge<u32> &)>>);

    // moving a node keeps its type (copy deduction candidate wins over the lambda guide)
    NodeLambda n4(std::move(n2));
    static_assert(std::is_same_v<decltype(n4), NodeLambda<void(IDataEdge<u32> &)>>);
    REQUIRE_EQUAL(n4.get_label(), "NodeLambda");
}

NEW_TEST(Unittest, "shamsolvergraph/node/NodeLambda/evaluate", 1) {
    using namespace shamrock::solvergraph;

    auto in_f64  = IDataEdge<f64>::make_shared("in_f64", "x");
    auto in_u32  = IDataEdge<u32>::make_shared("in_u32", "n");
    auto out_f64 = IDataEdge<f64>::make_shared("out_f64", "y");
    auto out_u32 = IDataEdge<u32>::make_shared("out_u32", "m");

    in_f64->data  = 1.5;
    in_u32->data  = 3;
    out_f64->data = 10;
    out_u32->data = 0;

    // inputs and outputs interleaved on purpose, the slot mapping must follow the constness
    NodeLambda node(
        "mixed",
        [](IDataEdge<f64> &y, const IDataEdge<u32> &n, IDataEdge<u32> &m, const IDataEdge<f64> &x) {
            y.data += x.data * n.data; // outputs are read write
            m.data = n.data + 1;
        });

    node.set_edges(out_f64, in_u32, out_u32, in_f64);

    // read only edges in lambda order of the inputs, read write edges in order of the outputs
    REQUIRE_EQUAL(node.get_ro_edges().size(), std::size_t{2});
    REQUIRE_EQUAL(node.get_rw_edges().size(), std::size_t{2});
    REQUIRE(node.get_ro_edges()[0] == in_u32);
    REQUIRE(node.get_ro_edges()[1] == in_f64);
    REQUIRE(node.get_rw_edges()[0] == out_f64);
    REQUIRE(node.get_rw_edges()[1] == out_u32);

    node.evaluate();
    REQUIRE_EQUAL(out_f64->data, 10 + 1.5 * 3);
    REQUIRE_EQUAL(out_u32->data, u32{4});
    REQUIRE_EQUAL(in_f64->data, 1.5);
    REQUIRE_EQUAL(in_u32->data, u32{3});

    // evaluating again applies the function again on the current edge state
    node.evaluate();
    REQUIRE_EQUAL(out_f64->data, 10 + 2 * 1.5 * 3);

    // rebinding the edges
    auto other_out_u32 = IDataEdge<u32>::make_shared("other", "o");
    node.set_edges(out_f64, in_u32, other_out_u32, in_f64);
    node.evaluate();
    REQUIRE_EQUAL(other_out_u32->data, u32{4});
}

NEW_TEST(Unittest, "shamsolvergraph/node/NodeLambda/derived_edges", 1) {
    using namespace shamrock::solvergraph;

    // the lambda takes a base edge type, a derived edge is accepted by set_edges
    auto in  = IDataEdge<u32>::make_shared("in", "a");
    auto out = IDataEdge<u32>::make_shared("out", "b");

    std::string seen_symbol = "";

    NodeLambda node("base", [&](const IEdgeNamed &e, IDataEdge<u32> &o) {
        seen_symbol = e.get_tex_symbol();
        o.data      = 7;
    });
    node.set_edges(in, out);
    node.evaluate();

    REQUIRE_EQUAL(seen_symbol, "{a}");
    REQUIRE_EQUAL(out->data, u32{7});
}

NEW_TEST(Unittest, "shamsolvergraph/node/NodeLambda/stateful", 1) {
    using namespace shamrock::solvergraph;

    auto counter = IDataEdge<u32>::make_shared("counter", "c");

    // mutable lambda, its state is kept between evaluations
    NodeLambda node("count", [calls = u32{0}](IDataEdge<u32> &c) mutable {
        calls++;
        c.data = calls;
    });
    node.set_edges(counter);

    node.evaluate();
    node.evaluate();
    node.evaluate();
    REQUIRE_EQUAL(counter->data, u32{3});
}

NEW_TEST(Unittest, "shamsolvergraph/node/NodeLambda/no_edges", 1) {
    using namespace shamrock::solvergraph;

    u32 calls = 0;
    NodeLambda node("side effect", [&]() {
        calls++;
    });
    static_assert(decltype(node)::edge_count == 0);

    // nothing to connect, the node is usable right away
    node.evaluate();
    REQUIRE_EQUAL(calls, u32{1});

    // set_edges() with no edges is still valid
    node.set_edges();
    node.evaluate();
    REQUIRE_EQUAL(calls, u32{2});
}

NEW_TEST(Unittest, "shamsolvergraph/node/NodeLambda/errors", 1) {
    using namespace shamrock::solvergraph;

    using NodeT = NodeLambda<void(const IDataEdge<u32> &, IDataEdge<u32> &)>;

    // empty function
    REQUIRE_EXCEPTION_THROW(NodeT("empty", NodeT::function_t{}), std::invalid_argument);

    // null edges are rejected when connecting, not at evaluation
    NodeT node("null", [](const IDataEdge<u32> &, IDataEdge<u32> &) {});
    auto edge = IDataEdge<u32>::make_shared("e", "e");
    REQUIRE_EXCEPTION_THROW(node.set_edges(nullptr, edge), std::invalid_argument);
    REQUIRE_EXCEPTION_THROW(node.set_edges(edge, nullptr), std::invalid_argument);
}

NEW_TEST(Unittest, "shamsolvergraph/node/NodeLambda/tex", 1) {
    using namespace shamrock::solvergraph;

    auto x = IDataEdge<f64>::make_shared("x", "x");
    auto a = IDataEdge<f64>::make_shared("a", "\\alpha");
    auto y = IDataEdge<f64>::make_shared("y", "y");

    NodeLambda node(
        "axpy", [](IDataEdge<f64> &out, const IDataEdge<f64> &alpha, const IDataEdge<f64> &in) {
            out.data += alpha.data * in.data;
        });
    node.set_edges(y, a, x);

    // default TeX: inputs then outputs, each in lambda parameter order
    REQUIRE_EQUAL(
        node.get_tex(), std::string("Lambda node : $({\\alpha}, {x}) \\rightarrow ({y})$\n"));

    // custom TeX: {argI} is the symbol of the edge of lambda parameter I, other braces are kept
    node.set_tex("${arg0} \\leftarrow {arg0} + {arg1} {arg2}^{2}$");
    REQUIRE_EQUAL(node.get_tex(), std::string("${y} \\leftarrow {y} + {\\alpha} {x}^{2}$"));

    // nodes without inputs or outputs
    NodeLambda set_only("set", [](IDataEdge<f64> &out) {
        out.data = 0;
    });
    set_only.set_edges(y);
    REQUIRE_EQUAL(
        set_only.get_tex(), std::string("Lambda node : $(\\emptyset) \\rightarrow ({y})$\n"));
}

NEW_TEST(Unittest, "shamsolvergraph/node/NodeLambda/solvergraph", 1) {
    using namespace shamrock::solvergraph;

    SolverGraph graph{};

    auto src = graph.register_edge("src", IDataEdge<u32>("src", "s"));
    auto dst = graph.register_edge("dst", IDataEdge<u32>("dst", "d"));

    auto node = graph.register_node(
        "copy", NodeLambda("copy", [](const IDataEdge<u32> &s, IDataEdge<u32> &d) {
            d.data = s.data;
        }));
    node->set_edges(src, dst);

    src->data = 12;
    graph.get_node_ref_base("copy").evaluate();
    REQUIRE_EQUAL(dst->data, u32{12});
    REQUIRE_EQUAL(graph.get_node_ref_base("copy").get_label(), "copy");
}
