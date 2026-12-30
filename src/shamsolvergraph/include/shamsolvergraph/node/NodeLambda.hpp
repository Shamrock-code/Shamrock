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
 * @file NodeLambda.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief A node whose edges and behaviour are declared by a single lambda
 *
 */

#include "shambase/exception.hpp"
#include "shambase/stacktrace.hpp"
#include "shambase/string.hpp"
#include "shamsolvergraph/edge/IEdge.hpp"
#include "shamsolvergraph/node/INode.hpp"
#include <type_traits>
#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace shamrock::solvergraph {

    namespace details {

        /// Placeholder signature produced when the call signature of `F` cannot be deduced
        template<class F>
        struct NodeLambdaInvalidSignature {};

        /// Call signature of a pointer to member function / function pointer, as `R(Args...)`
        template<class T>
        struct NodeLambdaFnSignature {
            using type = NodeLambdaInvalidSignature<T>;
        };

        template<class R, class C, class... Args>
        struct NodeLambdaFnSignature<R (C::*)(Args...)> {
            using type = R(Args...);
        };
        template<class R, class C, class... Args>
        struct NodeLambdaFnSignature<R (C::*)(Args...) const> {
            using type = R(Args...);
        };
        template<class R, class C, class... Args>
        struct NodeLambdaFnSignature<R (C::*)(Args...) noexcept> {
            using type = R(Args...);
        };
        template<class R, class C, class... Args>
        struct NodeLambdaFnSignature<R (C::*)(Args...) const noexcept> {
            using type = R(Args...);
        };
        template<class R, class... Args>
        struct NodeLambdaFnSignature<R (*)(Args...)> {
            using type = R(Args...);
        };
        template<class R, class... Args>
        struct NodeLambdaFnSignature<R (*)(Args...) noexcept> {
            using type = R(Args...);
        };

        /**
         * @brief Call signature of a callable `F`, as `R(Args...)`
         *
         * Works for non-generic lambdas (including `mutable` ones), functors with a single
         * non-template `operator()` and function pointers. For anything else (generic lambdas,
         * overloaded `operator()`) `type` is `NodeLambdaInvalidSignature<F>`, which makes the
         * `NodeLambda` primary template fire a readable `static_assert` (a hard error inside the
         * trait would instead break the deduction guide for unrelated arguments).
         */
        template<class F>
        struct NodeLambdaSignature : NodeLambdaFnSignature<F> {};

        template<class F>
            requires requires { &F::operator(); }
        struct NodeLambdaSignature<F> : NodeLambdaFnSignature<decltype(&F::operator())> {};

        /// Call signature of a callable `F`, see NodeLambdaSignature
        template<class F>
        using node_lambda_signature_t = typename NodeLambdaSignature<std::decay_t<F>>::type;

        template<class T>
        inline constexpr bool node_lambda_always_false = false;

    } // namespace details

    /**
     * @brief Primary template, only reached when the lambda signature is not supported
     *
     * See the `NodeLambda<void(Args...)>` specialization for the actual node.
     */
    template<class Signature>
    class NodeLambda {
        static_assert(
            details::node_lambda_always_false<Signature>,
            "NodeLambda: unsupported callable. It must be a non-generic lambda (no `auto` "
            "parameter) or a function returning void, whose parameters are all edges taken as "
            "`const Edge &` (input, read-only) or `Edge &` (output, read-write).");
    };

    /**
     * @brief A node declared by a lambda, its edges are deduced from the lambda parameters
     *
     * Each lambda parameter is one edge of the node, its direction is given by its constness:
     *  - `const Edge &` : input edge (read only edge of the node)
     *  - `Edge &`       : output edge (read write edge of the node, may also be read)
     *
     * Edges are connected with set_edges(), in the same order as the lambda parameters (inputs
     * and outputs may be mixed in any order). The edge types are only written once, in the lambda
     * signature; class template argument deduction recovers them from the lambda.
     *
     * @code{.cpp}
     * NodeLambda node("AXPY scalar",
     *     [](const IDataEdge<f64> &alpha, const IDataEdge<f64> &x, IDataEdge<f64> &y) {
     *         y.data += alpha.data * x.data;
     *     });
     * // type : NodeLambda<void(const IDataEdge<f64> &, const IDataEdge<f64> &, IDataEdge<f64> &)>
     *
     * node.set_edges(alpha_edge, x_edge, y_edge);
     * node.evaluate();
     * @endcode
     *
     * Notes:
     *  - Generic lambdas (`auto &` parameters) cannot be used, there is no signature to deduce.
     *  - The lambda is stored in the node, a node registered in a SolverGraph can outlive the
     *    scope where it was declared: beware of what is captured by reference.
     *
     * @tparam Args The lambda parameters, each `const Edge &` or `Edge &` with `Edge` an IEdge
     */
    template<class... Args>
    class NodeLambda<void(Args...)> : public INode {

        static_assert(
            (std::is_lvalue_reference_v<Args> && ...),
            "NodeLambda: every lambda parameter must be an lvalue reference to an edge, "
            "`const Edge &` for an input or `Edge &` for an output.");

        static_assert(
            (std::is_base_of_v<IEdge, std::remove_cvref_t<Args>> && ...),
            "NodeLambda: every lambda parameter must refer to a type deriving from IEdge.");

        static_assert(
            (!std::is_volatile_v<std::remove_reference_t<Args>> && ...),
            "NodeLambda: volatile edge parameters are not supported.");

        public:
        /// Number of edges (lambda parameters) of the node
        static constexpr std::size_t edge_count = sizeof...(Args);

        /// For each lambda parameter, true if it is an input (read only) edge
        static constexpr std::array<bool, edge_count> is_input
            = {std::is_const_v<std::remove_reference_t<Args>>...};

        /// Number of input (read only) edges
        static constexpr std::size_t input_count
            = (std::size_t{0} + ...
               + static_cast<std::size_t>(std::is_const_v<std::remove_reference_t<Args>>));

        /// Number of output (read write) edges
        static constexpr std::size_t output_count = edge_count - input_count;

        /// For each lambda parameter, its slot in the node read only or read write edge list
        static constexpr std::array<std::size_t, edge_count> slot = []() {
            std::array<std::size_t, edge_count> ret{};
            std::size_t ro = 0;
            std::size_t rw = 0;
            for (std::size_t i = 0; i < edge_count; i++) {
                ret[i] = is_input[i] ? ro++ : rw++;
            }
            return ret;
        }();

        /// Edge type of the `i`-th lambda parameter, without reference nor const
        template<std::size_t i>
        using edge_t = std::remove_cvref_t<std::tuple_element_t<i, std::tuple<Args...>>>;

        /// Type of the stored function
        using function_t = std::function<void(Args...)>;

        /**
         * @brief Construct a new NodeLambda
         *
         * @param label The node label (shown in the dot graph & TeX output)
         * @param func  The function called with the node edges on evaluation
         */
        NodeLambda(std::string label, function_t func)
            : label(std::move(label)), func(std::move(func)) {
            if (!this->func) {
                throw shambase::make_except_with_loc<std::invalid_argument>(
                    "NodeLambda: the function is empty");
            }
            if constexpr (edge_count == 0) {
                // no edges to set, so set_edges() may never be called: record the state update
                // that would otherwise be fired by it, now that the node is fully constructed
                notify_self_state_update();
            }
        }

        /**
         * @brief Construct a new NodeLambda with the default label "NodeLambda"
         *
         * @param func The function called with the node edges on evaluation
         */
        explicit NodeLambda(function_t func) : NodeLambda("NodeLambda", std::move(func)) {}

        /**
         * @brief Connect the edges of the node, in the lambda parameter order
         *
         * Inputs (`const Edge &` parameters) are registered as read only edges and outputs
         * (`Edge &` parameters) as read write edges. Pointers to derived edge types convert
         * implicitly.
         *
         * @param edges One edge per lambda parameter, none of them null
         * @param loc   Call site
         */
        inline void set_edges(
            const std::shared_ptr<std::remove_cvref_t<Args>> &...edges,
            SourceLocation loc = SourceLocation{}) {
            __shamrock_log_callsite(loc);

            std::array<std::shared_ptr<IEdge>, edge_count> all_edges = {edges...};

            std::vector<std::shared_ptr<IEdge>> ro_edges{};
            std::vector<std::shared_ptr<IEdge>> rw_edges{};
            ro_edges.reserve(input_count);
            rw_edges.reserve(output_count);

            for (std::size_t i = 0; i < edge_count; i++) {
                if (!all_edges[i]) {
                    throw shambase::make_except_with_loc<std::invalid_argument>(sham::format(
                        "NodeLambda \"{}\": the edge given for lambda parameter {} is null",
                        label,
                        i));
                }
                if (is_input[i]) {
                    ro_edges.push_back(all_edges[i]);
                } else {
                    rw_edges.push_back(all_edges[i]);
                }
            }

            __internal_set_ro_edges(std::move(ro_edges));
            __internal_set_rw_edges(std::move(rw_edges));
        }

        /**
         * @brief Set a custom TeX description of the node
         *
         * `{argI}` is replaced by the TeX symbol of the edge connected to the lambda parameter
         * `I` (e.g. `{arg0}`, `{arg1}`). Without a custom TeX, a default one listing the inputs
         * and outputs is generated.
         */
        inline void set_tex(std::string tex) { custom_tex = std::move(tex); }

        /// Evaluate the node: call the function on the connected edges
        inline void _impl_evaluate_internal() override {
            __shamrock_stack_entry();
            call(std::index_sequence_for<Args...>{});
        }

        /// Get the node label
        inline std::string _impl_get_label() const override { return label; }

        /// Get the TeX description of the node
        inline std::string _impl_get_tex() const override {
            if (custom_tex.has_value()) {
                std::string tex = *custom_tex;
                for (std::size_t i = 0; i < edge_count; i++) {
                    shambase::replace_all(tex, sham::format("{{arg{}}}", i), get_tex_symbol(i));
                }
                return tex;
            }

            auto join = [&](bool inputs) {
                std::string ret = "";
                for (std::size_t i = 0; i < edge_count; i++) {
                    if (is_input[i] != inputs) {
                        continue;
                    }
                    ret += (ret.empty() ? "" : ", ") + get_tex_symbol(i);
                }
                return ret.empty() ? std::string(R"(\emptyset)") : ret;
            };

            return sham::format(
                "Lambda node : $({}) \\rightarrow ({})$\n", join(true), join(false));
        }

        private:
        std::string label;
        function_t func;
        std::optional<std::string> custom_tex = std::nullopt;

        /// TeX symbol of the edge connected to the `i`-th lambda parameter
        inline std::string get_tex_symbol(std::size_t i) const {
            int s = static_cast<int>(slot[i]);
            return is_input[i] ? get_ro_edge_base(s).get_tex_symbol()
                               : get_rw_edge_base(s).get_tex_symbol();
        }

        /// Edge connected to the `i`-th lambda parameter, with the constness of the parameter
        template<std::size_t i>
        inline decltype(auto) get_arg() {
            constexpr int s = static_cast<int>(slot[i]);
            if constexpr (is_input[i]) {
                return get_ro_edge<edge_t<i>>(s);
            } else {
                return get_rw_edge<edge_t<i>>(s);
            }
        }

        template<std::size_t... i>
        inline void call(std::index_sequence<i...>) {
            func(get_arg<i>()...);
        }
    };

    /// Deduce the node signature from the lambda, e.g. `NodeLambda node("label", lambda);`
    template<class F>
    NodeLambda(std::string, F) -> NodeLambda<details::node_lambda_signature_t<F>>;

    /// Deduce the node signature from the lambda, e.g. `NodeLambda node(lambda);`
    template<class F>
    NodeLambda(F) -> NodeLambda<details::node_lambda_signature_t<F>>;

} // namespace shamrock::solvergraph
