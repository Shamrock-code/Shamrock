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
 * @file Substepping.hpp
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief Choose the length of the substeps of the external forces.
 *
 */

#include "shambase/exception.hpp"
#include "shambase/numeric_limits.hpp"
#include "shambase/stacktrace.hpp"
#include "shambackends/math.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"
#include <string>
#include <vector>

namespace shammodels::sph::modules {

    ////////////////////////////////////////////////////////////////////////////////////////////////
    // Beginning of the substeps
    ////////////////////////////////////////////////////////////////////////////////////////////////

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, dt_sph)                                          \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, dt_ext_gas)                                      \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, dt_sink_sink)                                    \
    X_RW(shamrock::solvergraph::IDataEdge<Tscal>, time_left)                                       \
    X_RW(shamrock::solvergraph::IDataEdge<u32>, n_substeps)                                        \
    X_RW(shamrock::solvergraph::IDataEdge<bool>, do_substep)

    /**
     * @brief Start the substeps of a SPH step: the whole SPH step is left to integrate.
     *
     * Throws if the step would need more than max_substeps substeps with the external force
     * timestep at its beginning, min(dt_ext_gas, dt_sink_sink). The number of substeps actually
     * done may be larger if this timestep decreases during the step.
     */
    template<class Tscal>
    class SubstepBegin : public shamrock::solvergraph::INode {

        u32 max_substeps;

        public:
        SubstepBegin(u32 max_substeps) : max_substeps(max_substeps) {}

        EXPAND_NODE_EDGES(NODE_EDGES)

        inline void _impl_evaluate_internal() {
            __shamrock_stack_entry();

            auto edges = get_edges();

            Tscal dt_sph     = edges.dt_sph.data;
            Tscal dt_ext_cfl = sham::min(edges.dt_ext_gas.data, edges.dt_sink_sink.data);

            // same expression as the cap of the SPH timestep at the end of the previous step
            // (Solver::evolve_once), so that it only throws for a timestep set by hand
            Tscal dt_sph_max
                = sham::min(Tscal(max_substeps) * dt_ext_cfl, shambase::get_max<Tscal>());

            if (dt_sph > 0 && !(dt_sph <= dt_sph_max)) {
                shambase::throw_with_loc<std::runtime_error>(sham::format(
                    "the substepping would require {} substeps, over the maximum of {} "
                    "(dt_sph = {}, dt_ext_cfl = {})",
                    dt_sph / dt_ext_cfl,
                    max_substeps,
                    dt_sph,
                    dt_ext_cfl));
            }

            edges.time_left.data  = dt_sph;
            edges.n_substeps.data = 0;
            edges.do_substep.data = true;
        }

        inline virtual std::string _impl_get_label() const { return "SubstepBegin"; }

        inline virtual std::string _impl_get_tex() const {
            std::string tex = R"tex(
                Beginning of the substeps

                \begin{align}
                {time_left} &= {dt_sph} \\
                {n_substeps} &= 0
                \end{align}
            )tex";

            replace_edges_tex_symbols(tex);

            return tex;
        }
    };

#undef NODE_EDGES

    ////////////////////////////////////////////////////////////////////////////////////////////////
    // Length of the next substep
    ////////////////////////////////////////////////////////////////////////////////////////////////

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, dt_ext_gas)                                      \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, dt_sink_sink)                                    \
    X_RW(shamrock::solvergraph::IDataEdge<Tscal>, time_left)                                       \
    X_RW(shamrock::solvergraph::IDataEdge<u32>, n_substeps)                                        \
    X_RW(shamrock::solvergraph::IDataEdge<bool>, do_substep)                                       \
    X_RW(shamrock::solvergraph::IDataEdge<Tscal>, dt_ext)                                          \
    X_RW(shamrock::solvergraph::IDataEdge<Tscal>, dt_ext_half)

    /**
     * @brief Choose the length of the next substep, from the current external force timestep.
     *
     * The time left in the SPH step is split in n equal parts, n being the smallest integer such
     * that time_left / n <= dt_ext_cfl = min(dt_ext_gas, dt_sink_sink), and the substep is one of
     * them. As in Phantom (and unlike Liptai & Price 2019, eq. 85, where the number of substeps m
     * is fixed for the whole step), the substeps follow the variations of dt_ext_cfl during the
     * SPH step. With a constant dt_ext_cfl this gives the m equal substeps of eq. 85, and the last
     * substep is never much shorter than the others.
     *
     * do_substep is set to false for the last substep, which integrates all the time left. A zero
     * SPH step (e.g. the first step of a simulation) gives a single zero length substep.
     */
    template<class Tscal>
    class SubstepComputeDt : public shamrock::solvergraph::INode {

        public:
        SubstepComputeDt() = default;

        EXPAND_NODE_EDGES(NODE_EDGES)

        inline void _impl_evaluate_internal() {
            __shamrock_stack_entry();

            auto edges = get_edges();

            Tscal time_left  = edges.time_left.data;
            Tscal dt_ext_cfl = sham::min(edges.dt_ext_gas.data, edges.dt_sink_sink.data);

            Tscal dt_ext = time_left;
            bool is_last = true;

            if (time_left > 0 && !(dt_ext_cfl >= time_left)) {

                dt_ext  = time_left / sycl::ceil(time_left / dt_ext_cfl);
                is_last = false;

                // zero or NaN timestep, or too small to advance the time
                if (!(dt_ext_cfl > 0) || !(time_left - dt_ext < time_left)) {
                    shambase::throw_with_loc<std::runtime_error>(sham::format(
                        "invalid external force timestep: dt_ext_cfl = {} (time left in the SPH "
                        "step = {}, substeps done = {})",
                        dt_ext_cfl,
                        time_left,
                        edges.n_substeps.data));
                }
            }

            edges.dt_ext.data      = dt_ext;
            edges.dt_ext_half.data = dt_ext / 2;
            edges.time_left.data   = is_last ? Tscal(0) : time_left - dt_ext;
            edges.do_substep.data  = !is_last;
            edges.n_substeps.data++;
        }

        inline virtual std::string _impl_get_label() const { return "SubstepComputeDt"; }

        inline std::vector<Citation> _impl_get_citations() const override {
            return {
                {"Liptai_Price_2019", "hybrid leapfrog with substeps (Sec. 6.3, eqs. 78-85)"},
                {"Phantom_2018", "external force timestep, updated at every substep"}};
        }

        inline virtual std::string _impl_get_tex() const {
            std::string tex = R"tex(
                Length of the next substep

                \begin{align}
                {dt_ext} &= {time_left} \left/ \left\lceil \frac{{time_left}}{\min({dt_ext_gas}, {dt_sink_sink})} \right\rceil \right. \\
                {dt_ext_half} &= {dt_ext} / 2 \\
                {time_left} &\leftarrow {time_left} - {dt_ext} \\
                {n_substeps} &\leftarrow {n_substeps} + 1
                \end{align}
            )tex";

            replace_edges_tex_symbols(tex);

            return tex;
        }
    };

#undef NODE_EDGES

} // namespace shammodels::sph::modules
