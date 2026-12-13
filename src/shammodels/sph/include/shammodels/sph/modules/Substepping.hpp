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
 * @brief Compute the number of substeps m.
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
    // Number of substeps
    ////////////////////////////////////////////////////////////////////////////////////////////////

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, dt_sph)                                          \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, dt_ext_gas)                                      \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, dt_sink_sink)                                    \
    X_RW(shamrock::solvergraph::IDataEdge<u32>, n_substeps)                                        \
    X_RW(shamrock::solvergraph::IDataEdge<Tscal>, dt_ext)                                          \
    X_RW(shamrock::solvergraph::IDataEdge<Tscal>, dt_ext_half)

    /**
     * @brief Choose the number of substeps of the step.
     *
     * The SPH step is split in m equal substeps, m being the smallest integer such that
     * dt_sph / m <= dt_ext_cfl, i.e. m = ceil(dt_sph / dt_ext_cfl) (Liptai & Price 2019, after
     * eq. 85), where dt_ext_cfl = min(dt_ext_gas, dt_sink_sink).
     *
     * A zero SPH step (e.g. the first step of a simulation) gives a single zero length substep.
     */
    template<class Tscal>
    class SubstepComputeCount : public shamrock::solvergraph::INode {

        u32 max_substeps;

        public:
        SubstepComputeCount(u32 max_substeps) : max_substeps(max_substeps) {}

        EXPAND_NODE_EDGES(NODE_EDGES)

        inline void _impl_evaluate_internal() {
            __shamrock_stack_entry();

            auto edges = get_edges();

            Tscal dt_sph     = edges.dt_sph.data;
            Tscal dt_ext_cfl = sham::min(edges.dt_ext_gas.data, edges.dt_sink_sink.data);

            u32 m = 1;

            if (dt_sph > 0 && !(dt_ext_cfl >= dt_sph)) {

                if (!(dt_ext_cfl > 0)) {
                    shambase::throw_with_loc<std::runtime_error>(sham::format(
                        "invalid external force timestep: dt_ext_cfl = {} (dt_sph = {})",
                        dt_ext_cfl,
                        dt_sph));
                }

                // same expression as the cap of the SPH timestep at the end of the previous step
                // (Solver::evolve_once), so that it only throws for a timestep set by hand
                Tscal dt_sph_max
                    = sham::min(Tscal(max_substeps) * dt_ext_cfl, shambase::get_max<Tscal>());

                if (!(dt_sph <= dt_sph_max)) {
                    shambase::throw_with_loc<std::runtime_error>(sham::format(
                        "the substepping would require {} substeps, over the maximum of {} "
                        "(dt_sph = {}, dt_ext_cfl = {})",
                        dt_sph / dt_ext_cfl,
                        max_substeps,
                        dt_sph,
                        dt_ext_cfl));
                }

                // the rounding of the ratio may exceed max_substeps when dt_sph = dt_sph_max
                m = sham::min(
                    sham::max(u32(1), u32(sycl::ceil(dt_sph / dt_ext_cfl))), max_substeps);
            }

            edges.n_substeps.data  = m;
            edges.dt_ext.data      = dt_sph / Tscal(m);
            edges.dt_ext_half.data = edges.dt_ext.data / 2;
        }

        inline virtual std::string _impl_get_label() const { return "SubstepComputeCount"; }

        inline std::vector<Citation> _impl_get_citations() const override {
            return {
                {"Liptai_Price_2019", "hybrid leapfrog with m equal substeps (Sec. 6.3, eq. 85)"},
                {"Phantom_2018", "external force timestep"}};
        }

        inline virtual std::string _impl_get_tex() const {
            std::string tex = R"tex(
                Number of substeps

                \begin{align}
                {n_substeps} &= \max\left(1, \left\lceil \frac{{dt_sph}}{\min({dt_ext_gas}, {dt_sink_sink})} \right\rceil\right) \\
                {dt_ext} &= {dt_sph} / {n_substeps} \\
                {dt_ext_half} &= {dt_ext} / 2
                \end{align}
            )tex";

            replace_edges_tex_symbols(tex);

            return tex;
        }
    };

#undef NODE_EDGES

} // namespace shammodels::sph::modules
