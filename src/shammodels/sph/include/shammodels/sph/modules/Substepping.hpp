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
 * @brief Compute dt_ext and number of substeps m.
 *
 */

#include "shambase/exception.hpp"
#include "shambase/numeric_limits.hpp"
#include "shambase/stacktrace.hpp"
#include "shamalgs/collective/reduction.hpp"
#include "shamalgs/primitives/reduction.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/kernel_call_distrib.hpp"
#include "shambackends/math.hpp"
#include "shamrock/solvergraph/IFieldSpan.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"
#include "shamsys/NodeInstance.hpp"
#include <string>

namespace shammodels::sph::modules {

    ////////////////////////////////////////////////////////////////////////////////////////////////
    // External force CFL
    ////////////////////////////////////////////////////////////////////////////////////////////////

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    X_RO(shamrock::solvergraph::Indexes<u32>, part_counts)                                         \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, C_force)                                         \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, hpart)                                          \
    X_RO(shamrock::solvergraph::IFieldSpan<Tvec>, accel_ext)                                       \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, dt_sink_sink)                                    \
    X_RW(shamrock::solvergraph::IDataEdge<Tscal>, dt_ext_cfl)

    /**
     * @brief Timestep of the substepped accelerations (Liptai & Price 2019 eq. 95), bounded by the
     * sink <-> sink timestep.
     */
    template<class Tvec>
    class SubstepComputeDtExt : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        public:
        SubstepComputeDtExt() = default;

        EXPAND_NODE_EDGES(NODE_EDGES)

        inline void _impl_evaluate_internal() {
            __shamrock_stack_entry();

            auto edges = get_edges();

            edges.hpart.check_sizes(edges.part_counts.indexes);
            edges.accel_ext.check_sizes(edges.part_counts.indexes);

            auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();
            Tscal C_force  = edges.C_force.data;

            auto &sizes = edges.part_counts.indexes;

            // temporary per particle timestep, one buffer per patch
            auto dt_part = sizes.template map<sham::DeviceBuffer<Tscal>>([&](u64 id, u32 cnt) {
                return sham::DeviceBuffer<Tscal>(cnt, dev_sched);
            });

            sham::distributed_data_kernel_call(
                dev_sched,
                sham::DDMultiRef{edges.hpart.get_spans(), edges.accel_ext.get_spans()},
                sham::DDMultiRef{dt_part},
                sizes,
                [C_force](
                    u32 id_a,
                    const Tscal *__restrict hpart,
                    const Tvec *__restrict accel,
                    Tscal *__restrict dt) {
                    // |a| = 0 gives an infinite timestep
                    dt[id_a] = C_force * sycl::sqrt(hpart[id_a] / sycl::length(accel[id_a]));
                });

            Tscal rank_min = shambase::get_infty<Tscal>();
            sizes.for_each([&](u64 id, const u32 &cnt) {
                if (cnt == 0) {
                    return;
                }
                rank_min = sham::min(
                    rank_min, shamalgs::primitives::min(dev_sched, dt_part.get(id), 0, cnt));
            });

            edges.dt_ext_cfl.data
                = sham::min(edges.dt_sink_sink.data, shamalgs::collective::allreduce_min(rank_min));
        }

        inline virtual std::string _impl_get_label() const { return "SubstepComputeDtExt"; }

        inline virtual std::string _impl_get_tex() const {
            std::string tex = R"tex(
                External force CFL

                \begin{align}
                {dt_ext_cfl} &= \min\left({dt_sink_sink}, \min_a {C_force} \sqrt{\frac{{hpart}_a}{\vert {accel_ext}_a \vert}}\right)
                \end{align}
            )tex";

            replace_edges_tex_symbols(tex);

            return tex;
        }
    };

#undef NODE_EDGES

    ////////////////////////////////////////////////////////////////////////////////////////////////
    // Number of substeps
    ////////////////////////////////////////////////////////////////////////////////////////////////

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, dt_sph)                                          \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, dt_ext_cfl)                                      \
    X_RW(shamrock::solvergraph::IDataEdge<u32>, n_substeps)                                        \
    X_RW(shamrock::solvergraph::IDataEdge<Tscal>, dt_ext)                                          \
    X_RW(shamrock::solvergraph::IDataEdge<Tscal>, dt_ext_half)

    /**
     * @brief Choose the number of substeps of the step.
     *
     * The SPH step is split in m equal substeps, m being the smallest integer such that
     * dt_sph / m <= dt_ext_cfl, i.e. m = ceil(dt_sph / dt_ext_cfl) (Liptai & Price 2019, after
     * eq. 85).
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
            Tscal dt_ext_cfl = edges.dt_ext_cfl.data;

            u32 m = 1;

            if (dt_sph > 0 && !(dt_ext_cfl >= dt_sph)) {

                if (!(dt_ext_cfl > 0)) {
                    shambase::throw_with_loc<std::runtime_error>(sham::format(
                        "invalid external force timestep: dt_ext_cfl = {} (dt_sph = {})",
                        dt_ext_cfl,
                        dt_sph));
                }

                Tscal ratio = dt_sph / dt_ext_cfl;

                if (!(ratio <= Tscal(max_substeps))) {
                    shambase::throw_with_loc<std::runtime_error>(sham::format(
                        "the substepping would require {} substeps, over the maximum of {} "
                        "(dt_sph = {}, dt_ext_cfl = {})",
                        ratio,
                        max_substeps,
                        dt_sph,
                        dt_ext_cfl));
                }

                m = sham::max(u32(1), u32(sycl::ceil(ratio)));
            }

            edges.n_substeps.data  = m;
            edges.dt_ext.data      = dt_sph / Tscal(m);
            edges.dt_ext_half.data = edges.dt_ext.data / 2;
        }

        inline virtual std::string _impl_get_label() const { return "SubstepComputeCount"; }

        inline virtual std::string _impl_get_tex() const {
            std::string tex = R"tex(
                Number of substeps

                \begin{align}
                {n_substeps} &= \max\left(1, \left\lceil \frac{{dt_sph}}{{dt_ext_cfl}} \right\rceil\right) \\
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
