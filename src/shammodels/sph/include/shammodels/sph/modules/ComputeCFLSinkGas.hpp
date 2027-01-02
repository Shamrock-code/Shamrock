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
 * @file ComputeCFLSinkGas.hpp
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief CFL condition of the gas in the gravity of the sinks.
 *
 */

#include "shambase/exception.hpp"
#include "shambase/stacktrace.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/kernel_call.hpp"
#include "shambackends/math.hpp"
#include "shambackends/vec.hpp"
#include "shamrock/solvergraph/IFieldSpan.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"
#include "shamsys/NodeInstance.hpp"
#include <stdexcept>
#include <string>
#include <vector>

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, constant_G)                                      \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, C_force)                                         \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, eta_phi)                                         \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, gpart_mass)                                      \
    X_RO(shamrock::solvergraph::Indexes<u32>, part_counts)                                         \
    X_RO(shamrock::solvergraph::IFieldSpan<Tvec>, xyz)                                             \
    X_RO(shamrock::solvergraph::IDataEdge<std::vector<Tvec>>, sink_positions)                      \
    X_RO(shamrock::solvergraph::IDataEdge<std::vector<Tscal>>, sink_mass)                          \
    X_RO(shamrock::solvergraph::IDataEdge<std::vector<Tscal>>, sink_accr_radii)                    \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, cfl_dt)

namespace shammodels::sph::modules {

    /**
     * @brief Timestep of the gas in the gravity of the sinks, as in Phantom (get_accel_sink_gas)
     *
     * With phi and f the potential and the acceleration of all the sinks at a particle:
     * dt = C_force min(eta_phi sqrt(|phi|) / |f|, min_s sqrt(r_s^3 / (G max(m_s, gpart_mass))))
     *
     * The first limit is the criterion of \cite Dehnen_Read_2011 (Sec. 2.3.3, eq. 20).
     *
     * As in SinkParticlesAddSPHForces, a sink has no effect below its accretion radius. cfl_dt is
     * only lowered.
     */
    template<class Tvec>
    class ComputeCFLSinkGas : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        public:
        ComputeCFLSinkGas() = default;

        EXPAND_NODE_EDGES(NODE_EDGES)

        inline void _impl_evaluate_internal() {
            __shamrock_stack_entry();

            auto edges = get_edges();

            const std::vector<Tvec> &sink_positions   = edges.sink_positions.data;
            const std::vector<Tscal> &sink_mass       = edges.sink_mass.data;
            const std::vector<Tscal> &sink_accr_radii = edges.sink_accr_radii.data;

            u32 sink_count = sink_positions.size();

            if (sink_mass.size() != sink_count || sink_accr_radii.size() != sink_count) {
                shambase::throw_with_loc<std::invalid_argument>(sham::format(
                    "sink edges size mismatch: pos={}, mass={}, accretion_radius={}",
                    sink_count,
                    sink_mass.size(),
                    sink_accr_radii.size()));
            }

            edges.xyz.check_sizes(edges.part_counts.indexes);
            edges.cfl_dt.check_sizes(edges.part_counts.indexes);

            if (sink_count == 0) {
                return;
            }

            auto dev_sched       = shamsys::instance::get_compute_scheduler_ptr();
            sham::DeviceQueue &q = shambase::get_check_ref(dev_sched).get_queue();

            sham::DeviceBuffer<Tvec> buf_pos(sink_count, dev_sched);
            sham::DeviceBuffer<Tscal> buf_mass(sink_count, dev_sched);
            sham::DeviceBuffer<Tscal> buf_racc(sink_count, dev_sched);
            buf_pos.copy_from_stdvec(sink_positions);
            buf_mass.copy_from_stdvec(sink_mass);
            buf_racc.copy_from_stdvec(sink_accr_radii);

            auto &xyz_spans = edges.xyz.get_spans();
            auto &dt_spans  = edges.cfl_dt.get_spans();

            edges.part_counts.indexes.for_each([&](u64 id_patch, u32 part_count) {
                sham::kernel_call(
                    q,
                    sham::MultiRef{xyz_spans.get(id_patch), buf_pos, buf_mass, buf_racc},
                    sham::MultiRef{dt_spans.get(id_patch)},
                    part_count,
                    [sink_count,
                     G          = edges.constant_G.data,
                     C_force    = edges.C_force.data,
                     eta_phi    = edges.eta_phi.data,
                     gpart_mass = edges.gpart_mass.data](
                        u32 id_a,
                        const Tvec *__restrict xyz,
                        const Tvec *__restrict sink_pos,
                        const Tscal *__restrict sink_mass,
                        const Tscal *__restrict sink_racc,
                        Tscal *__restrict cfl_dt) {
                        Tvec f        = {0, 0, 0};
                        Tscal phi     = 0;
                        Tscal fonrmax = 0;

                        for (u32 s = 0; s < sink_count; s++) {
                            Tvec delta = xyz[id_a] - sink_pos[s];
                            Tscal d    = sycl::length(delta);

                            if (d < sink_racc[s]) {
                                continue;
                            }

                            Tscal G_d3 = G / (d * d * d);
                            f -= delta * (sink_mass[s] * G_d3);
                            phi += G * sink_mass[s] / d;
                            fonrmax
                                = sham::max(fonrmax, sham::max(sink_mass[s], gpart_mass) * G_d3);
                        }

                        Tscal f_sq = sham::dot(f, f);

                        if (fonrmax > 0) {
                            cfl_dt[id_a] = sham::min(cfl_dt[id_a], C_force / sycl::sqrt(fonrmax));
                        }
                        // zero between the sinks, where only the first limit is left
                        if (f_sq > 0) {
                            cfl_dt[id_a] = sham::min(
                                cfl_dt[id_a], C_force * eta_phi * sycl::sqrt(phi / f_sq));
                        }
                    });
            });
        }

        inline virtual std::string _impl_get_label() const { return "ComputeCFLSinkGas"; }

        inline virtual std::string _impl_get_tex() const {
            std::string tex = R"tex(
                Sink-gas CFL

                \begin{align}
                r_{a,s} &= \vert {xyz}_a - {sink_positions}_s \vert, \quad
                \phi_a = \sum_s \frac{{constant_G} {sink_mass}_s}{r_{a,s}}, \quad
                {\bf f}_a = - \sum_s {constant_G} {sink_mass}_s
                    \frac{{xyz}_a - {sink_positions}_s}{r_{a,s}^3} \\
                {cfl_dt}_a &\leftarrow \min\left({cfl_dt}_a,
                    {C_force} {eta_phi} \frac{\sqrt{\phi_a}}{\vert {\bf f}_a \vert},
                    {C_force} \min_s \sqrt{\frac{r_{a,s}^3}
                        {{constant_G} \max({sink_mass}_s, {gpart_mass})}}\right)
                \end{align}
                (the sinks with $r_{a,s} < {sink_accr_radii}_s$ are ignored)
            )tex";

            replace_edges_tex_symbols(tex);

            return tex;
        }

        inline std::vector<Citation> _impl_get_citations() const override {
            return {
                {"Dehnen_Read_2011", "sink-gas timestep from the potential (Sec. 2.3.3, eq. 20)"},
                {"Phantom_2018", "sink-gas timestep"}};
        }
    };

} // namespace shammodels::sph::modules

#undef NODE_EDGES
