// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file SinkParticlesAddSPHForces.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambase/exception.hpp"
#include "shambase/string.hpp"
#include "shamalgs/collective/exchanges.hpp"
#include "shamalgs/primitives/reduction.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/kernel_call.hpp"
#include "shamcomm/worldInfo.hpp"
#include "shammodels/sph/modules/SinkParticlesAddSPHForces.hpp"
#include "shamrock/patch/PatchDataField.hpp"
#include "shamsys/NodeInstance.hpp"
#include <stdexcept>
#include <vector>

namespace shammodels::sph::modules {

    template<class Tvec>
    void SinkParticlesAddSPHForces<Tvec>::_impl_evaluate_internal() {

        __shamrock_stack_entry();

        auto edges = get_edges();

        auto dev_sched       = shamsys::instance::get_compute_scheduler_ptr();
        sham::DeviceQueue &q = shambase::get_check_ref(dev_sched).get_queue();

        Tscal G          = edges.constant_G.data;
        Tscal gpart_mass = edges.gpart_mass.data;

        const std::vector<Tvec> &sink_positions   = edges.sink_positions.data;
        const std::vector<Tscal> &sink_mass       = edges.sink_mass.data;
        const std::vector<Tscal> &sink_accr_radii = edges.sink_accr_radii.data;
        std::vector<Tvec> &sink_acc_sph           = edges.sink_acc_sph.data;

        size_t sink_count = sink_positions.size();

        if (sink_mass.size() != sink_count || sink_accr_radii.size() != sink_count
            || sink_acc_sph.size() != sink_count) {
            throw shambase::make_except_with_loc<std::invalid_argument>(shambase::format(
                "sink edges size mismatch: pos={}, mass={}, accretion_radius={}, acc_sph={}",
                sink_count,
                sink_mass.size(),
                sink_accr_radii.size(),
                sink_acc_sph.size()));
        }

        edges.positions.check_sizes(edges.part_counts.indexes);
        edges.accel_ext.check_sizes(edges.part_counts.indexes);

        auto &pos_spans       = edges.positions.get_spans();
        auto &accel_ext_spans = edges.accel_ext.get_spans();

        sham::DeviceBuffer<Tvec> buf_sync_axyz(0, dev_sched);

        std::vector<Tvec> result_acc_sinks{};

        for (size_t sink_id = 0; sink_id < sink_count; sink_id++) {

            Tvec sph_acc_sink = {};

            Tscal s_mass = sink_mass[sink_id];
            Tscal s_racc = sink_accr_radii[sink_id];
            Tvec s_pos   = sink_positions[sink_id];

            edges.part_counts.indexes.for_each([&](u64 id_patch, u32 part_count) {
                buf_sync_axyz.resize(part_count);

                sham::kernel_call(
                    q,
                    sham::MultiRef{pos_spans.get(id_patch)},
                    sham::MultiRef{accel_ext_spans.get(id_patch), buf_sync_axyz},
                    part_count,
                    [s_pos, G, s_mass, s_racc, gpart_mass](
                        u32 id_a,
                        const Tvec *__restrict xyz,
                        Tvec *__restrict axyz_ext,
                        Tvec *__restrict axyz_sync) {
                        Tvec r_a = xyz[id_a];

                        Tvec delta = r_a - s_pos;
                        Tscal d    = sycl::length(delta);

                        Tvec force = G * delta / (d * d * d);

                        // This is a hack to avoid the sink kaboom effect
                        // when the particle is being advected close to the sink before
                        // being accreted
                        if (d < s_racc) {
                            force = {0, 0, 0};
                        }

                        axyz_sync[id_a] = force * gpart_mass;
                        axyz_ext[id_a] += -force * s_mass;
                    });

                sph_acc_sink += shamalgs::primitives::sum(dev_sched, buf_sync_axyz, 0, part_count);
            });

            result_acc_sinks.push_back(sph_acc_sink);
        }

        std::vector<Tvec> gathered_result_acc_sinks{};
        shamalgs::collective::vector_allgatherv(
            result_acc_sinks, gathered_result_acc_sinks, MPI_COMM_WORLD);

        for (size_t id_s = 0; id_s < sink_count; id_s++) {

            sink_acc_sph[id_s] = {};

            for (u32 rid = 0; rid < shamcomm::world_size(); rid++) {
                sink_acc_sph[id_s] += gathered_result_acc_sinks[rid * sink_count + id_s];
            }
        }
    }

    template<class Tvec>
    std::string SinkParticlesAddSPHForces<Tvec>::_impl_get_tex() const {

        auto constant_G      = get_ro_edge_base(0).get_tex_symbol();
        auto gpart_mass      = get_ro_edge_base(1).get_tex_symbol();
        auto positions       = get_ro_edge_base(3).get_tex_symbol();
        auto sink_positions  = get_ro_edge_base(4).get_tex_symbol();
        auto sink_mass       = get_ro_edge_base(5).get_tex_symbol();
        auto sink_accr_radii = get_ro_edge_base(6).get_tex_symbol();
        auto axyz_ext        = get_rw_edge_base(0).get_tex_symbol();
        auto sink_acc_sph    = get_rw_edge_base(1).get_tex_symbol();

        std::string tex = R"tex(
                 Add sink / SPH particles gravitational interaction

                 \begin{align}
                 {\bf f}_{a,s} &= {constant_G} \frac{{positions}_a - {sink_positions}_s}{\vert {positions}_a - {sink_positions}_s \vert^3}
                    \quad (0 \text{ if } \vert {positions}_a - {sink_positions}_s \vert < {sink_accr_radii}_s) \\
                 {axyz_ext}_a &\mathrel{+}= - \sum_s {sink_mass}_s {\bf f}_{a,s} \\
                 {sink_acc_sph}_s &= \sum_a {gpart_mass} {\bf f}_{a,s}
                 \end{align}
             )tex";

        shambase::replace_all(tex, "{constant_G}", constant_G);
        shambase::replace_all(tex, "{gpart_mass}", gpart_mass);
        shambase::replace_all(tex, "{positions}", positions);
        shambase::replace_all(tex, "{sink_positions}", sink_positions);
        shambase::replace_all(tex, "{sink_mass}", sink_mass);
        shambase::replace_all(tex, "{sink_accr_radii}", sink_accr_radii);
        shambase::replace_all(tex, "{axyz_ext}", axyz_ext);
        shambase::replace_all(tex, "{sink_acc_sph}", sink_acc_sph);

        return tex;
    }

} // namespace shammodels::sph::modules

template class shammodels::sph::modules::SinkParticlesAddSPHForces<f64_3>;
