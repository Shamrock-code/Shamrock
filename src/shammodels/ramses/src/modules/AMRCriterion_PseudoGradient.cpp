// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file AMRCriterion_PseudoGradient.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief AMR refinement criterion based on the pseudo-gradient of the pressure in each block
 *
 */

#include "shammodels/ramses/modules/AMRCriterion_PseudoGradient.hpp"
#include "shammodels/common/amr/NeighGraph.hpp"
#include "shammodels/ramses/modules/SlopeLimitedGradientUtilities.hpp"
#include "shamsys/NodeInstance.hpp"

namespace shammodels::basegodunov::modules {

    template<class Tvec, class TgridVec>
    void AMRCriterion_PseudoGradient<Tvec, TgridVec>::_impl_evaluate_internal() {
        auto edges = get_edges();

        edges.spans_block_min.check_sizes(edges.block_counts.indexes);
        edges.spans_block_max.check_sizes(edges.block_counts.indexes);
        edges.spans_press.check_sizes(edges.block_counts.indexes);

        auto dev_sched       = shamsys::instance::get_compute_scheduler_ptr();
        sham::DeviceQueue &q = dev_sched->get_queue();

        // one flag per block
        auto alloc_flags = [&]() {
            return edges.block_counts.indexes.template map<sham::DeviceBuffer<u32>>(
                [&](u64 id, u32 block_count) {
                    return sham::DeviceBuffer<u32>(block_count, dev_sched);
                });
        };
        edges.refine_flags.buffers   = alloc_flags();
        edges.derefine_flags.buffers = alloc_flags();

        Tscal error_min = this->error_min;
        Tscal error_max = this->error_max;

        edges.block_counts.indexes.for_each([&](u64 id_patch, u32 block_count) {
            const OrientedAMRGraph<Tvec, TgridVec> &oriented_cell_graph
                = edges.cell_neigh_graph.graph.get(id_patch);

            AMRGraph &graph_neigh_xp
                = shambase::get_check_ref(oriented_cell_graph.graph_links[Direction::xp]);
            AMRGraph &graph_neigh_xm
                = shambase::get_check_ref(oriented_cell_graph.graph_links[Direction::xm]);
            AMRGraph &graph_neigh_yp
                = shambase::get_check_ref(oriented_cell_graph.graph_links[Direction::yp]);
            AMRGraph &graph_neigh_ym
                = shambase::get_check_ref(oriented_cell_graph.graph_links[Direction::ym]);
            AMRGraph &graph_neigh_zp
                = shambase::get_check_ref(oriented_cell_graph.graph_links[Direction::zp]);
            AMRGraph &graph_neigh_zm
                = shambase::get_check_ref(oriented_cell_graph.graph_links[Direction::zm]);

            auto &span_block_min = edges.spans_block_min.get_spans().get(id_patch);
            auto &span_block_max = edges.spans_block_max.get_spans().get(id_patch);
            auto &span_press     = edges.spans_press.get_spans().get(id_patch);

            sham::DeviceBuffer<u32> &buf_refine   = edges.refine_flags.buffers.get(id_patch);
            sham::DeviceBuffer<u32> &buf_derefine = edges.derefine_flags.buffers.get(id_patch);

            sham::EventList depends_list;

            auto block_low_bound  = span_block_min.get_read_access(depends_list);
            auto block_high_bound = span_block_max.get_read_access(depends_list);
            auto block_pressure   = span_press.get_read_access(depends_list);

            auto cell_graph_xp = graph_neigh_xp.get_read_access(depends_list);
            auto cell_graph_xm = graph_neigh_xm.get_read_access(depends_list);
            auto cell_graph_yp = graph_neigh_yp.get_read_access(depends_list);
            auto cell_graph_ym = graph_neigh_ym.get_read_access(depends_list);
            auto cell_graph_zp = graph_neigh_zp.get_read_access(depends_list);
            auto cell_graph_zm = graph_neigh_zm.get_read_access(depends_list);

            auto refine_acc   = buf_refine.get_write_access(depends_list);
            auto derefine_acc = buf_derefine.get_write_access(depends_list);

            auto e = q.submit(depends_list, [&](sycl::handler &cgh) {
                cgh.parallel_for(sycl::range<1>(block_count), [=](sycl::item<1> gid) {
                    u32 block_id = static_cast<u32>(gid.get_linear_id());

                    TgridVec low_bound  = block_low_bound[block_id];
                    TgridVec high_bound = block_high_bound[block_id];

                    // density slope term, currently disabled
                    Tscal block_rho_slope = shambase::VectorProperties<Tscal>::get_zero();

                    Tscal block_press_grad = shambase::VectorProperties<Tscal>::get_zero();
                    for (u32 i = 0; i < AMRBlock::block_size; i++) {
                        block_press_grad = sham::details::g_sycl_max(
                            block_press_grad,
                            get_pseudo_grad<Tscal, Tvec>(
                                i + block_id * AMRBlock::block_size,
                                cell_graph_xp,
                                cell_graph_xm,
                                cell_graph_yp,
                                cell_graph_ym,
                                cell_graph_zp,
                                cell_graph_zm,
                                [=](u32 id) {
                                    return block_pressure[id];
                                }));
                    }

                    Tscal error = sham::details::g_sycl_max(
                        block_press_grad, sham::details::g_sycl_max(block_rho_slope, 0.0));

                    bool should_refine   = false;
                    bool should_derefine = false;
                    if (error > error_max) {
                        should_refine = true;
                    } else if (error < (error_min * error_max)) {
                        should_derefine = true;
                    }

                    should_refine
                        = should_refine && (high_bound.x() - low_bound.x() > AMRBlock::Nside);
                    should_refine
                        = should_refine && (high_bound.y() - low_bound.y() > AMRBlock::Nside);
                    should_refine
                        = should_refine && (high_bound.z() - low_bound.z() > AMRBlock::Nside);

                    // This is just a safe guard to avoid this nonsensicall case
                    if (should_refine && should_derefine) {
                        should_derefine = false;
                    }

                    refine_acc[gid]   = (should_refine) ? 1 : 0;
                    derefine_acc[gid] = (should_derefine) ? 1 : 0;
                });
            });

            span_block_min.complete_event_state(e);
            span_block_max.complete_event_state(e);
            span_press.complete_event_state(e);

            graph_neigh_xp.complete_event_state(e);
            graph_neigh_xm.complete_event_state(e);
            graph_neigh_yp.complete_event_state(e);
            graph_neigh_ym.complete_event_state(e);
            graph_neigh_zp.complete_event_state(e);
            graph_neigh_zm.complete_event_state(e);

            buf_refine.complete_event_state(e);
            buf_derefine.complete_event_state(e);
        });
    }

    template<class Tvec, class TgridVec>
    std::string AMRCriterion_PseudoGradient<Tvec, TgridVec>::_impl_get_tex() const {
        std::string tex = R"tex(
            AMR pressure pseudo-gradient criterion

            \begin{align}
            E_i &= \max_{j \in {\rm block}_i} \nabla_{\rm pseudo} {spans_press}_j \\
            {refine_flags}_i &= E_i > E_{\rm max} \text{ and block can be split} \\
            {derefine_flags}_i &= E_i < E_{\rm min} E_{\rm max} \\
            i &\in [0,{block_counts}) \\
            E_{\rm min} &= {error_min} \\
            E_{\rm max} &= {error_max}
            \end{align}
        )tex";

        replace_edges_tex_symbols(tex);

        shambase::replace_all(tex, "{error_min}", sham::format("{}", error_min));
        shambase::replace_all(tex, "{error_max}", sham::format("{}", error_max));

        return tex;
    }

} // namespace shammodels::basegodunov::modules

template class shammodels::basegodunov::modules::AMRCriterion_PseudoGradient<f64_3, i64_3>;
