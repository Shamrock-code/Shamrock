// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file AMRCriterion_Mass.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief AMR refinement criterion based on the mass of each block
 *
 */

#include "shammodels/ramses/modules/AMRCriterion_Mass.hpp"
#include "shambackends/kernel_call_distrib.hpp"
#include "shamrock/patch/PatchDataField.hpp"
#include "shamsys/NodeInstance.hpp"

namespace shammodels::basegodunov::modules {

    template<class Tvec, class TgridVec>
    void AMRCriterion_Mass<Tvec, TgridVec>::_impl_evaluate_internal() {
        auto edges = get_edges();

        edges.spans_block_min.check_sizes(edges.block_counts.indexes);
        edges.spans_block_max.check_sizes(edges.block_counts.indexes);
        edges.spans_rho.check_sizes(edges.block_counts.indexes);

        auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

        // one flag per block
        auto alloc_flags = [&]() {
            return edges.block_counts.indexes.template map<sham::DeviceBuffer<u32>>(
                [&](u64 id, u32 block_count) {
                    return sham::DeviceBuffer<u32>(block_count, dev_sched);
                });
        };
        edges.refine_flags.buffers   = alloc_flags();
        edges.derefine_flags.buffers = alloc_flags();

        Tscal one_over_Nside = 1. / AMRBlock::Nside;
        Tscal dxfact         = this->dxfact;
        Tscal wanted_mass    = this->wanted_mass;

        sham::distributed_data_kernel_call(
            dev_sched,
            sham::DDMultiRef{
                edges.spans_block_min.get_spans(),
                edges.spans_block_max.get_spans(),
                edges.spans_rho.get_spans()},
            sham::DDMultiRef{edges.refine_flags.buffers, edges.derefine_flags.buffers},
            edges.block_counts.indexes,
            [one_over_Nside, dxfact, wanted_mass](
                u32 block_id,
                const TgridVec *__restrict block_low_bound,
                const TgridVec *__restrict block_high_bound,
                const Tscal *__restrict block_density_field,
                u32 *__restrict refine_flags,
                u32 *__restrict derefine_flags) {
                TgridVec low_bound  = block_low_bound[block_id];
                TgridVec high_bound = block_high_bound[block_id];

                Tvec block_cell_size = (high_bound - low_bound).template convert<Tscal>()
                                       * (dxfact * one_over_Nside);

                Tscal sum_mass = 0;
                for (u32 i = 0; i < AMRBlock::block_size; i++) {
                    sum_mass += block_density_field[i + block_id * AMRBlock::block_size];
                }
                sum_mass *= block_cell_size.x() * block_cell_size.y() * block_cell_size.z();

                bool should_refine   = false;
                bool should_derefine = false;

                if (sum_mass > wanted_mass * 8) {
                    should_refine   = true;
                    should_derefine = false;
                } else if (sum_mass < wanted_mass) {
                    should_refine   = false;
                    should_derefine = true;
                } else {
                    should_refine   = false;
                    should_derefine = false;
                }

                should_refine = should_refine && (high_bound.x() - low_bound.x() > AMRBlock::Nside);
                should_refine = should_refine && (high_bound.y() - low_bound.y() > AMRBlock::Nside);
                should_refine = should_refine && (high_bound.z() - low_bound.z() > AMRBlock::Nside);

                // This is just a safe guard to avoid this nonsensicall case
                if (should_refine && should_derefine) {
                    should_derefine = false;
                }

                refine_flags[block_id]   = (should_refine) ? 1 : 0;
                derefine_flags[block_id] = (should_derefine) ? 1 : 0;
            });
    }

    template<class Tvec, class TgridVec>
    std::string AMRCriterion_Mass<Tvec, TgridVec>::_impl_get_tex() const {
        std::string tex = R"tex(
            AMR mass criterion

            \begin{align}
            M_i &= \Delta x_i^3 \sum_{j \in {\rm block}_i} {spans_rho}_j \\
            {refine_flags}_i &= M_i > 8 M_{\rm wanted} \text{ and block can be split} \\
            {derefine_flags}_i &= M_i < M_{\rm wanted} \\
            i &\in [0,{block_counts}) \\
            M_{\rm wanted} &= {wanted_mass}
            \end{align}
        )tex";

        replace_edges_tex_symbols(tex);

        shambase::replace_all(tex, "{wanted_mass}", sham::format("{}", wanted_mass));

        return tex;
    }

} // namespace shammodels::basegodunov::modules

template class shammodels::basegodunov::modules::AMRCriterion_Mass<f64_3, i64_3>;
