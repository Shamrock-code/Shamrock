// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file AMRCriterion_JeansLength.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief AMR refinement criterion based on the number of cells per Jeans length
 *
 */

#include "shambase/constants.hpp"
#include "shambackends/kernel_call_distrib.hpp"
#include "shambackends/math.hpp"
#include "shammodels/ramses/modules/AMRCriterion_JeansLength.hpp"
#include "shamsys/NodeInstance.hpp"

namespace shammodels::basegodunov::modules {

    template<class Tvec, class TgridVec>
    void AMRCriterion_JeansLength<Tvec, TgridVec>::_impl_evaluate_internal() {
        auto edges = get_edges();

        edges.spans_block_min.check_sizes(edges.block_counts.indexes);
        edges.spans_block_max.check_sizes(edges.block_counts.indexes);
        edges.spans_rho.check_sizes(edges.block_counts.indexes);
        edges.spans_rhovel.check_sizes(edges.block_counts.indexes);
        edges.spans_rhoetot.check_sizes(edges.block_counts.indexes);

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

        Tscal one_over_Nside                           = 1. / AMRBlock::Nside;
        Tscal dxfact                                   = this->dxfact;
        Tscal N_J                                      = this->N_J;
        Tscal G                                        = this->G;
        bool use_barotrope                             = this->use_barotrope;
        shammath::FluidStateBarotropic<Tvec> barotrope = this->barotrope;
        shammath::FluidStateAdiabatic<Tvec> adiabatic  = this->adiabatic;

        sham::distributed_data_kernel_call(
            dev_sched,
            sham::DDMultiRef{
                edges.spans_block_min.get_spans(),
                edges.spans_block_max.get_spans(),
                edges.spans_rho.get_spans(),
                edges.spans_rhovel.get_spans(),
                edges.spans_rhoetot.get_spans()},
            sham::DDMultiRef{edges.refine_flags.buffers, edges.derefine_flags.buffers},
            edges.block_counts.indexes,
            [one_over_Nside, dxfact, N_J, G, use_barotrope, barotrope, adiabatic](
                u32 block_id,
                const TgridVec *__restrict block_low_bound,
                const TgridVec *__restrict block_high_bound,
                const Tscal *__restrict rho,
                const Tvec *__restrict rhovel,
                const Tscal *__restrict rhoetot,
                u32 *__restrict refine_flags,
                u32 *__restrict derefine_flags) {
                TgridVec low_bound  = block_low_bound[block_id];
                TgridVec high_bound = block_high_bound[block_id];

                // size from the int coords difference, so that it does not depend on the block
                // position
                Tscal dx = Tscal(high_bound.x() - low_bound.x()) * (dxfact * one_over_Nside);

                // max over the block of q = (N_J dx / lambda_J)^2 = (N_J dx)^2 G rho / (pi cs^2)
                Tscal q_max = 0;
                for (u32 i = 0; i < AMRBlock::block_size; i++) {
                    const u32 cell_id = i + block_id * AMRBlock::block_size;

                    shammath::ConsState<Tvec> cons{};
                    cons.rho    = rho[cell_id];
                    cons.rhovel = rhovel[cell_id];
                    cons.rhoe   = rhoetot[cell_id];

                    const Tscal cs = (use_barotrope)
                                         ? barotrope.sound_speed(barotrope.cons_to_prim(cons))
                                         : adiabatic.sound_speed(adiabatic.cons_to_prim(cons));

                    const Tscal q = (N_J * dx) * (N_J * dx) * G * cons.rho
                                    / (shambase::constants::pi<Tscal> * cs * cs);
                    q_max         = sham::max(q_max, q);
                }

                bool should_refine   = q_max > 1;
                bool should_derefine = 4 * q_max < 0.5;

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
    std::string AMRCriterion_JeansLength<Tvec, TgridVec>::_impl_get_tex() const {
        std::string tex = R"tex(
            AMR Jeans length criterion

            \begin{align}
            q_j &= (N_J \Delta x_i)^2 G {spans_rho}_j / (\pi c_{s,j}^2) \\
            Q_i &= \max_{j \in {\rm block}_i} q_j \\
            {refine_flags}_i &= Q_i > 1 \text{ and block can be split} \\
            {derefine_flags}_i &= 4 Q_i < 1/2 \\
            i &\in [0,{block_counts}) \\
            N_J &= {N_J} \\
            G &= {G}
            \end{align}
        )tex";

        replace_edges_tex_symbols(tex);

        shambase::replace_all(tex, "{N_J}", sham::format("{}", N_J));
        shambase::replace_all(tex, "{G}", sham::format("{}", G));

        return tex;
    }

} // namespace shammodels::basegodunov::modules

template class shammodels::basegodunov::modules::AMRCriterion_JeansLength<f64_3, i64_3>;
