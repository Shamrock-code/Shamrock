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
 * @file NodeMonofluidTVAAddSourceTerm.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambackends/kernel_call_distrib.hpp"
#include "shambackends/math.hpp"
#include "shambackends/vec.hpp"
#include "shamrock/solvergraph/IFieldSpan.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"
#include "shamsys/NodeInstance.hpp"
#include <experimental/mdspan>

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    /* counts */                                                                                   \
    X_RO(shamrock::solvergraph::Indexes<u32>, part_counts)                                         \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, rhodust_eps)                                     \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, tau_frac)                                        \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, dt_hydro)                                        \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, last_dt_cfl)                                     \
                                                                                                   \
    /* fields */                                                                                   \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, S)                                              \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, s_j)                                            \
                                                                                                   \
    /* outputs */                                                                                  \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, ds_j_dt)

namespace shammodels::sph::modules {

    template<class Tvec>
    class NodeMonofluidTVAAddSourceTerm : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        u32 nbins;

        public:
        NodeMonofluidTVAAddSourceTerm(u32 nbins) : nbins(nbins) {}

        EXPAND_NODE_EDGES(NODE_EDGES)

        inline void _impl_evaluate_internal() {

            __shamrock_stack_entry();

            auto edges = get_edges();

            edges.S.check_sizes(edges.part_counts.indexes);
            edges.s_j.check_sizes(edges.part_counts.indexes);
            edges.ds_j_dt.check_sizes(edges.part_counts.indexes);

            auto rhodust_eps = edges.rhodust_eps.data;

            shambase::DistributedData<u32> counts = edges.part_counts.indexes.template map<u32>(
                [nbins = this->nbins](u64 /**/, u32 count) -> u32 {
                    return count * nbins;
                });

            auto dt_hydro    = edges.dt_hydro.data;
            auto last_dt_cfl = edges.last_dt_cfl.data;
            auto drho_min    = edges.tau_frac.data * rhodust_eps;

            sham::distributed_data_kernel_call(
                shamsys::instance::get_compute_scheduler_ptr(),
                sham::DDMultiRef{edges.S.get_spans(), edges.s_j.get_spans()},
                sham::DDMultiRef{edges.ds_j_dt.get_spans()},
                counts,
                [drho_min, dt_eff = sham::max(dt_hydro, last_dt_cfl), nbins = this->nbins](
                    u32 id,
                    const Tscal *__restrict S,
                    const Tscal *__restrict s_j,
                    Tscal *__restrict ds_j_dt) {
                    Tscal src = S[id];

                    // no source, no contribution
                    if (src == 0) {
                        return;
                    }

                    Tscal sj = s_j[id];

                    // ds/dt = S / (2 sqrt(max(s^2, S dt_eff, drho_min)))
                    // - s^2 > S dt_eff: exactly the explicit rate S / (2 s), second order in the
                    // leapfrog.
                    // - nearly empty bin: the rate is bounded by S / (2 sqrt(S dt_eff)), so the
                    // derivative
                    //   stays finite. Using dt_eff = max(dt_hydro, last_dt_cfl), and not dt_hydro
                    //   alone, keeps a truncated step (dt_hydro ~ 0, e.g. right before a normal
                    //   step) from storing a huge derivative that the leapfrog would then apply
                    //   over the next, larger dt.
                    // - S < 0: S dt_eff < 0 drops out of the max, so draining uses max(s^2,
                    // drho_min).
                    Tscal denom2 = sham::max(sham::max(sj * sj, src * dt_eff), drho_min);

                    ds_j_dt[id] += src * sycl::rsqrt(Tscal(4) * denom2);
                });
        }

        inline virtual std::string _impl_get_label() const {
            return "NodeMonofluidTVAAddSourceTerm";
        };

        inline virtual std::string _impl_get_tex() const {
            std::string tex = R"tex(
                Monofluid TVA: dust-density source term $\rightarrow$ ${s_j}$ time derivative

                Per gas particle $a$ and mass bin $j$ (monofluid: $\rho_{{\rm d},j,a} = {s_j}_{j,a}^2$):

                \begin{align}
                \rho_{{\rm d},j,a} &= {s_j}_{j,a}^2 \\
                {S}_{j,a} &= \text{dust density source term } (\mathrm{d}\rho_{{\rm d},j,a}/\mathrm{d}t) \\
                \Delta t_{\rm eff} &= \max\bigl({dt_hydro}, {last_dt_cfl}\bigr) \\
                D_{j,a} &= \max\bigl({s_j}_{j,a}^2,\ {S}_{j,a} \Delta t_{\rm eff},\ {tau_frac}\, \rho_{\rm eps}\bigr) \\
                \delta_{j,a} &= \frac{{S}_{j,a}}{2 \sqrt{D_{j,a}}} \\
                {ds_j_dt}_{j,a} &\mathrel{+}= \delta_{j,a}
                \end{align}

                If ${s_j}_{j,a}^2$ dominates $D_{j,a}$, $\delta_{j,a} = {S}_{j,a}/(2 |{s_j}_{j,a}|)$ is the
                exact explicit rate of ${s_j}$ (second order in the leapfrog).
                For a nearly empty bin, the rate is bounded by ${S}_{j,a} / (2\sqrt{{S}_{j,a} \Delta t_{\rm eff}})$
                and the floor ${tau_frac}\, \rho_{\rm eps}$, so the derivative stays finite.
                $\Delta t_{\rm eff}$ uses the last CFL timestep ${last_dt_cfl}$ and not ${dt_hydro}$ alone, so
                that a truncated step (${dt_hydro} \to 0$, e.g. right before a normal step) cannot store a huge
                derivative that the leapfrog would then apply over the next, larger step.
                For ${S}_{j,a} < 0$ (draining), ${S}_{j,a} \Delta t_{\rm eff} < 0$ drops out of the max.
                ${S}_{j,a} = 0$ gives $\delta_{j,a} = 0$.

                $a \in [0, {part_counts})$, $j \in [0, N_{\rm bins})$,
                $\rho_{\rm eps} = {rhodust_eps}$, $N_{\rm bins} = {nbins}$
            )tex";

            replace_edges_tex_symbols(tex);

            shambase::replace_all(tex, "{nbins}", sham::format("{}", nbins));

            return tex;
        }
    };
} // namespace shammodels::sph::modules

#undef NODE_EDGES
