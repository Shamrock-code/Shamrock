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
 * @file SubstepKickExt.hpp
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief Substep kick with the velocity dependent external forces.
 *
 */

#include "shambase/exception.hpp"
#include "shambase/stacktrace.hpp"
#include "shambackends/kernel_call_distrib.hpp"
#include "shambackends/math.hpp"
#include "shambackends/vec.hpp"
#include "shamrock/solvergraph/IFieldSpan.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"
#include "shamsys/NodeInstance.hpp"
#include <string>
#include <vector>

namespace shammodels::sph::modules {

    /**
     * @brief The velocity dependent external forces, all linear in the velocity
     *
     * a_dep(x, v) = v x omega(x) - eta v, with omega the sum of the Lense-Thirring precession
     * vectors (same expression as AddForceLenseThirring, central object at rest) and eta the sum
     * of the velocity dissipation coefficients (AddForceVelocityDissipation).
     */
    template<class Tvec>
    struct LinearVelocityDependentForces {
        using Tscal = shambase::VecComponent<Tvec>;

        /// Maximum number of Lense-Thirring forces
        static constexpr u32 max_lense_thirring = 4;

        /// Sum of the velocity dissipation coefficients
        Tscal eta = 0;
        /// Number of Lense-Thirring forces
        u32 lense_thirring_count = 0;
        /// Position of the central object of each Lense-Thirring force
        Tvec central_pos[max_lense_thirring] = {};
        /// Spin vector S = a G^2 M^2 / c^3 of each Lense-Thirring force
        Tvec spin[max_lense_thirring] = {};

        /// Add a Lense-Thirring force
        inline void add_lense_thirring(Tvec pos, Tvec S) {
            if (lense_thirring_count >= max_lense_thirring) {
                shambase::throw_with_loc<std::invalid_argument>(sham::format(
                    "at most {} Lense-Thirring forces are supported with the substepping",
                    max_lense_thirring));
            }
            central_pos[lense_thirring_count] = pos;
            spin[lense_thirring_count]        = S;
            lense_thirring_count++;
        }

        /// Sum of the Lense-Thirring precession vectors at x
        inline Tvec omega(Tvec x) const {
            Tvec ret = {0, 0, 0};
            for (u32 i = 0; i < lense_thirring_count; i++) {
                Tvec r_a       = x - central_pos[i];
                Tvec S         = spin[i];
                Tscal abs_ra   = sycl::length(r_a);
                Tscal abs_ra_2 = abs_ra * abs_ra;
                Tscal abs_ra_3 = abs_ra_2 * abs_ra;
                Tscal abs_ra_5 = abs_ra_2 * abs_ra_2 * abs_ra;
                ret += (S * (2 / abs_ra_3)) - (6 * sham::dot(S, r_a) * r_a) / abs_ra_5;
            }
            return ret;
        }

        /// Total fast acceleration a + a_dep(x, v)
        inline Tvec total_acceleration(Tvec x, Tvec v, Tvec a) const {
            return a + sycl::cross(v, omega(x)) - eta * v;
        }

        /// Explicit kick v + h (a + a_dep(x, v)) (Liptai & Price 2019, eq. 83)
        inline Tvec kick_explicit(Tvec x, Tvec v, Tvec a, Tscal h) const {
            return v + h * total_acceleration(x, v, a);
        }

        /**
         * @brief Implicit kick: the solution v' of v' = v + h (a + a_dep(x, v')) (Liptai & Price
         * 2019, eq. 79)
         *
         * With k = 1 + h eta, u = h omega and w = v + h a, it reads k v' + u x v' = w, whose
         * exact solution is v' = (k w - u x w + (u.w) u / k) / (k^2 + |u|^2).
         */
        inline Tvec kick_implicit(Tvec x, Tvec v, Tvec a, Tscal h) const {
            Tvec w  = v + h * a;
            Tvec u  = h * omega(x);
            Tscal k = 1 + h * eta;
            return (k * w - sycl::cross(u, w) + (sham::dot(u, w) / k) * u)
                   / (k * k + sham::dot(u, u));
        }
    };

#define NODE_EDGES(X_RO, X_RW, X_RO_OPTIONAL, X_RW_OPTIONAL)                                       \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, dt_half)                                         \
    X_RO(shamrock::solvergraph::Indexes<u32>, part_counts)                                         \
    X_RO(shamrock::solvergraph::IFieldSpan<Tvec>, xyz)                                             \
    X_RO(shamrock::solvergraph::IFieldSpan<Tvec>, axyz_ext)                                        \
    /* the particles with a non zero flag keep their velocity */                                   \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<u32>, freeze_flag)                             \
    X_RW(shamrock::solvergraph::IFieldSpan<Tvec>, vxyz)

    /**
     * @brief Half kick of the substeps with all the external forces, v <- v + dt_half (axyz_ext
     * + a_dep(x, v)), a_dep being the velocity dependent external forces
     *
     * Implicit in a_dep for the first kick of a substep (Liptai & Price 2019, eq. 79), explicit
     * for the second one (eq. 83). The velocity independent ones (axyz_ext) are given.
     */
    template<class Tvec>
    class SubstepKickExt : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        LinearVelocityDependentForces<Tvec> forces;
        bool implicit;

        public:
        SubstepKickExt(LinearVelocityDependentForces<Tvec> forces, bool implicit)
            : forces(forces), implicit(implicit) {}

        EXPAND_NODE_EDGES_OPTIONAL(NODE_EDGES)

        inline void _impl_evaluate_internal() {
            __shamrock_stack_entry();

            auto edges = get_edges();

            edges.xyz.check_sizes(edges.part_counts.indexes);
            edges.axyz_ext.check_sizes(edges.part_counts.indexes);
            edges.vxyz.check_sizes(edges.part_counts.indexes);

            auto kick = [forces = forces, implicit = implicit, h = edges.dt_half.data](
                            Tvec x, Tvec v, Tvec a) {
                return implicit ? forces.kick_implicit(x, v, a, h)
                                : forces.kick_explicit(x, v, a, h);
            };

            auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

            if (edges.freeze_flag.has_value()) {
                auto &freeze_flag = edges.freeze_flag.value().get();
                freeze_flag.check_sizes(edges.part_counts.indexes);

                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{
                        edges.xyz.get_spans(), edges.axyz_ext.get_spans(), freeze_flag.get_spans()},
                    sham::DDMultiRef{edges.vxyz.get_spans()},
                    edges.part_counts.indexes,
                    [kick](
                        u32 i,
                        const Tvec *__restrict xyz,
                        const Tvec *__restrict axyz_ext,
                        const u32 *__restrict freeze_flag,
                        Tvec *__restrict vxyz) {
                        if (freeze_flag[i] == 0) {
                            vxyz[i] = kick(xyz[i], vxyz[i], axyz_ext[i]);
                        }
                    });
            } else {
                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{edges.xyz.get_spans(), edges.axyz_ext.get_spans()},
                    sham::DDMultiRef{edges.vxyz.get_spans()},
                    edges.part_counts.indexes,
                    [kick](
                        u32 i,
                        const Tvec *__restrict xyz,
                        const Tvec *__restrict axyz_ext,
                        Tvec *__restrict vxyz) {
                        vxyz[i] = kick(xyz[i], vxyz[i], axyz_ext[i]);
                    });
            }
        }

        inline virtual std::string _impl_get_label() const { return "SubstepKickExt"; }

        inline virtual std::string _impl_get_tex() const {
            std::string tex = implicit ? R"tex(
                Implicit substep kick

                \begin{align}
                {vxyz} &\leftarrow {vxyz}' \textrm{ solution of } {vxyz}' = {vxyz} + {dt_half}
                \left({axyz_ext} + \mathbf{a}_{\rm dep}({xyz}, {vxyz}')\right)
                \end{align}
            )tex"
                                       : R"tex(
                Explicit substep kick

                \begin{align}
                {vxyz} &\leftarrow {vxyz} + {dt_half}
                \left({axyz_ext} + \mathbf{a}_{\rm dep}({xyz}, {vxyz})\right)
                \end{align}
            )tex";

            replace_edges_tex_symbols(tex);

            return tex;
        }

        inline std::vector<Citation> _impl_get_citations() const override {
            return {
                {"Liptai_Price_2019",
                 implicit ? "implicit substep kick (Sec. 6.3, eq. 79)"
                          : "explicit substep kick (Sec. 6.3, eq. 83)"}};
        }
    };

#undef NODE_EDGES

#define NODE_EDGES(X_RO, X_RW, X_RO_OPTIONAL, X_RW_OPTIONAL)                                       \
    X_RO(shamrock::solvergraph::Indexes<u32>, part_counts)                                         \
    X_RO(shamrock::solvergraph::IFieldSpan<Tvec>, xyz)                                             \
    X_RO(shamrock::solvergraph::IFieldSpan<Tvec>, vxyz)                                            \
    X_RO(shamrock::solvergraph::IFieldSpan<Tvec>, axyz_ext)                                        \
    /* the particles with a non zero flag have no acceleration */                                  \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<u32>, freeze_flag)                             \
    X_RW(shamrock::solvergraph::IFieldSpan<Tvec>, axyz_fast)

    /**
     * @brief Acceleration due to all the external forces, axyz_fast = axyz_ext + a_dep(x, v),
     * a_dep being the velocity dependent external forces
     */
    template<class Tvec>
    class SubstepFastAcceleration : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        LinearVelocityDependentForces<Tvec> forces;

        public:
        SubstepFastAcceleration(LinearVelocityDependentForces<Tvec> forces) : forces(forces) {}

        EXPAND_NODE_EDGES_OPTIONAL(NODE_EDGES)

        inline void _impl_evaluate_internal() {
            __shamrock_stack_entry();

            auto edges = get_edges();

            edges.xyz.check_sizes(edges.part_counts.indexes);
            edges.vxyz.check_sizes(edges.part_counts.indexes);
            edges.axyz_ext.check_sizes(edges.part_counts.indexes);
            edges.axyz_fast.ensure_sizes(edges.part_counts.indexes);

            auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

            if (edges.freeze_flag.has_value()) {
                auto &freeze_flag = edges.freeze_flag.value().get();
                freeze_flag.check_sizes(edges.part_counts.indexes);

                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{
                        edges.xyz.get_spans(),
                        edges.vxyz.get_spans(),
                        edges.axyz_ext.get_spans(),
                        freeze_flag.get_spans()},
                    sham::DDMultiRef{edges.axyz_fast.get_spans()},
                    edges.part_counts.indexes,
                    [forces = forces](
                        u32 i,
                        const Tvec *__restrict xyz,
                        const Tvec *__restrict vxyz,
                        const Tvec *__restrict axyz_ext,
                        const u32 *__restrict freeze_flag,
                        Tvec *__restrict axyz_fast) {
                        axyz_fast[i] = (freeze_flag[i] == 0)
                                           ? forces.total_acceleration(xyz[i], vxyz[i], axyz_ext[i])
                                           : Tvec{0, 0, 0};
                    });
            } else {
                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{
                        edges.xyz.get_spans(), edges.vxyz.get_spans(), edges.axyz_ext.get_spans()},
                    sham::DDMultiRef{edges.axyz_fast.get_spans()},
                    edges.part_counts.indexes,
                    [forces = forces](
                        u32 i,
                        const Tvec *__restrict xyz,
                        const Tvec *__restrict vxyz,
                        const Tvec *__restrict axyz_ext,
                        Tvec *__restrict axyz_fast) {
                        axyz_fast[i] = forces.total_acceleration(xyz[i], vxyz[i], axyz_ext[i]);
                    });
            }
        }

        inline virtual std::string _impl_get_label() const { return "SubstepFastAcceleration"; }

        inline virtual std::string _impl_get_tex() const {
            std::string tex = R"tex(
                Acceleration due to all the external forces

                \begin{align}
                {axyz_fast} &= {axyz_ext} + \mathbf{a}_{\rm dep}({xyz}, {vxyz})
                \end{align}
            )tex";

            replace_edges_tex_symbols(tex);

            return tex;
        }
    };

#undef NODE_EDGES

} // namespace shammodels::sph::modules
