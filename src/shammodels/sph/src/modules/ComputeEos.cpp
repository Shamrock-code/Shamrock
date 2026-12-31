// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file ComputeEos.cpp
 * @author David Fang (david.fang@ikmail.com)
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief
 *
 */

#include "shambase/DistributedData.hpp"
#include "shambase/exception.hpp"
#include "shambase/memory.hpp"
#include "shambase/narrowing.hpp"
#include "shambackends/kernel_call.hpp"
#include "shambackends/kernel_call_distrib.hpp"
#include "shammath/sphkernels.hpp"
#include "shammodels/sph/math/density.hpp"
#include "shammodels/sph/modules/ComputeEos.hpp"
#include "shammodels/sph/sink_edges_helper.hpp"
#include "shamphys/eos.hpp"
#include "shamrock/patch/PatchDataField.hpp"
#include "shamrock/patch/PatchDataLayer.hpp"
#include "shamrock/solvergraph/Field.hpp"
#include "shamrock/solvergraph/FieldRefs.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"
#include "shamunits/unit_table.hpp"
#include <memory>

#define NODE_EDGES(X_RO, X_RW, X_RO_OPTIONAL, X_RW_OPTIONAL)                                       \
    /* ------------------- inputs ------------------- */                                           \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, cs)                                              \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, hfactd)                                          \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, pmass)                                           \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, spans_rho)                             \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, spans_h)                               \
    X_RO(shamrock::solvergraph::Indexes<u32>, sizes)                                               \
                                                                                                   \
    /* ------------------- outputs ------------------- */                                          \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, spans_pressure)                                 \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, spans_soundspeed)

namespace shammodels::common::modules {
    template<class Tvec>
    class ComputeEOSIsothermal : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        public:
        ComputeEOSIsothermal() = default;

        EXPAND_NODE_EDGES_OPTIONAL(NODE_EDGES)

        inline static void internal_eos(
            const Tscal &cs, const Tscal &rho, Tscal &pressure, Tscal &soundspeed) noexcept {
            using EOS  = shamphys::EOS_Isothermal<Tscal>;
            Tscal P_a  = EOS::pressure(cs, rho);
            pressure   = P_a;
            soundspeed = cs;
        }

        inline void _impl_evaluate_internal() {

            __shamrock_stack_entry();

            auto edges = get_edges();

            bool has_rho = edges.spans_rho.has_value();
            bool has_h   = edges.spans_h.has_value();

            // must have either rho or h
            if ((has_rho && has_h) || (!has_rho && !has_h)) {
                throw shambase::make_except_with_loc<std::invalid_argument>(
                    "Must have either rho or h");
            }

            edges.spans_pressure.ensure_sizes(edges.sizes.indexes);
            edges.spans_soundspeed.ensure_sizes(edges.sizes.indexes);

            Tscal cs     = edges.cs.data;
            Tscal pmass  = edges.pmass.data;
            Tscal hfactd = edges.hfactd.data;

            auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

            auto out_refs = sham::DDMultiRef{
                edges.spans_pressure.get_spans(), edges.spans_soundspeed.get_spans()};

            if (has_rho) {
                auto &spans_rho = edges.spans_rho.value().get();
                spans_rho.check_sizes(edges.sizes.indexes);

                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{spans_rho.get_spans()},
                    out_refs,
                    edges.sizes.indexes,
                    [cs](u32 gid, const Tscal *rho, Tscal *pressure, Tscal *soundspeed) {
                        Tscal rho_a = rho[gid];
                        internal_eos(cs, rho_a, pressure[gid], soundspeed[gid]);
                    });
            } else if (has_h) {
                auto &spans_h = edges.spans_h.value().get();
                spans_h.check_sizes(edges.sizes.indexes);

                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{spans_h.get_spans()},
                    out_refs,
                    edges.sizes.indexes,
                    [cs, pmass, hfactd](
                        u32 gid, const Tscal *h, Tscal *pressure, Tscal *soundspeed) {
                        using namespace shamrock::sph;
                        Tscal rho = rho_h(pmass, h[gid], hfactd);
                        internal_eos(cs, rho, pressure[gid], soundspeed[gid]);
                    });
            }
        }

        inline virtual std::string _impl_get_label() const { return "ComputeEOSIsothermal"; };

        inline virtual std::string _impl_get_tex() const { return "TODO"; };
    };
} // namespace shammodels::common::modules

#undef NODE_EDGES

#define NODE_EDGES(X_RO, X_RW, X_RO_OPTIONAL, X_RW_OPTIONAL)                                       \
    /* ------------------- inputs ------------------- */                                           \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, gamma)                                           \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, hfactd)                                          \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, pmass)                                           \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, spans_rho)                             \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, spans_h)                               \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, spans_uint)                                     \
    X_RO(shamrock::solvergraph::Indexes<u32>, sizes)                                               \
                                                                                                   \
    /* ------------------- outputs ------------------- */                                          \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, spans_pressure)                                 \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, spans_soundspeed)

namespace shammodels::common::modules {
    template<class Tvec>
    class ComputeEOSAdiabatic : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        public:
        ComputeEOSAdiabatic() = default;

        EXPAND_NODE_EDGES_OPTIONAL(NODE_EDGES)

        inline static void internal_eos(
            const Tscal &gamma,
            const Tscal &rho,
            const Tscal &uint,
            Tscal &pressure,
            Tscal &soundspeed) noexcept {
            using EOS  = shamphys::EOS_Adiabatic<Tscal>;
            Tscal P_a  = EOS::pressure(gamma, rho, uint);
            Tscal cs_a = EOS::cs_from_p(gamma, rho, P_a);
            pressure   = P_a;
            soundspeed = cs_a;
        }

        inline void _impl_evaluate_internal() {

            __shamrock_stack_entry();

            auto edges = get_edges();

            bool has_rho = edges.spans_rho.has_value();
            bool has_h   = edges.spans_h.has_value();

            // must have either rho or h
            if ((has_rho && has_h) || (!has_rho && !has_h)) {
                throw shambase::make_except_with_loc<std::invalid_argument>(
                    "Must have either rho or h");
            }

            edges.spans_pressure.ensure_sizes(edges.sizes.indexes);
            edges.spans_soundspeed.ensure_sizes(edges.sizes.indexes);

            Tscal gamma  = edges.gamma.data;
            Tscal pmass  = edges.pmass.data;
            Tscal hfactd = edges.hfactd.data;

            auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

            auto out_refs = sham::DDMultiRef{
                edges.spans_pressure.get_spans(), edges.spans_soundspeed.get_spans()};

            if (has_rho) {
                auto &spans_rho = edges.spans_rho.value().get();
                spans_rho.check_sizes(edges.sizes.indexes);

                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{spans_rho.get_spans(), edges.spans_uint.get_spans()},
                    out_refs,
                    edges.sizes.indexes,
                    [gamma](
                        u32 gid,
                        const Tscal *rho,
                        const Tscal *uint,
                        Tscal *pressure,
                        Tscal *soundspeed) {
                        Tscal rho_a  = rho[gid];
                        Tscal uint_a = uint[gid];
                        internal_eos(gamma, rho_a, uint_a, pressure[gid], soundspeed[gid]);
                    });
            } else if (has_h) {
                auto &spans_h = edges.spans_h.value().get();
                spans_h.check_sizes(edges.sizes.indexes);

                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{spans_h.get_spans(), edges.spans_uint.get_spans()},
                    out_refs,
                    edges.sizes.indexes,
                    [gamma, pmass, hfactd](
                        u32 gid,
                        const Tscal *h,
                        const Tscal *uint,
                        Tscal *pressure,
                        Tscal *soundspeed) {
                        using namespace shamrock::sph;
                        Tscal rho    = rho_h(pmass, h[gid], hfactd);
                        Tscal uint_a = uint[gid];
                        internal_eos(gamma, rho, uint_a, pressure[gid], soundspeed[gid]);
                    });
            }
        }

        inline virtual std::string _impl_get_label() const { return "ComputeEOSAdiabatic"; };

        inline virtual std::string _impl_get_tex() const { return "TODO"; };
    };
} // namespace shammodels::common::modules

#undef NODE_EDGES

#define NODE_EDGES(X_RO, X_RW, X_RO_OPTIONAL, X_RW_OPTIONAL)                                       \
    /* ------------------- inputs ------------------- */                                           \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, K)                                               \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, gamma)                                           \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, hfactd)                                          \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, pmass)                                           \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, spans_rho)                             \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, spans_h)                               \
    X_RO(shamrock::solvergraph::Indexes<u32>, sizes)                                               \
                                                                                                   \
    /* ------------------- outputs ------------------- */                                          \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, spans_pressure)                                 \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, spans_soundspeed)

namespace shammodels::common::modules {
    template<class Tvec>
    class ComputeEOSPolytropic : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        public:
        ComputeEOSPolytropic() = default;

        EXPAND_NODE_EDGES_OPTIONAL(NODE_EDGES)

        inline static void internal_eos(
            const Tscal &K,
            const Tscal &gamma,
            const Tscal &rho,
            Tscal &pressure,
            Tscal &soundspeed) noexcept {
            using EOS  = shamphys::EOS_Polytropic<Tscal>;
            Tscal P_a  = EOS::pressure(gamma, K, rho);
            Tscal cs_a = EOS::soundspeed(gamma, K, rho);
            pressure   = P_a;
            soundspeed = cs_a;
        }

        inline void _impl_evaluate_internal() {

            __shamrock_stack_entry();

            auto edges = get_edges();

            bool has_rho = edges.spans_rho.has_value();
            bool has_h   = edges.spans_h.has_value();

            // must have either rho or h
            if ((has_rho && has_h) || (!has_rho && !has_h)) {
                throw shambase::make_except_with_loc<std::invalid_argument>(
                    "Must have either rho or h");
            }

            edges.spans_pressure.ensure_sizes(edges.sizes.indexes);
            edges.spans_soundspeed.ensure_sizes(edges.sizes.indexes);

            Tscal K      = edges.K.data;
            Tscal gamma  = edges.gamma.data;
            Tscal pmass  = edges.pmass.data;
            Tscal hfactd = edges.hfactd.data;

            auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

            auto out_refs = sham::DDMultiRef{
                edges.spans_pressure.get_spans(), edges.spans_soundspeed.get_spans()};

            if (has_rho) {
                auto &spans_rho = edges.spans_rho.value().get();
                spans_rho.check_sizes(edges.sizes.indexes);

                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{spans_rho.get_spans()},
                    out_refs,
                    edges.sizes.indexes,
                    [K, gamma](u32 gid, const Tscal *rho, Tscal *pressure, Tscal *soundspeed) {
                        Tscal rho_a = rho[gid];
                        internal_eos(K, gamma, rho_a, pressure[gid], soundspeed[gid]);
                    });
            } else if (has_h) {
                auto &spans_h = edges.spans_h.value().get();
                spans_h.check_sizes(edges.sizes.indexes);

                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{spans_h.get_spans()},
                    out_refs,
                    edges.sizes.indexes,
                    [K, gamma, pmass, hfactd](
                        u32 gid, const Tscal *h, Tscal *pressure, Tscal *soundspeed) {
                        using namespace shamrock::sph;
                        Tscal rho = rho_h(pmass, h[gid], hfactd);
                        internal_eos(K, gamma, rho, pressure[gid], soundspeed[gid]);
                    });
            }
        }

        inline virtual std::string _impl_get_label() const { return "ComputeEOSPolytropic"; };

        inline virtual std::string _impl_get_tex() const { return "TODO"; };
    };
} // namespace shammodels::common::modules

#undef NODE_EDGES

#define NODE_EDGES(X_RO, X_RW, X_RO_OPTIONAL, X_RW_OPTIONAL)                                       \
    /* ------------------- inputs ------------------- */                                           \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, cs0)                                             \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, rho0)                                            \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, gamma0)                                          \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, hfactd)                                          \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, pmass)                                           \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, spans_rho)                             \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, spans_h)                               \
    X_RO(shamrock::solvergraph::Indexes<u32>, sizes)                                               \
                                                                                                   \
    /* ------------------- outputs ------------------- */                                          \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, spans_pressure)                                 \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, spans_soundspeed)

namespace shammodels::common::modules {

    template<class Tvec>
    class ComputeEOSBarotropic : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        public:
        ComputeEOSBarotropic() = default;

        EXPAND_NODE_EDGES_OPTIONAL(NODE_EDGES)

        inline static void internal_eos(
            const Tscal &cs0,
            const Tscal &rho0,
            const Tscal &gamma0,
            const Tscal &rho,
            Tscal &pressure,
            Tscal &soundspeed) noexcept {
            using EOS  = shamphys::EOS_Barotropic<Tscal>;
            pressure   = EOS::pressure(cs0, rho0, gamma0, rho);
            soundspeed = EOS::soundspeed(cs0, rho0, gamma0, rho);
        }

        inline void _impl_evaluate_internal() {

            __shamrock_stack_entry();

            auto edges = get_edges();

            bool has_rho = edges.spans_rho.has_value();
            bool has_h   = edges.spans_h.has_value();

            // must have either rho or h
            if ((has_rho && has_h) || (!has_rho && !has_h)) {
                throw shambase::make_except_with_loc<std::invalid_argument>(
                    "Must have either rho or h");
            }

            edges.spans_pressure.ensure_sizes(edges.sizes.indexes);
            edges.spans_soundspeed.ensure_sizes(edges.sizes.indexes);

            Tscal cs0    = edges.cs0.data;
            Tscal rho0   = edges.rho0.data;
            Tscal gamma0 = edges.gamma0.data;
            Tscal pmass  = edges.pmass.data;
            Tscal hfactd = edges.hfactd.data;

            auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

            auto out_refs = sham::DDMultiRef{
                edges.spans_pressure.get_spans(), edges.spans_soundspeed.get_spans()};

            if (has_rho) {
                auto &spans_rho = edges.spans_rho.value().get();
                spans_rho.check_sizes(edges.sizes.indexes);

                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{spans_rho.get_spans()},
                    out_refs,
                    edges.sizes.indexes,
                    [cs0, rho0, gamma0](
                        u32 gid, const Tscal *rho, Tscal *pressure, Tscal *soundspeed) {
                        internal_eos(cs0, rho0, gamma0, rho[gid], pressure[gid], soundspeed[gid]);
                    });
            } else if (has_h) {
                auto &spans_h = edges.spans_h.value().get();
                spans_h.check_sizes(edges.sizes.indexes);

                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{spans_h.get_spans()},
                    out_refs,
                    edges.sizes.indexes,
                    [cs0, rho0, gamma0, pmass, hfactd](
                        u32 gid, const Tscal *h, Tscal *pressure, Tscal *soundspeed) {
                        using namespace shamrock::sph;
                        Tscal rho = rho_h(pmass, h[gid], hfactd);
                        internal_eos(cs0, rho0, gamma0, rho, pressure[gid], soundspeed[gid]);
                    });
            }
        }

        inline virtual std::string _impl_get_label() const { return "ComputeEOSBarotropic"; };

        inline virtual std::string _impl_get_tex() const { return "TODO"; };
    };
} // namespace shammodels::common::modules

#undef NODE_EDGES

#define NODE_EDGES(X_RO, X_RW, X_RO_OPTIONAL, X_RW_OPTIONAL)                                       \
    /* ------------------- inputs ------------------- */                                           \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, hfactd)                                          \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, pmass)                                           \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, spans_rho)                             \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, spans_h)                               \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, spans_cs0)                                      \
    X_RO(shamrock::solvergraph::Indexes<u32>, sizes)                                               \
                                                                                                   \
    /* ------------------- outputs ------------------- */                                          \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, spans_pressure)                                 \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, spans_soundspeed)

namespace shammodels::common::modules {
    template<class Tvec>
    class ComputeEOSLocallyIsothermal : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        public:
        ComputeEOSLocallyIsothermal() = default;

        EXPAND_NODE_EDGES_OPTIONAL(NODE_EDGES)

        inline static void internal_eos(
            const Tscal &cs0, const Tscal &rho, Tscal &pressure, Tscal &soundspeed) noexcept {
            using EOS  = shamphys::EOS_LocallyIsothermal<Tscal>;
            pressure   = EOS::pressure_from_cs(cs0 * cs0, rho);
            soundspeed = cs0;
        }

        inline void _impl_evaluate_internal() {

            __shamrock_stack_entry();

            auto edges = get_edges();

            bool has_rho = edges.spans_rho.has_value();
            bool has_h   = edges.spans_h.has_value();

            // must have either rho or h
            if ((has_rho && has_h) || (!has_rho && !has_h)) {
                throw shambase::make_except_with_loc<std::invalid_argument>(
                    "Must have either rho or h");
            }

            edges.spans_pressure.ensure_sizes(edges.sizes.indexes);
            edges.spans_soundspeed.ensure_sizes(edges.sizes.indexes);

            Tscal pmass  = edges.pmass.data;
            Tscal hfactd = edges.hfactd.data;

            auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

            auto out_refs = sham::DDMultiRef{
                edges.spans_pressure.get_spans(), edges.spans_soundspeed.get_spans()};

            if (has_rho) {
                auto &spans_rho = edges.spans_rho.value().get();
                spans_rho.check_sizes(edges.sizes.indexes);

                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{spans_rho.get_spans(), edges.spans_cs0.get_spans()},
                    out_refs,
                    edges.sizes.indexes,
                    [](u32 gid,
                       const Tscal *rho,
                       const Tscal *cs0,
                       Tscal *pressure,
                       Tscal *soundspeed) {
                        Tscal rho_a = rho[gid];
                        Tscal cs0_a = cs0[gid];
                        internal_eos(cs0_a, rho_a, pressure[gid], soundspeed[gid]);
                    });
            } else if (has_h) {
                auto &spans_h = edges.spans_h.value().get();
                spans_h.check_sizes(edges.sizes.indexes);

                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{spans_h.get_spans(), edges.spans_cs0.get_spans()},
                    out_refs,
                    edges.sizes.indexes,
                    [pmass, hfactd](
                        u32 gid,
                        const Tscal *h,
                        const Tscal *cs0,
                        Tscal *pressure,
                        Tscal *soundspeed) {
                        using namespace shamrock::sph;
                        Tscal rho   = rho_h(pmass, h[gid], hfactd);
                        Tscal cs0_a = cs0[gid];
                        internal_eos(cs0_a, rho, pressure[gid], soundspeed[gid]);
                    });
            }
        }

        inline virtual std::string _impl_get_label() const {
            return "ComputeEOSLocallyIsothermal";
        };

        inline virtual std::string _impl_get_tex() const { return "TODO"; };
    };
} // namespace shammodels::common::modules

#undef NODE_EDGES

#define NODE_EDGES(X_RO, X_RW, X_RO_OPTIONAL, X_RW_OPTIONAL)                                       \
    /* ------------------- inputs ------------------- */                                           \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, cs0)                                             \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, r0)                                              \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, q)                                               \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, hfactd)                                          \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, pmass)                                           \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, spans_rho)                             \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, spans_h)                               \
    X_RO(shamrock::solvergraph::IFieldSpan<Tvec>, spans_xyz)                                       \
    X_RO(shamrock::solvergraph::Indexes<u32>, sizes)                                               \
                                                                                                   \
    /* ------------------- outputs ------------------- */                                          \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, spans_pressure)                                 \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, spans_soundspeed)

namespace shammodels::common::modules {
    template<class Tvec>
    class ComputeEOSLocallyIsothermalLP07 : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        public:
        ComputeEOSLocallyIsothermalLP07() = default;

        EXPAND_NODE_EDGES_OPTIONAL(NODE_EDGES)

        inline static void internal_eos(
            const Tvec &R,
            const Tscal &cs0,
            const Tscal &r0sq,
            const Tscal &mq,
            const Tscal &rho_a,
            Tscal &pressure,
            Tscal &soundspeed) noexcept {
            using EOS    = shamphys::EOS_LocallyIsothermal<Tscal>;
            Tscal Rsq    = sycl::dot(R, R);
            Tscal cs_sq  = EOS::soundspeed_sq(cs0 * cs0, Rsq / r0sq, mq);
            Tscal cs_out = sycl::sqrt(cs_sq);

            Tscal P_a = EOS::pressure_from_cs(cs_sq, rho_a);

            pressure   = P_a;
            soundspeed = cs_out;
        }

        inline void _impl_evaluate_internal() {

            __shamrock_stack_entry();

            auto edges = get_edges();

            bool has_rho = edges.spans_rho.has_value();
            bool has_h   = edges.spans_h.has_value();

            // must have either rho or h
            if ((has_rho && has_h) || (!has_rho && !has_h)) {
                throw shambase::make_except_with_loc<std::invalid_argument>(
                    "Must have either rho or h");
            }

            edges.spans_pressure.ensure_sizes(edges.sizes.indexes);
            edges.spans_soundspeed.ensure_sizes(edges.sizes.indexes);

            Tscal cs0    = edges.cs0.data;
            Tscal r0sq   = edges.r0.data * edges.r0.data;
            Tscal mq     = -edges.q.data;
            Tscal pmass  = edges.pmass.data;
            Tscal hfactd = edges.hfactd.data;

            auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

            auto out_refs = sham::DDMultiRef{
                edges.spans_pressure.get_spans(), edges.spans_soundspeed.get_spans()};

            if (has_rho) {
                auto &spans_rho = edges.spans_rho.value().get();
                spans_rho.check_sizes(edges.sizes.indexes);

                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{spans_rho.get_spans(), edges.spans_xyz.get_spans()},
                    out_refs,
                    edges.sizes.indexes,
                    [cs0, r0sq, mq](
                        u32 gid,
                        const Tscal *rho,
                        const Tvec *xyz,
                        Tscal *pressure,
                        Tscal *soundspeed) {
                        Tvec R_a    = xyz[gid];
                        Tscal rho_a = rho[gid];
                        internal_eos(R_a, cs0, r0sq, mq, rho_a, pressure[gid], soundspeed[gid]);
                    });
            } else if (has_h) {
                auto &spans_h = edges.spans_h.value().get();
                spans_h.check_sizes(edges.sizes.indexes);

                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{spans_h.get_spans(), edges.spans_xyz.get_spans()},
                    out_refs,
                    edges.sizes.indexes,
                    [cs0, r0sq, mq, pmass, hfactd](
                        u32 gid,
                        const Tscal *h,
                        const Tvec *xyz,
                        Tscal *pressure,
                        Tscal *soundspeed) {
                        using namespace shamrock::sph;
                        Tvec R_a    = xyz[gid];
                        Tscal rho_a = rho_h(pmass, h[gid], hfactd);
                        internal_eos(R_a, cs0, r0sq, mq, rho_a, pressure[gid], soundspeed[gid]);
                    });
            }
        }

        inline virtual std::string _impl_get_label() const {
            return "ComputeEOSLocallyIsothermalLP07";
        };

        inline virtual std::string _impl_get_tex() const { return "TODO"; };
    };
} // namespace shammodels::common::modules

#undef NODE_EDGES

#define NODE_EDGES(X_RO, X_RW, X_RO_OPTIONAL, X_RW_OPTIONAL)                                       \
    /* ------------------- inputs ------------------- */                                           \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, mu_e)                                            \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, density_unit)                                    \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, pressure_unit)                                   \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, velocity_unit)                                   \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, hfactd)                                          \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, pmass)                                           \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, spans_rho)                             \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, spans_h)                               \
    X_RO(shamrock::solvergraph::Indexes<u32>, sizes)                                               \
                                                                                                   \
    /* ------------------- outputs ------------------- */                                          \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, spans_pressure)                                 \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, spans_soundspeed)

namespace shammodels::common::modules {
    template<class Tvec>
    class ComputeEOSFermi : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        public:
        ComputeEOSFermi() = default;

        EXPAND_NODE_EDGES_OPTIONAL(NODE_EDGES)

        inline static void internal_eos(
            const Tscal &mu_e,
            const Tscal &density_unit,
            const Tscal &pressure_unit,
            const Tscal &velocity_unit,
            const Tscal &rho,
            Tscal &pressure,
            Tscal &soundspeed) noexcept {
            using EOS      = shamphys::EOS_Fermi<Tscal>;
            auto const res = EOS::pressure_and_soundspeed(mu_e, rho * density_unit);
            pressure       = res.pressure / pressure_unit;
            soundspeed     = res.soundspeed / velocity_unit;
        }

        inline void _impl_evaluate_internal() {

            __shamrock_stack_entry();

            auto edges = get_edges();

            bool has_rho = edges.spans_rho.has_value();
            bool has_h   = edges.spans_h.has_value();

            // must have either rho or h
            if ((has_rho && has_h) || (!has_rho && !has_h)) {
                throw shambase::make_except_with_loc<std::invalid_argument>(
                    "Must have either rho or h");
            }

            edges.spans_pressure.ensure_sizes(edges.sizes.indexes);
            edges.spans_soundspeed.ensure_sizes(edges.sizes.indexes);

            Tscal mu_e          = edges.mu_e.data;
            Tscal density_unit  = edges.density_unit.data;
            Tscal pressure_unit = edges.pressure_unit.data;
            Tscal velocity_unit = edges.velocity_unit.data;
            Tscal pmass         = edges.pmass.data;
            Tscal hfactd        = edges.hfactd.data;

            auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

            auto out_refs = sham::DDMultiRef{
                edges.spans_pressure.get_spans(), edges.spans_soundspeed.get_spans()};

            if (has_rho) {
                auto &spans_rho = edges.spans_rho.value().get();
                spans_rho.check_sizes(edges.sizes.indexes);

                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{spans_rho.get_spans()},
                    out_refs,
                    edges.sizes.indexes,
                    [mu_e, density_unit, pressure_unit, velocity_unit](
                        u32 gid, const Tscal *rho, Tscal *pressure, Tscal *soundspeed) {
                        Tscal rho_a = rho[gid];
                        internal_eos(
                            mu_e,
                            density_unit,
                            pressure_unit,
                            velocity_unit,
                            rho_a,
                            pressure[gid],
                            soundspeed[gid]);
                    });
            } else if (has_h) {
                auto &spans_h = edges.spans_h.value().get();
                spans_h.check_sizes(edges.sizes.indexes);

                sham::distributed_data_kernel_call(
                    dev_sched,
                    sham::DDMultiRef{spans_h.get_spans()},
                    out_refs,
                    edges.sizes.indexes,
                    [mu_e, density_unit, pressure_unit, velocity_unit, pmass, hfactd](
                        u32 gid, const Tscal *h, Tscal *pressure, Tscal *soundspeed) {
                        using namespace shamrock::sph;
                        Tscal rho = rho_h(pmass, h[gid], hfactd);
                        internal_eos(
                            mu_e,
                            density_unit,
                            pressure_unit,
                            velocity_unit,
                            rho,
                            pressure[gid],
                            soundspeed[gid]);
                    });
            }
        }

        inline virtual std::string _impl_get_label() const { return "ComputeEOSFermi"; };

        inline virtual std::string _impl_get_tex() const { return "TODO"; };
    };
} // namespace shammodels::common::modules

#undef NODE_EDGES

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::ComputeEos<Tvec, SPHKernel>::compute_eos_internal(
    const std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> &hfactd,
    const std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> &pmass,
    const std::optional<std::shared_ptr<shamrock::solvergraph::IFieldSpan<Tscal>>> &spans_rho,
    const std::optional<std::shared_ptr<shamrock::solvergraph::IFieldSpan<Tscal>>> &spans_h,
    const std::optional<std::shared_ptr<shamrock::solvergraph::IFieldSpan<Tscal>>> &spans_uint,
    const std::shared_ptr<shamrock::solvergraph::Indexes<u32>> &sizes,
    const std::shared_ptr<shamrock::solvergraph::IFieldSpan<Tscal>> &spans_pressure,
    const std::shared_ptr<shamrock::solvergraph::IFieldSpan<Tscal>> &spans_soundspeed) {

    shamrock::patch::PatchDataLayerLayout &ghost_layout
        = shambase::get_check_ref(storage.ghost_layout.get());

    using namespace shamrock;
    using namespace shamrock::patch;

    using SolverConfigEOS                   = typename Config::EOSConfig;
    using SolverEOS_Isothermal              = typename SolverConfigEOS::Isothermal;
    using SolverEOS_Adiabatic               = typename SolverConfigEOS::Adiabatic;
    using SolverEOS_Polytropic              = typename SolverConfigEOS::Polytropic;
    using SolverEOS_LocallyIsothermal       = typename SolverConfigEOS::LocallyIsothermal;
    using SolverEOS_LocallyIsothermalLP07   = typename SolverConfigEOS::LocallyIsothermalLP07;
    using SolverEOS_LocallyIsothermalFA2014 = typename SolverConfigEOS::LocallyIsothermalFA2014;
    using SolverEOS_LocallyIsothermalFA2014Extended =
        typename SolverConfigEOS::LocallyIsothermalFA2014Extended;
    using SolverEOS_Fermi      = typename SolverConfigEOS::Fermi;
    using SolverEOS_Barotropic = typename SolverConfigEOS::Barotropic;

    sham::DeviceQueue &q = shamsys::instance::get_compute_scheduler().get_queue();
    auto dev_sched       = shamsys::instance::get_compute_scheduler_ptr();

    const auto &sizes_indexes = shambase::get_check_ref(sizes).indexes;

    shambase::get_check_ref(storage.pressure).ensure_sizes(sizes_indexes);
    shambase::get_check_ref(storage.soundspeed).ensure_sizes(sizes_indexes);

    bool has_rho = spans_rho.has_value();
    bool has_h   = spans_h.has_value();

    // must have either rho or h
    if ((!has_rho || has_h) && (has_rho || !has_h)) {
        throw shambase::make_except_with_loc<std::invalid_argument>("Must have either rho or h");
    }

    auto map_opt_span
        = [](const std::optional<std::shared_ptr<shamrock::solvergraph::IFieldSpan<Tscal>>> &opt)
        -> std::optional<std::reference_wrapper<shamrock::solvergraph::IFieldSpan<Tscal>>> {
        if (!opt.has_value()) {
            return std::nullopt;
        }
        return std::ref(shambase::get_check_ref(opt.value()));
    };

    struct Edges {
        const std::optional<std::reference_wrapper<shamrock::solvergraph::IFieldSpan<Tscal>>>
            spans_rho;
        const std::optional<std::reference_wrapper<shamrock::solvergraph::IFieldSpan<Tscal>>>
            spans_h;
        const std::optional<std::reference_wrapper<shamrock::solvergraph::IFieldSpan<Tscal>>>
            spans_uint;
    } edges{map_opt_span(spans_rho), map_opt_span(spans_h), map_opt_span(spans_uint)};

    auto out_refs = sham::DDMultiRef{
        shambase::get_check_ref(spans_pressure).get_spans(),
        shambase::get_check_ref(spans_soundspeed).get_spans()};

    if (SolverEOS_Isothermal *eos_config
        = std::get_if<SolverEOS_Isothermal>(&solver_config.eos_config.config)) {

        auto cs  = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("cs", "c_s");
        cs->data = eos_config->cs;

        shammodels::common::modules::ComputeEOSIsothermal<Tvec> node;
        node.set_edges(
            cs, hfactd, pmass, spans_rho, spans_h, sizes, spans_pressure, spans_soundspeed);
        node.evaluate();
    } else if (
        SolverEOS_Adiabatic *eos_config
        = std::get_if<SolverEOS_Adiabatic>(&solver_config.eos_config.config)) {

        auto gamma  = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("gamma", "\\gamma");
        gamma->data = eos_config->gamma;

        shammodels::common::modules::ComputeEOSAdiabatic<Tvec> node;
        node.set_edges(
            gamma,
            hfactd,
            pmass,
            spans_rho,
            spans_h,
            spans_uint.value(),
            sizes,
            spans_pressure,
            spans_soundspeed);
        node.evaluate();
    } else if (
        SolverEOS_Polytropic *eos_config
        = std::get_if<SolverEOS_Polytropic>(&solver_config.eos_config.config)) {

        auto K      = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("K", "K");
        auto gamma  = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("gamma", "\\gamma");
        K->data     = eos_config->K;
        gamma->data = eos_config->gamma;

        shammodels::common::modules::ComputeEOSPolytropic<Tvec> node;
        node.set_edges(
            K, gamma, hfactd, pmass, spans_rho, spans_h, sizes, spans_pressure, spans_soundspeed);
        node.evaluate();
    } else if (
        [[maybe_unused]] SolverEOS_LocallyIsothermal *eos_config
        = std::get_if<SolverEOS_LocallyIsothermal>(&solver_config.eos_config.config)) {

        u32 isoundspeed_interf = ghost_layout.get_field_idx<Tscal>("soundspeed");

        auto soundspeed_refs
            = shamrock::solvergraph::FieldRefs<Tscal>::make_shared("cs0", "c_{s,0}");
        auto refs = storage.merged_patchdata_ghost.get()
                        .template map<shamrock::solvergraph::PatchDataFieldRef<Tscal>>(
                            [&](u64 id, PatchDataLayer &mpdat)
                                -> shamrock::solvergraph::PatchDataFieldRef<Tscal> {
                                return mpdat.get_field<Tscal>(isoundspeed_interf);
                            });
        soundspeed_refs->set_refs(refs);

        shammodels::common::modules::ComputeEOSLocallyIsothermal<Tvec> node;
        node.set_edges(
            hfactd,
            pmass,
            spans_rho,
            spans_h,
            soundspeed_refs,
            sizes,
            spans_pressure,
            spans_soundspeed);
        node.evaluate();
    } else if (
        SolverEOS_LocallyIsothermalLP07 *eos_config
        = std::get_if<SolverEOS_LocallyIsothermalLP07>(&solver_config.eos_config.config)) {

        auto cs0  = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("cs0", "c_{s,0}");
        auto r0   = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("r0", "r_0");
        auto q_   = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("q", "q");
        cs0->data = eos_config->cs0;
        r0->data  = eos_config->r0;
        q_->data  = eos_config->q;

        auto xyz_refs = shamrock::solvergraph::FieldRefs<Tvec>::make_shared("xyz", "\\mathbf{r}");
        auto refs
            = storage.merged_xyzh.get()
                  .template map<shamrock::solvergraph::PatchDataFieldRef<Tvec>>(
                      [&](u64 id,
                          PatchDataLayer &mpdat) -> shamrock::solvergraph::PatchDataFieldRef<Tvec> {
                          return mpdat.get_field<Tvec>(0);
                      });
        xyz_refs->set_refs(refs);

        shammodels::common::modules::ComputeEOSLocallyIsothermalLP07<Tvec> node;
        node.set_edges(
            cs0,
            r0,
            q_,
            hfactd,
            pmass,
            spans_rho,
            spans_h,
            xyz_refs,
            sizes,
            spans_pressure,
            spans_soundspeed);
        node.evaluate();
    } else if (
        SolverEOS_LocallyIsothermalFA2014 *eos_config
        = std::get_if<SolverEOS_LocallyIsothermalFA2014>(&solver_config.eos_config.config)) {

        Tscal G        = solver_config.get_constant_G();
        Tscal h_over_r = eos_config->h_over_r;
        Tscal pmass_   = shambase::get_check_ref(pmass).data;
        Tscal hfactd_  = shambase::get_check_ref(hfactd).data;

        using EOS = shamphys::EOS_LocallyIsothermal<Tscal>;

        auto &sink_pos  = get_sink_pos<Tvec>(scheduler().synchronized_data);
        auto &sink_mass = get_sink_mass<Tvec>(scheduler().synchronized_data);
        u32 sink_cnt    = shambase::narrow_or_throw<u32>(sink_pos.size());

        if (sink_cnt == 0) {
            throw shambase::make_except_with_loc<std::runtime_error>(
                "No sinks found for the equation of state");
        }

        shamrock::solvergraph::FieldRefs<Tvec> xyz_refs{"", ""};
        auto refs
            = storage.merged_xyzh.get()
                  .template map<shamrock::solvergraph::PatchDataFieldRef<Tvec>>(
                      [&](u64 id,
                          PatchDataLayer &mpdat) -> shamrock::solvergraph::PatchDataFieldRef<Tvec> {
                          return mpdat.get_field<Tvec>(0);
                      });
        xyz_refs.set_refs(refs);

        sham::DeviceBuffer<Tvec> sink_pos_buf(sink_pos.size(), dev_sched);
        sham::DeviceBuffer<Tscal> sink_mass_buf(sink_mass.size(), dev_sched);

        sink_pos_buf.copy_from_stdvec(sink_pos);
        sink_mass_buf.copy_from_stdvec(sink_mass);

        auto eos_internal = [](Tvec R,
                               Tscal rho_a,
                               u32 scount,
                               auto spos,
                               auto smass,
                               Tscal G,
                               Tscal h_over_r,
                               Tscal &pressure,
                               Tscal &soundspeed) {
            Tscal mpotential = 0;
            for (u32 i = 0; i < scount; i++) {
                Tvec s_r      = spos[i] - R;
                Tscal s_m     = smass[i];
                Tscal s_r_abs = sycl::length(s_r);
                mpotential += G * s_m / s_r_abs;
            }

            Tscal cs_out = h_over_r * sycl::sqrt(mpotential);
            Tscal P_a    = EOS::pressure_from_cs(cs_out * cs_out, rho_a);

            pressure   = P_a;
            soundspeed = cs_out;
        };

        if (has_rho) {
            auto &spans_rho_ = edges.spans_rho.value().get();
            spans_rho_.check_sizes(sizes_indexes);

            sizes_indexes.for_each([&](u64 id, u32 count) {
                sham::kernel_call(
                    q,
                    sham::MultiRef{
                        spans_rho_.get_spans().get(id),
                        xyz_refs.get_spans().get(id),
                        sink_pos_buf,
                        sink_mass_buf},
                    out_refs.get(id),
                    count,
                    [G, h_over_r, sink_cnt, eos_internal](
                        u32 gid,
                        const Tscal *rho,
                        const Tvec *xyz,
                        const Tvec *spos,
                        const Tscal *smass,
                        Tscal *pressure,
                        Tscal *soundspeed) {
                        Tvec R_a    = xyz[gid];
                        Tscal rho_a = rho[gid];
                        eos_internal(
                            R_a,
                            rho_a,
                            sink_cnt,
                            spos,
                            smass,
                            G,
                            h_over_r,
                            pressure[gid],
                            soundspeed[gid]);
                    });
            });

        } else if (has_h) {
            auto &spans_h_ = edges.spans_h.value().get();
            spans_h_.check_sizes(sizes_indexes);

            sizes_indexes.for_each([&](u64 id, u32 count) {
                sham::kernel_call(
                    q,
                    sham::MultiRef{
                        spans_h_.get_spans().get(id),
                        xyz_refs.get_spans().get(id),
                        sink_pos_buf,
                        sink_mass_buf},
                    out_refs.get(id),
                    count,
                    [G, h_over_r, sink_cnt, pmass_, hfactd_, eos_internal](
                        u32 gid,
                        const Tscal *h,
                        const Tvec *xyz,
                        const Tvec *spos,
                        const Tscal *smass,
                        Tscal *pressure,
                        Tscal *soundspeed) {
                        using namespace shamrock::sph;
                        Tvec R_a    = xyz[gid];
                        Tscal rho_a = rho_h(pmass_, h[gid], hfactd_);
                        eos_internal(
                            R_a,
                            rho_a,
                            sink_cnt,
                            spos,
                            smass,
                            G,
                            h_over_r,
                            pressure[gid],
                            soundspeed[gid]);
                    });
            });
        }

    } else if (
        SolverEOS_LocallyIsothermalFA2014Extended *eos_config
        = std::get_if<SolverEOS_LocallyIsothermalFA2014Extended>(
            &solver_config.eos_config.config)) {

        Tscal cs0     = eos_config->cs0;
        Tscal r0      = eos_config->r0;
        Tscal q_      = eos_config->q;
        Tscal pmass_  = shambase::get_check_ref(pmass).data;
        Tscal hfactd_ = shambase::get_check_ref(hfactd).data;
        u32 n_sinks   = eos_config->n_sinks;

        // cs = cs0 * (r0 * phi / M)^q, with phi = sum_i m_i / |r - r_i| and M = sum_i m_i, so that
        // a single sink gives cs = cs0 * (r / r0)^-q, i.e. cs0 at r0 as for LP07
        Tscal r0_q = sycl::pow(r0, q_);

        using EOS = shamphys::EOS_LocallyIsothermal<Tscal>;

        auto &all_sink_pos  = get_sink_pos<Tvec>(scheduler().synchronized_data);
        auto &all_sink_mass = get_sink_mass<Tvec>(scheduler().synchronized_data);
        std::vector<Tvec> sink_pos;
        std::vector<Tscal> sink_mass;
        u32 sink_cnt = 0;

        for (size_t i = 0; i < all_sink_pos.size(); i++) {
            sink_pos.push_back(all_sink_pos[i]);
            sink_mass.push_back(all_sink_mass[i]);
            sink_cnt++;
            if (sink_pos.size() >= n_sinks) { // We only consider the first n_sinks sinks
                break;
            }
        }

        if (sink_cnt == 0) {
            throw shambase::make_except_with_loc<std::runtime_error>(
                "No sinks found for the equation of state");
        }

        shamrock::solvergraph::FieldRefs<Tvec> xyz_refs{"", ""};
        auto refs
            = storage.merged_xyzh.get()
                  .template map<shamrock::solvergraph::PatchDataFieldRef<Tvec>>(
                      [&](u64 id,
                          PatchDataLayer &mpdat) -> shamrock::solvergraph::PatchDataFieldRef<Tvec> {
                          return mpdat.get_field<Tvec>(0);
                      });
        xyz_refs.set_refs(refs);

        sham::DeviceBuffer<Tvec> sink_pos_buf(sink_pos.size(), dev_sched);
        sham::DeviceBuffer<Tscal> sink_mass_buf(sink_mass.size(), dev_sched);

        sink_pos_buf.copy_from_stdvec(sink_pos);
        sink_mass_buf.copy_from_stdvec(sink_mass);

        auto eos_internal = [](Tvec R,
                               Tscal rho_a,
                               u32 scount,
                               auto spos,
                               auto smass,
                               Tscal cs0,
                               Tscal r0_q,
                               Tscal q,
                               Tscal &pressure,
                               Tscal &soundspeed) {
            Tscal sink_mass_sum = 0;
            Tscal pot_sum       = 0;
            for (u32 i = 0; i < scount; i++) {
                Tvec s_r      = spos[i] - R;
                Tscal s_m     = smass[i];
                Tscal s_r_abs = sycl::length(s_r);
                sink_mass_sum += s_m;
                pot_sum += s_m / s_r_abs;
            }

            Tscal cs_out = cs0 * r0_q * sycl::pow(pot_sum / sink_mass_sum, q);
            Tscal P_a    = EOS::pressure_from_cs(cs_out * cs_out, rho_a);

            pressure   = P_a;
            soundspeed = cs_out;
        };

        if (has_rho) {
            auto &spans_rho_ = edges.spans_rho.value().get();
            spans_rho_.check_sizes(sizes_indexes);

            sizes_indexes.for_each([&](u64 id, u32 count) {
                sham::kernel_call(
                    q,
                    sham::MultiRef{
                        spans_rho_.get_spans().get(id),
                        xyz_refs.get_spans().get(id),
                        sink_pos_buf,
                        sink_mass_buf},
                    out_refs.get(id),
                    count,
                    [cs0, r0_q, q_, sink_cnt, eos_internal](
                        u32 gid,
                        const Tscal *rho,
                        const Tvec *xyz,
                        const Tvec *spos,
                        const Tscal *smass,
                        Tscal *pressure,
                        Tscal *soundspeed) {
                        Tvec R_a    = xyz[gid];
                        Tscal rho_a = rho[gid];
                        eos_internal(
                            R_a,
                            rho_a,
                            sink_cnt,
                            spos,
                            smass,
                            cs0,
                            r0_q,
                            q_,
                            pressure[gid],
                            soundspeed[gid]);
                    });
            });
        } else if (has_h) {
            auto &spans_h_ = edges.spans_h.value().get();
            spans_h_.check_sizes(sizes_indexes);

            sizes_indexes.for_each([&](u64 id, u32 count) {
                sham::kernel_call(
                    q,
                    sham::MultiRef{
                        spans_h_.get_spans().get(id),
                        xyz_refs.get_spans().get(id),
                        sink_pos_buf,
                        sink_mass_buf},
                    out_refs.get(id),
                    count,
                    [cs0, r0_q, q_, sink_cnt, pmass_, hfactd_, eos_internal](
                        u32 gid,
                        const Tscal *h,
                        const Tvec *xyz,
                        const Tvec *spos,
                        const Tscal *smass,
                        Tscal *pressure,
                        Tscal *soundspeed) {
                        using namespace shamrock::sph;
                        Tvec R_a    = xyz[gid];
                        Tscal rho_a = rho_h(pmass_, h[gid], hfactd_);
                        eos_internal(
                            R_a,
                            rho_a,
                            sink_cnt,
                            spos,
                            smass,
                            cs0,
                            r0_q,
                            q_,
                            pressure[gid],
                            soundspeed[gid]);
                    });
            });
        }

    } else if (
        SolverEOS_Fermi *eos_config
        = std::get_if<SolverEOS_Fermi>(&solver_config.eos_config.config)) {

        auto unit_sys = *solver_config.unit_sys;

        Tscal mass   = unit_sys.template to<shamunits::units::kilogram>();
        Tscal length = unit_sys.template to<shamunits::units::metre>();
        Tscal time   = unit_sys.template to<shamunits::units::second>();

        auto mu_e  = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("mu_e", "\\mu_e");
        mu_e->data = eos_config->mu_e;

        auto density_unit
            = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("density_unit", "\\rho_u");
        density_unit->data = mass / (length * length * length);

        auto pressure_unit
            = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("pressure_unit", "P_u");
        pressure_unit->data = mass / length / (time * time);

        auto velocity_unit
            = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("velocity_unit", "v_u");
        velocity_unit->data = length / time;

        shammodels::common::modules::ComputeEOSFermi<Tvec> node;
        node.set_edges(
            mu_e,
            density_unit,
            pressure_unit,
            velocity_unit,
            hfactd,
            pmass,
            spans_rho,
            spans_h,
            sizes,
            spans_pressure,
            spans_soundspeed);
        node.evaluate();
    } else if (
        SolverEOS_Barotropic *eos_config
        = std::get_if<SolverEOS_Barotropic>(&solver_config.eos_config.config)) {

        auto cs0     = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("cs0", "c_{s,0}");
        auto rho0    = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("rho0", "\\rho_0");
        auto gamma0  = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("gamma0", "\\gamma_0");
        cs0->data    = eos_config->cs0;
        rho0->data   = eos_config->rho0;
        gamma0->data = eos_config->gamma0;

        shammodels::common::modules::ComputeEOSBarotropic<Tvec> node;
        node.set_edges(
            cs0,
            rho0,
            gamma0,
            hfactd,
            pmass,
            spans_rho,
            spans_h,
            sizes,
            spans_pressure,
            spans_soundspeed);
        node.evaluate();
    } else {
        shambase::throw_unimplemented();
    }
}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::ComputeEos<Tvec, SPHKernel>::compute_eos() {

    NamedStackEntry stack_loc{"compute eos"};

    Tscal gpart_mass = solver_config.gpart_mass;

    using namespace shamrock;
    using namespace shamrock::patch;

    shamrock::patch::PatchDataLayerLayout &ghost_layout
        = shambase::get_check_ref(storage.ghost_layout.get());
    u32 ihpart_interf = ghost_layout.get_field_idx<Tscal>("hpart");
    u32 iuint_interf  = ghost_layout.get_field_idx<Tscal>("uint");

    auto hfactd = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("hfactd", "hfactd");
    auto pmass  = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("pmass", "pmass");

    hfactd->data = Kernel::hfactd;
    pmass->data  = gpart_mass;

    auto sizes = storage.part_counts_with_ghost;

    auto h_refs = shamrock::solvergraph::FieldRefs<Tscal>::make_shared("", "");
    {
        auto refs = storage.merged_patchdata_ghost.get()
                        .template map<shamrock::solvergraph::PatchDataFieldRef<Tscal>>(
                            [&](u64 id, PatchDataLayer &mpdat)
                                -> shamrock::solvergraph::PatchDataFieldRef<Tscal> {
                                return mpdat.get_field<Tscal>(ihpart_interf);
                            });
        h_refs->set_refs(refs);
    }

    auto uint_refs = shamrock::solvergraph::FieldRefs<Tscal>::make_shared("", "");
    {
        auto refs = storage.merged_patchdata_ghost.get()
                        .template map<shamrock::solvergraph::PatchDataFieldRef<Tscal>>(
                            [&](u64 id, PatchDataLayer &mpdat)
                                -> shamrock::solvergraph::PatchDataFieldRef<Tscal> {
                                return mpdat.get_field<Tscal>(iuint_interf);
                            });
        uint_refs->set_refs(refs);
    }

    auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

    if (solver_config.dust_config.has_epsilon_field()) {

        u32 iepsilon_interf = ghost_layout.get_field_idx<Tscal>("epsilon");
        u32 nvar_dust       = solver_config.dust_config.get_dust_nvar();

        auto rho_g  = std::make_shared<shamrock::solvergraph::Field<Tscal>>(1, "rho_g", "rho_g");
        auto uint_g = std::make_shared<shamrock::solvergraph::Field<Tscal>>(1, "uint_g", "uint_g");

        rho_g->ensure_sizes(shambase::get_check_ref(sizes).indexes);
        uint_g->ensure_sizes(shambase::get_check_ref(sizes).indexes);

        shamrock::solvergraph::FieldRefs<Tscal> epsilon_refs{"", ""};
        auto refs = storage.merged_patchdata_ghost.get()
                        .template map<shamrock::solvergraph::PatchDataFieldRef<Tscal>>(
                            [&](u64 id, PatchDataLayer &mpdat)
                                -> shamrock::solvergraph::PatchDataFieldRef<Tscal> {
                                return mpdat.get_field<Tscal>(iepsilon_interf);
                            });
        epsilon_refs.set_refs(refs);

        sham::distributed_data_kernel_call(
            dev_sched,
            sham::DDMultiRef{h_refs->get_spans(), uint_refs->get_spans(), epsilon_refs.get_spans()},
            sham::DDMultiRef{rho_g->get_spans(), uint_g->get_spans()},
            shambase::get_check_ref(sizes).indexes,
            [pmass = pmass->data, hfactd = hfactd->data, nvar_dust](
                u32 gid,
                const Tscal *h,
                const Tscal *uint,
                const Tscal *epsilon,
                Tscal *rho_g,
                Tscal *uint_g) {
                using namespace shamrock::sph;
                Tscal rho_a  = rho_h(pmass, h[gid], hfactd);
                Tscal uint_a = uint[gid];

                Tscal epsilon_sum = 0;
                for (u32 j = 0; j < nvar_dust; j++) {
                    epsilon_sum += epsilon[gid * nvar_dust + j];
                }

                Tscal rho_g_a  = rho_a * (1 - epsilon_sum);
                Tscal uint_g_a = uint_a / (1 - epsilon_sum);

                rho_g[gid]  = rho_g_a;
                uint_g[gid] = uint_g_a;
            });

        compute_eos_internal(
            hfactd,
            pmass,
            rho_g,
            std::nullopt,
            uint_g,
            sizes,
            storage.pressure,
            storage.soundspeed);
    } else if (solver_config.dust_config.has_s_j_field()) {

        u32 is_j_interf = ghost_layout.get_field_idx<Tscal>("s_j");
        u32 nvar_dust   = solver_config.dust_config.get_dust_nvar();

        auto rho_g  = std::make_shared<shamrock::solvergraph::Field<Tscal>>(1, "rho_g", "rho_g");
        auto uint_g = std::make_shared<shamrock::solvergraph::Field<Tscal>>(1, "uint_g", "uint_g");

        rho_g->ensure_sizes(shambase::get_check_ref(sizes).indexes);
        uint_g->ensure_sizes(shambase::get_check_ref(sizes).indexes);

        shamrock::solvergraph::FieldRefs<Tscal> s_j_refs{"", ""};
        auto refs = storage.merged_patchdata_ghost.get()
                        .template map<shamrock::solvergraph::PatchDataFieldRef<Tscal>>(
                            [&](u64 id, PatchDataLayer &mpdat)
                                -> shamrock::solvergraph::PatchDataFieldRef<Tscal> {
                                return mpdat.get_field<Tscal>(is_j_interf);
                            });
        s_j_refs.set_refs(refs);

        sham::distributed_data_kernel_call(
            dev_sched,
            sham::DDMultiRef{h_refs->get_spans(), uint_refs->get_spans(), s_j_refs.get_spans()},
            sham::DDMultiRef{rho_g->get_spans(), uint_g->get_spans()},
            shambase::get_check_ref(sizes).indexes,
            [pmass = pmass->data, hfactd = hfactd->data, nvar_dust](
                u32 gid,
                const Tscal *h,
                const Tscal *uint,
                const Tscal *s_j,
                Tscal *rho_g,
                Tscal *uint_g) {
                using namespace shamrock::sph;
                Tscal rho_a  = rho_h(pmass, h[gid], hfactd);
                Tscal uint_a = uint[gid];

                Tscal epsilon_sum = 0;
                for (u32 j = 0; j < nvar_dust; j++) {
                    Tscal s = s_j[gid * nvar_dust + j];
                    epsilon_sum += s * s / rho_a;
                }

                Tscal rho_g_a  = rho_a * (1 - epsilon_sum);
                Tscal uint_g_a = uint_a / (1 - epsilon_sum);

                rho_g[gid]  = rho_g_a;
                uint_g[gid] = uint_g_a;
            });

        compute_eos_internal(
            hfactd,
            pmass,
            rho_g,
            std::nullopt,
            uint_g,
            sizes,
            storage.pressure,
            storage.soundspeed);
    } else {

        compute_eos_internal(
            hfactd,
            pmass,
            std::nullopt,
            h_refs,
            uint_refs,
            sizes,
            storage.pressure,
            storage.soundspeed);
    }
}

using namespace shammath;
template class shammodels::sph::modules::ComputeEos<f64_3, M4>;
template class shammodels::sph::modules::ComputeEos<f64_3, M6>;
template class shammodels::sph::modules::ComputeEos<f64_3, M8>;

template class shammodels::sph::modules::ComputeEos<f64_3, C2>;
template class shammodels::sph::modules::ComputeEos<f64_3, C4>;
template class shammodels::sph::modules::ComputeEos<f64_3, C6>;
