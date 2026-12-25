// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file NodeUpdateDerivsMHD.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambase/exception.hpp"
#include "shambase/memory.hpp"
#include "shambackends/kernel_call.hpp"
#include "shambackends/kernel_call/MultiRefOpt.hpp"
#include "shammath/sphkernels.hpp"
#include "shammodels/sph/math/density.hpp"
#include "shammodels/sph/math/mhd.hpp"
#include "shammodels/sph/modules/NodeUpdateDerivsMHD.hpp"
#include "shamrock/patch/PatchDataFieldSpan.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamtree/TreeTraversal.hpp"
#include <stdexcept>

namespace {

    /**
     * @brief Optional read-only DeviceBuffer usable as an element of a `sham::MultiRef`.
     *
     * Yields a nullptr (and registers no dependency) when empty. `sham::MultiRefOpt` only holds
     * DeviceBuffers, so it cannot be combined with the neighbour cache in the same `MultiRef`.
     */
    template<class T>
    struct OptionalReadBuf {
        shambase::opt_ref<sham::DeviceBuffer<T>> buf;

        const T *get_read_access(sham::EventList &depends_list) {
            if (!buf.has_value()) {
                return nullptr;
            }
            return buf.value().get().get_read_access(depends_list);
        }

        void complete_event_state(sycl::event e) {
            if (buf.has_value()) {
                buf.value().get().complete_event_state(e);
            }
        }
    };

    /// Throw if an optional edge is set while its switch is off (or the other way around)
    template<class OptEdge>
    void check_opt_edge(const OptEdge &edge, bool expected, const char *name) {
        if (edge.has_value() != expected) {
            shambase::throw_with_loc<std::invalid_argument>(shambase::format(
                "NodeUpdateDerivsMHD: the optional edge {} is {} while its switch is {}",
                name,
                edge.has_value() ? "set" : "not set",
                expected ? "on" : "off"));
        }
    }

    /**
     * @brief Kernel adding the pure MHD terms to the derivatives of particle id_a, for one
     * compile time combination of MHD flavour, tensile correction & density weighting
     *
     * J, the eta fields and the debug fields are null pointers when their runtime switch is off.
     */
    template<
        class Tvec,
        template<class> class SPHKernel,
        shamrock::sph::mhd::MHDType mhd_mode,
        shammodels::TensileCorrection tensile_corr_mode,
        shammodels::MHDDensityWeighting density_weighting>
    struct KernelUpdateDerivsMHD {
        using Tscal             = shambase::VecComponent<Tvec>;
        using Kernel            = SPHKernel<Tscal>;
        using TensileCorrection = shammodels::TensileCorrection;

        Tscal pmass;
        Tscal sigma_mhd;
        Tscal cleaning_fac;
        Tscal alpha_B;
        Tscal mu_0;
        Tscal etaO;
        Tscal etaH;
        Tscal etaAD;
        bool eta_fields;
        bool do_nimhd;
        bool do_MHD_debug;

        inline void operator()(
            unsigned int id_a,
            shamrock::tree::ObjectCache::ptrs_read ploop_ptrs,
            const Tvec *__restrict xyz,
            const Tvec *__restrict vxyz,
            const Tscal *__restrict hpart,
            const Tscal *__restrict omega,
            const Tscal *__restrict cs,
            const Tscal *__restrict pressure,
            const Tvec *__restrict B_on_rho,
            const Tscal *__restrict psi_on_ch,
            const Tvec *__restrict J_field,       // nullptr if !do_nimhd
            const Tscal *__restrict eta_o_field,  // nullptr if !eta_fields
            const Tscal *__restrict eta_h_field,  // nullptr if !eta_fields
            const Tscal *__restrict eta_ad_field, // nullptr if !eta_fields
            Tvec *__restrict axyz,
            Tscal *__restrict du,
            Tvec *__restrict dB_on_rho,
            Tscal *__restrict dpsi_on_ch,
            Tscal *__restrict drho_dt,
            Tvec *__restrict mag_pressure,   // nullptr if !do_MHD_debug
            Tvec *__restrict mag_tension,    // nullptr if !do_MHD_debug
            Tvec *__restrict gas_pressure,   // nullptr if !do_MHD_debug
            Tvec *__restrict tensile_corr,   // nullptr if !do_MHD_debug
            Tscal *__restrict psi_propag,    // nullptr if !do_MHD_debug
            Tscal *__restrict psi_diff,      // nullptr if !do_MHD_debug
            Tscal *__restrict psi_cons,      // nullptr if !do_MHD_debug
            Tscal *__restrict u_mhd) const { // nullptr if !do_MHD_debug
            using namespace shamrock::sph;

            shamrock::tree::ObjectCacheIterator particle_looper(ploop_ptrs);

            constexpr Tscal Rker2 = Kernel::Rkern * Kernel::Rkern;

            Tscal h_a     = hpart[id_a];
            Tvec xyz_a    = xyz[id_a];
            Tvec vxyz_a   = vxyz[id_a];
            Tscal cs_a    = cs[id_a];
            Tscal omega_a = omega[id_a];

            Tvec J_a = (do_nimhd) ? J_field[id_a] : Tvec{0, 0, 0};

            Tscal etaO_a  = (eta_fields) ? eta_o_field[id_a] : etaO;
            Tscal etaH_a  = (eta_fields) ? eta_h_field[id_a] : etaH;
            Tscal etaAD_a = (eta_fields) ? eta_ad_field[id_a] : etaAD;

            Tscal rho_a    = rho_h(pmass, h_a, Kernel::hfactd);
            Tscal rho_a_sq = rho_a * rho_a;

            Tvec B_a         = B_on_rho[id_a] * rho_a;
            Tscal v_alfven_a = sycl::sqrt(sycl::dot(B_a, B_a) / (mu_0 * rho_a));
            Tscal v_shock_a  = sycl::sqrt(cs_a * cs_a + v_alfven_a * v_alfven_a);
            Tscal psi_a      = cleaning_fac * psi_on_ch[id_a] * v_shock_a;

            // prefactor of the tensile instability correction, Bhat_a = factor * B_a
            // compile time selection
            Tscal tensile_corr_factor_a;
            if constexpr (tensile_corr_mode == TensileCorrection::PhantomBetaSwitch) {
                tensile_corr_factor_a = shamrock::sph::mhd::tensile_corr_factor_beta_switch(
                    pressure[id_a], B_a, mu_0);
            } else {
                tensile_corr_factor_a = shamrock::sph::mhd::tensile_corr_factor_borve<Tscal>();
            }

            Tvec force_mhd{0, 0, 0};
            Tscal tmpdU_mhd = 0;
            Tvec magnetic_eq{0, 0, 0};
            Tscal psi_eq  = 0;
            Tscal drho_eq = 0;

            Tvec mag_pressure_term{0, 0, 0};
            Tvec mag_tension_term{0, 0, 0};
            Tvec tensile_corr_term{0, 0, 0};
            Tscal psi_propag_term = 0;
            Tscal psi_diff_term   = 0;
            Tscal psi_cons_term   = 0;

            particle_looper.for_each_object(id_a, [&](u32 id_b) {
                Tvec dr    = xyz_a - xyz[id_b];
                Tscal rab2 = sycl::dot(dr, dr);
                Tscal h_b  = hpart[id_b];

                if (rab2 > h_a * h_a * Rker2 && rab2 > h_b * h_b * Rker2) {
                    return;
                }

                Tvec vxyz_b   = vxyz[id_b];
                Tscal omega_b = omega[id_b];
                Tscal cs_b    = cs[id_b];
                Tscal rab     = sycl::sqrt(rab2);

                Tvec J_b = (do_nimhd) ? J_field[id_b] : Tvec{0, 0, 0};

                Tscal etaO_b  = (eta_fields) ? eta_o_field[id_b] : etaO;
                Tscal etaH_b  = (eta_fields) ? eta_h_field[id_b] : etaH;
                Tscal etaAD_b = (eta_fields) ? eta_ad_field[id_b] : etaAD;

                Tscal rho_b      = rho_h(pmass, h_b, Kernel::hfactd);
                Tvec B_b         = B_on_rho[id_b] * rho_b;
                Tscal v_alfven_b = sycl::sqrt(sycl::dot(B_b, B_b) / (mu_0 * rho_b));
                Tscal v_shock_b  = sycl::sqrt(cs_b * cs_b + v_alfven_b * v_alfven_b);
                Tscal psi_b      = cleaning_fac * psi_on_ch[id_b] * v_shock_b;

                Tscal Fab_a = Kernel::dW_3d(rab, h_a);
                Tscal Fab_b = Kernel::dW_3d(rab, h_b);

                shamrock::sph::mhd::
                    add_to_derivs_spmhd<Kernel, Tvec, Tscal, mhd_mode, density_weighting>(
                        pmass,
                        dr,
                        rab,
                        rho_a,
                        rho_a_sq,
                        rho_b,
                        omega_a,
                        omega_b,
                        Fab_a,
                        Fab_b,
                        vxyz_a,
                        vxyz_b,
                        cs_a,
                        cs_b,
                        h_a,
                        h_b,
                        alpha_B,
                        B_a,
                        B_b,
                        J_a,
                        J_b,
                        psi_a,
                        psi_b,
                        mu_0,
                        sigma_mhd,
                        tensile_corr_factor_a,
                        etaO_a,
                        etaH_a,
                        etaAD_a,
                        etaO_b,
                        etaH_b,
                        etaAD_b,
                        force_mhd,
                        tmpdU_mhd,
                        magnetic_eq,
                        psi_eq,
                        drho_eq,
                        mag_pressure_term,
                        mag_tension_term,
                        tensile_corr_term,
                        psi_propag_term,
                        psi_diff_term,
                        psi_cons_term);
            });

            if (do_nimhd) {
                // only add once per particle
                Tscal u_NI = shamrock::sph::mhd::u_ni_heating<Tvec, Tscal, mhd_mode>(
                    B_a, J_a, rho_a, etaO_a, etaH_a, etaAD_a, mu_0);
                tmpdU_mhd += u_NI;
            }

            if (do_MHD_debug) {
                // at this point axyz only contains the hydro terms (gas pressure + AV)
                gas_pressure[id_a] = axyz[id_a];
                mag_pressure[id_a] = mag_pressure_term;
                mag_tension[id_a]  = mag_tension_term;
                tensile_corr[id_a] = tensile_corr_term;
                psi_propag[id_a]   = cleaning_fac * psi_propag_term;
                psi_diff[id_a]     = psi_diff_term;
                psi_cons[id_a]     = -sigma_mhd * psi_a / h_a;
                u_mhd[id_a]        = tmpdU_mhd;
            }

            axyz[id_a] += force_mhd;
            du[id_a] += tmpdU_mhd;
            dB_on_rho[id_a] = magnetic_eq;
            // damping -psi/(ch tau), tau = h/(sigma ch) (Tricco & Price 2012)
            dpsi_on_ch[id_a] = cleaning_fac * (psi_eq - sigma_mhd * psi_a / h_a);
            drho_dt[id_a]    = drho_eq;
        }
    };

} // namespace

template<class Tvec, template<class> class SPHKernel>
template<
    shamrock::sph::mhd::MHDType mhd_mode,
    shammodels::TensileCorrection tensile_corr_mode,
    shammodels::MHDDensityWeighting density_weighting>
void shammodels::sph::modules::NodeUpdateDerivsMHD<Tvec, SPHKernel>::update_derivs_mhd_impl(
    Tscal sigma_mhd, Tscal alpha_B, Tscal etaO, Tscal etaH, Tscal etaAD, bool eta_fields) {

    StackEntry stack_loc{};

    using namespace shamrock;
    using namespace shamrock::patch;
    using shamrock::solvergraph::FieldRefs;
    using shamrock::solvergraph::IDataEdge;
    using shamrock::solvergraph::IFieldSpan;
    using shamrock::solvergraph::Indexes;

    ////////////////////////////////////////////////////////////////////////////////////////////
    // dereference edges (same types as get_edges() in a node with optional edges)
    ////////////////////////////////////////////////////////////////////////////////////////////

    auto edges = get_edges();

    const IDataEdge<Tscal> &gpart_mass   = edges.gpart_mass;
    const IDataEdge<Tscal> &mu_0_e       = edges.mu_0;
    const IDataEdge<Tscal> &sigma_mhd_e  = edges.sigma_mhd;
    const IDataEdge<Tscal> &alpha_B_e    = edges.alpha_B;
    const IDataEdge<Tscal> &eta_o_const  = edges.eta_o_const;
    const IDataEdge<Tscal> &eta_h_const  = edges.eta_h_const;
    const IDataEdge<Tscal> &eta_ad_const = edges.eta_ad_const;

    const Indexes<u32> &part_counts            = edges.part_counts;
    const Indexes<u32> &part_counts_with_ghost = edges.part_counts_with_ghost;

    const IFieldSpan<Tvec> &xyz        = edges.xyz;
    const IFieldSpan<Tvec> &vxyz       = edges.vxyz;
    const IFieldSpan<Tscal> &hpart     = edges.hpart;
    const IFieldSpan<Tscal> &omega     = edges.omega;
    const IFieldSpan<Tscal> &cs        = edges.cs;
    const IFieldSpan<Tscal> &pressure  = edges.pressure;
    const IFieldSpan<Tvec> &B_on_rho   = edges.B_on_rho;
    const IFieldSpan<Tscal> &psi_on_ch = edges.psi_on_ch;

    const shammodels::sph::solvergraph::NeighCache &neigh_cache = edges.neigh_cache;

    auto J      = edges.J;
    auto eta_o  = edges.eta_o;
    auto eta_h  = edges.eta_h;
    auto eta_ad = edges.eta_ad;

    IFieldSpan<Tvec> &axyz        = edges.axyz;
    IFieldSpan<Tscal> &duint      = edges.duint;
    IFieldSpan<Tvec> &dB_on_rho   = edges.dB_on_rho;
    IFieldSpan<Tscal> &dpsi_on_ch = edges.dpsi_on_ch;
    IFieldSpan<Tscal> &drho_dt    = edges.drho_dt;

    auto mag_pressure = edges.mag_pressure;
    auto mag_tension  = edges.mag_tension;
    auto gas_pressure = edges.gas_pressure;
    auto tensile_corr = edges.tensile_corr;
    auto psi_propag   = edges.psi_propag;
    auto psi_diff     = edges.psi_diff;
    auto psi_cons     = edges.psi_cons;
    auto u_mhd        = edges.u_mhd;

    ////////////////////////////////////////////////////////////////////////////////////////////
    // kernel call for each patch
    ////////////////////////////////////////////////////////////////////////////////////////////

    const Tscal pmass = gpart_mass.data;
    const Tscal mu_0  = mu_0_e.data;

    // buffer of patch id_patch of an optional edge (empty if the edge is not set)
    auto opt_buf = [](auto &opt_edge, u64 id_patch) {
        using Buf = std::remove_reference_t<
            decltype(opt_edge.value().get().get_spans().get(id_patch).field_ref.get_buf())>;
        if (opt_edge.has_value()) {
            return sham::to_opt_ref(
                opt_edge.value().get().get_spans().get(id_patch).field_ref.get_buf());
        }
        return shambase::opt_ref<Buf>{};
    };

    part_counts.indexes.for_each([&](u64 id_patch, u32 obj_cnt) {
        const tree::ObjectCache &pcache = neigh_cache.get_cache(id_patch);

        sham::DeviceQueue &q = shamsys::instance::get_compute_scheduler().get_queue();

        shamlog_debug_ln("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@", "");
        shamlog_debug_sycl_ln("deriv kernel", "sigma_mhd  :", sigma_mhd);
        shamlog_debug_sycl_ln("deriv kernel", "alpha_B    :", alpha_B);
        shamlog_debug_sycl_ln("deriv kernel", "etaO       :", etaO);
        shamlog_debug_sycl_ln("deriv kernel", "etaH       :", etaH);
        shamlog_debug_sycl_ln("deriv kernel", "etaAD      :", etaAD);
        shamlog_debug_ln("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@", "");

        // sigma_mhd = 0 disables the divergence cleaning entirely.
        const Tscal cleaning_fac = (sigma_mhd_e.data > 0) ? Tscal(1) : Tscal(0);

        // optional buffers: J only with nimhd, the eta fields only with per-particle etas, the
        // debug fields only with MHD debug (named: sham::MultiRef binds lvalue references only)
        OptionalReadBuf<Tvec> opt_J{opt_buf(J, id_patch)};
        OptionalReadBuf<Tscal> opt_eta_o{opt_buf(eta_o, id_patch)};
        OptionalReadBuf<Tscal> opt_eta_h{opt_buf(eta_h, id_patch)};
        OptionalReadBuf<Tscal> opt_eta_ad{opt_buf(eta_ad, id_patch)};

        // axyz & du already contain the hydro terms, the MHD terms are added on top
        sham::kernel_call(
            q,
            sham::MultiRef{
                pcache,
                xyz.get_spans().get(id_patch),
                vxyz.get_spans().get(id_patch),
                hpart.get_spans().get(id_patch),
                omega.get_spans().get(id_patch),
                cs.get_spans().get(id_patch),
                pressure.get_spans().get(id_patch),
                B_on_rho.get_spans().get(id_patch),
                psi_on_ch.get_spans().get(id_patch),
                opt_J,
                opt_eta_o,
                opt_eta_h,
                opt_eta_ad},
            sham::MultiRefOpt{
                sham::to_opt_ref(axyz.get_spans().get(id_patch).field_ref.get_buf()),
                sham::to_opt_ref(duint.get_spans().get(id_patch).field_ref.get_buf()),
                sham::to_opt_ref(dB_on_rho.get_spans().get(id_patch).field_ref.get_buf()),
                sham::to_opt_ref(dpsi_on_ch.get_spans().get(id_patch).field_ref.get_buf()),
                sham::to_opt_ref(drho_dt.get_spans().get(id_patch).field_ref.get_buf()),
                opt_buf(mag_pressure, id_patch),
                opt_buf(mag_tension, id_patch),
                opt_buf(gas_pressure, id_patch),
                opt_buf(tensile_corr, id_patch),
                opt_buf(psi_propag, id_patch),
                opt_buf(psi_diff, id_patch),
                opt_buf(psi_cons, id_patch),
                opt_buf(u_mhd, id_patch)},
            obj_cnt,
            KernelUpdateDerivsMHD<Tvec, SPHKernel, mhd_mode, tensile_corr_mode, density_weighting>{
                pmass,
                sigma_mhd_e.data,
                cleaning_fac,
                alpha_B_e.data,
                mu_0,
                eta_o_const.data,
                eta_h_const.data,
                eta_ad_const.data,
                eta_fields,
                do_nimhd,
                do_MHD_debug});
    });

    // storage.MagCurrentJ.reset();
}

template<class Tvec, template<class> class SPHKernel>
template<shamrock::sph::mhd::MHDType mhd_mode>
void shammodels::sph::modules::NodeUpdateDerivsMHD<Tvec, SPHKernel>::
    dispatch_update_derivs_mhd_impl(
        Tscal sigma_mhd,
        Tscal alpha_B,
        Tscal etaO,
        Tscal etaH,
        Tscal etaAD,
        bool eta_fields,
        TensileCorrection tensile_corr,
        MHDDensityWeighting density_weighting) {

    dispatch_mhd_density_weighting(density_weighting, [&](auto weighting_tag) {
        constexpr MHDDensityWeighting weighting = decltype(weighting_tag)::value;

        if constexpr (
            mhd_mode == shamrock::sph::mhd::MHDType::NonIdeal
            && weighting == MHDDensityWeighting::Geometric) {
            // also rejected by MHDConfig::check_config, the kernels are not even instantiated
            shambase::throw_unimplemented(
                "Geometric density weighting is not implemented for non-ideal MHD");
        } else {
            switch (tensile_corr) {
            case TensileCorrection::Borve:
                update_derivs_mhd_impl<mhd_mode, TensileCorrection::Borve, weighting>(
                    sigma_mhd, alpha_B, etaO, etaH, etaAD, eta_fields);
                return;
            case TensileCorrection::PhantomBetaSwitch:
                update_derivs_mhd_impl<mhd_mode, TensileCorrection::PhantomBetaSwitch, weighting>(
                    sigma_mhd, alpha_B, etaO, etaH, etaAD, eta_fields);
                return;
            }
            shambase::throw_unimplemented();
        }
    });
}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::NodeUpdateDerivsMHD<Tvec, SPHKernel>::_impl_evaluate_internal() {

    __shamrock_stack_entry();

    using MHDType = shamrock::sph::mhd::MHDType;

    auto edges = get_edges();

    auto &part_counts_with_ghost = edges.part_counts_with_ghost.indexes;
    auto &part_counts            = edges.part_counts.indexes;

    check_opt_edge(edges.J, do_nimhd, "J");
    check_opt_edge(edges.eta_o, eta_fields, "eta_o");
    check_opt_edge(edges.eta_h, eta_fields, "eta_h");
    check_opt_edge(edges.eta_ad, eta_fields, "eta_ad");
    check_opt_edge(edges.mag_pressure, do_MHD_debug, "mag_pressure");
    check_opt_edge(edges.mag_tension, do_MHD_debug, "mag_tension");
    check_opt_edge(edges.gas_pressure, do_MHD_debug, "gas_pressure");
    check_opt_edge(edges.tensile_corr, do_MHD_debug, "tensile_corr");
    check_opt_edge(edges.psi_propag, do_MHD_debug, "psi_propag");
    check_opt_edge(edges.psi_diff, do_MHD_debug, "psi_diff");
    check_opt_edge(edges.psi_cons, do_MHD_debug, "psi_cons");
    check_opt_edge(edges.u_mhd, do_MHD_debug, "u_mhd");

    // check that all input edges have the particles with ghosts zones
    edges.xyz.check_sizes(part_counts_with_ghost);
    edges.vxyz.check_sizes(part_counts_with_ghost);
    edges.hpart.check_sizes(part_counts_with_ghost);
    edges.omega.check_sizes(part_counts_with_ghost);
    edges.cs.check_sizes(part_counts_with_ghost);
    edges.pressure.check_sizes(part_counts_with_ghost);
    edges.B_on_rho.check_sizes(part_counts_with_ghost);
    edges.psi_on_ch.check_sizes(part_counts_with_ghost);
    edges.neigh_cache.check_sizes(part_counts);

    auto check_opt_in = [&](auto &edge) {
        if (edge.has_value()) {
            edge.value().get().check_sizes(part_counts_with_ghost);
        }
    };
    check_opt_in(edges.J);
    check_opt_in(edges.eta_o);
    check_opt_in(edges.eta_h);
    check_opt_in(edges.eta_ad);

    // ensure that the output edges are of size part_counts (output without ghosts zones)
    edges.axyz.ensure_sizes(part_counts);
    edges.duint.ensure_sizes(part_counts);
    edges.dB_on_rho.ensure_sizes(part_counts);
    edges.dpsi_on_ch.ensure_sizes(part_counts);
    edges.drho_dt.ensure_sizes(part_counts);

    auto ensure_opt_out = [&](auto &edge) {
        if (edge.has_value()) {
            edge.value().get().ensure_sizes(part_counts);
        }
    };
    ensure_opt_out(edges.mag_pressure);
    ensure_opt_out(edges.mag_tension);
    ensure_opt_out(edges.gas_pressure);
    ensure_opt_out(edges.tensile_corr);
    ensure_opt_out(edges.psi_propag);
    ensure_opt_out(edges.psi_diff);
    ensure_opt_out(edges.psi_cons);
    ensure_opt_out(edges.u_mhd);

    // runtime config -> compile time kernel selection
    switch (mhd_mode) {
    case MHDType::Ideal:
        dispatch_update_derivs_mhd_impl<MHDType::Ideal>(
            edges.sigma_mhd.data,
            edges.alpha_B.data,
            edges.eta_o_const.data,
            edges.eta_h_const.data,
            edges.eta_ad_const.data,
            eta_fields,
            tensile_corr_mode,
            density_weighting);
        return;
    case MHDType::NonIdeal:
        dispatch_update_derivs_mhd_impl<MHDType::NonIdeal>(
            edges.sigma_mhd.data,
            edges.alpha_B.data,
            edges.eta_o_const.data,
            edges.eta_h_const.data,
            edges.eta_ad_const.data,
            eta_fields,
            tensile_corr_mode,
            density_weighting);
        return;
    }
    shambase::throw_unimplemented();
}

using namespace shammath;
template class shammodels::sph::modules::NodeUpdateDerivsMHD<f64_3, M4>;
template class shammodels::sph::modules::NodeUpdateDerivsMHD<f64_3, M6>;
template class shammodels::sph::modules::NodeUpdateDerivsMHD<f64_3, M8>;

template class shammodels::sph::modules::NodeUpdateDerivsMHD<f64_3, C2>;
template class shammodels::sph::modules::NodeUpdateDerivsMHD<f64_3, C4>;
template class shammodels::sph::modules::NodeUpdateDerivsMHD<f64_3, C6>;
