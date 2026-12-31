// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file UpdateDerivs.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief
 *
 */

#include "shambase/DistributedData.hpp"
#include "shambase/memory.hpp"
#include "shambackends/kernel_call.hpp"
#include "shambackends/kernel_call_distrib.hpp"
#include "shambackends/math.hpp"
#include "shamcomm/logs.hpp"
#include "shammath/sphkernels.hpp"
#include "shammodels/sph/SolverConfig.hpp"
#include "shammodels/sph/math/density.hpp"
#include "shammodels/sph/math/forces.hpp"
#include "shammodels/sph/math/mhd.hpp"
#include "shammodels/sph/math/q_ab.hpp"
#include "shammodels/sph/modules/ComputeDustTtilde.hpp"
#include "shammodels/sph/modules/MonoFluidTVADeltav.hpp"
#include "shammodels/sph/modules/NodeComputePressureGrad.hpp"
#include "shammodels/sph/modules/NodeEvolveDustCOALASourceTerm.hpp"
#include "shammodels/sph/modules/NodeMonofluidTVAAddSourceTerm.hpp"
#include "shammodels/sph/modules/NodeMonofluidTVASmoothSPositivityLimiter.hpp"
#include "shammodels/sph/modules/NodeUpdateDerivsConstantAV.hpp"
#include "shammodels/sph/modules/NodeUpdateDerivsConstantAVMHD.hpp"
#include "shammodels/sph/modules/NodeUpdateDerivsConstantDiscAV.hpp"
#include "shammodels/sph/modules/NodeUpdateDerivsConstantDiscAVMHD.hpp"
#include "shammodels/sph/modules/NodeUpdateDerivsMonofluidTVA.hpp"
#include "shammodels/sph/modules/NodeUpdateDerivsVaryingAlphaAV.hpp"
#include "shammodels/sph/modules/NodeUpdateDerivsVaryingAlphaAVDustTVA.hpp"
#include "shammodels/sph/modules/NodeUpdateDerivsVaryingAlphaAVMHD.hpp"
#include "shammodels/sph/modules/SetDustStoppingTimeConstant.hpp"
#include "shammodels/sph/modules/SetDustStoppingTimeEpstein.hpp"
#include "shammodels/sph/modules/UpdateDerivs.hpp"
#include "shamphys/mhd.hpp"
#include "shamrock/patch/PatchDataFieldSpan.hpp"
#include "shamrock/scheduler/SchedulerUtility.hpp"
#include "shamrock/solvergraph/FieldRefs.hpp"
#include "shamrock/solvergraph/IFieldSpan.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include <memory>
#include <vector>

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
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs(Tscal dt_hydro) {

    Cfg_AV cfg_av       = solver_config.artif_viscosity;
    Cfg_MHD cfg_mhd     = solver_config.mhd_config;
    DustConfig cfg_dust = solver_config.dust_config;

    // dt += hydro _dt
    if (Constant *v = std::get_if<Constant>(&cfg_av.config)) {
        update_derivs_constantAV(*v);
    } else if (VaryingMM97 *v = std::get_if<VaryingMM97>(&cfg_av.config)) {
        update_derivs_mm97(*v);
    } else if (VaryingCD10 *v = std::get_if<VaryingCD10>(&cfg_av.config)) {
        update_derivs_cd10(*v);
    } else if (ConstantDisc *v = std::get_if<ConstantDisc>(&cfg_av.config)) {
        update_derivs_disc_visco(*v);
    } else if (None *v = std::get_if<None>(&cfg_av.config)) {
        shambase::throw_unimplemented();
    } else {
        shambase::throw_unimplemented();
    }

    // dt += MHD _dt
    if (IdealMHD *v = std::get_if<IdealMHD>(&cfg_mhd.configMHD)) {
        update_derivs_mhd(*v);
    } else if (NonIdealMHD *v = std::get_if<NonIdealMHD>(&cfg_mhd.configMHD)) {
        update_derivs_nimhd(*v);
    } else if (NoneMHD *v = std::get_if<NoneMHD>(&cfg_mhd.configMHD)) {
        // do nothing as god intended
    } else {
        shambase::throw_unimplemented();
    }

    // dt += dust _dt
    if (cfg_dust.has_s_j_field()) {
        // we can do it separately because the backreaction is done only through the pressure
        update_derivs_dust_monofluid_tva_Sj(cfg_dust, dt_hydro);
    }
}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_noAV(None cfg) {}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_constantAV(
    Constant cfg) {
    StackEntry stack_loc{};

    using namespace shamrock;
    using namespace shamrock::patch;

    shamrock::patch::PatchDataLayerLayout &ghost_layout
        = shambase::get_check_ref(storage.ghost_layout.get());
    u32 ihpart_interf = ghost_layout.get_field_idx<Tscal>("hpart");
    u32 iuint_interf  = ghost_layout.get_field_idx<Tscal>("uint");
    u32 ivxyz_interf  = ghost_layout.get_field_idx<Tvec>("vxyz");
    u32 iomega_interf = ghost_layout.get_field_idx<Tscal>("omega");

    shambase::DistributedData<PatchDataLayer> &mpdats = storage.merged_patchdata_ghost.get();

    auto &part_counts            = storage.part_counts;
    auto &part_counts_with_ghost = storage.part_counts_with_ghost;
    auto &xyz_refs               = storage.positions_with_ghosts;
    auto &pressure_field         = storage.pressure;
    auto &soundspeed_field       = storage.soundspeed;

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> uint_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("uint", "u");
    {
        shambase::get_check_ref(uint_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(iuint_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> vxyz_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("vxyz", "v");
    {
        shambase::get_check_ref(vxyz_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tvec>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tvec>(ivxyz_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> hpart_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("hpart", "h");
    {
        shambase::get_check_ref(hpart_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(ihpart_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> omega_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("omega", "omega");
    {
        shambase::get_check_ref(omega_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(iomega_interf));
                }));
    }

    shamrock::solvergraph::SolverGraph &solver_graph = storage.solver_graph;

    auto axyz_refs  = solver_graph.get_edge_ptr<shamrock::solvergraph::FieldRefs<Tvec>>("axyz");
    auto duint_refs = solver_graph.get_edge_ptr<shamrock::solvergraph::FieldRefs<Tscal>>("duint");
    auto gpart_mass
        = solver_graph.get_edge_ptr<shamrock::solvergraph::IDataEdge<Tscal>>("gpart_mass");

    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> alpha_u
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("alpha_u", "alpha_u");
    {
        shambase::get_check_ref(alpha_u).data = cfg.alpha_u;
    }
    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> alpha_AV
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("alpha_AV", "alpha_AV");
    {
        shambase::get_check_ref(alpha_AV).data = cfg.alpha_AV;
    }
    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> beta_AV
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("beta_AV", "beta_AV");
    {
        shambase::get_check_ref(beta_AV).data = cfg.beta_AV;
    }

    // with MHD the signal velocity uses the fast magnetosonic speed instead of cs
    if (solver_config.has_field_b_on_rho()) {
        u32 iB_on_rho_interf = ghost_layout.get_field_idx<Tvec>("B/rho");

        std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> B_on_rho_refs
            = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("B/rho", "B/rho");
        {
            shambase::get_check_ref(B_on_rho_refs)
                .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tvec>>>(
                    [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                        return std::ref(mpdat.get_field<Tvec>(iB_on_rho_interf));
                    }));
        }

        std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> mu_0
            = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("mu_0", "\\mu_0");
        {
            shambase::get_check_ref(mu_0).data = solver_config.get_constant_mu_0();
        }

        std::shared_ptr<NodeUpdateDerivsConstantAVMHD<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsConstantAVMHD<Tvec, SPHKernel>>();
        {
            node->set_edges(
                gpart_mass,
                alpha_u,
                alpha_AV,
                beta_AV,
                mu_0,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                uint_refs,
                omega_refs,
                pressure_field,
                soundspeed_field,
                B_on_rho_refs,
                storage.neigh_cache,
                axyz_refs,
                duint_refs);
        }
        node->evaluate();
    } else {
        std::shared_ptr<NodeUpdateDerivsConstantAV<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsConstantAV<Tvec, SPHKernel>>();
        {
            node->set_edges(
                gpart_mass,
                alpha_u,
                alpha_AV,
                beta_AV,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                uint_refs,
                omega_refs,
                pressure_field,
                soundspeed_field,
                storage.neigh_cache,
                axyz_refs,
                duint_refs);
        }
        node->evaluate();
    }
}
template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_mm97(VaryingMM97 cfg) {
    StackEntry stack_loc{};

    using namespace shamrock;
    using namespace shamrock::patch;

    PatchDataLayerLayout &pdl = scheduler().pdl_old();

    const u32 ixyz   = pdl.get_field_idx<Tvec>("xyz");
    const u32 ivxyz  = pdl.get_field_idx<Tvec>("vxyz");
    const u32 iaxyz  = pdl.get_field_idx<Tvec>("axyz");
    const u32 iuint  = pdl.get_field_idx<Tscal>("uint");
    const u32 iduint = pdl.get_field_idx<Tscal>("duint");
    const u32 ihpart = pdl.get_field_idx<Tscal>("hpart");

    shamrock::patch::PatchDataLayerLayout &ghost_layout
        = shambase::get_check_ref(storage.ghost_layout.get());
    u32 ihpart_interf = ghost_layout.get_field_idx<Tscal>("hpart");
    u32 iuint_interf  = ghost_layout.get_field_idx<Tscal>("uint");
    u32 ivxyz_interf  = ghost_layout.get_field_idx<Tvec>("vxyz");
    u32 iomega_interf = ghost_layout.get_field_idx<Tscal>("omega");

    auto &merged_xyzh                                 = storage.merged_xyzh.get();
    shamrock::solvergraph::Field<Tscal> &omega        = shambase::get_check_ref(storage.omega);
    shambase::DistributedData<PatchDataLayer> &mpdats = storage.merged_patchdata_ghost.get();

    auto &part_counts            = storage.part_counts;
    auto &part_counts_with_ghost = storage.part_counts_with_ghost;
    auto &xyz_refs               = storage.positions_with_ghosts;
    auto &pressure_field         = storage.pressure;
    auto &soundspeed_field       = storage.soundspeed;

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> uint_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("uint", "u");
    {
        shambase::get_check_ref(uint_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(iuint_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> vxyz_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("vxyz", "v");
    {
        shambase::get_check_ref(vxyz_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tvec>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tvec>(ivxyz_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> hpart_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("hpart", "h");
    { // if was just reset before this call
        shambase::get_check_ref(hpart_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(ihpart_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> omega_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("omega", "omega");
    {
        shambase::get_check_ref(omega_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(iomega_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> alpha_av_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("alpha_av", "alpha_av");
    {
        shambase::DistributedData<std::reference_wrapper<PatchDataField<Tscal>>> refs{};
        scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
            refs.add_obj(
                cur_p.id_patch, std::ref(storage.alpha_av_ghost.get().get(cur_p.id_patch)));
        });
        shambase::get_check_ref(alpha_av_refs).set_refs(refs);
    }

    shamrock::solvergraph::SolverGraph &solver_graph = storage.solver_graph;

    auto axyz_refs  = solver_graph.get_edge_ptr<shamrock::solvergraph::FieldRefs<Tvec>>("axyz");
    auto duint_refs = solver_graph.get_edge_ptr<shamrock::solvergraph::FieldRefs<Tscal>>("duint");
    auto gpart_mass
        = solver_graph.get_edge_ptr<shamrock::solvergraph::IDataEdge<Tscal>>("gpart_mass");

    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> alpha_u
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("alpha_u", "alpha_u");
    {
        shambase::get_check_ref(alpha_u).data = cfg.alpha_u;
    }
    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> beta_AV
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("beta_AV", "beta_AV");
    {
        shambase::get_check_ref(beta_AV).data = cfg.beta_AV;
    }

    if (solver_config.has_field_b_on_rho()) { // common for IMHD & NIMHD
        u32 iB_on_rho_interf = ghost_layout.get_field_idx<Tvec>("B/rho");

        std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> B_on_rho_refs
            = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("B/rho", "B/rho");
        {
            shambase::get_check_ref(B_on_rho_refs)
                .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tvec>>>(
                    [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                        return std::ref(mpdat.get_field<Tvec>(iB_on_rho_interf));
                    }));
        }

        std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> mu_0
            = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("mu_0", "\\mu_0");
        {
            shambase::get_check_ref(mu_0).data = solver_config.get_constant_mu_0();
        }

        std::shared_ptr<NodeUpdateDerivsVaryingAlphaAVMHD<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsVaryingAlphaAVMHD<Tvec, SPHKernel>>();
        {
            node->set_edges(
                gpart_mass,
                alpha_u,
                beta_AV,
                mu_0,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                uint_refs,
                omega_refs,
                pressure_field,
                soundspeed_field,
                alpha_av_refs,
                B_on_rho_refs,
                storage.neigh_cache,
                axyz_refs,
                duint_refs);
        }
        node->evaluate();
    } else {
        std::shared_ptr<NodeUpdateDerivsVaryingAlphaAV<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsVaryingAlphaAV<Tvec, SPHKernel>>();
        {
            node->set_edges(
                gpart_mass,
                alpha_u,
                beta_AV,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                uint_refs,
                omega_refs,
                pressure_field,
                soundspeed_field,
                alpha_av_refs,
                storage.neigh_cache,
                axyz_refs,
                duint_refs);
        }
        node->evaluate();
    }
}
template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_cd10(VaryingCD10 cfg) {
    StackEntry stack_loc{};

    using namespace shamrock;
    using namespace shamrock::patch;

    PatchDataLayerLayout &pdl = scheduler().pdl_old();

    const u32 ixyz   = pdl.get_field_idx<Tvec>("xyz");
    const u32 ivxyz  = pdl.get_field_idx<Tvec>("vxyz");
    const u32 iaxyz  = pdl.get_field_idx<Tvec>("axyz");
    const u32 iuint  = pdl.get_field_idx<Tscal>("uint");
    const u32 iduint = pdl.get_field_idx<Tscal>("duint");
    const u32 ihpart = pdl.get_field_idx<Tscal>("hpart");

    shamrock::patch::PatchDataLayerLayout &ghost_layout
        = shambase::get_check_ref(storage.ghost_layout.get());
    u32 ihpart_interf = ghost_layout.get_field_idx<Tscal>("hpart");
    u32 iuint_interf  = ghost_layout.get_field_idx<Tscal>("uint");
    u32 ivxyz_interf  = ghost_layout.get_field_idx<Tvec>("vxyz");
    u32 iomega_interf = ghost_layout.get_field_idx<Tscal>("omega");

    auto &merged_xyzh                                 = storage.merged_xyzh.get();
    shamrock::solvergraph::Field<Tscal> &omega        = shambase::get_check_ref(storage.omega);
    shambase::DistributedData<PatchDataLayer> &mpdats = storage.merged_patchdata_ghost.get();

    auto &part_counts            = storage.part_counts;
    auto &part_counts_with_ghost = storage.part_counts_with_ghost;
    auto &xyz_refs               = storage.positions_with_ghosts;
    auto &pressure_field         = storage.pressure;
    auto &soundspeed_field       = storage.soundspeed;

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> uint_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("uint", "u");
    {
        shambase::get_check_ref(uint_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(iuint_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> vxyz_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("vxyz", "v");
    {
        shambase::get_check_ref(vxyz_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tvec>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tvec>(ivxyz_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> hpart_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("hpart", "h");
    { // if was just reset before this call
        shambase::get_check_ref(hpart_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(ihpart_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> omega_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("omega", "omega");
    {
        shambase::get_check_ref(omega_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(iomega_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> alpha_av_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("alpha_av", "alpha_av");
    {
        shambase::DistributedData<std::reference_wrapper<PatchDataField<Tscal>>> refs{};
        scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
            refs.add_obj(
                cur_p.id_patch, std::ref(storage.alpha_av_ghost.get().get(cur_p.id_patch)));
        });
        shambase::get_check_ref(alpha_av_refs).set_refs(refs);
    }

    shamrock::solvergraph::SolverGraph &solver_graph = storage.solver_graph;

    auto axyz_refs  = solver_graph.get_edge_ptr<shamrock::solvergraph::FieldRefs<Tvec>>("axyz");
    auto duint_refs = solver_graph.get_edge_ptr<shamrock::solvergraph::FieldRefs<Tscal>>("duint");
    auto gpart_mass
        = solver_graph.get_edge_ptr<shamrock::solvergraph::IDataEdge<Tscal>>("gpart_mass");

    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> alpha_u
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("alpha_u", "alpha_u");
    {
        shambase::get_check_ref(alpha_u).data = cfg.alpha_u;
    }
    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> beta_AV
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("beta_AV", "beta_AV");
    {
        shambase::get_check_ref(beta_AV).data = cfg.beta_AV;
    }

    if (solver_config.dust_config.should_use_dust_av()) {
        u32 ndust       = solver_config.dust_config.get_dust_nvar();
        u32 is_j_interf = ghost_layout.get_field_idx<Tscal>("s_j");

        std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> s_j_refs
            = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("s_j", "s_j");
        {
            shambase::get_check_ref(s_j_refs).set_refs(
                mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                    [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                        return std::ref(mpdat.get_field<Tscal>(is_j_interf));
                    }));
        }

        std::shared_ptr<NodeUpdateDerivsVaryingAlphaAVDustTVA<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsVaryingAlphaAVDustTVA<Tvec, SPHKernel>>(ndust);
        {
            node->set_edges(
                gpart_mass,
                alpha_u,
                beta_AV,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                uint_refs,
                omega_refs,
                pressure_field,
                soundspeed_field,
                alpha_av_refs,
                s_j_refs,
                storage.neigh_cache,
                axyz_refs,
                duint_refs);
        }
        node->evaluate();
    } else if (solver_config.has_field_b_on_rho()) { // common for IMHD & NIMHD
        u32 iB_on_rho_interf = ghost_layout.get_field_idx<Tvec>("B/rho");

        std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> B_on_rho_refs
            = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("B/rho", "B/rho");
        {
            shambase::get_check_ref(B_on_rho_refs)
                .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tvec>>>(
                    [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                        return std::ref(mpdat.get_field<Tvec>(iB_on_rho_interf));
                    }));
        }

        std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> mu_0
            = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("mu_0", "\\mu_0");
        {
            shambase::get_check_ref(mu_0).data = solver_config.get_constant_mu_0();
        }

        std::shared_ptr<NodeUpdateDerivsVaryingAlphaAVMHD<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsVaryingAlphaAVMHD<Tvec, SPHKernel>>();
        {
            node->set_edges(
                gpart_mass,
                alpha_u,
                beta_AV,
                mu_0,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                uint_refs,
                omega_refs,
                pressure_field,
                soundspeed_field,
                alpha_av_refs,
                B_on_rho_refs,
                storage.neigh_cache,
                axyz_refs,
                duint_refs);
        }
        node->evaluate();
    } else {
        std::shared_ptr<NodeUpdateDerivsVaryingAlphaAV<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsVaryingAlphaAV<Tvec, SPHKernel>>();
        {
            node->set_edges(
                gpart_mass,
                alpha_u,
                beta_AV,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                uint_refs,
                omega_refs,
                pressure_field,
                soundspeed_field,
                alpha_av_refs,
                storage.neigh_cache,
                axyz_refs,
                duint_refs);
        }
        node->evaluate();
    }
}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_disc_visco(
    ConstantDisc cfg) {
    StackEntry stack_loc{};

    using namespace shamrock;
    using namespace shamrock::patch;

    shamrock::patch::PatchDataLayerLayout &ghost_layout
        = shambase::get_check_ref(storage.ghost_layout.get());
    u32 ihpart_interf = ghost_layout.get_field_idx<Tscal>("hpart");
    u32 iuint_interf  = ghost_layout.get_field_idx<Tscal>("uint");
    u32 ivxyz_interf  = ghost_layout.get_field_idx<Tvec>("vxyz");
    u32 iomega_interf = ghost_layout.get_field_idx<Tscal>("omega");

    shambase::DistributedData<PatchDataLayer> &mpdats = storage.merged_patchdata_ghost.get();

    auto &part_counts            = storage.part_counts;
    auto &part_counts_with_ghost = storage.part_counts_with_ghost;
    auto &xyz_refs               = storage.positions_with_ghosts;
    auto &pressure_field         = storage.pressure;
    auto &soundspeed_field       = storage.soundspeed;

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> uint_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("uint", "u");
    {
        shambase::get_check_ref(uint_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(iuint_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> vxyz_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("vxyz", "v");
    {
        shambase::get_check_ref(vxyz_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tvec>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tvec>(ivxyz_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> hpart_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("hpart", "h");
    {
        shambase::get_check_ref(hpart_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(ihpart_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> omega_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("omega", "omega");
    {
        shambase::get_check_ref(omega_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(iomega_interf));
                }));
    }

    shamrock::solvergraph::SolverGraph &solver_graph = storage.solver_graph;

    auto axyz_refs  = solver_graph.get_edge_ptr<shamrock::solvergraph::FieldRefs<Tvec>>("axyz");
    auto duint_refs = solver_graph.get_edge_ptr<shamrock::solvergraph::FieldRefs<Tscal>>("duint");
    auto gpart_mass
        = solver_graph.get_edge_ptr<shamrock::solvergraph::IDataEdge<Tscal>>("gpart_mass");

    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> alpha_u
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("alpha_u", "alpha_u");
    {
        shambase::get_check_ref(alpha_u).data = cfg.alpha_u;
    }
    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> alpha_AV
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("alpha_AV", "alpha_AV");
    {
        shambase::get_check_ref(alpha_AV).data = cfg.alpha_AV;
    }
    std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> beta_AV
        = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("beta_AV", "beta_AV");
    {
        shambase::get_check_ref(beta_AV).data = cfg.beta_AV;
    }

    // with MHD the signal velocity uses the fast magnetosonic speed instead of cs
    // @@@ not entirely sure that's correct, maybe only if alfven point not
    // reached within the disc ?
    if (solver_config.has_field_b_on_rho()) {
        u32 iB_on_rho_interf = ghost_layout.get_field_idx<Tvec>("B/rho");

        std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> B_on_rho_refs
            = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("B/rho", "B/rho");
        {
            shambase::get_check_ref(B_on_rho_refs)
                .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tvec>>>(
                    [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                        return std::ref(mpdat.get_field<Tvec>(iB_on_rho_interf));
                    }));
        }

        std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> mu_0
            = std::make_shared<shamrock::solvergraph::IDataEdge<Tscal>>("mu_0", "\\mu_0");
        {
            shambase::get_check_ref(mu_0).data = solver_config.get_constant_mu_0();
        }

        std::shared_ptr<NodeUpdateDerivsConstantDiscAVMHD<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsConstantDiscAVMHD<Tvec, SPHKernel>>();
        {
            node->set_edges(
                gpart_mass,
                alpha_u,
                alpha_AV,
                beta_AV,
                mu_0,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                uint_refs,
                omega_refs,
                pressure_field,
                soundspeed_field,
                B_on_rho_refs,
                storage.neigh_cache,
                axyz_refs,
                duint_refs);
        }
        node->evaluate();
    } else {
        std::shared_ptr<NodeUpdateDerivsConstantDiscAV<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsConstantDiscAV<Tvec, SPHKernel>>();
        {
            node->set_edges(
                gpart_mass,
                alpha_u,
                alpha_AV,
                beta_AV,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                uint_refs,
                omega_refs,
                pressure_field,
                soundspeed_field,
                storage.neigh_cache,
                axyz_refs,
                duint_refs);
        }
        node->evaluate();
    }
}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_mhd(IdealMHD cfg) {
    dispatch_update_derivs_mhd_impl<shamrock::sph::mhd::MHDType::Ideal>(
        cfg.sigma_mhd,
        cfg.alpha_B,
        /*etaO=*/Tscal(0),
        /*etaH=*/Tscal(0),
        /*etaAD=*/Tscal(0),
        /*eta_fields=*/false,
        cfg.tensile_corr,
        cfg.density_weighting);
}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_nimhd(NonIdealMHD cfg) {
    dispatch_update_derivs_mhd_impl<shamrock::sph::mhd::MHDType::NonIdeal>(
        cfg.sigma_mhd,
        cfg.alpha_B,
        cfg.etaO,
        cfg.etaH,
        cfg.etaAD,
        /*eta_fields=*/cfg.eta_fields || cfg.eta_semi_constant,
        cfg.tensile_corr,
        cfg.density_weighting);
}

template<class Tvec, template<class> class SPHKernel>
template<shamrock::sph::mhd::MHDType mhd_mode>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::dispatch_update_derivs_mhd_impl(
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
template<
    shamrock::sph::mhd::MHDType mhd_mode,
    shammodels::TensileCorrection tensile_corr_mode,
    shammodels::MHDDensityWeighting density_weighting>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_mhd_impl(
    Tscal sigma_mhd, Tscal alpha_B, Tscal etaO, Tscal etaH, Tscal etaAD, bool eta_fields) {

    StackEntry stack_loc{};

    using namespace shamrock;
    using namespace shamrock::patch;
    using shamrock::solvergraph::FieldRefs;
    using shamrock::solvergraph::IDataEdge;
    using shamrock::solvergraph::IFieldSpan;
    using shamrock::solvergraph::Indexes;

    PatchDataLayerLayout &pdl = scheduler().pdl_old();

    bool do_MHD_debug = solver_config.do_MHD_debug();
    bool do_nimhd     = solver_config.do_nimhd();

    shamrock::patch::PatchDataLayerLayout &ghost_layout
        = shambase::get_check_ref(storage.ghost_layout.get());

    shambase::DistributedData<PatchDataLayer> &mpdats = storage.merged_patchdata_ghost.get();

    shamrock::solvergraph::SolverGraph &solver_graph = storage.solver_graph;

    ////////////////////////////////////////////////////////////////////////////////////////////
    // setup edges
    ////////////////////////////////////////////////////////////////////////////////////////////

    // refs to a field of the merged ghost layer
    auto ghost_refs = [&](auto type_tag, const std::string &name, const std::string &tex) {
        using T    = typename decltype(type_tag)::type;
        u32 ifield = ghost_layout.get_field_idx<T>(name);
        auto refs  = FieldRefs<T>::make_shared(name, tex);
        refs->set_refs(mpdats.map<std::reference_wrapper<PatchDataField<T>>>(
            [&](u64 id, PatchDataLayer &mpdat) {
                return std::ref(mpdat.get_field<T>(ifield));
            }));
        return refs;
    };

    // refs to a field of the patchdata (no ghosts)
    auto pdat_refs = [&](auto type_tag, const std::string &name, const std::string &tex) {
        using T    = typename decltype(type_tag)::type;
        u32 ifield = pdl.get_field_idx<T>(name);
        auto refs  = FieldRefs<T>::make_shared(name, tex);
        shambase::DistributedData<std::reference_wrapper<PatchDataField<T>>> field_refs;
        scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
            field_refs.add_obj(cur_p.id_patch, std::ref(pdat.get_field<T>(ifield)));
        });
        refs->set_refs(field_refs);
        return refs;
    };

    auto make_scal = [](const std::string &name, const std::string &tex, Tscal value) {
        auto edge  = IDataEdge<Tscal>::make_shared(name, tex);
        edge->data = value;
        return edge;
    };

    using tag_vec  = std::type_identity<Tvec>;
    using tag_scal = std::type_identity<Tscal>;

    // scalars
    std::shared_ptr<IDataEdge<Tscal>> gpart_mass_edge
        = solver_graph.get_edge_ptr<IDataEdge<Tscal>>("gpart_mass");
    std::shared_ptr<IDataEdge<Tscal>> mu_0_edge
        = make_scal("mu_0", "\\mu_0", solver_config.get_constant_mu_0());
    std::shared_ptr<IDataEdge<Tscal>> sigma_mhd_edge
        = make_scal("sigma_mhd", "\\sigma_{\\rm mhd}", sigma_mhd);
    std::shared_ptr<IDataEdge<Tscal>> alpha_B_edge     = make_scal("alpha_B", "\\alpha_B", alpha_B);
    std::shared_ptr<IDataEdge<Tscal>> eta_o_const_edge = make_scal("etaO", "\\eta_O", etaO);
    std::shared_ptr<IDataEdge<Tscal>> eta_h_const_edge = make_scal("etaH", "\\eta_H", etaH);
    std::shared_ptr<IDataEdge<Tscal>> eta_ad_const_edge = make_scal("etaAD", "\\eta_{AD}", etaAD);

    // counts
    std::shared_ptr<Indexes<u32>> part_counts_edge            = storage.part_counts;
    std::shared_ptr<Indexes<u32>> part_counts_with_ghost_edge = storage.part_counts_with_ghost;

    // fields (with ghosts)
    std::shared_ptr<IFieldSpan<Tvec>> xyz_edge       = storage.positions_with_ghosts;
    std::shared_ptr<IFieldSpan<Tvec>> vxyz_edge      = ghost_refs(tag_vec{}, "vxyz", "v");
    std::shared_ptr<IFieldSpan<Tscal>> hpart_edge    = ghost_refs(tag_scal{}, "hpart", "h");
    std::shared_ptr<IFieldSpan<Tscal>> omega_edge    = ghost_refs(tag_scal{}, "omega", "\\Omega");
    std::shared_ptr<IFieldSpan<Tscal>> cs_edge       = storage.soundspeed;
    std::shared_ptr<IFieldSpan<Tscal>> pressure_edge = storage.pressure;
    std::shared_ptr<IFieldSpan<Tvec>> B_on_rho_edge  = ghost_refs(tag_vec{}, "B/rho", "B/\\rho");
    std::shared_ptr<IFieldSpan<Tscal>> psi_on_ch_edge
        = ghost_refs(tag_scal{}, "psi/ch", "\\psi/c_h");

    // neigh
    std::shared_ptr<shammodels::sph::solvergraph::NeighCache> neigh_cache_edge
        = storage.neigh_cache;

    // optional fields (with ghosts): J only with nimhd, eta only with per-particle etas
    std::optional<std::shared_ptr<IFieldSpan<Tvec>>> J_edge = std::nullopt;
    if (do_nimhd) {
        auto refs = FieldRefs<Tvec>::make_shared("J", "\\mathbf{J}");
        refs->set_refs(storage.MagCurrentJ_ghost.get()
                           .template map<std::reference_wrapper<PatchDataField<Tvec>>>(
                               [&](u64 id, PatchDataField<Tvec> &J) {
                                   return std::ref(J);
                               }));
        J_edge = refs;
    }

    std::optional<std::shared_ptr<IFieldSpan<Tscal>>> eta_o_edge  = std::nullopt;
    std::optional<std::shared_ptr<IFieldSpan<Tscal>>> eta_h_edge  = std::nullopt;
    std::optional<std::shared_ptr<IFieldSpan<Tscal>>> eta_ad_edge = std::nullopt;
    if (eta_fields) {
        eta_o_edge  = ghost_refs(tag_scal{}, "eta_o", "\\eta_O");
        eta_h_edge  = ghost_refs(tag_scal{}, "eta_h", "\\eta_H");
        eta_ad_edge = ghost_refs(tag_scal{}, "eta_ad", "\\eta_{AD}");
    }

    // outputs (axyz & duint already contain the hydro terms)
    std::shared_ptr<IFieldSpan<Tvec>> axyz_edge
        = solver_graph.get_edge_ptr<FieldRefs<Tvec>>("axyz");
    std::shared_ptr<IFieldSpan<Tscal>> duint_edge
        = solver_graph.get_edge_ptr<FieldRefs<Tscal>>("duint");
    std::shared_ptr<IFieldSpan<Tvec>> dB_on_rho_edge
        = solver_graph.get_edge_ptr<FieldRefs<Tvec>>("dB/rho");
    std::shared_ptr<IFieldSpan<Tscal>> dpsi_on_ch_edge
        = solver_graph.get_edge_ptr<FieldRefs<Tscal>>("dpsi/ch");
    std::shared_ptr<IFieldSpan<Tscal>> drho_dt_edge = pdat_refs(tag_scal{}, "drho/dt", "d\\rho/dt");

    // optional outputs, only with MHD debug
    std::optional<std::shared_ptr<IFieldSpan<Tvec>>> mag_pressure_edge = std::nullopt;
    std::optional<std::shared_ptr<IFieldSpan<Tvec>>> mag_tension_edge  = std::nullopt;
    std::optional<std::shared_ptr<IFieldSpan<Tvec>>> gas_pressure_edge = std::nullopt;
    std::optional<std::shared_ptr<IFieldSpan<Tvec>>> tensile_corr_edge = std::nullopt;
    std::optional<std::shared_ptr<IFieldSpan<Tscal>>> psi_propag_edge  = std::nullopt;
    std::optional<std::shared_ptr<IFieldSpan<Tscal>>> psi_diff_edge    = std::nullopt;
    std::optional<std::shared_ptr<IFieldSpan<Tscal>>> psi_cons_edge    = std::nullopt;
    std::optional<std::shared_ptr<IFieldSpan<Tscal>>> u_mhd_edge       = std::nullopt;
    if (do_MHD_debug) {
        mag_pressure_edge = pdat_refs(tag_vec{}, "mag_pressure", "mag_pressure");
        mag_tension_edge  = pdat_refs(tag_vec{}, "mag_tension", "mag_tension");
        gas_pressure_edge = pdat_refs(tag_vec{}, "gas_pressure", "gas_pressure");
        tensile_corr_edge = pdat_refs(tag_vec{}, "tensile_corr", "tensile_corr");
        psi_propag_edge   = pdat_refs(tag_scal{}, "psi_propag", "psi_propag");
        psi_diff_edge     = pdat_refs(tag_scal{}, "psi_diff", "psi_diff");
        psi_cons_edge     = pdat_refs(tag_scal{}, "psi_cons", "psi_cons");
        u_mhd_edge        = pdat_refs(tag_scal{}, "u_mhd", "u_mhd");
    }

    ////////////////////////////////////////////////////////////////////////////////////////////
    // dereference edges (same types as get_edges() in a node with optional edges)
    ////////////////////////////////////////////////////////////////////////////////////////////

    // read only optional edge -> std::optional<std::reference_wrapper<const Edge>>
    auto deref_opt_ro = [](auto &opt_edge) {
        using Edge = typename std::remove_reference_t<decltype(opt_edge)>::value_type::element_type;
        std::optional<std::reference_wrapper<const Edge>> ret = std::nullopt;
        if (opt_edge.has_value()) {
            ret = std::cref(shambase::get_check_ref(opt_edge.value()));
        }
        return ret;
    };

    // read write optional edge -> std::optional<std::reference_wrapper<Edge>>
    auto deref_opt_rw = [](auto &opt_edge) {
        using Edge = typename std::remove_reference_t<decltype(opt_edge)>::value_type::element_type;
        std::optional<std::reference_wrapper<Edge>> ret = std::nullopt;
        if (opt_edge.has_value()) {
            ret = std::ref(shambase::get_check_ref(opt_edge.value()));
        }
        return ret;
    };

    const IDataEdge<Tscal> &gpart_mass   = shambase::get_check_ref(gpart_mass_edge);
    const IDataEdge<Tscal> &mu_0_e       = shambase::get_check_ref(mu_0_edge);
    const IDataEdge<Tscal> &sigma_mhd_e  = shambase::get_check_ref(sigma_mhd_edge);
    const IDataEdge<Tscal> &alpha_B_e    = shambase::get_check_ref(alpha_B_edge);
    const IDataEdge<Tscal> &eta_o_const  = shambase::get_check_ref(eta_o_const_edge);
    const IDataEdge<Tscal> &eta_h_const  = shambase::get_check_ref(eta_h_const_edge);
    const IDataEdge<Tscal> &eta_ad_const = shambase::get_check_ref(eta_ad_const_edge);

    const Indexes<u32> &part_counts = shambase::get_check_ref(part_counts_edge);
    const Indexes<u32> &part_counts_with_ghost
        = shambase::get_check_ref(part_counts_with_ghost_edge);

    const IFieldSpan<Tvec> &xyz        = shambase::get_check_ref(xyz_edge);
    const IFieldSpan<Tvec> &vxyz       = shambase::get_check_ref(vxyz_edge);
    const IFieldSpan<Tscal> &hpart     = shambase::get_check_ref(hpart_edge);
    const IFieldSpan<Tscal> &omega     = shambase::get_check_ref(omega_edge);
    const IFieldSpan<Tscal> &cs        = shambase::get_check_ref(cs_edge);
    const IFieldSpan<Tscal> &pressure  = shambase::get_check_ref(pressure_edge);
    const IFieldSpan<Tvec> &B_on_rho   = shambase::get_check_ref(B_on_rho_edge);
    const IFieldSpan<Tscal> &psi_on_ch = shambase::get_check_ref(psi_on_ch_edge);

    const shammodels::sph::solvergraph::NeighCache &neigh_cache
        = shambase::get_check_ref(neigh_cache_edge);

    auto J      = deref_opt_ro(J_edge);
    auto eta_o  = deref_opt_ro(eta_o_edge);
    auto eta_h  = deref_opt_ro(eta_h_edge);
    auto eta_ad = deref_opt_ro(eta_ad_edge);

    IFieldSpan<Tvec> &axyz        = shambase::get_check_ref(axyz_edge);
    IFieldSpan<Tscal> &duint      = shambase::get_check_ref(duint_edge);
    IFieldSpan<Tvec> &dB_on_rho   = shambase::get_check_ref(dB_on_rho_edge);
    IFieldSpan<Tscal> &dpsi_on_ch = shambase::get_check_ref(dpsi_on_ch_edge);
    IFieldSpan<Tscal> &drho_dt    = shambase::get_check_ref(drho_dt_edge);

    auto mag_pressure = deref_opt_rw(mag_pressure_edge);
    auto mag_tension  = deref_opt_rw(mag_tension_edge);
    auto gas_pressure = deref_opt_rw(gas_pressure_edge);
    auto tensile_corr = deref_opt_rw(tensile_corr_edge);
    auto psi_propag   = deref_opt_rw(psi_propag_edge);
    auto psi_diff     = deref_opt_rw(psi_diff_edge);
    auto psi_cons     = deref_opt_rw(psi_cons_edge);
    auto u_mhd        = deref_opt_rw(u_mhd_edge);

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

    scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
        u64 id_patch = cur_p.id_patch;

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
            pdat.get_obj_cnt(),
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
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_dust_monofluid_tva_Sj(
    DustConfig cfg, Tscal dt_hydro) {

    using MonofluidTVA = typename DustConfig::MonofluidTVA;

    StackEntry stack_loc{};

    using namespace shamrock;
    using namespace shamrock::patch;

    PatchDataLayerLayout &pdl = scheduler().pdl_old();

    const u32 ixyz     = pdl.get_field_idx<Tvec>("xyz");
    const u32 ivxyz    = pdl.get_field_idx<Tvec>("vxyz");
    const u32 iaxyz    = pdl.get_field_idx<Tvec>("axyz");
    const u32 ihpart   = pdl.get_field_idx<Tscal>("hpart");
    const u32 is_j     = pdl.get_field_idx<Tscal>("s_j");
    const u32 ids_j_dt = pdl.get_field_idx<Tscal>("ds_j_dt");

    shamrock::patch::PatchDataLayerLayout &ghost_layout
        = shambase::get_check_ref(storage.ghost_layout.get());
    u32 ihpart_interf = ghost_layout.get_field_idx<Tscal>("hpart");
    u32 ivxyz_interf  = ghost_layout.get_field_idx<Tvec>("vxyz");
    u32 iomega_interf = ghost_layout.get_field_idx<Tscal>("omega");
    u32 is_j_interf   = ghost_layout.get_field_idx<Tscal>("s_j");

    u32 ndust = cfg.get_dust_nvar();

    auto &merged_xyzh                                 = storage.merged_xyzh.get();
    shamrock::solvergraph::Field<Tscal> &omega        = shambase::get_check_ref(storage.omega);
    shambase::DistributedData<PatchDataLayer> &mpdats = storage.merged_patchdata_ghost.get();

    auto &part_counts            = storage.part_counts;
    auto &part_counts_with_ghost = storage.part_counts_with_ghost;
    auto &xyz_refs               = storage.positions_with_ghosts;
    auto &pressure_field         = storage.pressure;

    shamrock::solvergraph::SolverGraph &solver_graph = storage.solver_graph;
    auto gpart_mass
        = solver_graph.get_edge_ptr<shamrock::solvergraph::IDataEdge<Tscal>>("gpart_mass");

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> vxyz_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("vxyz", "v");
    {
        shambase::get_check_ref(vxyz_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tvec>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tvec>(ivxyz_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> hpart_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("hpart", "h");
    { // if was just reset before this call
        shambase::get_check_ref(hpart_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(ihpart_interf));
                }));
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> omega_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("omega", "omega");
    {
        shambase::get_check_ref(omega_refs)
            .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(iomega_interf));
                }));
    }

    // s_j_interf
    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> s_j_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("s_j", "s_j");
    {
        shambase::get_check_ref(s_j_refs).set_refs(
            mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return std::ref(mpdat.get_field<Tscal>(is_j_interf));
                }));
    }

    auto t_j_field
        = storage.solver_graph.template get_edge_ptr<shamrock::solvergraph::Field<Tscal>>("Ts_j");

    std::shared_ptr<shamrock::solvergraph::Field<Tscal>> Ttilde_sj_field
        = std::make_shared<shamrock::solvergraph::Field<Tscal>>(ndust, "Ttilde_sj", "Ttilde_sj");

    auto ds_j_dt_refs
        = solver_graph.get_edge_ptr<shamrock::solvergraph::FieldRefs<Tscal>>("ds_j_dt");

    MonofluidTVA &cfg_monofluid_tva
        = shambase::get_check_ref((std::get_if<MonofluidTVA>(&cfg.current_mode)));

    // the pair gate is independent of the limiter choice; when combined with the smooth limiter
    // it replaces its per-particle xi switch
    const bool use_pair_gate = cfg_monofluid_tva.pair_gate_s_positivity_limiter;

    // with the dust fluid derivatives disabled, ds_j/dt is zero before the dust evolution source
    // terms (e.g. COALA) are added, so that s_j only evolves through them
    const bool disable_fluid_derivs = cfg_monofluid_tva.disable_dust_fluid_derivatives;

    if (disable_fluid_derivs) {
        scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
            pdat.get_field_buf_ref<Tscal>(ids_j_dt).fill(0);
        });
    } else {
        std::shared_ptr<ComputeDustTtilde<Tvec, SPHKernel>> node_tj
            = std::make_shared<ComputeDustTtilde<Tvec, SPHKernel>>(ndust);
        {
            node_tj->set_edges(
                gpart_mass,
                part_counts_with_ghost,
                hpart_refs,
                s_j_refs,
                t_j_field,
                Ttilde_sj_field);
        }
        node_tj->evaluate();

        std::shared_ptr<NodeUpdateDerivsMonofluidTVA<Tvec, SPHKernel>> node
            = std::make_shared<NodeUpdateDerivsMonofluidTVA<Tvec, SPHKernel>>(ndust, use_pair_gate);
        {
            node->set_edges(
                gpart_mass,
                part_counts,
                part_counts_with_ghost,
                xyz_refs,
                hpart_refs,
                vxyz_refs,
                omega_refs,
                pressure_field,
                s_j_refs,
                Ttilde_sj_field,
                storage.neigh_cache,
                ds_j_dt_refs);
        }
        node->evaluate();
    }

    if (DustEvolCoalaCoag<Tscal> *cfg_evol
        = std::get_if<DustEvolCoalaCoag<Tscal>>(&cfg.dust_evol_config)) {

        auto massgrid  = shamrock::solvergraph::IDataEdge<std::vector<Tscal>>::make_shared("", "");
        massgrid->data = cfg_evol->massgrid;

        auto tabflux_coag
            = shamrock::solvergraph::IDataEdge<std::vector<Tscal>>::make_shared("", "");
        tabflux_coag->data = cfg_evol->tabflux_coag;

        auto rhodust_eps  = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("", "");
        rhodust_eps->data = cfg_evol->rhodust_eps;

        auto vfrag_threshold  = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("", "");
        vfrag_threshold->data = cfg_evol->vfrag_threshold;

        auto dt_hydro_edge  = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("", "");
        dt_hydro_edge->data = dt_hydro;

        // last global CFL dt, synchronized edge registered by the solver (Solver::cfl_dt_edge_name)
        auto last_dt_cfl_edge
            = scheduler()
                  .synchronized_data.template get_edge_ptr<shamrock::solvergraph::IDataEdge<Tscal>>(
                      "cfl_dt");

        std::shared_ptr<shamrock::solvergraph::Field<Tvec>> grad_P_on_rho
            = std::make_shared<shamrock::solvergraph::Field<Tvec>>(1, "grad P/rho", "grad P/rho");

        std::shared_ptr<shamrock::solvergraph::Field<Tvec>> delta_v
            = std::make_shared<shamrock::solvergraph::Field<Tvec>>(ndust, "Delta v", "Delta v");

        std::shared_ptr<shamrock::solvergraph::Field<Tscal>> S_coag
            = std::make_shared<shamrock::solvergraph::Field<Tscal>>(ndust, "S_coag", "S_coag");

        auto press_grad_node      = std::make_shared<NodeComputePressureGrad<Tvec, SPHKernel>>();
        auto delta_v_node         = std::make_shared<MonoFluidTVADeltav<Tvec, SPHKernel>>(ndust);
        auto node                 = std::make_shared<NodeEvolveDustCOALASourceTerm<Tvec>>(ndust);
        auto node_add_source_term = std::make_shared<NodeMonofluidTVAAddSourceTerm<Tvec>>(ndust);

        press_grad_node->set_edges(
            gpart_mass,
            part_counts,
            part_counts_with_ghost,
            xyz_refs,
            hpart_refs,
            omega_refs,
            pressure_field,
            storage.neigh_cache,
            grad_P_on_rho);

        delta_v_node->set_edges(
            gpart_mass, part_counts, hpart_refs, grad_P_on_rho, s_j_refs, t_j_field, delta_v);

        node->set_edges(
            rhodust_eps,
            vfrag_threshold,
            massgrid,
            tabflux_coag,
            part_counts,
            s_j_refs,
            delta_v,
            S_coag);

        node_add_source_term->set_edges(
            part_counts,
            rhodust_eps,
            dt_hydro_edge,
            last_dt_cfl_edge,
            S_coag,
            s_j_refs,
            ds_j_dt_refs);

        press_grad_node->evaluate();
        delta_v_node->evaluate();
        node->evaluate();

        // here we could compute the sum of S_coag to see if we are fucking up the dust mass
        // conservation

        node_add_source_term->evaluate();
    }

    if (cfg_monofluid_tva.smooth_s_positivity_limiter && !disable_fluid_derivs) {
        // with the pair gate the xi switch was already applied pairwise in the TVA derivative,
        // only the restoring term (phi) remains
        std::shared_ptr<NodeMonofluidTVASmoothSPositivityLimiter<Tvec>> node_limiter
            = std::make_shared<NodeMonofluidTVASmoothSPositivityLimiter<Tvec>>(
                ndust, !use_pair_gate);
        {
            node_limiter->set_edges(part_counts, s_j_refs, Ttilde_sj_field, ds_j_dt_refs);
        }
        node_limiter->evaluate();
    }

    if (cfg_monofluid_tva.pure_diffusion_mode) {
        // reset accelerations & du/dt to 0

        const u32 iaxyz  = pdl.get_field_idx<Tvec>("axyz");
        const u32 iduint = pdl.get_field_idx<Tscal>("duint");

        scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
            pdat.get_field_buf_ref<Tvec>(iaxyz).fill({0, 0, 0});
            pdat.get_field_buf_ref<Tscal>(iduint).fill(0);
        });
    }
}

using namespace shammath;
template class shammodels::sph::modules::UpdateDerivs<f64_3, M4>;
template class shammodels::sph::modules::UpdateDerivs<f64_3, M6>;
template class shammodels::sph::modules::UpdateDerivs<f64_3, M8>;

template class shammodels::sph::modules::UpdateDerivs<f64_3, C2>;
template class shammodels::sph::modules::UpdateDerivs<f64_3, C4>;
template class shammodels::sph::modules::UpdateDerivs<f64_3, C6>;
