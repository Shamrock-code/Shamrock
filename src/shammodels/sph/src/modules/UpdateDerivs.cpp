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

    // with MHD the signal velocity uses the fast magnetosonic speed instead of cs
    bool use_mhd = solver_config.has_field_b_on_rho();

    auto &merged_xyzh                                 = storage.merged_xyzh.get();
    shamrock::solvergraph::Field<Tscal> &omega        = shambase::get_check_ref(storage.omega);
    shambase::DistributedData<PatchDataLayer> &mpdats = storage.merged_patchdata_ghost.get();

    scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
        PatchDataLayer &mpdat = mpdats.get(cur_p.id_patch);

        sham::DeviceBuffer<Tvec> &buf_xyz
            = merged_xyzh.get(cur_p.id_patch).template get_field_buf_ref<Tvec>(0);
        sham::DeviceBuffer<Tvec> &buf_axyz   = pdat.get_field_buf_ref<Tvec>(iaxyz);
        sham::DeviceBuffer<Tscal> &buf_duint = pdat.get_field_buf_ref<Tscal>(iduint);
        sham::DeviceBuffer<Tvec> &buf_vxyz   = mpdat.get_field_buf_ref<Tvec>(ivxyz_interf);
        sham::DeviceBuffer<Tscal> &buf_hpart = mpdat.get_field_buf_ref<Tscal>(ihpart_interf);
        sham::DeviceBuffer<Tscal> &buf_omega = mpdat.get_field_buf_ref<Tscal>(iomega_interf);
        sham::DeviceBuffer<Tscal> &buf_uint  = mpdat.get_field_buf_ref<Tscal>(iuint_interf);
        sham::DeviceBuffer<Tscal> &buf_pressure
            = shambase::get_check_ref(storage.pressure).get_field(cur_p.id_patch).get_buf();
        sham::DeviceBuffer<Tscal> &buf_cs
            = shambase::get_check_ref(storage.soundspeed).get_field(cur_p.id_patch).get_buf();

        sycl::range range_npart{pdat.get_obj_cnt()};

        tree::ObjectCache &pcache
            = shambase::get_check_ref(storage.neigh_cache).get_cache(cur_p.id_patch);

        /////////////////////////////////////////////

        sham::DeviceQueue &q = shamsys::instance::get_compute_scheduler().get_queue();
        sham::EventList depends_list;

        auto xyz        = buf_xyz.get_read_access(depends_list);
        auto axyz       = buf_axyz.get_write_access(depends_list);
        auto du         = buf_duint.get_write_access(depends_list);
        auto vxyz       = buf_vxyz.get_read_access(depends_list);
        auto hpart      = buf_hpart.get_read_access(depends_list);
        auto omega      = buf_omega.get_read_access(depends_list);
        auto u          = buf_uint.get_read_access(depends_list); // TODO rename to uint
        auto pressure   = buf_pressure.get_read_access(depends_list);
        auto cs         = buf_cs.get_read_access(depends_list);
        auto ploop_ptrs = pcache.get_read_access(depends_list);

        sycl::event e;
        if (!use_mhd) {
            e = q.submit(depends_list, [&](sycl::handler &cgh) {
                const Tscal pmass    = solver_config.gpart_mass;
                const Tscal alpha_u  = cfg.alpha_u;
                const Tscal alpha_AV = cfg.alpha_AV;
                const Tscal beta_AV  = cfg.beta_AV;

                shamlog_debug_sycl_ln("deriv kernel", "alpha_u  :", alpha_u);
                shamlog_debug_sycl_ln("deriv kernel", "alpha_AV :", alpha_AV);
                shamlog_debug_sycl_ln("deriv kernel", "beta_AV  :", beta_AV);

                // tree::ObjectIterator particle_looper(tree,cgh);

                // tree::LeafCacheObjectIterator
                // particle_looper(tree,*xyz_cell_id,leaf_cache,cgh);

                tree::ObjectCacheIterator particle_looper(ploop_ptrs);

                // sycl::accessor hmax_tree{tree_field_hmax, cgh, sycl::read_only};

                // sycl::stream out {4096,1024,cgh};

                constexpr Tscal Rker2 = Kernel::Rkern * Kernel::Rkern;

                shambase::parallel_for(
                    cgh, pdat.get_obj_cnt(), "compute force cte AV", [=](u64 gid) {
                        u32 id_a = (u32) gid;

                        using namespace shamrock::sph;

                        Tvec sum_axyz  = {0, 0, 0};
                        Tscal sum_du_a = 0;

                        Tscal h_a       = hpart[id_a];
                        Tvec xyz_a      = xyz[id_a];
                        Tvec vxyz_a     = vxyz[id_a];
                        Tscal P_a       = pressure[id_a];
                        Tscal omega_a   = omega[id_a];
                        const Tscal u_a = u[id_a];

                        Tscal rho_a     = rho_h(pmass, h_a, Kernel::hfactd);
                        Tscal rho_a_sq  = rho_a * rho_a;
                        Tscal rho_a_inv = 1. / rho_a;

                        // f32 P_a     = cs * cs * rho_a;

                        Tscal omega_a_rho_a_inv = 1 / (omega_a * rho_a);

                        Tscal cs_a = cs[id_a];

                        Tvec force_pressure{0, 0, 0};
                        Tscal tmpdU_pressure = 0;

                        particle_looper.for_each_object(id_a, [&](u32 id_b) {
                            // compute only omega_a
                            Tvec dr    = xyz_a - xyz[id_b];
                            Tscal rab2 = sycl::dot(dr, dr);
                            Tscal h_b  = hpart[id_b];

                            if (rab2 > h_a * h_a * Rker2 && rab2 > h_b * h_b * Rker2) {
                                return;
                            }

                            Tscal rab       = sycl::sqrt(rab2);
                            Tvec vxyz_b     = vxyz[id_b];
                            const Tscal u_b = u[id_b];

                            Tscal rho_b = rho_h(pmass, h_b, Kernel::hfactd);
                            Tscal P_b   = pressure[id_b];
                            // f32 P_b     = cs * cs * rho_b;
                            Tscal omega_b = omega[id_b];
                            Tscal cs_b    = cs[id_b];

                            const Tscal alpha_a = alpha_AV;
                            const Tscal alpha_b = alpha_AV;

                            Tscal Fab_a = Kernel::dW_3d(rab, h_a);
                            Tscal Fab_b = Kernel::dW_3d(rab, h_b);

                            Tvec v_ab = vxyz_a - vxyz_b;

                            Tvec r_ab_unit = dr * sham::inv_sat_positive(rab);

                            // f32 P_b     = cs * cs * rho_b;
                            Tscal v_ab_r_ab     = sycl::dot(v_ab, r_ab_unit);
                            Tscal abs_v_ab_r_ab = sycl::fabs(v_ab_r_ab);

                            Tscal vsig_a = alpha_a * cs_a + beta_AV * abs_v_ab_r_ab;
                            Tscal vsig_b = alpha_b * cs_b + beta_AV * abs_v_ab_r_ab;

                            Tscal vsig_u = shamrock::sph::vsig_u(P_a, P_b, rho_a, rho_b);

                            Tscal qa_ab = shamrock::sph::q_av(rho_a, vsig_a, v_ab_r_ab);
                            Tscal qb_ab = shamrock::sph::q_av(rho_b, vsig_b, v_ab_r_ab);

                            add_to_derivs_sph_artif_visco_cond(
                                pmass,
                                rho_a_sq,
                                omega_a_rho_a_inv,
                                rho_a_inv,
                                rho_b,
                                omega_a,
                                omega_b,
                                Fab_a,
                                Fab_b,
                                u_a,
                                u_b,
                                P_a,
                                P_b,
                                alpha_u,
                                v_ab,
                                r_ab_unit,
                                vsig_u,
                                qa_ab,
                                qb_ab,
                                force_pressure,
                                tmpdU_pressure);
                        });
                        axyz[id_a] = force_pressure;
                        du[id_a]   = tmpdU_pressure;
                    });
            });
        } else {
            u32 iB_on_rho_interf = ghost_layout.get_field_idx<Tvec>("B/rho");
            Tscal const mu_0     = solver_config.get_constant_mu_0();

            sham::DeviceBuffer<Tvec> &buf_B_on_rho
                = mpdat.get_field_buf_ref<Tvec>(iB_on_rho_interf);
            auto B_on_rho = buf_B_on_rho.get_read_access(depends_list);

            e = q.submit(depends_list, [&](sycl::handler &cgh) {
                const Tscal pmass    = solver_config.gpart_mass;
                const Tscal alpha_u  = cfg.alpha_u;
                const Tscal alpha_AV = cfg.alpha_AV;
                const Tscal beta_AV  = cfg.beta_AV;

                shamlog_debug_sycl_ln("deriv kernel", "alpha_u  :", alpha_u);
                shamlog_debug_sycl_ln("deriv kernel", "alpha_AV :", alpha_AV);
                shamlog_debug_sycl_ln("deriv kernel", "beta_AV  :", beta_AV);

                // tree::ObjectIterator particle_looper(tree,cgh);

                // tree::LeafCacheObjectIterator
                // particle_looper(tree,*xyz_cell_id,leaf_cache,cgh);

                tree::ObjectCacheIterator particle_looper(ploop_ptrs);

                // sycl::accessor hmax_tree{tree_field_hmax, cgh, sycl::read_only};

                // sycl::stream out {4096,1024,cgh};

                constexpr Tscal Rker2 = Kernel::Rkern * Kernel::Rkern;

                shambase::parallel_for(
                    cgh, pdat.get_obj_cnt(), "compute force cte AV", [=](u64 gid) {
                        u32 id_a = (u32) gid;

                        using namespace shamrock::sph;

                        Tvec sum_axyz  = {0, 0, 0};
                        Tscal sum_du_a = 0;

                        Tscal h_a       = hpart[id_a];
                        Tvec xyz_a      = xyz[id_a];
                        Tvec vxyz_a     = vxyz[id_a];
                        Tscal P_a       = pressure[id_a];
                        Tscal omega_a   = omega[id_a];
                        const Tscal u_a = u[id_a];

                        Tscal rho_a     = rho_h(pmass, h_a, Kernel::hfactd);
                        Tscal rho_a_sq  = rho_a * rho_a;
                        Tscal rho_a_inv = 1. / rho_a;

                        // f32 P_a     = cs * cs * rho_a;

                        Tscal omega_a_rho_a_inv = 1 / (omega_a * rho_a);

                        Tscal cs_a = cs[id_a];

                        // signal speed (sound speed, or fast magnetosonic speed with MHD)
                        Tscal c_sig_a = shamphys::MHD_physics<Tvec, Tscal>::v_shock(
                            cs_a, B_on_rho[id_a] * rho_a, rho_a, mu_0);

                        Tvec force_pressure{0, 0, 0};
                        Tscal tmpdU_pressure = 0;

                        particle_looper.for_each_object(id_a, [&](u32 id_b) {
                            // compute only omega_a
                            Tvec dr    = xyz_a - xyz[id_b];
                            Tscal rab2 = sycl::dot(dr, dr);
                            Tscal h_b  = hpart[id_b];

                            if (rab2 > h_a * h_a * Rker2 && rab2 > h_b * h_b * Rker2) {
                                return;
                            }

                            Tscal rab       = sycl::sqrt(rab2);
                            Tvec vxyz_b     = vxyz[id_b];
                            const Tscal u_b = u[id_b];

                            Tscal rho_b = rho_h(pmass, h_b, Kernel::hfactd);
                            Tscal P_b   = pressure[id_b];
                            // f32 P_b     = cs * cs * rho_b;
                            Tscal omega_b = omega[id_b];
                            Tscal cs_b    = cs[id_b];

                            Tscal c_sig_b = shamphys::MHD_physics<Tvec, Tscal>::v_shock(
                                cs_b, B_on_rho[id_b] * rho_b, rho_b, mu_0);

                            const Tscal alpha_a = alpha_AV;
                            const Tscal alpha_b = alpha_AV;

                            Tscal Fab_a = Kernel::dW_3d(rab, h_a);
                            Tscal Fab_b = Kernel::dW_3d(rab, h_b);

                            Tvec v_ab = vxyz_a - vxyz_b;

                            Tvec r_ab_unit = dr * sham::inv_sat_positive(rab);

                            // f32 P_b     = cs * cs * rho_b;
                            Tscal v_ab_r_ab     = sycl::dot(v_ab, r_ab_unit);
                            Tscal abs_v_ab_r_ab = sycl::fabs(v_ab_r_ab);

                            Tscal vsig_a = alpha_a * c_sig_a + beta_AV * abs_v_ab_r_ab;
                            Tscal vsig_b = alpha_b * c_sig_b + beta_AV * abs_v_ab_r_ab;

                            Tscal vsig_u = shamrock::sph::vsig_u(P_a, P_b, rho_a, rho_b);

                            Tscal qa_ab = shamrock::sph::q_av(rho_a, vsig_a, v_ab_r_ab);
                            Tscal qb_ab = shamrock::sph::q_av(rho_b, vsig_b, v_ab_r_ab);

                            add_to_derivs_sph_artif_visco_cond(
                                pmass,
                                rho_a_sq,
                                omega_a_rho_a_inv,
                                rho_a_inv,
                                rho_b,
                                omega_a,
                                omega_b,
                                Fab_a,
                                Fab_b,
                                u_a,
                                u_b,
                                P_a,
                                P_b,
                                alpha_u,
                                v_ab,
                                r_ab_unit,
                                vsig_u,
                                qa_ab,
                                qb_ab,
                                force_pressure,
                                tmpdU_pressure);
                        });
                        axyz[id_a] = force_pressure;
                        du[id_a]   = tmpdU_pressure;
                    });
            });

            buf_B_on_rho.complete_event_state(e);
        }

        buf_xyz.complete_event_state(e);
        buf_axyz.complete_event_state(e);
        buf_duint.complete_event_state(e);
        buf_vxyz.complete_event_state(e);
        buf_hpart.complete_event_state(e);
        buf_omega.complete_event_state(e);
        buf_uint.complete_event_state(e);
        buf_pressure.complete_event_state(e);
        buf_cs.complete_event_state(e);

        sham::EventList resulting_events;
        resulting_events.add_event(e);
        pcache.complete_event_state(resulting_events);
    });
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

    // with MHD the signal velocity->fast magnetosonic speed instead of cs
    // @@@ not entirely sure that's correct, maybe only if alfven point not
    // reached within the disc ?
    bool use_mhd = solver_config.has_field_b_on_rho();

    auto &merged_xyzh                                 = storage.merged_xyzh.get();
    shamrock::solvergraph::Field<Tscal> &omega        = shambase::get_check_ref(storage.omega);
    shambase::DistributedData<PatchDataLayer> &mpdats = storage.merged_patchdata_ghost.get();

    scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
        PatchDataLayer &mpdat = mpdats.get(cur_p.id_patch);

        sham::DeviceBuffer<Tvec> &buf_xyz
            = merged_xyzh.get(cur_p.id_patch).template get_field_buf_ref<Tvec>(0);
        sham::DeviceBuffer<Tvec> &buf_axyz   = pdat.get_field_buf_ref<Tvec>(iaxyz);
        sham::DeviceBuffer<Tscal> &buf_duint = pdat.get_field_buf_ref<Tscal>(iduint);
        sham::DeviceBuffer<Tvec> &buf_vxyz   = mpdat.get_field_buf_ref<Tvec>(ivxyz_interf);
        sham::DeviceBuffer<Tscal> &buf_hpart = mpdat.get_field_buf_ref<Tscal>(ihpart_interf);
        sham::DeviceBuffer<Tscal> &buf_omega = mpdat.get_field_buf_ref<Tscal>(iomega_interf);
        sham::DeviceBuffer<Tscal> &buf_uint  = mpdat.get_field_buf_ref<Tscal>(iuint_interf);
        sham::DeviceBuffer<Tscal> &buf_pressure
            = shambase::get_check_ref(storage.pressure).get_field(cur_p.id_patch).get_buf();
        sham::DeviceBuffer<Tscal> &buf_cs
            = shambase::get_check_ref(storage.soundspeed).get_field(cur_p.id_patch).get_buf();

        sycl::range range_npart{pdat.get_obj_cnt()};

        tree::ObjectCache &pcache
            = shambase::get_check_ref(storage.neigh_cache).get_cache(cur_p.id_patch);

        /////////////////////////////////////////////

        sham::DeviceQueue &q = shamsys::instance::get_compute_scheduler().get_queue();
        sham::EventList depends_list;

        auto xyz        = buf_xyz.get_read_access(depends_list);
        auto axyz       = buf_axyz.get_write_access(depends_list);
        auto du         = buf_duint.get_write_access(depends_list);
        auto vxyz       = buf_vxyz.get_read_access(depends_list);
        auto hpart      = buf_hpart.get_read_access(depends_list);
        auto omega      = buf_omega.get_read_access(depends_list);
        auto u          = buf_uint.get_read_access(depends_list);
        auto pressure   = buf_pressure.get_read_access(depends_list);
        auto cs         = buf_cs.get_read_access(depends_list);
        auto ploop_ptrs = pcache.get_read_access(depends_list);

        sycl::event e;
        if (!use_mhd) {
            e = q.submit(depends_list, [&](sycl::handler &cgh) {
                const Tscal pmass    = solver_config.gpart_mass;
                const Tscal alpha_AV = cfg.alpha_AV;
                const Tscal alpha_u  = cfg.alpha_u;
                const Tscal beta_AV  = cfg.beta_AV;

                shamlog_debug_sycl_ln("deriv kernel", "alpha_AV  :", alpha_AV);
                shamlog_debug_sycl_ln("deriv kernel", "alpha_u  :", alpha_u);
                shamlog_debug_sycl_ln("deriv kernel", "beta_AV  :", beta_AV);

                // tree::ObjectIterator particle_looper(tree,cgh);

                // tree::LeafCacheObjectIterator
                // particle_looper(tree,*xyz_cell_id,leaf_cache,cgh);

                tree::ObjectCacheIterator particle_looper(ploop_ptrs);

                // sycl::accessor hmax_tree{tree_field_hmax, cgh, sycl::read_only};

                // sycl::stream out {4096,1024,cgh};

                constexpr Tscal Rker2 = Kernel::Rkern * Kernel::Rkern;

                shambase::parallel_for(cgh, pdat.get_obj_cnt(), "compute force disc", [=](u64 gid) {
                    u32 id_a = (u32) gid;

                    using namespace shamrock::sph;

                    Tvec sum_axyz  = {0, 0, 0};
                    Tscal sum_du_a = 0;

                    Tscal h_a       = hpart[id_a];
                    Tvec xyz_a      = xyz[id_a];
                    Tvec vxyz_a     = vxyz[id_a];
                    Tscal P_a       = pressure[id_a];
                    Tscal cs_a      = cs[id_a];
                    Tscal omega_a   = omega[id_a];
                    const Tscal u_a = u[id_a];

                    Tscal rho_a     = rho_h(pmass, h_a, Kernel::hfactd);
                    Tscal rho_a_sq  = rho_a * rho_a;
                    Tscal rho_a_inv = 1. / rho_a;

                    // f32 P_a     = cs * cs * rho_a;

                    Tscal omega_a_rho_a_inv = 1 / (omega_a * rho_a);

                    Tvec force_pressure{0, 0, 0};
                    Tscal tmpdU_pressure = 0;

                    particle_looper.for_each_object(id_a, [&](u32 id_b) {
                        // compute only omega_a
                        Tvec dr    = xyz_a - xyz[id_b];
                        Tscal rab2 = sycl::dot(dr, dr);
                        Tscal h_b  = hpart[id_b];

                        if (rab2 > h_a * h_a * Rker2 && rab2 > h_b * h_b * Rker2) {
                            return;
                        }

                        Tvec vxyz_b     = vxyz[id_b];
                        const Tscal u_b = u[id_b];
                        Tscal P_b       = pressure[id_b];
                        Tscal omega_b   = omega[id_b];
                        Tscal cs_b      = cs[id_b];

                        Tscal rab = sycl::sqrt(rab2);

                        Tscal rho_b         = rho_h(pmass, h_b, Kernel::hfactd);
                        const Tscal alpha_a = alpha_AV;
                        const Tscal alpha_b = alpha_AV;
                        Tscal Fab_a         = Kernel::dW_3d(rab, h_a);
                        Tscal Fab_b         = Kernel::dW_3d(rab, h_b);

                        Tvec v_ab = vxyz_a - vxyz_b;

                        Tvec r_ab_unit = dr * sham::inv_sat_positive(rab);

                        // f32 P_b     = cs * cs * rho_b;
                        Tscal v_ab_r_ab     = sycl::dot(v_ab, r_ab_unit);
                        Tscal abs_v_ab_r_ab = sycl::fabs(v_ab_r_ab);

                        Tscal vsig_a = alpha_a * cs_a + beta_AV * abs_v_ab_r_ab;
                        Tscal vsig_b = alpha_b * cs_b + beta_AV * abs_v_ab_r_ab;

                        Tscal vsig_u = shamrock::sph::vsig_u(P_a, P_b, rho_a, rho_b);

                        Tscal qa_ab = shamrock::sph::q_av_disc(
                            rho_a, h_a, rab, alpha_a, cs_a, vsig_a, v_ab_r_ab);
                        Tscal qb_ab = shamrock::sph::q_av_disc(
                            rho_b, h_b, rab, alpha_b, cs_b, vsig_b, v_ab_r_ab);

                        add_to_derivs_sph_artif_visco_cond(
                            pmass,
                            rho_a_sq,
                            omega_a_rho_a_inv,
                            rho_a_inv,
                            rho_b,
                            omega_a,
                            omega_b,
                            Fab_a,
                            Fab_b,
                            u_a,
                            u_b,
                            P_a,
                            P_b,
                            alpha_u,
                            v_ab,
                            r_ab_unit,
                            vsig_u,
                            qa_ab,
                            qb_ab,

                            force_pressure,
                            tmpdU_pressure);
                    });

                    axyz[id_a] = force_pressure;
                    du[id_a]   = tmpdU_pressure;
                });
            });
        } else {
            u32 iB_on_rho_interf = ghost_layout.get_field_idx<Tvec>("B/rho");
            Tscal const mu_0     = solver_config.get_constant_mu_0();

            sham::DeviceBuffer<Tvec> &buf_B_on_rho
                = mpdat.get_field_buf_ref<Tvec>(iB_on_rho_interf);
            auto B_on_rho = buf_B_on_rho.get_read_access(depends_list);

            e = q.submit(depends_list, [&](sycl::handler &cgh) {
                const Tscal pmass    = solver_config.gpart_mass;
                const Tscal alpha_AV = cfg.alpha_AV;
                const Tscal alpha_u  = cfg.alpha_u;
                const Tscal beta_AV  = cfg.beta_AV;

                shamlog_debug_sycl_ln("deriv kernel", "alpha_AV  :", alpha_AV);
                shamlog_debug_sycl_ln("deriv kernel", "alpha_u  :", alpha_u);
                shamlog_debug_sycl_ln("deriv kernel", "beta_AV  :", beta_AV);

                // tree::ObjectIterator particle_looper(tree,cgh);

                // tree::LeafCacheObjectIterator
                // particle_looper(tree,*xyz_cell_id,leaf_cache,cgh);

                tree::ObjectCacheIterator particle_looper(ploop_ptrs);

                // sycl::accessor hmax_tree{tree_field_hmax, cgh, sycl::read_only};

                // sycl::stream out {4096,1024,cgh};

                constexpr Tscal Rker2 = Kernel::Rkern * Kernel::Rkern;

                shambase::parallel_for(
                    cgh, pdat.get_obj_cnt(), "compute force disc MHD", [=](u64 gid) {
                        u32 id_a = (u32) gid;

                        using namespace shamrock::sph;

                        Tvec sum_axyz  = {0, 0, 0};
                        Tscal sum_du_a = 0;

                        Tscal h_a       = hpart[id_a];
                        Tvec xyz_a      = xyz[id_a];
                        Tvec vxyz_a     = vxyz[id_a];
                        Tscal P_a       = pressure[id_a];
                        Tscal cs_a      = cs[id_a];
                        Tscal omega_a   = omega[id_a];
                        const Tscal u_a = u[id_a];

                        Tscal rho_a     = rho_h(pmass, h_a, Kernel::hfactd);
                        Tscal rho_a_sq  = rho_a * rho_a;
                        Tscal rho_a_inv = 1. / rho_a;

                        // f32 P_a     = cs * cs * rho_a;

                        Tscal omega_a_rho_a_inv = 1 / (omega_a * rho_a);

                        // fast magnetosonic speed instead of the sound speed
                        Tscal v_shock_a = shamphys::MHD_physics<Tvec, Tscal>::v_shock(
                            cs_a, B_on_rho[id_a] * rho_a, rho_a, mu_0);

                        Tvec force_pressure{0, 0, 0};
                        Tscal tmpdU_pressure = 0;

                        particle_looper.for_each_object(id_a, [&](u32 id_b) {
                            // compute only omega_a
                            Tvec dr    = xyz_a - xyz[id_b];
                            Tscal rab2 = sycl::dot(dr, dr);
                            Tscal h_b  = hpart[id_b];

                            if (rab2 > h_a * h_a * Rker2 && rab2 > h_b * h_b * Rker2) {
                                return;
                            }

                            Tvec vxyz_b     = vxyz[id_b];
                            const Tscal u_b = u[id_b];
                            Tscal P_b       = pressure[id_b];
                            Tscal omega_b   = omega[id_b];
                            Tscal cs_b      = cs[id_b];

                            Tscal rab = sycl::sqrt(rab2);

                            Tscal rho_b     = rho_h(pmass, h_b, Kernel::hfactd);
                            Tscal v_shock_b = shamphys::MHD_physics<Tvec, Tscal>::v_shock(
                                cs_b, B_on_rho[id_b] * rho_b, rho_b, mu_0);

                            const Tscal alpha_a = alpha_AV;
                            const Tscal alpha_b = alpha_AV;
                            Tscal Fab_a         = Kernel::dW_3d(rab, h_a);
                            Tscal Fab_b         = Kernel::dW_3d(rab, h_b);

                            Tvec v_ab = vxyz_a - vxyz_b;

                            Tvec r_ab_unit = dr * sham::inv_sat_positive(rab);

                            // f32 P_b     = cs * cs * rho_b;
                            Tscal v_ab_r_ab     = sycl::dot(v_ab, r_ab_unit);
                            Tscal abs_v_ab_r_ab = sycl::fabs(v_ab_r_ab);

                            Tscal vsig_a = alpha_a * v_shock_a + beta_AV * abs_v_ab_r_ab;
                            Tscal vsig_b = alpha_b * v_shock_b + beta_AV * abs_v_ab_r_ab;

                            Tscal vsig_u = shamrock::sph::vsig_u(P_a, P_b, rho_a, rho_b);

                            Tscal qa_ab = shamrock::sph::q_av_disc(
                                rho_a, h_a, rab, alpha_a, v_shock_a, vsig_a, v_ab_r_ab);
                            Tscal qb_ab = shamrock::sph::q_av_disc(
                                rho_b, h_b, rab, alpha_b, v_shock_b, vsig_b, v_ab_r_ab);

                            add_to_derivs_sph_artif_visco_cond(
                                pmass,
                                rho_a_sq,
                                omega_a_rho_a_inv,
                                rho_a_inv,
                                rho_b,
                                omega_a,
                                omega_b,
                                Fab_a,
                                Fab_b,
                                u_a,
                                u_b,
                                P_a,
                                P_b,
                                alpha_u,
                                v_ab,
                                r_ab_unit,
                                vsig_u,
                                qa_ab,
                                qb_ab,

                                force_pressure,
                                tmpdU_pressure);
                        });

                        axyz[id_a] = force_pressure;
                        du[id_a]   = tmpdU_pressure;
                    });
            });

            buf_B_on_rho.complete_event_state(e);
        }

        buf_xyz.complete_event_state(e);
        buf_axyz.complete_event_state(e);
        buf_duint.complete_event_state(e);
        buf_vxyz.complete_event_state(e);
        buf_hpart.complete_event_state(e);
        buf_omega.complete_event_state(e);
        buf_uint.complete_event_state(e);
        buf_pressure.complete_event_state(e);
        buf_cs.complete_event_state(e);

        sham::EventList resulting_events;
        resulting_events.add_event(e);
        pcache.complete_event_state(resulting_events);
    });
}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_mhd(IdealMHD cfg) {
    dispatch_update_derivs_mhd_impl<shamrock::sph::mhd::MHDType::Ideal>(
        cfg.sigma_mhd,
        cfg.alpha_B,
        /*etaO=*/Tscal(0),
        /*etaH=*/Tscal(0),
        /*etaAD=*/Tscal(0),
        cfg.tensile_corr,
        cfg.density_weighting,
        /*eta_fields=*/false);
}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::update_derivs_nimhd(NonIdealMHD cfg) {
    dispatch_update_derivs_mhd_impl<shamrock::sph::mhd::MHDType::NonIdeal>(
        cfg.sigma_mhd,
        cfg.alpha_B,
        cfg.etaO,
        cfg.etaH,
        cfg.etaAD,
        cfg.tensile_corr,
        cfg.density_weighting);
        /*eta_fields=*/cfg.eta_fields || cfg.eta_semi_constant,
        cfg.tensile_corr);
}

template<class Tvec, template<class> class SPHKernel>
template<shamrock::sph::mhd::MHDType mhd_mode>
void shammodels::sph::modules::UpdateDerivs<Tvec, SPHKernel>::dispatch_update_derivs_mhd_impl(
    Tscal sigma_mhd,
    Tscal alpha_B,
    Tscal etaO,
    Tscal etaH,
    Tscal etaAD,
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
                    sigma_mhd, alpha_B, etaO, etaH, etaAD);
                return;
            case TensileCorrection::PhantomBetaSwitch:
                update_derivs_mhd_impl<mhd_mode, TensileCorrection::PhantomBetaSwitch, weighting>(
                    sigma_mhd, alpha_B, etaO, etaH, etaAD);
                return;
            }
            shambase::throw_unimplemented();
        }
    });
    bool eta_fields,
    TensileCorrection tensile_corr) {
    switch (tensile_corr) {
    case TensileCorrection::Borve:
        update_derivs_mhd_impl<mhd_mode, TensileCorrection::Borve>(
            sigma_mhd, alpha_B, etaO, etaH, etaAD, eta_fields);
        return;
    case TensileCorrection::PhantomBetaSwitch:
        update_derivs_mhd_impl<mhd_mode, TensileCorrection::PhantomBetaSwitch>(
            sigma_mhd, alpha_B, etaO, etaH, etaAD, eta_fields);
        return;
    }
    shambase::throw_unimplemented();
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

    PatchDataLayerLayout &pdl = scheduler().pdl_old();

    const u32 ixyz        = pdl.get_field_idx<Tvec>("xyz");
    const u32 ivxyz       = pdl.get_field_idx<Tvec>("vxyz");
    const u32 iaxyz       = pdl.get_field_idx<Tvec>("axyz");
    const u32 iuint       = pdl.get_field_idx<Tscal>("uint");
    const u32 iduint      = pdl.get_field_idx<Tscal>("duint");
    const u32 ihpart      = pdl.get_field_idx<Tscal>("hpart");
    const u32 iB_on_rho   = pdl.get_field_idx<Tvec>("B/rho");
    const u32 idB_on_rho  = pdl.get_field_idx<Tvec>("dB/rho");
    const u32 ipsi_on_ch  = pdl.get_field_idx<Tscal>("psi/ch");
    const u32 idpsi_on_ch = pdl.get_field_idx<Tscal>("dpsi/ch");
    const u32 idrho_dt    = pdl.get_field_idx<Tscal>("drho/dt");

    bool do_MHD_debug       = solver_config.do_MHD_debug();
    const u32 imag_pressure = (do_MHD_debug) ? pdl.get_field_idx<Tvec>("mag_pressure") : -1;
    const u32 imag_tension  = (do_MHD_debug) ? pdl.get_field_idx<Tvec>("mag_tension") : -1;
    const u32 igas_pressure = (do_MHD_debug) ? pdl.get_field_idx<Tvec>("gas_pressure") : -1;
    const u32 itensile_corr = (do_MHD_debug) ? pdl.get_field_idx<Tvec>("tensile_corr") : -1;
    const u32 ipsi_propag   = (do_MHD_debug) ? pdl.get_field_idx<Tscal>("psi_propag") : -1;
    const u32 ipsi_diff     = (do_MHD_debug) ? pdl.get_field_idx<Tscal>("psi_diff") : -1;
    const u32 ipsi_cons     = (do_MHD_debug) ? pdl.get_field_idx<Tscal>("psi_cons") : -1;
    const u32 iu_mhd        = (do_MHD_debug) ? pdl.get_field_idx<Tscal>("u_mhd") : -1;

    Tscal const mu_0 = solver_config.get_constant_mu_0();

    shamrock::patch::PatchDataLayerLayout &ghost_layout
        = shambase::get_check_ref(storage.ghost_layout.get());
    u32 ihpart_interf     = ghost_layout.get_field_idx<Tscal>("hpart");
    u32 iuint_interf      = ghost_layout.get_field_idx<Tscal>("uint");
    u32 ivxyz_interf      = ghost_layout.get_field_idx<Tvec>("vxyz");
    u32 iomega_interf     = ghost_layout.get_field_idx<Tscal>("omega");
    u32 iB_on_rho_interf  = ghost_layout.get_field_idx<Tvec>("B/rho");
    u32 ipsi_on_ch_interf = ghost_layout.get_field_idx<Tscal>("psi/ch");

    u32 ieta_o_interf  = (eta_fields) ? ghost_layout.get_field_idx<Tscal>("eta_o") : 0;
    u32 ieta_h_interf  = (eta_fields) ? ghost_layout.get_field_idx<Tscal>("eta_h") : 0;
    u32 ieta_ad_interf = (eta_fields) ? ghost_layout.get_field_idx<Tscal>("eta_ad") : 0;

    bool do_nimhd = solver_config.do_nimhd();

    auto &merged_xyzh                                 = storage.merged_xyzh.get();
    shamrock::solvergraph::Field<Tscal> &omega        = shambase::get_check_ref(storage.omega);
    shambase::DistributedData<PatchDataLayer> &mpdats = storage.merged_patchdata_ghost.get();

    scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
        PatchDataLayer &mpdat = mpdats.get(cur_p.id_patch);

        sham::DeviceBuffer<Tvec> &buf_xyz
            = merged_xyzh.get(cur_p.id_patch).template get_field_buf_ref<Tvec>(0);
        sham::DeviceBuffer<Tvec> &buf_axyz   = pdat.get_field_buf_ref<Tvec>(iaxyz);
        sham::DeviceBuffer<Tscal> &buf_duint = pdat.get_field_buf_ref<Tscal>(iduint);
        sham::DeviceBuffer<Tvec> &buf_vxyz   = mpdat.get_field_buf_ref<Tvec>(ivxyz_interf);
        sham::DeviceBuffer<Tscal> &buf_hpart = mpdat.get_field_buf_ref<Tscal>(ihpart_interf);
        sham::DeviceBuffer<Tscal> &buf_omega = mpdat.get_field_buf_ref<Tscal>(iomega_interf);
        sham::DeviceBuffer<Tscal> &buf_cs
            = shambase::get_check_ref(storage.soundspeed).get_field(cur_p.id_patch).get_buf();
        sham::DeviceBuffer<Tscal> &buf_pressure
            = shambase::get_check_ref(storage.pressure).get_field(cur_p.id_patch).get_buf();

        sham::DeviceBuffer<Tvec> &buf_dB_on_rho   = pdat.get_field_buf_ref<Tvec>(idB_on_rho);
        sham::DeviceBuffer<Tscal> &buf_dpsi_on_ch = pdat.get_field_buf_ref<Tscal>(idpsi_on_ch);
        sham::DeviceBuffer<Tscal> &buf_drho_dt    = pdat.get_field_buf_ref<Tscal>(idrho_dt);

        sham::DeviceBuffer<Tvec> &buf_B_on_rho = mpdat.get_field_buf_ref<Tvec>(iB_on_rho_interf);
        sham::DeviceBuffer<Tscal> &buf_psi_on_ch
            = mpdat.get_field_buf_ref<Tscal>(ipsi_on_ch_interf);

        tree::ObjectCache &pcache
            = shambase::get_check_ref(storage.neigh_cache).get_cache(cur_p.id_patch);

        sham::DeviceQueue &q = shamsys::instance::get_compute_scheduler().get_queue();

        const Tscal pmass = solver_config.gpart_mass;

        shamlog_debug_ln("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@", "");
        shamlog_debug_sycl_ln("deriv kernel", "sigma_mhd  :", sigma_mhd);
        shamlog_debug_sycl_ln("deriv kernel", "alpha_B    :", alpha_B);
        shamlog_debug_sycl_ln("deriv kernel", "etaO       :", etaO);
        shamlog_debug_sycl_ln("deriv kernel", "etaH       :", etaH);
        shamlog_debug_sycl_ln("deriv kernel", "etaAD      :", etaAD);
        shamlog_debug_ln("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@", "");

        // optional buffers: J only with nimhd, the eta fields only with per-particle etas, the
        // debug fields only with MHD debug
        OptionalReadBuf<Tvec> opt_J{
            (do_nimhd)
                ? sham::to_opt_ref(storage.MagCurrentJ_ghost.get().get(cur_p.id_patch).get_buf())
                : sham::empty_buf_ref<Tvec>()};

        auto opt_eta = [&](u32 ifield) -> OptionalReadBuf<Tscal> {
            if (eta_fields) {
                return {sham::to_opt_ref(mpdat.get_field_buf_ref<Tscal>(ifield))};
            }
            return {sham::empty_buf_ref<Tscal>()};
        };
        // named: sham::MultiRef binds lvalue references only
        OptionalReadBuf<Tscal> opt_eta_o  = opt_eta(ieta_o_interf);
        OptionalReadBuf<Tscal> opt_eta_h  = opt_eta(ieta_h_interf);
        OptionalReadBuf<Tscal> opt_eta_ad = opt_eta(ieta_ad_interf);

        auto opt_debug_vec = [&](u32 ifield) -> shambase::opt_ref<sham::DeviceBuffer<Tvec>> {
            if (do_MHD_debug) {
                return sham::to_opt_ref(pdat.get_field_buf_ref<Tvec>(ifield));
            }
            return sham::empty_buf_ref<Tvec>();
        };
        auto opt_debug_scal = [&](u32 ifield) -> shambase::opt_ref<sham::DeviceBuffer<Tscal>> {
            if (do_MHD_debug) {
                return sham::to_opt_ref(pdat.get_field_buf_ref<Tscal>(ifield));
            }
            return sham::empty_buf_ref<Tscal>();
        };

        // axyz & du already contain the hydro terms, the MHD terms are added on top
        sham::kernel_call(
            q,
            sham::MultiRef{
                pcache,
                buf_xyz,
                buf_vxyz,
                buf_hpart,
                buf_omega,
                buf_cs,
                buf_pressure,
                buf_B_on_rho,
                buf_psi_on_ch,
                opt_J,
                opt_eta_o,
                opt_eta_h,
                opt_eta_ad},
            sham::MultiRefOpt{
                buf_axyz,
                buf_duint,
                buf_dB_on_rho,
                buf_dpsi_on_ch,
                buf_drho_dt,
                opt_debug_vec(imag_pressure),
                opt_debug_vec(imag_tension),
                opt_debug_vec(igas_pressure),
                opt_debug_vec(itensile_corr),
                opt_debug_scal(ipsi_propag),
                opt_debug_scal(ipsi_diff),
                opt_debug_scal(ipsi_cons),
                opt_debug_scal(iu_mhd)},
            pdat.get_obj_cnt(),
            [pmass,
             sigma_mhd,
             alpha_B,
             mu_0,
             etaO,
             etaH,
             etaAD,
             eta_fields,
             do_nimhd,
             do_MHD_debug](
                u32 id_a,
                auto ploop_ptrs,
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
                Tvec *__restrict mag_pressure, // nullptr if !do_MHD_debug
                Tvec *__restrict mag_tension,  // nullptr if !do_MHD_debug
                Tvec *__restrict gas_pressure, // nullptr if !do_MHD_debug
                Tvec *__restrict tensile_corr, // nullptr if !do_MHD_debug
                Tscal *__restrict psi_propag,  // nullptr if !do_MHD_debug
                Tscal *__restrict psi_diff,    // nullptr if !do_MHD_debug
                Tscal *__restrict psi_cons,    // nullptr if !do_MHD_debug
                Tscal *__restrict u_mhd) {     // nullptr if !do_MHD_debug
                using namespace shamrock::sph;

                tree::ObjectCacheIterator particle_looper(ploop_ptrs);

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
                Tscal psi_a      = psi_on_ch[id_a] * v_shock_a;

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
                    Tscal psi_b      = psi_on_ch[id_b] * v_shock_b;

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
                    psi_propag[id_a]   = psi_propag_term;
                    psi_diff[id_a]     = psi_diff_term;
                    psi_cons[id_a]     = -psi_a / h_a;
                    u_mhd[id_a]        = tmpdU_mhd;
                }

                axyz[id_a] += force_mhd;
                du[id_a] += tmpdU_mhd;
                dB_on_rho[id_a]  = magnetic_eq;
                dpsi_on_ch[id_a] = psi_eq - psi_a / h_a;
                drho_dt[id_a]    = drho_eq;
            });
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

    std::shared_ptr<ComputeDustTtilde<Tvec, SPHKernel>> node_tj
        = std::make_shared<ComputeDustTtilde<Tvec, SPHKernel>>(ndust);
    {
        node_tj->set_edges(
            gpart_mass, part_counts_with_ghost, hpart_refs, s_j_refs, t_j_field, Ttilde_sj_field);
    }
    node_tj->evaluate();

    MonofluidTVA &cfg_monofluid_tva
        = shambase::get_check_ref((std::get_if<MonofluidTVA>(&cfg.current_mode)));

    // the pair gate is independent of the limiter choice; when combined with the smooth limiter
    // it replaces its per-particle xi switch
    const bool use_pair_gate = cfg_monofluid_tva.pair_gate_s_positivity_limiter;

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

    if (DustEvolCoalaCoag<Tscal> *cfg_evol
        = std::get_if<DustEvolCoalaCoag<Tscal>>(&cfg.dust_evol_config)) {

        auto massgrid  = shamrock::solvergraph::IDataEdge<std::vector<Tscal>>::make_shared("", "");
        massgrid->data = cfg_evol->massgrid;

        auto tabflux_coag
            = shamrock::solvergraph::IDataEdge<std::vector<Tscal>>::make_shared("", "");
        tabflux_coag->data = cfg_evol->tabflux_coag;

        auto rhodust_eps  = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("", "");
        rhodust_eps->data = cfg_evol->rhodust_eps;

        auto tau_frac  = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("", "");
        tau_frac->data = cfg_evol->tau_frac;

        auto vfrag_threshold  = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("", "");
        vfrag_threshold->data = cfg_evol->vfrag_threshold;

        auto dt_hydro_edge  = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("", "");
        dt_hydro_edge->data = dt_hydro;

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
            part_counts, rhodust_eps, tau_frac, dt_hydro_edge, S_coag, s_j_refs, ds_j_dt_refs);

        press_grad_node->evaluate();
        delta_v_node->evaluate();
        node->evaluate();

        // here we could compute the sum of S_coag to see if we are fucking up the dust mass
        // conservation

        node_add_source_term->evaluate();
    }

    if (cfg_monofluid_tva.smooth_s_positivity_limiter) {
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
