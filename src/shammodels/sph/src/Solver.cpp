// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file Solver.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief
 */

#include "shambase/assert.hpp"
#include "shambase/exception.hpp"
#include "shambase/logs/loglevels.hpp"
#include "shambase/memory.hpp"
#include "shambase/numeric_limits.hpp"
#include "shambase/overloaded.hpp"
#include "shambase/string.hpp"
#include "shambase/tabulate.hpp"
#include "shambase/time.hpp"
#include "shamalgs/collective/exchanges.hpp"
#include "shamalgs/collective/gather_str.hpp"
#include "shamalgs/collective/reduction.hpp"
#include "shamalgs/reduction.hpp"
#include "shambackends/MemPerfInfos.hpp"
#include "shambackends/details/memoryHandle.hpp"
#include "shambackends/kernel_call.hpp"
#include "shambackends/math.hpp"
#include "shamcomm/logs.hpp"
#include "shamcomm/worldInfo.hpp"
#include "shamcomm/wrapper.hpp"
#include "shammath/sphkernels.hpp"
#include "shammodels/common/modules/AddForceCentralGravPotential.hpp"
#include "shammodels/common/modules/AddForceLenseThirring.hpp"
#include "shammodels/common/modules/AddForcePaczynskiWiita.hpp"
#include "shammodels/common/modules/AddForceShearingBoxInertialPart.hpp"
#include "shammodels/common/modules/AddForceShearingBoxNonInertial.hpp"
#include "shammodels/common/modules/AddForceVelocityDissipation.hpp"
#include "shammodels/common/modules/AddForceVerticalDiscPotential.hpp"
#include "shammodels/common/modules/ComputeGravWave.hpp"
#include "shammodels/common/modules/ForwardEuler.hpp"
#include "shammodels/common/modules/ForwardEulerPositive.hpp"
#include "shammodels/common/timestep_report.hpp"
#include "shammodels/sph/BasicSPHGhosts.hpp"
#include "shammodels/sph/Solver.hpp"
#include "shammodels/sph/SolverConfig.hpp"
#include "shammodels/sph/io/PhantomDump.hpp"
#include "shammodels/sph/math/density.hpp"
#include "shammodels/sph/math/forces.hpp"
#include "shammodels/sph/math/q_ab.hpp"
#include "shammodels/sph/modules/BallabioTsLimiter.hpp"
#include "shammodels/sph/modules/BuildGhostInterfaceIdTable.hpp"
#include "shammodels/sph/modules/BuildTrees.hpp"
#include "shammodels/sph/modules/ComputeCFLCourant.hpp"
#include "shammodels/sph/modules/ComputeCFLDivBCleaning.hpp"
#include "shammodels/sph/modules/ComputeCFLDust1Fluid.hpp"
#include "shammodels/sph/modules/ComputeCFLDustDrift.hpp"
#include "shammodels/sph/modules/ComputeCFLForce.hpp"
#include "shammodels/sph/modules/ComputeCFLNIMHD.hpp"
#include "shammodels/sph/modules/ComputeCFLNIMHDVaryingEta.hpp"
#include "shammodels/sph/modules/ComputeCFLSinkGas.hpp"
#include "shammodels/sph/modules/ComputeCFLSinkSink.hpp"
#include "shammodels/sph/modules/ComputeEos.hpp"
#include "shammodels/sph/modules/ComputeEtaSemiConstant.hpp"
#include "shammodels/sph/modules/ComputeJ.hpp"
#include "shammodels/sph/modules/ComputeLoadBalanceValue.hpp"
#include "shammodels/sph/modules/ComputeLuminosity.hpp"
#include "shammodels/sph/modules/ComputeNeighStats.hpp"
#include "shammodels/sph/modules/ComputeOmega.hpp"
#include "shammodels/sph/modules/ConservativeCheck.hpp"
#include "shammodels/sph/modules/DiffOperator.hpp"
#include "shammodels/sph/modules/DiffOperatorDtDivv.hpp"
#include "shammodels/sph/modules/FindGhostInterfaces.hpp"
#include "shammodels/sph/modules/GetParticlesOutsideSphere.hpp"
#include "shammodels/sph/modules/IterateSmoothingLengthDensity.hpp"
#include "shammodels/sph/modules/IterateSmoothingLengthDensityBisectingNR.hpp"
#include "shammodels/sph/modules/IterateSmoothingLengthDensityNeighLim.hpp"
#include "shammodels/sph/modules/KillParticles.hpp"
#include "shammodels/sph/modules/LoopSmoothingLengthIter.hpp"
#include "shammodels/sph/modules/MonoFluidTVADeltav.hpp"
#include "shammodels/sph/modules/NeighbourCache.hpp"
#include "shammodels/sph/modules/NodeComputePressureGrad.hpp"
#include "shammodels/sph/modules/NodeMonofluidTVADustDensityClamp.hpp"
#include "shammodels/sph/modules/ParticleReordering.hpp"
#include "shammodels/sph/modules/SetDustStoppingTimeConstant.hpp"
#include "shammodels/sph/modules/SetDustStoppingTimeEpstein.hpp"
#include "shammodels/sph/modules/SetWhenMask.hpp"
#include "shammodels/sph/modules/SinkParticlesAccreteQuantities.hpp"
#include "shammodels/sph/modules/SinkParticlesAddSPHForces.hpp"
#include "shammodels/sph/modules/SinkParticlesEvictAccretedParticles.hpp"
#include "shammodels/sph/modules/SinkParticlesFlagAccreteHard.hpp"
#include "shammodels/sph/modules/SinkSelfGravityHost.hpp"
#include "shammodels/sph/modules/SubstepKickExt.hpp"
#include "shammodels/sph/modules/Substepping.hpp"
#include "shammodels/sph/modules/UpdateDerivs.hpp"
#include "shammodels/sph/modules/UpdateViscosity.hpp"
#include "shammodels/sph/modules/io/VTKDump.hpp"
#include "shammodels/sph/modules/self_gravity/SGDirectPlummer.hpp"
#include "shammodels/sph/modules/self_gravity/SGFMMPlummer.hpp"
#include "shammodels/sph/modules/self_gravity/SGMMPlummer.hpp"
#include "shammodels/sph/modules/self_gravity/SGSFMMPlummer.hpp"
#include "shammodels/sph/sink_edges_helper.hpp"
#include "shammodels/sph/solvergraph/NeighCache.hpp"
#include "shammodels/sph/solvergraph/register_constant_set.hpp"
#include "shamphys/mhd.hpp"
#include "shamrock/patch/Patch.hpp"
#include "shamrock/patch/PatchDataLayer.hpp"
#include "shamrock/patch/PatchDataLayerLayout.hpp"
#include "shamrock/scheduler/ComputeField.hpp"
#include "shamrock/scheduler/InterfacesUtility.hpp"
#include "shamrock/scheduler/PatchScheduler.hpp"
#include "shamrock/scheduler/ReattributeDataUtility.hpp"
#include "shamrock/scheduler/SchedulerUtility.hpp"
#include "shamrock/scheduler/SerialPatchTree.hpp"
#include "shamrock/solvergraph/CopyPatchDataField.hpp"
#include "shamrock/solvergraph/CopyPatchDataFieldFromLayer.hpp"
#include "shamrock/solvergraph/DDSharedScalar.hpp"
#include "shamrock/solvergraph/DistributedBuffers.hpp"
#include "shamrock/solvergraph/Field.hpp"
#include "shamrock/solvergraph/FieldRefs.hpp"
#include "shamrock/solvergraph/GetFieldRefFromLayer.hpp"
#include "shamrock/solvergraph/GetObjCntFromLayer.hpp"
#include "shamrock/solvergraph/IFieldRefs.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamrock/solvergraph/NodeXPY.hpp"
#include "shamrock/solvergraph/PatchDataLayerRefs.hpp"
#include "shamrock/solvergraph/PatchtreeFieldEdge.hpp"
#include "shamrock/solvergraph/RankGetter.hpp"
#include "shamrock/solvergraph/ScalarEdge.hpp"
#include "shamrock/solvergraph/ScalarsEdge.hpp"
#include "shamrock/solvergraph/SerialPatchTreeEdge.hpp"
#include "shamrock/solvergraph/SetFieldValue.hpp"
#include "shamsolvergraph/SolverGraph.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamsolvergraph/edge/IDataEdgeSerializable.hpp"
#include "shamsolvergraph/node/ForwardEulerHost.hpp"
#include "shamsolvergraph/node/ForwardEulerHost2Deriv.hpp"
#include "shamsolvergraph/node/NodeFreeAlloc.hpp"
#include "shamsolvergraph/node/NodeMapEdge.hpp"
#include "shamsolvergraph/node/NodeSetEdge.hpp"
#include "shamsolvergraph/node/OperationIf.hpp"
#include "shamsolvergraph/node/OperationSequence.hpp"
#include "shamsolvergraph/node/OperationWhile.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamsys/legacy/log.hpp"
#include "shamsys/system_metrics.hpp"
#include "shamtree/KarrasRadixTreeField.hpp"
#include "shamtree/TreeTraversalCache.hpp"
#include <memory>
#include <stdexcept>
#include <vector>

namespace shambase {

    template<class T>
    std::shared_ptr<T> to_shared(T &&t) {
        return std::make_shared<T>(std::forward<T>(t));
    }
} // namespace shambase

namespace shammodels::sph {

    namespace {
        /// Build the self-gravity solver-graph node selected by self_grav_config
        template<class Tvec>
        std::shared_ptr<shamrock::solvergraph::INode> build_self_gravity_node(
            SelfGravConfig &self_grav_config,
            std::shared_ptr<shamrock::solvergraph::Indexes<u32>> sizes,
            std::shared_ptr<shamrock::solvergraph::IDataEdge<shambase::VecComponent<Tvec>>>
                gpart_mass,
            std::shared_ptr<shamrock::solvergraph::IDataEdge<shambase::VecComponent<Tvec>>>
                constant_G,
            std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> field_xyz,
            std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> field_axyz_ext) {

            using Tscal = shambase::VecComponent<Tvec>;

            Tscal eps_grav = shambase::get_check_ref(
                                 std::get_if<SelfGravConfig::SofteningPlummer>(
                                     &self_grav_config.softening_mode))
                                 .epsilon;

            std::shared_ptr<shamrock::solvergraph::INode> sg_inode;

            if (self_grav_config.is_none()) {
                throw shambase::make_except_with_loc<std::runtime_error>(
                    "How did you get there ?\?\?!!!");
            } else if (self_grav_config.is_direct()) {

                SelfGravConfig::Direct &direct_config = shambase::get_check_ref(
                    std::get_if<SelfGravConfig::Direct>(&self_grav_config.config));

                modules::SGDirectPlummer<Tvec> self_gravity_direct_node(
                    eps_grav, direct_config.reference_mode);
                self_gravity_direct_node.set_edges(
                    sizes, gpart_mass, constant_G, field_xyz, field_axyz_ext);

                sg_inode = shambase::to_shared(std::move(self_gravity_direct_node));

            } else if (self_grav_config.is_mm()) {

                SelfGravConfig::MM &mm_config = shambase::get_check_ref(
                    std::get_if<SelfGravConfig::MM>(&self_grav_config.config));

                auto run_sg_mm = [&](auto mm_order_tag) {
                    constexpr u32 order = decltype(mm_order_tag)::value;
                    modules::SGMMPlummer<Tvec, order> self_gravity_mm_node(
                        eps_grav, mm_config.opening_angle, mm_config.reduction_level);
                    self_gravity_mm_node.set_edges(
                        sizes, gpart_mass, constant_G, field_xyz, field_axyz_ext);
                    sg_inode = shambase::to_shared(std::move(self_gravity_mm_node));
                };

                switch (mm_config.order) {
                case 1 : run_sg_mm(std::integral_constant<u32, 1>{}); break;
                case 2 : run_sg_mm(std::integral_constant<u32, 2>{}); break;
                case 3 : run_sg_mm(std::integral_constant<u32, 3>{}); break;
                case 4 : run_sg_mm(std::integral_constant<u32, 4>{}); break;
                case 5 : run_sg_mm(std::integral_constant<u32, 5>{}); break;
                default: shambase::throw_unimplemented();
                }

            } else if (self_grav_config.is_fmm()) {

                SelfGravConfig::FMM &fmm_config = shambase::get_check_ref(
                    std::get_if<SelfGravConfig::FMM>(&self_grav_config.config));

                auto run_sg_fmm = [&](auto fmm_order_tag) {
                    constexpr u32 order = decltype(fmm_order_tag)::value;
                    modules::SGFMMPlummer<Tvec, order> self_gravity_fmm_node(
                        eps_grav, fmm_config.opening_angle, fmm_config.reduction_level);
                    self_gravity_fmm_node.set_edges(
                        sizes, gpart_mass, constant_G, field_xyz, field_axyz_ext);
                    sg_inode = shambase::to_shared(std::move(self_gravity_fmm_node));
                };

                switch (fmm_config.order) {
                case 1 : run_sg_fmm(std::integral_constant<u32, 1>{}); break;
                case 2 : run_sg_fmm(std::integral_constant<u32, 2>{}); break;
                case 3 : run_sg_fmm(std::integral_constant<u32, 3>{}); break;
                case 4 : run_sg_fmm(std::integral_constant<u32, 4>{}); break;
                case 5 : run_sg_fmm(std::integral_constant<u32, 5>{}); break;
                default: shambase::throw_unimplemented();
                }

            } else if (self_grav_config.is_sfmm()) {

                SelfGravConfig::SFMM &sfmm_config = shambase::get_check_ref(
                    std::get_if<SelfGravConfig::SFMM>(&self_grav_config.config));

                auto run_sg_sfmm = [&](auto sfmm_order_tag) {
                    constexpr u32 order = decltype(sfmm_order_tag)::value;
                    modules::SGSFMMPlummer<Tvec, order> self_gravity_sfmm_node(
                        eps_grav,
                        sfmm_config.opening_angle,
                        sfmm_config.leaf_lowering,
                        sfmm_config.reduction_level);
                    self_gravity_sfmm_node.set_edges(
                        sizes, gpart_mass, constant_G, field_xyz, field_axyz_ext);
                    sg_inode = shambase::to_shared(std::move(self_gravity_sfmm_node));
                };

                switch (sfmm_config.order) {
                case 1 : run_sg_sfmm(std::integral_constant<u32, 1>{}); break;
                case 2 : run_sg_sfmm(std::integral_constant<u32, 2>{}); break;
                case 3 : run_sg_sfmm(std::integral_constant<u32, 3>{}); break;
                case 4 : run_sg_sfmm(std::integral_constant<u32, 4>{}); break;
                case 5 : run_sg_sfmm(std::integral_constant<u32, 5>{}); break;
                default: shambase::throw_unimplemented();
                }

            } else {
                throw shambase::make_except_with_loc<std::runtime_error>(
                    "Self gravity config not supported, current state is : \n"
                    + nlohmann::json{self_grav_config}.dump(4));
            }

            return sg_inode;
        }
    } // namespace

} // namespace shammodels::sph

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::init_solver_graph() {

    PatchScheduler &sched = scheduler();

    auto &sync_data = sched.synchronized_data;

    shamrock::patch::PatchDataLayerLayout &pdl = scheduler().pdl_old();
    bool has_b_field                           = solver_config.has_field_b_on_rho();
    bool has_psi_field                         = solver_config.has_field_psi_on_ch();
    bool has_epsilon_field                     = solver_config.dust_config.has_epsilon_field();
    bool has_deltav_field                      = solver_config.dust_config.has_deltav_field();
    bool has_s_j_field                         = solver_config.dust_config.has_s_j_field();
    bool has_freeze_flag_field                 = solver_config.has_field_freeze_flag();

    using namespace shamrock::solvergraph;

    ////////////////////////////////////////////////////////////////////////////////////////
    // synchronized edges
    ////////////////////////////////////////////////////////////////////////////////////////

    // register a synchronized edge only if missing, as it may have been restored from a dump
    auto ensure_sync_edge
        = [&](const std::string &name, const std::string &tex_symbol, auto init_value) {
              using T = decltype(init_value);
              if (!sync_data.has_edge(name)) {
                  auto edge
                      = sync_data.register_edge(name, IDataEdgeSerializable<T>(name, tex_symbol));
                  edge->data = std::move(init_value);
              }
          };

    ensure_sync_edge("time", "t", Tscal{0});
    ensure_sync_edge("dt", "dt", Tscal{0});
    ensure_sync_edge("cfl_multiplier", "C_{\\rm CFL}", Tscal{1e-2});

    // last cfl dt, plus one edge per cfl type if cfl detail is on
    // (the types must match the ones evaluated in evolve_once)
    ensure_sync_edge(cfl_dt_edge_name, "\\Delta t_{\\rm cfl}", Tscal{0});
    if (solver_config.show_cfl_detail) {
        auto ensure_cfl_detail_edge = [&](const std::string &type, const std::string &tex_type) {
            ensure_sync_edge(
                cfl_dt_detail_edge_prefix + type,
                "\\Delta t_{\\rm cfl, " + tex_type + "}",
                Tscal{0});
        };
        ensure_cfl_detail_edge("courant", "courant");
        ensure_cfl_detail_edge("force", "force");
        if (solver_config.do_nimhd()) {
            ensure_cfl_detail_edge("NIMHD", "NIMHD");
        }
        if (has_psi_field) {
            ensure_cfl_detail_edge("divB_cleaning", "\\nabla \\cdot B\\ cleaning");
        }
        if (has_s_j_field) {
            ensure_cfl_detail_edge("dust1_fluid", "dust\\ 1\\ fluid");
            ensure_cfl_detail_edge("dust_drift", "dust\\ drift");
        }
        // sinks can be added at any time, so this edge is always registered
        ensure_cfl_detail_edge("sink_sink", "sink-sink");
    }

    // sink sink and gas external force timesteps at the end of the last substep, which limit the
    // first substep of the next step (the maximum stands for unset)
    if (solver_config.do_substepping()) {
        ensure_sync_edge(
            "substep_dt_sink_sink", "\\Delta t_{\\rm sink-sink}", shambase::get_max<Tscal>());
        ensure_sync_edge(
            "substep_dt_ext_gas", "\\Delta t_{\\rm ext, gas}", shambase::get_max<Tscal>());
        if (solver_config.show_cfl_detail) {
            ensure_sync_edge(
                cfl_dt_detail_edge_prefix + std::string("max_substeps"),
                "\\Delta t_{\\rm cfl, max\\ substeps}",
                Tscal{0});
        }
    }

    ensure_sync_edge("sink_pos", "\\bf{r}_{\\mathrm{sink}}", std::vector<Tvec>{});
    ensure_sync_edge("sink_vel", "\\bf{v}_{\\mathrm{sink}}", std::vector<Tvec>{});
    ensure_sync_edge("sink_acc_sph", "\\bf{a}_{\\mathrm{sink, sph}}", std::vector<Tvec>{});
    ensure_sync_edge("sink_acc_ext", "\\bf{a}_{\\mathrm{sink, ext}}", std::vector<Tvec>{});
    ensure_sync_edge("sink_mass", "m_{\\mathrm{sink}}", std::vector<Tscal>{});
    ensure_sync_edge("sink_angular_momentum", "\\bf{L}_{\\mathrm{sink}}", std::vector<Tvec>{});
    ensure_sync_edge("sink_accretion_radius", "r_{\\mathrm{accretion}}", std::vector<Tscal>{});
    // per species accreted dust mass, flattened as [i_sink * ndust + j_dust]
    if (has_s_j_field) {
        ensure_sync_edge(
            "sink_accreted_dust_mass", "m_{\\mathrm{sink, acc}, j}", std::vector<Tscal>{});
    }

    ////////////////////////////////////////////////////////////////////////////////////////
    // main solver graph
    ////////////////////////////////////////////////////////////////////////////////////////

    SolverGraph &solver_graph = storage.solver_graph;

    solver_graph.register_edge(
        "scheduler_patchdata", PatchDataLayerRefs("patchdatas", "\\mathbb{U}_{\\rm patch}"));
    solver_graph.register_edge("part_counts", Indexes<u32>("Npart_patch", "N_{\\rm part}_p"));

    solver_graph.register_edge("dt_half", IDataEdge<Tscal>("dt_half", "\\frac{dt}{2}"));
    solver_graph.register_edge("gpart_mass", IDataEdge<Tscal>("m", "m"));

    solver_graph.register_edge("xyz", FieldRefs<Tvec>("xyz", "\\mathbf{r}"));
    solver_graph.register_edge("vxyz", FieldRefs<Tvec>("vxyz", "\\mathbf{v}"));
    solver_graph.register_edge("axyz", FieldRefs<Tvec>("axyz", "\\mathbf{a}"));
    solver_graph.register_edge("uint", FieldRefs<Tscal>("uint", "u_{\\rm int}"));
    solver_graph.register_edge("duint", FieldRefs<Tscal>("duint", "du_{\\rm int}"));
    solver_graph.register_edge("hpart", FieldRefs<Tscal>("hpart", "h_{\\rm part}"));

    if (has_b_field) {
        solver_graph.register_edge("B/rho", FieldRefs<Tvec>("B/rho", "B_{\\rho}"));
        solver_graph.register_edge("dB/rho", FieldRefs<Tvec>("dB/rho", "dB_{\\rho}"));
    }
    if (has_psi_field) {
        solver_graph.register_edge("psi/ch", FieldRefs<Tscal>("psi/ch", "\\psi_{\\rm ch}"));
        solver_graph.register_edge("dpsi/ch", FieldRefs<Tscal>("dpsi/ch", "d\\psi_{\\rm ch}"));
    }
    if (has_epsilon_field) {
        solver_graph.register_edge("epsilon", FieldRefs<Tscal>("epsilon", "\\epsilon"));
        solver_graph.register_edge("dtepsilon", FieldRefs<Tscal>("dtepsilon", "d\\epsilon"));
    }
    if (has_deltav_field) {
        solver_graph.register_edge("deltav", FieldRefs<Tvec>("deltav", "\\Delta v"));
        solver_graph.register_edge("dtdeltav", FieldRefs<Tvec>("dtdeltav", "d\\Delta v"));
    }
    if (has_s_j_field) {
        solver_graph.register_edge("s_j", FieldRefs<Tscal>("s_j", "S_j"));
        solver_graph.register_edge("ds_j_dt", FieldRefs<Tscal>("ds_j_dt", "dS_j/dt"));

        u32 ndust = solver_config.dust_config.get_dust_nvar();
        solver_graph.register_edge("Ts_j", Field<Tscal>(ndust, "Ts_j", "Ts_j"));
    }
    if (has_freeze_flag_field) {
        solver_graph.register_edge("freeze_flag", FieldRefs<u32>("freeze_flag", "f_{\\rm freeze}"));
    }

    {
        auto set_gpart_mass = solver_graph.register_node(
            "set_gpart_mass", NodeSetEdge<IDataEdge<Tscal>>([&](IDataEdge<Tscal> &gpart_mass) {
                gpart_mass.data = solver_config.gpart_mass;
            }));
        shambase::get_check_ref(set_gpart_mass)
            .set_edges(solver_graph.get_edge_ptr<IDataEdge<Tscal>>("gpart_mass"));
    }

    ////////////////////////////////////////////////////////////////////////////////////////
    // attach fields to scheduler
    ////////////////////////////////////////////////////////////////////////////////////////
    {
        std::vector<std::shared_ptr<shamrock::solvergraph::INode>> attach_field_sequence;

        {
            auto set_scheduler_patchdata = solver_graph.register_node(
                "set_scheduler_patchdata",
                NodeSetEdge<PatchDataLayerRefs>([&](PatchDataLayerRefs &scheduler_patchdata) {
                    scheduler_patchdata.free_alloc();
                    scheduler().for_each_patchdata_nonempty(
                        [&](const shamrock::patch::Patch &p,
                            shamrock::patch::PatchDataLayer &pdat) {
                            scheduler_patchdata.patchdatas.add_obj(p.id_patch, std::ref(pdat));
                        });
                }));
            shambase::get_check_ref(set_scheduler_patchdata)
                .set_edges(solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"));
            attach_field_sequence.push_back(set_scheduler_patchdata);
        }

        {
            auto attach_part_counts
                = solver_graph.register_node("attach_part_counts", GetObjCntFromLayer{});
            shambase::get_check_ref(attach_part_counts)
                .set_edges(
                    solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
                    solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"));
            attach_field_sequence.push_back(attach_part_counts);
        }

        {
            auto attach_xyz
                = solver_graph.register_node("attach_xyz", GetFieldRefFromLayer<Tvec>(pdl, "xyz"));
            shambase::get_check_ref(attach_xyz)
                .set_edges(
                    solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
                    solver_graph.get_edge_ptr<FieldRefs<Tvec>>("xyz"));
            attach_field_sequence.push_back(attach_xyz);
        }

        {
            auto attach_vxyz = solver_graph.register_node(
                "attach_vxyz", GetFieldRefFromLayer<Tvec>(pdl, "vxyz"));
            shambase::get_check_ref(attach_vxyz)
                .set_edges(
                    solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
                    solver_graph.get_edge_ptr<FieldRefs<Tvec>>("vxyz"));
            attach_field_sequence.push_back(attach_vxyz);
        }

        {
            auto attach_axyz = solver_graph.register_node(
                "attach_axyz", GetFieldRefFromLayer<Tvec>(pdl, "axyz"));
            shambase::get_check_ref(attach_axyz)
                .set_edges(
                    solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
                    solver_graph.get_edge_ptr<FieldRefs<Tvec>>("axyz"));
            attach_field_sequence.push_back(attach_axyz);
        }

        {
            auto attach_uint = solver_graph.register_node(
                "attach_uint", GetFieldRefFromLayer<Tscal>(pdl, "uint"));
            shambase::get_check_ref(attach_uint)
                .set_edges(
                    solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
                    solver_graph.get_edge_ptr<FieldRefs<Tscal>>("uint"));
            attach_field_sequence.push_back(attach_uint);
        }

        {
            auto attach_duint = solver_graph.register_node(
                "attach_duint", GetFieldRefFromLayer<Tscal>(pdl, "duint"));
            shambase::get_check_ref(attach_duint)
                .set_edges(
                    solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
                    solver_graph.get_edge_ptr<FieldRefs<Tscal>>("duint"));
            attach_field_sequence.push_back(attach_duint);
        }

        {
            auto attach_hpart = solver_graph.register_node(
                "attach_hpart", GetFieldRefFromLayer<Tscal>(pdl, "hpart"));
            shambase::get_check_ref(attach_hpart)
                .set_edges(
                    solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
                    solver_graph.get_edge_ptr<FieldRefs<Tscal>>("hpart"));
            attach_field_sequence.push_back(attach_hpart);
        }

        if (has_b_field) {
            auto attach_B_on_rho = solver_graph.register_node(
                "attach_B_on_rho", GetFieldRefFromLayer<Tvec>(pdl, "B/rho"));
            shambase::get_check_ref(attach_B_on_rho)
                .set_edges(
                    solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
                    solver_graph.get_edge_ptr<FieldRefs<Tvec>>("B/rho"));
            attach_field_sequence.push_back(attach_B_on_rho);
        }

        if (has_b_field) {
            auto attach_dB_on_rho = solver_graph.register_node(
                "attach_dB_on_rho", GetFieldRefFromLayer<Tvec>(pdl, "dB/rho"));
            shambase::get_check_ref(attach_dB_on_rho)
                .set_edges(
                    solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
                    solver_graph.get_edge_ptr<FieldRefs<Tvec>>("dB/rho"));
            attach_field_sequence.push_back(attach_dB_on_rho);
        }

        if (has_psi_field) {
            auto attach_psi_on_ch = solver_graph.register_node(
                "attach_psi_on_ch", GetFieldRefFromLayer<Tscal>(pdl, "psi/ch"));
            shambase::get_check_ref(attach_psi_on_ch)
                .set_edges(
                    solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
                    solver_graph.get_edge_ptr<FieldRefs<Tscal>>("psi/ch"));
            attach_field_sequence.push_back(attach_psi_on_ch);
        }

        if (has_psi_field) {
            auto attach_dpsi_on_ch = solver_graph.register_node(
                "attach_dpsi_on_ch", GetFieldRefFromLayer<Tscal>(pdl, "dpsi/ch"));
            shambase::get_check_ref(attach_dpsi_on_ch)
                .set_edges(
                    solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
                    solver_graph.get_edge_ptr<FieldRefs<Tscal>>("dpsi/ch"));
            attach_field_sequence.push_back(attach_dpsi_on_ch);
        }

        if (has_epsilon_field) {
            auto attach_epsilon = solver_graph.register_node(
                "attach_epsilon", GetFieldRefFromLayer<Tscal>(pdl, "epsilon"));
            shambase::get_check_ref(attach_epsilon)
                .set_edges(
                    solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
                    solver_graph.get_edge_ptr<FieldRefs<Tscal>>("epsilon"));
            attach_field_sequence.push_back(attach_epsilon);
        }

        if (has_epsilon_field) {
            auto attach_dtepsilon = solver_graph.register_node(
                "attach_dtepsilon", GetFieldRefFromLayer<Tscal>(pdl, "dtepsilon"));
            shambase::get_check_ref(attach_dtepsilon)
                .set_edges(
                    solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
                    solver_graph.get_edge_ptr<FieldRefs<Tscal>>("dtepsilon"));
            attach_field_sequence.push_back(attach_dtepsilon);
        }

        if (has_deltav_field) {
            auto attach_deltav = solver_graph.register_node(
                "attach_deltav", GetFieldRefFromLayer<Tvec>(pdl, "deltav"));
            shambase::get_check_ref(attach_deltav)
                .set_edges(
                    solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
                    solver_graph.get_edge_ptr<FieldRefs<Tvec>>("deltav"));
            attach_field_sequence.push_back(attach_deltav);
        }

        if (has_deltav_field) {
            auto attach_dtdeltav = solver_graph.register_node(
                "attach_dtdeltav", GetFieldRefFromLayer<Tvec>(pdl, "dtdeltav"));
            shambase::get_check_ref(attach_dtdeltav)
                .set_edges(
                    solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
                    solver_graph.get_edge_ptr<FieldRefs<Tvec>>("dtdeltav"));
            attach_field_sequence.push_back(attach_dtdeltav);
        }

        if (has_s_j_field) {
            auto attach_s_j
                = solver_graph.register_node("attach_s_j", GetFieldRefFromLayer<Tscal>(pdl, "s_j"));
            shambase::get_check_ref(attach_s_j)
                .set_edges(
                    solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
                    solver_graph.get_edge_ptr<FieldRefs<Tscal>>("s_j"));
            attach_field_sequence.push_back(attach_s_j);
        }

        if (has_s_j_field) {
            auto attach_ds_j_dt = solver_graph.register_node(
                "attach_ds_j_dt", GetFieldRefFromLayer<Tscal>(pdl, "ds_j_dt"));
            shambase::get_check_ref(attach_ds_j_dt)
                .set_edges(
                    solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
                    solver_graph.get_edge_ptr<FieldRefs<Tscal>>("ds_j_dt"));
            attach_field_sequence.push_back(attach_ds_j_dt);
        }
        if (has_freeze_flag_field) {
            auto attach_freeze_flag = solver_graph.register_node(
                "attach_freeze_flag", GetFieldRefFromLayer<u32>(pdl, "freeze_flag"));
            shambase::get_check_ref(attach_freeze_flag)
                .set_edges(
                    solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
                    solver_graph.get_edge_ptr<FieldRefs<u32>>("freeze_flag"));
            attach_field_sequence.push_back(attach_freeze_flag);
        }

        solver_graph.register_node(
            "attach fields to scheduler",
            OperationSequence("attach fields", std::move(attach_field_sequence)));
    }

    ////////////////////////////////////////////////////////////////////////////////////////
    // freeze boundary particles
    ////////////////////////////////////////////////////////////////////////////////////////

    if (has_freeze_flag_field) {
        // Boundary particles (freeze_flag != 0) keep all their evolved quantities: every time
        // derivative is set to zero, so that the leapfrog kicks and the corrector leave them
        // unchanged, while the drift moves them at their constant velocity.
        std::vector<std::shared_ptr<shamrock::solvergraph::INode>> freeze_sequence;

        auto add_freeze_node = [&](const std::string &edge_name, auto zero, u32 nvar) {
            using T   = decltype(zero);
            auto node = solver_graph.register_node(
                "freeze_" + edge_name, modules::SetWhenMask<T>(zero, nvar));
            shambase::get_check_ref(node).set_edges(
                solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                solver_graph.get_edge_ptr<FieldRefs<u32>>("freeze_flag"),
                solver_graph.get_edge_ptr<FieldRefs<T>>(edge_name));
            freeze_sequence.push_back(node);
        };

        add_freeze_node("axyz", Tvec{0, 0, 0}, 1);
        add_freeze_node("duint", Tscal{0}, 1);

        if (has_b_field) {
            add_freeze_node("dB/rho", Tvec{0, 0, 0}, 1);
        }
        if (has_psi_field) {
            add_freeze_node("dpsi/ch", Tscal{0}, 1);
        }

        if (has_epsilon_field) {
            u32 ndust = solver_config.dust_config.get_dust_nvar();
            add_freeze_node("dtepsilon", Tscal{0}, ndust);
        }
        if (has_deltav_field) {
            u32 ndust = solver_config.dust_config.get_dust_nvar();
            add_freeze_node("dtdeltav", Tvec{0, 0, 0}, ndust);
        }
        if (has_s_j_field) {
            u32 ndust = solver_config.dust_config.get_dust_nvar();
            add_freeze_node("ds_j_dt", Tscal{0}, ndust);
        }

        solver_graph.register_node(
            "freeze boundary particles",
            OperationSequence("freeze boundary particles", std::move(freeze_sequence)));
    }

    ////////////////////////////////////////////////////////////////////////////////////////
    // leapfrog predictor
    ////////////////////////////////////////////////////////////////////////////////////////

    {

        auto make_half_step_sequence = [&](std::string prefix) {
            std::vector<std::shared_ptr<shamrock::solvergraph::INode>> half_step_sequence;

            {
                auto half_step_vxyz = solver_graph.register_node(
                    prefix + "_vxyz", shammodels::common::modules::ForwardEuler<Tvec>{});
                shambase::get_check_ref(half_step_vxyz)
                    .set_edges(solver_graph, "dt_half", "axyz", "part_counts", "vxyz");
                half_step_sequence.push_back(half_step_vxyz);
            }

            {
                auto half_step_uint = solver_graph.register_node(
                    prefix + "_uint", shammodels::common::modules::ForwardEuler<Tscal>{});
                shambase::get_check_ref(half_step_uint)
                    .set_edges(
                        solver_graph.get_edge_ptr<IDataEdge<Tscal>>("dt_half"),
                        solver_graph.get_edge_ptr<FieldRefs<Tscal>>("duint"),
                        solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                        solver_graph.get_edge_ptr<FieldRefs<Tscal>>("uint"));
                half_step_sequence.push_back(half_step_uint);
            }

            if (has_b_field) {
                auto half_step_B_on_rho = solver_graph.register_node(
                    prefix + "_B_on_rho", shammodels::common::modules::ForwardEuler<Tvec>{});
                shambase::get_check_ref(half_step_B_on_rho)
                    .set_edges(
                        solver_graph.get_edge_ptr<IDataEdge<Tscal>>("dt_half"),
                        solver_graph.get_edge_ptr<FieldRefs<Tvec>>("dB/rho"),
                        solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                        solver_graph.get_edge_ptr<FieldRefs<Tvec>>("B/rho"));
                half_step_sequence.push_back(half_step_B_on_rho);
            }

            if (has_psi_field) {
                auto half_step_psi_on_ch = solver_graph.register_node(
                    prefix + "_psi_on_ch", shammodels::common::modules::ForwardEuler<Tscal>{});
                shambase::get_check_ref(half_step_psi_on_ch)
                    .set_edges(
                        solver_graph.get_edge_ptr<IDataEdge<Tscal>>("dt_half"),
                        solver_graph.get_edge_ptr<FieldRefs<Tscal>>("dpsi/ch"),
                        solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                        solver_graph.get_edge_ptr<FieldRefs<Tscal>>("psi/ch"));
                half_step_sequence.push_back(half_step_psi_on_ch);
            }

            if (has_epsilon_field) {
                auto half_step_epsilon = solver_graph.register_node(
                    prefix + "_epsilon", shammodels::common::modules::ForwardEuler<Tscal>{});
                shambase::get_check_ref(half_step_epsilon)
                    .set_edges(
                        solver_graph.get_edge_ptr<IDataEdge<Tscal>>("dt_half"),
                        solver_graph.get_edge_ptr<FieldRefs<Tscal>>("dtepsilon"),
                        solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                        solver_graph.get_edge_ptr<FieldRefs<Tscal>>("epsilon"));
                half_step_sequence.push_back(half_step_epsilon);
            }

            if (has_deltav_field) {
                auto half_step_deltav = solver_graph.register_node(
                    prefix + "_deltav", shammodels::common::modules::ForwardEuler<Tvec>{});
                shambase::get_check_ref(half_step_deltav)
                    .set_edges(
                        solver_graph.get_edge_ptr<IDataEdge<Tscal>>("dt_half"),
                        solver_graph.get_edge_ptr<FieldRefs<Tvec>>("dtdeltav"),
                        solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                        solver_graph.get_edge_ptr<FieldRefs<Tvec>>("deltav"));
                half_step_sequence.push_back(half_step_deltav);
            }

            if (has_s_j_field) {
                u32 ndust = solver_config.dust_config.get_dust_nvar();

                auto &cfg = solver_config.dust_config.get_monofluid_tva();

                if (cfg.ensure_s_j_positivity) {
                    auto half_step_s_j = solver_graph.register_node(
                        prefix + "_s_j",
                        shammodels::common::modules::ForwardEulerPositive<Tscal>(ndust));
                    shambase::get_check_ref(half_step_s_j)
                        .set_edges(
                            solver_graph.get_edge_ptr<IDataEdge<Tscal>>("dt_half"),
                            solver_graph.get_edge_ptr<FieldRefs<Tscal>>("ds_j_dt"),
                            solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                            solver_graph.get_edge_ptr<FieldRefs<Tscal>>("s_j"));
                    half_step_sequence.push_back(half_step_s_j);
                } else {
                    auto half_step_s_j = solver_graph.register_node(
                        prefix + "_s_j", shammodels::common::modules::ForwardEuler<Tscal>(ndust));
                    shambase::get_check_ref(half_step_s_j)
                        .set_edges(
                            solver_graph.get_edge_ptr<IDataEdge<Tscal>>("dt_half"),
                            solver_graph.get_edge_ptr<FieldRefs<Tscal>>("ds_j_dt"),
                            solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                            solver_graph.get_edge_ptr<FieldRefs<Tscal>>("s_j"));
                    half_step_sequence.push_back(half_step_s_j);
                }

                if (cfg.should_clamp_dust_density()) {
                    auto hfactd_edge  = IDataEdge<Tscal>::make_shared("hfactd", "hfactd");
                    hfactd_edge->data = Kernel::hfactd;

                    auto clamp_frac_edge
                        = IDataEdge<Tscal>::make_shared("clamp_frac", "clamp_frac");
                    clamp_frac_edge->data = cfg.get_clamp_dust_frac();

                    auto half_step_s_j_density_clamp = solver_graph.register_node(
                        prefix + "_s_j_density_clamp",
                        shammodels::sph::modules::NodeMonofluidTVADustDensityClamp<Tvec>(ndust));
                    shambase::get_check_ref(half_step_s_j_density_clamp)
                        .set_edges(
                            solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                            solver_graph.get_edge_ptr<IDataEdge<Tscal>>("gpart_mass"),
                            hfactd_edge,
                            clamp_frac_edge,
                            solver_graph.get_edge_ptr<FieldRefs<Tscal>>("hpart"),
                            solver_graph.get_edge_ptr<FieldRefs<Tscal>>("s_j"));
                    half_step_sequence.push_back(half_step_s_j_density_clamp);
                }
            }

            return OperationSequence("half step", std::move(half_step_sequence));
        };

        solver_graph.register_node("half_step1", make_half_step_sequence("half_step1"));
        solver_graph.register_node("half_step2", make_half_step_sequence("half_step2"));

        {
            auto full_step_xyz = solver_graph.register_node(
                "full_step_xyz", shammodels::common::modules::ForwardEuler<Tvec>{});
            shambase::get_check_ref(full_step_xyz)
                .set_edges(
                    sync_data.get_edge_ptr<IDataEdge<Tscal>>("dt"),
                    solver_graph.get_edge_ptr<FieldRefs<Tvec>>("vxyz"),
                    solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                    solver_graph.get_edge_ptr<FieldRefs<Tvec>>("xyz"));
        }

        {
            auto leapfrog_predictor = solver_graph.register_node(
                "leapfrog predictor",
                OperationSequence(
                    "leapfrog predictor",
                    {
                        solver_graph.get_node_ptr_base("half_step1"),
                        solver_graph.get_node_ptr_base("full_step_xyz"),
                        solver_graph.get_node_ptr_base("half_step2"),
                    }));
        }
    }

    ////////////////////////////////////////////////////////////////////////////////////////
    // Part killing step
    ////////////////////////////////////////////////////////////////////////////////////////
    bool do_part_killing_step = solver_config.particle_killing.kill_list.size() > 0;

    if (do_part_killing_step) {

        auto patchdatas = solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata");
        auto xyz_edge   = solver_graph.get_edge_ptr<FieldRefs<Tvec>>("xyz");

        auto part_to_remove = solver_graph.register_edge(
            "part_to_remove", DistributedBuffers<u32>("part_to_remove", "part_to_remove"));

        std::vector<std::shared_ptr<shamrock::solvergraph::INode>> part_kill_sequence{};

        {

            auto empty_part_to_remove
                = solver_graph.register_node("empty_part_to_remove", NodeFreeAlloc{});
            shambase::get_check_ref(empty_part_to_remove).set_edges(part_to_remove);
            part_kill_sequence.push_back(empty_part_to_remove);
        }

        using kill_t      = typename ParticleKillingConfig<Tvec>::kill_t;
        using kill_sphere = typename ParticleKillingConfig<Tvec>::Sphere;

        // selectors
        for (kill_t &kill_obj : solver_config.particle_killing.kill_list) {
            if (kill_sphere *kill_info = std::get_if<kill_sphere>(&kill_obj)) {

                modules::GetParticlesOutsideSphere<Tvec> node_selector(
                    kill_info->center, kill_info->radius);
                node_selector.set_edges(xyz_edge, part_to_remove);

                part_kill_sequence.push_back(
                    std::make_shared<decltype(node_selector)>(std::move(node_selector)));
            }
        }

        { // killing
            modules::KillParticles node_killer{};
            node_killer.set_edges(part_to_remove, patchdatas);

            part_kill_sequence.push_back(
                std::make_shared<decltype(node_killer)>(std::move(node_killer)));
        }

        // update part counts and spans since particles have been killed and thus
        // patches can become empty
        part_kill_sequence.push_back(solver_graph.get_node_ptr_base("attach fields to scheduler"));

        solver_graph.register_node(
            "part killing step",
            OperationSequence("part killing step", std::move(part_kill_sequence)));
    }

    {
        auto dt_to_half_dt = solver_graph.register_node(
            "dt_to_half_dt",
            NodeMapEdge<IDataEdge<Tscal>, IDataEdge<Tscal>>{
                [](const IDataEdge<Tscal> &dt, IDataEdge<Tscal> &half_dt) {
                    half_dt.data = dt.data / 2;
                }});
        shambase::get_check_ref(dt_to_half_dt)
            .set_edges(
                sync_data.get_edge_ptr<IDataEdge<Tscal>>("dt"),
                solver_graph.get_edge_ptr<IDataEdge<Tscal>>("dt_half"));
    }

    storage.part_counts
        = std::make_shared<shamrock::solvergraph::Indexes<u32>>("part_counts", "N_{\\rm part}");

    storage.part_counts_with_ghost = std::make_shared<shamrock::solvergraph::Indexes<u32>>(
        "part_counts_with_ghost", "N_{\\rm part, with ghost}");

    storage.patch_rank_owner = std::make_shared<shamrock::solvergraph::RankGetter>(
        [&](u64 patch_id) -> u32 {
            return scheduler().get_patch_rank_owner(patch_id);
        },
        "patch_rank_owner",
        "rank");

    // merged ghost spans
    storage.positions_with_ghosts
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("part_pos", "\\mathbf{r}");
    storage.hpart_with_ghosts
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("h_part", "h");

    storage.neigh_cache
        = std::make_shared<shammodels::sph::solvergraph::NeighCache>("neigh_cache", "neigh");

    storage.omega = std::make_shared<shamrock::solvergraph::Field<Tscal>>(1, "omega", "\\Omega");

    storage.MagCurrentJ
        = std::make_shared<shamrock::solvergraph::Field<Tvec>>(1, "MagCurrentJ", "\\mathbf{J}");

    if (solver_config.has_field_alphaAV()) {
        storage.alpha_av_updated = std::make_shared<shamrock::solvergraph::Field<Tscal>>(
            1, "alpha_av_updated", "\\alpha_{\\rm AV}");
    }

    storage.pressure = std::make_shared<shamrock::solvergraph::Field<Tscal>>(1, "pressure", "P");
    storage.soundspeed
        = std::make_shared<shamrock::solvergraph::Field<Tscal>>(1, "soundspeed", "c_s");

    storage.exchange_gz_alpha
        = std::make_shared<shamrock::solvergraph::ExchangeGhostField<Tscal>>();
    storage.exchange_gz_node
        = std::make_shared<shamrock::solvergraph::ExchangeGhostLayer>(storage.ghost_layout);
    storage.exchange_gz_positions
        = std::make_shared<shamrock::solvergraph::ExchangeGhostLayer>(storage.xyzh_ghost_layout);

    storage.exchange_gz_J = std::make_shared<shamrock::solvergraph::ExchangeGhostField<Tvec>>();

    ////////////////////////////////////////////////////////////////////////////////////////
    // sink accretion
    ////////////////////////////////////////////////////////////////////////////////////////
    {
        solver_graph.register_edge("has_sinks", IDataEdge<bool>("has_sinks", "has_sinks"));

        auto set_has_sinks = solver_graph.register_node(
            "set_has_sinks", NodeSetEdge<IDataEdge<bool>>([&](IDataEdge<bool> &has_sinks_edge) {
                has_sinks_edge.data = has_sinks<Tvec>(sync_data);
            }));
        shambase::get_check_ref(set_has_sinks)
            .set_edges(solver_graph.get_edge_ptr<IDataEdge<bool>>("has_sinks"));

        auto free_xyz = solver_graph.register_node("free_xyz_refs", NodeFreeAlloc{});
        shambase::get_check_ref(free_xyz).set_edges(
            solver_graph.get_edge_ptr<FieldRefs<Tvec>>("xyz"));

        auto free_vxyz = solver_graph.register_node("free_vxyz_refs", NodeFreeAlloc{});
        shambase::get_check_ref(free_vxyz).set_edges(
            solver_graph.get_edge_ptr<FieldRefs<Tvec>>("vxyz"));

        auto free_axyz = solver_graph.register_node("free_axyz_refs", NodeFreeAlloc{});
        shambase::get_check_ref(free_axyz).set_edges(
            solver_graph.get_edge_ptr<FieldRefs<Tvec>>("axyz"));

        // dust fields needed to track the accreted dust mass per species (monofluid TVA only)
        u32 sink_acc_ndust = has_s_j_field ? solver_config.dust_config.get_dust_nvar() : 0;

        std::optional<std::shared_ptr<FieldRefs<Tscal>>> sink_acc_hpart = std::nullopt;
        std::optional<std::shared_ptr<FieldRefs<Tscal>>> sink_acc_s_j   = std::nullopt;

        std::vector<std::shared_ptr<shamrock::solvergraph::INode>> attach_sink_dust_fields{};
        std::vector<std::shared_ptr<shamrock::solvergraph::INode>> free_sink_dust_fields{};

        auto add_sink_dust_field = [&](const std::string &name) {
            auto edge = solver_graph.get_edge_ptr<FieldRefs<Tscal>>(name);
            attach_sink_dust_fields.push_back(solver_graph.get_node_ptr_base("attach_" + name));
            auto free_node
                = solver_graph.register_node("free_" + name + "_refs_sink", NodeFreeAlloc{});
            shambase::get_check_ref(free_node).set_edges(edge);
            free_sink_dust_fields.push_back(free_node);
            return edge;
        };

        if (has_s_j_field) {
            sink_acc_hpart = add_sink_dust_field("hpart");
            sink_acc_s_j   = add_sink_dust_field("s_j");
        }

        // sink synchronized edges, kept around as they are used by several nodes below
        auto sink_positions
            = sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>("sink_pos");
        auto sink_velocities
            = sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>("sink_vel");
        auto sink_accelerations
            = sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>("sink_acc_sph");
        auto sink_angmom = sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>(
            "sink_angular_momentum");
        auto sink_mass
            = sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tscal>>>("sink_mass");
        auto sink_accr_radii = sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tscal>>>(
            "sink_accretion_radius");
        // only registered with monofluid TVA dust (see synchronized edges above)
        std::optional<std::shared_ptr<IDataEdgeSerializable<std::vector<Tscal>>>>
            sink_accreted_dust_mass = std::nullopt;
        if (sink_acc_ndust > 0) {
            sink_accreted_dust_mass
                = sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tscal>>>(
                    "sink_accreted_dust_mass");
        }

        solver_graph.register_edge(
            "sink_accretion_table", Field<u32>(1, "sink_accretion_table", "\\mathrm{acc}"));

        auto flag_node = solver_graph.register_node(
            "flag_accrete_hard", modules::SinkParticlesFlagAccreteHard<Tvec>{});
        shambase::get_check_ref(flag_node).set_edges(
            solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
            solver_graph.get_edge_ptr<FieldRefs<Tvec>>("xyz"),
            sink_positions,
            sink_accr_radii,
            solver_graph.get_edge_ptr<Field<u32>>("sink_accretion_table"));

        auto qty_node = solver_graph.register_node(
            "accrete_quantities",
            modules::SinkParticlesAccreteQuantities<Tvec>{sink_acc_ndust, Kernel::hfactd});
        shambase::get_check_ref(qty_node).set_edges(
            solver_graph.get_edge_ptr<IDataEdge<Tscal>>("gpart_mass"),
            sync_data.get_edge_ptr<IDataEdge<Tscal>>("dt"),
            solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
            solver_graph.get_edge_ptr<FieldRefs<Tvec>>("xyz"),
            solver_graph.get_edge_ptr<FieldRefs<Tvec>>("vxyz"),
            solver_graph.get_edge_ptr<FieldRefs<Tvec>>("axyz"),
            sink_acc_hpart,
            sink_acc_s_j,
            solver_graph.get_edge_ptr<Field<u32>>("sink_accretion_table"),
            sink_positions,
            sink_velocities,
            sink_accelerations,
            sink_angmom,
            sink_mass,
            sink_accreted_dust_mass);

        auto evict_node = solver_graph.register_node(
            "evict_accreted_particles", modules::SinkParticlesEvictAccretedParticles<Tvec>{});
        shambase::get_check_ref(evict_node)
            .set_edges(
                solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                solver_graph.get_edge_ptr<Field<u32>>("sink_accretion_table"),
                solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"));

        // the "time_step" sequence (set_gpart_mass, attach fields to scheduler, ...)
        // has not run yet at this stage of the timestep
        std::vector<std::shared_ptr<shamrock::solvergraph::INode>> accretion_sequence{
            solver_graph.get_node_ptr_base("set_gpart_mass"),
            solver_graph.get_node_ptr_base("set_scheduler_patchdata"),
            solver_graph.get_node_ptr_base("attach_part_counts"),
            solver_graph.get_node_ptr_base("attach_xyz"),
            solver_graph.get_node_ptr_base("attach_vxyz"),
            solver_graph.get_node_ptr_base("attach_axyz"),
        };
        accretion_sequence.insert(
            accretion_sequence.end(),
            attach_sink_dust_fields.begin(),
            attach_sink_dust_fields.end());

        // Actually perform the accretion
        accretion_sequence.push_back(flag_node);
        accretion_sequence.push_back(qty_node);
        accretion_sequence.push_back(evict_node);

        // free the refs since the particle counts may have changed
        accretion_sequence.push_back(free_xyz);
        accretion_sequence.push_back(free_vxyz);
        accretion_sequence.push_back(free_axyz);
        accretion_sequence.insert(
            accretion_sequence.end(), free_sink_dust_fields.begin(), free_sink_dust_fields.end());

        auto accretion_body = solver_graph.register_node(
            "sink accretion body",
            OperationSequence("sink accretion body", std::move(accretion_sequence)));

        // skip the accretion entirely when there are no sinks
        auto if_has_sinks = solver_graph.register_node(
            "if_has_sinks", OperationIf("if_has_sinks", accretion_body));
        shambase::get_check_ref(if_has_sinks)
            .set_edges(solver_graph.get_edge_ptr<IDataEdge<bool>>("has_sinks"));

        // register the actual node that will be used
        solver_graph.register_node(
            "sink accretion",
            OperationSequence(
                "sink accretion",
                {
                    set_has_sinks,
                    if_has_sinks,
                }));
    }

    ////////////////////////////////////////////////////////////////////////////////////////
    // sink ext force (pairwise self-gravity between sink particles)
    ////////////////////////////////////////////////////////////////////////////////////////
    {
        solver_graph.register_edge("sink_ext_force_G", IDataEdge<Tscal>("G", "G"));
        solver_graph.register_edge(
            "sink_ext_force_epsilon", IDataEdge<Tscal>("epsilon_grav_sink", "\\epsilon"));

        auto set_G = solver_graph.register_node(
            "set_sink_ext_force_G", NodeSetEdge<IDataEdge<Tscal>>([&](IDataEdge<Tscal> &g_edge) {
                g_edge.data = solver_config.get_constant_G();
            }));
        shambase::get_check_ref(set_G).set_edges(
            solver_graph.get_edge_ptr<IDataEdge<Tscal>>("sink_ext_force_G"));

        auto set_epsilon = solver_graph.register_node(
            "set_sink_ext_force_epsilon",
            NodeSetEdge<IDataEdge<Tscal>>([&](IDataEdge<Tscal> &epsilon_edge) {
                epsilon_edge.data = 1e-9;
            }));
        shambase::get_check_ref(set_epsilon)
            .set_edges(solver_graph.get_edge_ptr<IDataEdge<Tscal>>("sink_ext_force_epsilon"));

        auto reset_acc_ext = solver_graph.register_node(
            "reset_sink_acc_ext",
            NodeSetEdge<IDataEdgeSerializable<std::vector<Tvec>>>(
                [](IDataEdgeSerializable<std::vector<Tvec>> &acc_ext) {
                    for (Tvec &a : acc_ext.data) {
                        a = Tvec{};
                    }
                }));
        shambase::get_check_ref(reset_acc_ext)
            .set_edges(
                sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>("sink_acc_ext"));

        auto self_gravity
            = solver_graph.register_node("sink_self_gravity", modules::SinkSelfGravityHost<Tvec>{});
        shambase::get_check_ref(self_gravity)
            .set_edges(
                solver_graph.get_edge_ptr<IDataEdge<Tscal>>("sink_ext_force_G"),
                solver_graph.get_edge_ptr<IDataEdge<Tscal>>("sink_ext_force_epsilon"),
                sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>("sink_pos"),
                sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tscal>>>("sink_mass"),
                sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>("sink_acc_ext"));

        auto ext_force_body = solver_graph.register_node(
            "sink_ext_force_body",
            OperationSequence(
                "sink ext force body",
                {
                    set_G,
                    set_epsilon,
                    reset_acc_ext,
                    self_gravity,
                }));

        // register the actual node that will be used, gated on the same "has_sinks" edge
        // maintained by the "sink accretion" section above
        auto sink_ext_force = solver_graph.register_node(
            "sink ext force", OperationIf("sink ext force", ext_force_body));
        shambase::get_check_ref(sink_ext_force)
            .set_edges(solver_graph.get_edge_ptr<IDataEdge<bool>>("has_sinks"));
    }

    ////////////////////////////////////////////////////////////////////////////////////////
    // sink predictor step (leapfrog kick-drift of the sink particles themselves)
    ////////////////////////////////////////////////////////////////////////////////////////
    {
        solver_graph.register_edge(
            "sink_predictor_dt_half", IDataEdge<Tscal>("dt_half", "\\frac{dt}{2}"));

        auto sink_predictor_dt_to_half_dt = solver_graph.register_node(
            "sink_predictor_dt_to_half_dt",
            NodeMapEdge<IDataEdge<Tscal>, IDataEdge<Tscal>>{
                [](const IDataEdge<Tscal> &dt, IDataEdge<Tscal> &half_dt) {
                    half_dt.data = dt.data / 2;
                }});
        shambase::get_check_ref(sink_predictor_dt_to_half_dt)
            .set_edges(
                sync_data.get_edge_ptr<IDataEdge<Tscal>>("dt"),
                solver_graph.get_edge_ptr<IDataEdge<Tscal>>("sink_predictor_dt_half"));

        auto sink_predictor_vel_update = solver_graph.register_node(
            "sink_predictor_vel_update", ForwardEulerHost2Deriv<Tvec, Tscal>{});
        shambase::get_check_ref(sink_predictor_vel_update)
            .set_edges(
                solver_graph.get_edge_ptr<IDataEdge<Tscal>>("sink_predictor_dt_half"),
                sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>("sink_acc_sph"),
                sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>("sink_acc_ext"),
                sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>("sink_vel"));

        auto sink_predictor_pos_update = solver_graph.register_node(
            "sink_predictor_pos_update", ForwardEulerHost<Tvec, Tscal>{});
        shambase::get_check_ref(sink_predictor_pos_update)
            .set_edges(
                sync_data.get_edge_ptr<IDataEdge<Tscal>>("dt"),
                sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>("sink_vel"),
                sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>("sink_pos"));

        auto sink_predictor_body = solver_graph.register_node(
            "sink_predictor_body",
            OperationSequence(
                "sink predictor body",
                {
                    // recompute the sink self-gravity at the current (pre-predictor) sink
                    // positions before using it to kick the sink velocities
                    solver_graph.get_node_ptr_base("sink ext force"),
                    sink_predictor_dt_to_half_dt,
                    sink_predictor_vel_update,
                    sink_predictor_pos_update,
                }));

        // register the actual node that will be used, gated on the same "has_sinks" edge
        // maintained by the "sink accretion" section above
        auto sink_predictor = solver_graph.register_node(
            "sink predictor", OperationIf("sink predictor", sink_predictor_body));
        shambase::get_check_ref(sink_predictor)
            .set_edges(solver_graph.get_edge_ptr<IDataEdge<bool>>("has_sinks"));
    }

    ////////////////////////////////////////////////////////////////////////////////////////
    // sink corrector step (leapfrog kick of the sink particles themselves)
    ////////////////////////////////////////////////////////////////////////////////////////
    {
        auto sink_corrector_vel_update = solver_graph.register_node(
            "sink_corrector_vel_update", ForwardEulerHost2Deriv<Tvec, Tscal>{});
        shambase::get_check_ref(sink_corrector_vel_update)
            .set_edges(
                solver_graph.get_edge_ptr<IDataEdge<Tscal>>("dt_half"),
                sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>("sink_acc_sph"),
                sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>("sink_acc_ext"),
                sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>("sink_vel"));

        // register the actual node that will be used, gated on the same "has_sinks" edge
        // maintained by the "sink accretion" section above
        auto sink_corrector = solver_graph.register_node(
            "sink corrector", OperationIf("sink corrector", sink_corrector_vel_update));
        shambase::get_check_ref(sink_corrector)
            .set_edges(solver_graph.get_edge_ptr<IDataEdge<bool>>("has_sinks"));
    }

    ////////////////////////////////////////////////////////////////////////////////////////
    // sink <-> SPH particles gravitational interaction
    ////////////////////////////////////////////////////////////////////////////////////////
    init_sink_sph_forces_graph();

    ////////////////////////////////////////////////////////////////////////////////////////
    // external forces
    ////////////////////////////////////////////////////////////////////////////////////////
    init_ext_forces_indep_v_graph();
    init_add_ext_forces_graph();

    ////////////////////////////////////////////////////////////////////////////////////////
    // external force (point mass) accretion
    ////////////////////////////////////////////////////////////////////////////////////////
    {
        using EF_PointMass     = typename Config::ExtForceConfig::PointMass;
        using EF_PN_PW         = typename Config::ExtForceConfig::PN_PW;
        using EF_LenseThirring = typename Config::ExtForceConfig::LenseThirring;

        // Collect the accretion centers and radii of every external force able to accrete.
        // This is re-done at every timestep, hence a lambda rather than a one shot list.
        auto collect_accretors = [&]() {
            std::vector<Tvec> positions{};
            std::vector<Tscal> radii{};
            for (auto &var_force : solver_config.ext_force_config.ext_forces) {
                if (EF_PointMass *ext_force = std::get_if<EF_PointMass>(&var_force.val)) {
                    positions.push_back(ext_force->central_pos);
                    radii.push_back(ext_force->Racc);
                } else if (EF_PN_PW *ext_force = std::get_if<EF_PN_PW>(&var_force.val)) {
                    positions.push_back(ext_force->central_pos);
                    radii.push_back(ext_force->Racc);
                } else if (
                    EF_LenseThirring *ext_force = std::get_if<EF_LenseThirring>(&var_force.val)) {
                    positions.push_back(ext_force->central_pos);
                    radii.push_back(ext_force->Racc);
                }
            }
            return std::pair{std::move(positions), std::move(radii)};
        };

        solver_graph.register_edge(
            "ext_force_accretion_pos",
            IDataEdge<std::vector<Tvec>>("ext_force_accretion_pos", "\\mathbf{r}_{\\rm acc, ext}"));
        solver_graph.register_edge(
            "ext_force_accretion_racc",
            IDataEdge<std::vector<Tscal>>("ext_force_accretion_racc", "R_{\\rm acc, ext}"));
        solver_graph.register_edge(
            "ext_force_accretion_table",
            Field<u32>(1, "ext_force_accretion_table", "\\mathrm{acc}"));
        solver_graph.register_edge(
            "has_ext_force_accretion",
            IDataEdge<bool>("has_ext_force_accretion", "\\rm has\\_ext\\_force\\_accretion"));

        auto set_accretion_pos = solver_graph.register_node(
            "set_ext_force_accretion_pos",
            NodeSetEdge<IDataEdge<std::vector<Tvec>>>(
                [collect_accretors](IDataEdge<std::vector<Tvec>> &accretion_pos) {
                    accretion_pos.data = std::get<0>(collect_accretors());
                }));
        shambase::get_check_ref(set_accretion_pos)
            .set_edges(
                solver_graph.get_edge_ptr<IDataEdge<std::vector<Tvec>>>("ext_force_accretion_pos"));

        auto set_accretion_racc = solver_graph.register_node(
            "set_ext_force_accretion_racc",
            NodeSetEdge<IDataEdge<std::vector<Tscal>>>(
                [collect_accretors](IDataEdge<std::vector<Tscal>> &accretion_racc) {
                    accretion_racc.data = std::get<1>(collect_accretors());
                }));
        shambase::get_check_ref(set_accretion_racc)
            .set_edges(solver_graph.get_edge_ptr<IDataEdge<std::vector<Tscal>>>(
                "ext_force_accretion_racc"));

        auto set_has_accretion = solver_graph.register_node(
            "set_has_ext_force_accretion",
            NodeMapEdge<IDataEdge<std::vector<Tvec>>, IDataEdge<bool>>{
                [](const IDataEdge<std::vector<Tvec>> &accretion_pos,
                   IDataEdge<bool> &has_ext_force_accretion) {
                    has_ext_force_accretion.data = !accretion_pos.data.empty();
                }});
        shambase::get_check_ref(set_has_accretion)
            .set_edges(
                solver_graph.get_edge_ptr<IDataEdge<std::vector<Tvec>>>("ext_force_accretion_pos"),
                solver_graph.get_edge_ptr<IDataEdge<bool>>("has_ext_force_accretion"));

        // reuse the sink accretion nodes, without the quantity accretion step since external
        // forces have no dynamical state to conserve onto
        auto flag_node = solver_graph.register_node(
            "ext_force_flag_accrete_hard", modules::SinkParticlesFlagAccreteHard<Tvec>{});
        shambase::get_check_ref(flag_node).set_edges(
            solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
            solver_graph.get_edge_ptr<FieldRefs<Tvec>>("xyz"),
            solver_graph.get_edge_ptr<IDataEdge<std::vector<Tvec>>>("ext_force_accretion_pos"),
            solver_graph.get_edge_ptr<IDataEdge<std::vector<Tscal>>>("ext_force_accretion_racc"),
            solver_graph.get_edge_ptr<Field<u32>>("ext_force_accretion_table"));

        auto evict_node = solver_graph.register_node(
            "ext_force_evict_accreted", modules::SinkParticlesEvictAccretedParticles<Tvec>{});
        shambase::get_check_ref(evict_node)
            .set_edges(
                solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                solver_graph.get_edge_ptr<Field<u32>>("ext_force_accretion_table"),
                solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"));

        auto accretion_body = solver_graph.register_node(
            "ext_force_accretion_body",
            OperationSequence(
                "ext force accretion",
                {
                    // the "time_step" sequence (attach fields to scheduler, ...) has not run
                    // yet at this stage of the timestep
                    solver_graph.get_node_ptr_base("set_scheduler_patchdata"),
                    solver_graph.get_node_ptr_base("attach_part_counts"),
                    solver_graph.get_node_ptr_base("attach_xyz"),
                    // Actually perform the accretion
                    flag_node,
                    evict_node,
                    // free the refs since the particle counts may have changed
                    solver_graph.get_node_ptr_base("free_xyz_refs"),
                }));

        auto if_has_accretion = solver_graph.register_node(
            "if_has_ext_force_accretion",
            OperationIf("if_has_ext_force_accretion", accretion_body));
        shambase::get_check_ref(if_has_accretion)
            .set_edges(solver_graph.get_edge_ptr<IDataEdge<bool>>("has_ext_force_accretion"));

        // register the actual node that will be used
        solver_graph.register_node(
            "point mass accretion",
            OperationSequence(
                "point mass accretion",
                {
                    set_accretion_pos,
                    set_accretion_racc,
                    set_has_accretion,
                    if_has_accretion,
                }));
    }

    ////////////////////////////////////////////////////////////////////////////////////////
    // leapfrog predictor with substepping of the external forces (RESPA)
    ////////////////////////////////////////////////////////////////////////////////////////
    // Liptai & Price (2019) hybrid leapfrog (Sec. 6.3, eqs. 78-85) in the Newtonian limit: the
    // slow accelerations (axyz: SPH and self gravity) kick over the SPH half steps (eqs. 78 and
    // 84), all the external forces are integrated with kick drift kick substeps in between. As in
    // Phantom, the length of the substeps is updated after every one of them (the number of
    // substeps m is fixed in the paper), see SubstepComputeDt.
    // In the substeps, the velocity independent ones and the sink gravity are held by axyz_ext,
    // while the velocity dependent ones are applied by the kicks themselves, implicitly in the
    // first kick (eq. 79) and explicitly in the second one (eq. 83), see SubstepKickExt. As in
    // Phantom, the external force timestep (eq. 95) only uses the velocity independent ones, but it
    // is also limited by the velocity dissipation (dt_ext <= C_force / eta).
    //
    // the sinks only feel fast accelerations
    // (sink <-> gas and sink <-> sink gravity): they are kicked and drifted in the substeps with
    // the gas, and the accretion is done at the end of every substep, when gas and sinks are
    // synchronised. The sink predictor and corrector are then not used.
    //
    // axyz_ext only holds the velocity independent fast accelerations, which are not added to
    // axyz in the corrector.
    // Without self gravity they are kept after the step, as without substepping, and reused by
    // the next one with free boundaries (see keep_substep_fast_forces and
    // reuse_substep_fast_forces). With self gravity, evolve_once resets axyz_ext after the
    // substeps and self gravity is then added to it for the corrector.
    if (solver_config.do_substepping()) {

        auto substep_count  = solver_graph.register_edge("substep_count", IDataEdge<u32>("m", "m"));
        substep_count->data = 1;
        auto substep_dt     = solver_graph.register_edge(
            "substep_dt", IDataEdge<Tscal>("dt_ext", "\\Delta t_{\\rm ext}"));
        auto substep_dt_half = solver_graph.register_edge(
            "substep_dt_half", IDataEdge<Tscal>("dt_ext_half", "\\frac{\\Delta t_{\\rm ext}}{2}"));
        auto substep_time_left = solver_graph.register_edge(
            "substep_time_left", IDataEdge<Tscal>("time_left", "t_{\\rm left}"));
        auto substep_continue = solver_graph.register_edge(
            "substep_continue", IDataEdge<bool>("continue", "\\mathrm{continue}"));
        auto substep_C_force = solver_graph.register_edge(
            "substep_C_force", IDataEdge<Tscal>("C_force", "C_{\\rm force}"));

        // same force CFL coefficient as the SPH timestep
        auto set_C_force = solver_graph.register_node(
            "substep_set_C_force",
            NodeMapEdge<IDataEdge<Tscal>, IDataEdge<Tscal>>{
                [&](const IDataEdge<Tscal> &cfl_multiplier, IDataEdge<Tscal> &C_force) {
                    C_force.data = solver_config.cfl_config.cfl_force * cfl_multiplier.data;
                }});
        shambase::get_check_ref(set_C_force)
            .set_edges(sync_data.get_edge_ptr<IDataEdge<Tscal>>("cfl_multiplier"), substep_C_force);

        // sink synchronized edges
        using SinkVecEdge  = IDataEdgeSerializable<std::vector<Tvec>>;
        using SinkScalEdge = IDataEdgeSerializable<std::vector<Tscal>>;
        auto has_sinks     = solver_graph.get_edge_ptr<IDataEdge<bool>>("has_sinks");
        auto sink_pos      = sync_data.get_edge_ptr<SinkVecEdge>("sink_pos");
        auto sink_vel      = sync_data.get_edge_ptr<SinkVecEdge>("sink_vel");
        auto sink_acc_sph  = sync_data.get_edge_ptr<SinkVecEdge>("sink_acc_sph");
        auto sink_acc_ext  = sync_data.get_edge_ptr<SinkVecEdge>("sink_acc_ext");
        auto sink_mass     = sync_data.get_edge_ptr<SinkScalEdge>("sink_mass");

        // the velocity dependent external forces (shearing box excluded by check_config)
        modules::LinearVelocityDependentForces<Tvec> vdep_forces{};
        bool has_vdep_forces = false;
        for (auto &var_force : solver_config.ext_force_config.ext_forces) {
            using EF = typename Config::ExtForceConfig;
            if (auto *ext_force = std::get_if<typename EF::LenseThirring>(&var_force.val)) {
                // as in AddForceLenseThirring, with the central object at rest
                Tscal G  = solver_config.get_constant_G();
                Tscal c  = solver_config.get_constant_c();
                Tscal GM = ext_force->central_mass * G;
                vdep_forces.add_lense_thirring(
                    ext_force->central_pos,
                    shammodels::common::modules::lense_thirring_spin(
                        GM, c, ext_force->a_spin, ext_force->dir_spin));
                has_vdep_forces = true;
            } else if (
                auto *ext_force = std::get_if<typename EF::VelocityDissipation>(&var_force.val)) {
                vdep_forces.eta += ext_force->eta;
                has_vdep_forces = true;
            }
        }

        // eq. 95 for the gas with the fast accelerations at the end of each substep, stored in a
        // synchronized edge: the end of step timestep, the next step and a restart then see the
        // same value
        auto substep_dt_ext_gas  = sync_data.get_edge_ptr<IDataEdge<Tscal>>("substep_dt_ext_gas");
        auto substep_dt_ext_part = solver_graph.register_edge(
            "substep_dt_ext_part", Field<Tscal>(1, "dt_ext_part", "\\Delta t_{{\\rm ext}, a}"));

        auto reset_dt_ext_part = solver_graph.register_node(
            "substep_reset_dt_ext_part", SetFieldValue<Tscal>{1, shambase::get_infty<Tscal>()});
        shambase::get_check_ref(reset_dt_ext_part)
            .set_edges(solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"), substep_dt_ext_part);

        auto compute_dt_ext_part
            = solver_graph.register_node("substep_compute_dt_ext_part", ComputeCFLForce<Tvec>{});
        shambase::get_check_ref(compute_dt_ext_part)
            .set_edges(
                solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                substep_C_force,
                solver_graph.get_edge_ptr<FieldRefs<Tscal>>("hpart"),
                solver_graph.get_edge_ptr<FieldRefs<Tvec>>("axyz_ext"),
                substep_dt_ext_part);

        // the velocity dissipation is not in eq. 95: without its own limit, a half kick is longer
        // than the damping time 1/eta and the explicit one changes the sign of the velocity
        auto limit_dt_ext_dissipation = solver_graph.register_node(
            "substep_limit_dt_ext_dissipation",
            NodeMapEdge<IDataEdge<Tscal>, IDataEdge<Tscal>>{
                [eta
                 = vdep_forces.eta](const IDataEdge<Tscal> &C_force, IDataEdge<Tscal> &dt_ext_gas) {
                    if (eta > 0) {
                        dt_ext_gas.data = sham::min(dt_ext_gas.data, C_force.data / eta);
                    }
                }});
        shambase::get_check_ref(limit_dt_ext_dissipation)
            .set_edges(substep_C_force, substep_dt_ext_gas);

        // global minimum (exact: deterministic), capped to the maximum to be stored in dumps
        auto reduce_dt_ext_gas = solver_graph.register_node(
            "substep_reduce_dt_ext_gas",
            NodeMapEdge<Field<Tscal>, IDataEdge<Tscal>>{
                [](const Field<Tscal> &dt_ext_part, IDataEdge<Tscal> &dt_ext_gas) {
                    dt_ext_gas.data = sham::min(
                        shamalgs::collective::allreduce_min(
                            dt_ext_part.get_native().compute_rank_min()),
                        shambase::get_max<Tscal>());
                }});
        shambase::get_check_ref(reduce_dt_ext_gas)
            .set_edges(substep_dt_ext_part, substep_dt_ext_gas);

        // sink <-> sink timestep, also capped to the maximum (a single sink has no limit)
        auto substep_dt_sink_sink
            = sync_data.get_edge_ptr<IDataEdge<Tscal>>("substep_dt_sink_sink");
        auto substep_eta_phi = solver_graph.register_edge(
            "substep_eta_phi", IDataEdge<Tscal>("eta_phi", "\\eta_{\\phi}"));

        auto set_eta_phi = solver_graph.register_node(
            "substep_set_eta_phi", NodeSetEdge<IDataEdge<Tscal>>([&](IDataEdge<Tscal> &eta_phi) {
                eta_phi.data = solver_config.cfl_config.eta_sink;
            }));
        shambase::get_check_ref(set_eta_phi).set_edges(substep_eta_phi);

        // sink <-> gas timestep: eq. 95 alone is looser than Phantom's close to a sink, where h is
        // not small compared to the distance to the sink
        auto compute_dt_sink_gas = solver_graph.register_node(
            "substep_compute_dt_sink_gas", modules::ComputeCFLSinkGas<Tvec>{});
        shambase::get_check_ref(compute_dt_sink_gas)
            .set_edges(
                solver_graph.get_edge_ptr<IDataEdge<Tscal>>("sink_ext_force_G"),
                substep_C_force,
                substep_eta_phi,
                solver_graph.get_edge_ptr<IDataEdge<Tscal>>("gpart_mass"),
                solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                solver_graph.get_edge_ptr<FieldRefs<Tvec>>("xyz"),
                sink_pos,
                sink_mass,
                sync_data.get_edge_ptr<SinkScalEdge>("sink_accretion_radius"),
                substep_dt_ext_part);

        auto if_compute_dt_sink_gas = solver_graph.register_node(
            "if_substep_compute_dt_sink_gas",
            OperationIf("if_substep_compute_dt_sink_gas", compute_dt_sink_gas));
        shambase::get_check_ref(if_compute_dt_sink_gas).set_edges(has_sinks);

        auto compute_dt_sink_sink = solver_graph.register_node(
            "substep_compute_dt_sink_sink", ComputeCFLSinkSink<Tvec>{});
        shambase::get_check_ref(compute_dt_sink_sink)
            .set_edges(
                solver_graph.get_edge_ptr<IDataEdge<Tscal>>("sink_ext_force_G"),
                substep_C_force,
                substep_eta_phi,
                sink_pos,
                sink_mass,
                sink_acc_ext,
                substep_dt_sink_sink);

        auto cap_dt_sink_sink = solver_graph.register_node(
            "substep_cap_dt_sink_sink",
            NodeSetEdge<IDataEdge<Tscal>>([](IDataEdge<Tscal> &dt_sink_sink) {
                dt_sink_sink.data = sham::min(dt_sink_sink.data, shambase::get_max<Tscal>());
            }));
        shambase::get_check_ref(cap_dt_sink_sink).set_edges(substep_dt_sink_sink);

        auto if_compute_dt_sink_sink = solver_graph.register_node(
            "if_substep_compute_dt_sink_sink",
            OperationIf(
                "if_substep_compute_dt_sink_sink",
                solver_graph.register_node(
                    "substep_compute_dt_sink_sink_body",
                    OperationSequence(
                        "substep compute dt sink sink",
                        {compute_dt_sink_sink, cap_dt_sink_sink}))));
        shambase::get_check_ref(if_compute_dt_sink_sink).set_edges(has_sinks);

        auto compute_dt_ext_cfl = solver_graph.register_node(
            "substep_compute_dt_ext_cfl",
            OperationSequence(
                "substep compute dt ext",
                {set_C_force,
                 set_eta_phi,
                 reset_dt_ext_part,
                 compute_dt_ext_part,
                 if_compute_dt_sink_gas,
                 reduce_dt_ext_gas,
                 limit_dt_ext_dissipation,
                 if_compute_dt_sink_sink}));

        // without a value from the previous step (first step, restart from a dump without
        // substepping), compute it at the beginning of the step
        auto substep_dt_ext_gas_unset = solver_graph.register_edge(
            "substep_dt_ext_gas_unset",
            IDataEdge<bool>("dt_ext_gas_unset", "\\mathrm{unset}(\\Delta t_{\\rm ext, gas})"));
        auto set_dt_ext_gas_unset = solver_graph.register_node(
            "substep_set_dt_ext_gas_unset",
            NodeMapEdge<IDataEdge<Tscal>, IDataEdge<bool>>{
                [](const IDataEdge<Tscal> &dt_ext_gas, IDataEdge<bool> &unset) {
                    unset.data = dt_ext_gas.data == shambase::get_max<Tscal>();
                }});
        shambase::get_check_ref(set_dt_ext_gas_unset)
            .set_edges(substep_dt_ext_gas, substep_dt_ext_gas_unset);
        auto if_dt_ext_gas_unset = solver_graph.register_node(
            "if_substep_dt_ext_gas_unset",
            OperationIf("if_substep_dt_ext_gas_unset", compute_dt_ext_cfl));
        shambase::get_check_ref(if_dt_ext_gas_unset).set_edges(substep_dt_ext_gas_unset);

        // the end of the previous step caps the SPH timestep at max_substeps times the minimum of
        // the gas and sink <-> sink timesteps
        auto begin_substeps = solver_graph.register_node(
            "substep_begin",
            modules::SubstepBegin<Tscal>{solver_config.substepping_config.max_substeps});
        shambase::get_check_ref(begin_substeps)
            .set_edges(
                sync_data.get_edge_ptr<IDataEdge<Tscal>>("dt"),
                substep_dt_ext_gas,
                substep_dt_sink_sink,
                substep_time_left,
                substep_count,
                substep_continue);

        // length of the next substep
        auto compute_substep_dt
            = solver_graph.register_node("substep_compute_dt", modules::SubstepComputeDt<Tscal>{});
        shambase::get_check_ref(compute_substep_dt)
            .set_edges(
                substep_dt_ext_gas,
                substep_dt_sink_sink,
                substep_time_left,
                substep_count,
                substep_continue,
                substep_dt,
                substep_dt_half);

        // v <- v + dt_ext/2 (axyz_ext + a_dep(x, v)), implicit in a_dep for the first kick of the
        // substep (eq. 79), explicit for the second one (eq. 83)
        auto make_kick = [&](const std::string &name, bool implicit) {
            std::shared_ptr<INode> kick;
            if (has_vdep_forces) {
                auto kick_ext = solver_graph.register_node(
                    name, modules::SubstepKickExt<Tvec>{vdep_forces, implicit});
                std::optional<std::shared_ptr<FieldRefs<u32>>> freeze_flag = std::nullopt;
                if (has_freeze_flag_field) {
                    freeze_flag = solver_graph.get_edge_ptr<FieldRefs<u32>>("freeze_flag");
                }
                shambase::get_check_ref(kick_ext).set_edges(
                    substep_dt_half,
                    solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                    solver_graph.get_edge_ptr<FieldRefs<Tvec>>("xyz"),
                    solver_graph.get_edge_ptr<FieldRefs<Tvec>>("axyz_ext"),
                    freeze_flag,
                    solver_graph.get_edge_ptr<FieldRefs<Tvec>>("vxyz"));
                kick = kick_ext;
            } else {
                auto euler = solver_graph.register_node(
                    name, shammodels::common::modules::ForwardEuler<Tvec>{});
                shambase::get_check_ref(euler).set_edges(
                    substep_dt_half,
                    solver_graph.get_edge_ptr<FieldRefs<Tvec>>("axyz_ext"),
                    solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                    solver_graph.get_edge_ptr<FieldRefs<Tvec>>("vxyz"));
                kick = euler;
            }
            return kick;
        };

        {
            // d(div v)/dt and the diagnostics need the total acceleration, while axyz only holds
            // the slow one: store the fast one after the substeps, to be added to axyz
            auto compute_axyz_fast = solver_graph.register_node(
                "substep_compute_axyz_fast_body",
                modules::SubstepFastAcceleration<Tvec>{vdep_forces});
            std::optional<std::shared_ptr<FieldRefs<u32>>> freeze_flag = std::nullopt;
            if (has_freeze_flag_field) {
                freeze_flag = solver_graph.get_edge_ptr<FieldRefs<u32>>("freeze_flag");
            }
            shambase::get_check_ref(compute_axyz_fast)
                .set_edges(
                    solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                    solver_graph.get_edge_ptr<FieldRefs<Tvec>>("xyz"),
                    solver_graph.get_edge_ptr<FieldRefs<Tvec>>("vxyz"),
                    solver_graph.get_edge_ptr<FieldRefs<Tvec>>("axyz_ext"),
                    freeze_flag,
                    solver_graph.register_edge(
                        "substep_axyz_fast",
                        Field<Tvec>(1, "axyz_fast", "\\mathbf{a}_{\\rm fast}")));

            solver_graph.register_node(
                "substep_compute_axyz_fast",
                OperationSequence(
                    "substep compute axyz_fast",
                    {solver_graph.get_node_ptr_base("attach_axyz_ext"), compute_axyz_fast}));

            auto axyz_total = solver_graph.register_edge(
                "substep_axyz_total", Field<Tvec>(1, "axyz_total", "\\mathbf{a}_{\\rm total}"));

            auto copy_axyz
                = solver_graph.register_node("substep_copy_axyz_total", CopyPatchDataField<Tvec>{});
            shambase::get_check_ref(copy_axyz).set_edges(
                solver_graph.get_edge_ptr<FieldRefs<Tvec>>("axyz"), axyz_total);

            auto add_axyz_fast
                = solver_graph.register_node("substep_add_axyz_fast", NodeXPY<Tvec>{1});
            shambase::get_check_ref(add_axyz_fast)
                .set_edges(
                    solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                    solver_graph.get_edge_ptr<Field<Tvec>>("substep_axyz_fast"),
                    axyz_total);

            solver_graph.register_node(
                "substep_compute_axyz_total",
                OperationSequence(
                    "substep compute axyz_total",
                    {solver_graph.get_node_ptr_base("attach_axyz"), copy_axyz, add_axyz_fast}));
        }

        // x <- x + dt_ext v (eq. 81)
        auto drift = solver_graph.register_node(
            "substep_drift", shammodels::common::modules::ForwardEuler<Tvec>{});
        shambase::get_check_ref(drift).set_edges(
            substep_dt,
            solver_graph.get_edge_ptr<FieldRefs<Tvec>>("vxyz"),
            solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
            solver_graph.get_edge_ptr<FieldRefs<Tvec>>("xyz"));

        // v_sink <- v_sink + dt_ext/2 (sink_acc_sph + sink_acc_ext)
        auto make_sink_kick = [&](const std::string &name) {
            auto kick = solver_graph.register_node(name, ForwardEulerHost2Deriv<Tvec, Tscal>{});
            shambase::get_check_ref(kick).set_edges(
                substep_dt_half, sink_acc_sph, sink_acc_ext, sink_vel);
            auto if_kick
                = solver_graph.register_node("if_" + name, OperationIf("if_" + name, kick));
            shambase::get_check_ref(if_kick).set_edges(has_sinks);
            return if_kick;
        };

        // x_sink <- x_sink + dt_ext v_sink
        auto sink_drift
            = solver_graph.register_node("substep_sink_drift", ForwardEulerHost<Tvec, Tscal>{});
        shambase::get_check_ref(sink_drift).set_edges(substep_dt, sink_vel, sink_pos);
        auto if_sink_drift = solver_graph.register_node(
            "if_substep_sink_drift", OperationIf("if_substep_sink_drift", sink_drift));
        shambase::get_check_ref(if_sink_drift).set_edges(has_sinks);

        // fast accelerations of the gas (axyz_ext) and of the sinks (sink_acc_sph from the gas in
        // "compute_ext_forces_indep_v", sink_acc_ext from the other sinks in "sink ext force")
        std::vector<std::shared_ptr<INode>> compute_fast_forces_seq{
            solver_graph.get_node_ptr_base("compute_ext_forces_indep_v")};

        if (has_freeze_flag_field) {
            // the boundary particles keep their velocity (see "freeze boundary particles")
            auto freeze_axyz_ext = solver_graph.register_node(
                "freeze_axyz_ext", modules::SetWhenMask<Tvec>(Tvec{0, 0, 0}, 1));
            shambase::get_check_ref(freeze_axyz_ext)
                .set_edges(
                    solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                    solver_graph.get_edge_ptr<FieldRefs<u32>>("freeze_flag"),
                    solver_graph.get_edge_ptr<FieldRefs<Tvec>>("axyz_ext"));

            compute_fast_forces_seq.push_back(freeze_axyz_ext);
        }

        compute_fast_forces_seq.push_back(solver_graph.get_node_ptr_base("sink ext force"));

        auto compute_ext_forces = solver_graph.register_node(
            "substep_compute_fast_forces",
            OperationSequence("Compute fast accelerations", std::move(compute_fast_forces_seq)));

        // fast accelerations at the beginning of the step: when axyz_ext is kept, they are those
        // of the last substep of the previous step, as nothing moves the particles in between
        std::shared_ptr<INode> start_fast_forces = compute_ext_forces;
        if (reuse_substep_fast_forces()) {
            // set by evolve_once: true for the first step of an evolve_until call (Python may have
            // modified the particles) and with sinks, as their sum over the patches in
            // sink_acc_sph depends on the domain decomposition, which changes between two steps,
            // so that reusing it would break the bitwise reproducibility of a restart
            auto substep_recompute_fast_forces = solver_graph.register_edge(
                "substep_recompute_fast_forces",
                IDataEdge<bool>("recompute_fast_forces", "\\mathrm{recompute}"));
            substep_recompute_fast_forces->data = true;

            auto if_recompute_fast_forces = solver_graph.register_node(
                "if_substep_recompute_fast_forces",
                OperationIf("if_substep_recompute_fast_forces", compute_ext_forces));
            shambase::get_check_ref(if_recompute_fast_forces)
                .set_edges(substep_recompute_fast_forces);
            start_fast_forces = if_recompute_fast_forces;
        }

        // accretion at the end of the substep, sinks first then external force accretors, as in
        // the time step without substepping
        u32 sink_acc_ndust = has_s_j_field ? solver_config.dust_config.get_dust_nvar() : 0;

        std::optional<std::shared_ptr<FieldRefs<Tscal>>> sink_acc_hpart      = std::nullopt;
        std::optional<std::shared_ptr<FieldRefs<Tscal>>> sink_acc_s_j        = std::nullopt;
        std::optional<std::shared_ptr<SinkScalEdge>> sink_accreted_dust_mass = std::nullopt;
        if (sink_acc_ndust > 0) {
            sink_acc_hpart = solver_graph.get_edge_ptr<FieldRefs<Tscal>>("hpart");
            sink_acc_s_j   = solver_graph.get_edge_ptr<FieldRefs<Tscal>>("s_j");
            sink_accreted_dust_mass
                = sync_data.get_edge_ptr<SinkScalEdge>("sink_accreted_dust_mass");
        }

        auto substep_accretion_dt = solver_graph.register_edge(
            "substep_accretion_dt", IDataEdge<Tscal>("dt_acc", "\\Delta t_{\\rm acc}"));
        substep_accretion_dt->data = 0;

        auto accrete_quantities = solver_graph.register_node(
            "substep_accrete_quantities",
            modules::SinkParticlesAccreteQuantities<Tvec>{sink_acc_ndust, Kernel::hfactd});
        shambase::get_check_ref(accrete_quantities)
            .set_edges(
                solver_graph.get_edge_ptr<IDataEdge<Tscal>>("gpart_mass"),
                substep_accretion_dt,
                solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
                solver_graph.get_edge_ptr<FieldRefs<Tvec>>("xyz"),
                solver_graph.get_edge_ptr<FieldRefs<Tvec>>("vxyz"),
                // the fast accelerations are recomputed after an accretion (see below), merging
                // them into the sink accelerations is not needed
                std::nullopt,
                sink_acc_hpart,
                sink_acc_s_j,
                solver_graph.get_edge_ptr<Field<u32>>("sink_accretion_table"),
                sink_pos,
                sink_vel,
                std::nullopt,
                sync_data.get_edge_ptr<SinkVecEdge>("sink_angular_momentum"),
                sink_mass,
                sink_accreted_dust_mass);

        // whether a particle was accreted on any rank (one collective per kind of accretor), the
        // accretion tables hold the index of the accretor, or u32_max if none
        auto any_flagged = [](const Field<u32> &table) {
            return shamalgs::collective::allreduce_min(table.get_native().compute_rank_min())
                   != shambase::get_max<u32>();
        };

        auto substep_accreted = solver_graph.register_edge(
            "substep_accreted", IDataEdge<bool>("accreted", "\\mathrm{accreted}"));
        auto reset_accreted = solver_graph.register_node(
            "substep_reset_accreted", NodeSetEdge<IDataEdge<bool>>([](IDataEdge<bool> &accreted) {
                accreted.data = false;
            }));
        shambase::get_check_ref(reset_accreted).set_edges(substep_accreted);

        // sinks: as in Phantom, they are only updated when something is accreted
        auto substep_sink_accreted = solver_graph.register_edge(
            "substep_sink_accreted", IDataEdge<bool>("sink_accreted", "\\mathrm{sink\\ accreted}"));
        auto set_sink_accreted = solver_graph.register_node(
            "substep_set_sink_accreted",
            NodeMapEdge<Field<u32>, IDataEdge<bool>>{
                [any_flagged](const Field<u32> &sink_table, IDataEdge<bool> &sink_accreted) {
                    sink_accreted.data = any_flagged(sink_table);
                }});
        shambase::get_check_ref(set_sink_accreted)
            .set_edges(
                solver_graph.get_edge_ptr<Field<u32>>("sink_accretion_table"),
                substep_sink_accreted);

        auto mark_accreted = solver_graph.register_node(
            "substep_mark_accreted", NodeSetEdge<IDataEdge<bool>>([](IDataEdge<bool> &accreted) {
                accreted.data = true;
            }));
        shambase::get_check_ref(mark_accreted).set_edges(substep_accreted);

        auto sink_accrete = solver_graph.register_node(
            "substep_sink_accrete",
            OperationSequence(
                "substep sink accrete",
                {
                    accrete_quantities,
                    solver_graph.get_node_ptr_base("evict_accreted_particles"),
                    // the particle counts have changed
                    solver_graph.get_node_ptr_base("attach fields to scheduler"),
                    solver_graph.get_node_ptr_base("attach_axyz_ext"),
                    mark_accreted,
                }));
        auto if_sink_accreted = solver_graph.register_node(
            "if_substep_sink_accreted", OperationIf("if_substep_sink_accreted", sink_accrete));
        shambase::get_check_ref(if_sink_accreted).set_edges(substep_sink_accreted);

        auto sink_accretion = solver_graph.register_node(
            "substep_sink_accretion",
            OperationSequence(
                "substep sink accretion",
                {
                    solver_graph.get_node_ptr_base("flag_accrete_hard"),
                    set_sink_accreted,
                    if_sink_accreted,
                }));
        auto if_sink_accretion = solver_graph.register_node(
            "if_substep_sink_accretion", OperationIf("if_substep_sink_accretion", sink_accretion));
        shambase::get_check_ref(if_sink_accretion).set_edges(has_sinks);

        // external force accretors, then re-attach since the particle counts may have changed
        auto update_accreted_point_mass = solver_graph.register_node(
            "substep_update_accreted_point_mass",
            NodeMapEdge<Field<u32>, IDataEdge<bool>>{
                [any_flagged](const Field<u32> &point_mass_table, IDataEdge<bool> &accreted) {
                    accreted.data = any_flagged(point_mass_table) || accreted.data;
                }});
        shambase::get_check_ref(update_accreted_point_mass)
            .set_edges(
                solver_graph.get_edge_ptr<Field<u32>>("ext_force_accretion_table"),
                substep_accreted);

        auto point_mass_accretion = solver_graph.register_node(
            "substep_point_mass_accretion",
            OperationSequence(
                "substep point mass accretion",
                {
                    solver_graph.get_node_ptr_base("point mass accretion"),
                    solver_graph.get_node_ptr_base("attach fields to scheduler"),
                    solver_graph.get_node_ptr_base("attach_axyz_ext"),
                    update_accreted_point_mass,
                }));
        auto if_point_mass_accretion = solver_graph.register_node(
            "if_substep_point_mass_accretion",
            OperationIf("if_substep_point_mass_accretion", point_mass_accretion));
        shambase::get_check_ref(if_point_mass_accretion)
            .set_edges(solver_graph.get_edge_ptr<IDataEdge<bool>>("has_ext_force_accretion"));

        // Phantom recomputes the forces after an accretion to conserve the angular momentum
        auto if_accreted = solver_graph.register_node(
            "if_substep_accreted", OperationIf("if_substep_accreted", compute_ext_forces));
        shambase::get_check_ref(if_accreted).set_edges(substep_accreted);

        auto accretion = solver_graph.register_node(
            "substep_accretion",
            OperationSequence(
                "substep accretion",
                {
                    reset_accreted,
                    if_sink_accretion,
                    if_point_mass_accretion,
                    if_accreted,
                }));

        auto substep = solver_graph.register_node(
            "substep",
            OperationSequence(
                "substep",
                {
                    compute_substep_dt,
                    make_kick("substep_kick1", true),
                    make_sink_kick("substep_sink_kick1"),
                    drift,
                    if_sink_drift,
                    // fast accelerations at the new positions (eq. 82)
                    compute_ext_forces,
                    make_kick("substep_kick2", false),
                    make_sink_kick("substep_sink_kick2"),
                    accretion,
                    // for the next substep, or the next step
                    compute_dt_ext_cfl,
                }));

        auto substep_loop
            = solver_graph.register_node("substep_loop", OperationWhile("substep loop", substep));
        shambase::get_check_ref(substep_loop).set_edges(substep_continue);

        solver_graph.register_node(
            "leapfrog predictor substepping",
            OperationSequence(
                "leapfrog predictor substepping",
                {
                    // refreshed here, since the fast forces may not be recomputed
                    solver_graph.get_node_ptr_base("set_has_sinks"),
                    solver_graph.get_node_ptr_base("set_ext_force_accretion_pos"),
                    solver_graph.get_node_ptr_base("set_has_ext_force_accretion"),
                    solver_graph.get_node_ptr_base("attach_axyz_ext"),
                    start_fast_forces,
                    set_dt_ext_gas_unset,
                    if_dt_ext_gas_unset,
                    // before anything is advanced, as it may throw
                    begin_substeps,
                    // eq. 78, and the predictor half step of the other fields
                    solver_graph.get_node_ptr_base("half_step1"),
                    substep_loop,
                    // prediction of the velocity at the end of the step for the corrector
                    solver_graph.get_node_ptr_base("half_step2"),
                }));
    }

    {
        std::vector<std::shared_ptr<shamrock::solvergraph::INode>> seq{};

        if (!solver_config.do_substepping()) {
            // with substepping the accretion and the sinks are handled within the substeps
            seq.push_back(solver_graph.get_node_ptr_base("sink accretion"));
            seq.push_back(solver_graph.get_node_ptr_base("point mass accretion"));
            seq.push_back(solver_graph.get_node_ptr_base("sink predictor"));
        }
        seq.push_back(solver_graph.get_node_ptr_base("dt_to_half_dt"));
        seq.push_back(solver_graph.get_node_ptr_base("set_gpart_mass"));
        seq.push_back(solver_graph.get_node_ptr_base("attach fields to scheduler"));
        if (has_freeze_flag_field) {
            // the derivatives may come from a dump or a setup, ensure that the predictor kicks
            // nothing on the boundary particles
            seq.push_back(solver_graph.get_node_ptr_base("freeze boundary particles"));
        }
        seq.push_back(solver_graph.get_node_ptr_base(
            solver_config.do_substepping() ? "leapfrog predictor substepping"
                                           : "leapfrog predictor"));
        if (do_part_killing_step) {
            seq.push_back(solver_graph.get_node_ptr_base("part killing step"));
        }
        if (!solver_config.do_substepping()) {
            seq.push_back(solver_graph.get_node_ptr_base("sink ext force"));
        }

        storage.solver_sequence = solver_graph.register_node(
            "time_step", OperationSequence("time step", std::move(seq)));
    }

    ////////////////////////////////////////////////////////////////////////////////////////
    // self gravity sequence
    ////////////////////////////////////////////////////////////////////////////////////////
    if (solver_config.self_grav_config.is_sg_on()) {

        const u32 ixyz = pdl.get_field_idx<Tvec>("xyz");

        auto constant_G = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("", "");

        shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::IDataEdge<Tscal>> set_constant_G(
            [&](shamrock::solvergraph::IDataEdge<Tscal> &constant_G) {
                constant_G.data = solver_config.get_constant_G();
            });

        set_constant_G.set_edges(constant_G);

        auto field_xyz = shamrock::solvergraph::FieldRefs<Tvec>::make_shared("", "");

        shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::FieldRefs<Tvec>> set_field_xyz(
            [&, ixyz](shamrock::solvergraph::FieldRefs<Tvec> &field_xyz_edge) {
                shamrock::solvergraph::DDPatchDataFieldRef<Tvec> field_xyz_refs = {};
                scheduler().for_each_patchdata_nonempty(
                    [&](const shamrock::patch::Patch p, shamrock::patch::PatchDataLayer &pdat) {
                        auto &field = pdat.get_field<Tvec>(ixyz);
                        field_xyz_refs.add_obj(p.id_patch, std::ref(field));
                    });
                field_xyz_edge.set_refs(field_xyz_refs);
            });
        set_field_xyz.set_edges(field_xyz);

        const u32 iaxyz_ext = pdl.get_field_idx<Tvec>("axyz_ext");

        auto field_axyz_ext = shamrock::solvergraph::FieldRefs<Tvec>::make_shared("", "");

        shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::FieldRefs<Tvec>>
        set_field_axyz_ext(
            [&, iaxyz_ext](shamrock::solvergraph::FieldRefs<Tvec> &field_axyz_ext_edge) {
                shamrock::solvergraph::DDPatchDataFieldRef<Tvec> field_axyz_ext_refs = {};
                scheduler().for_each_patchdata_nonempty(
                    [&](const shamrock::patch::Patch p, shamrock::patch::PatchDataLayer &pdat) {
                        auto &field = pdat.get_field<Tvec>(iaxyz_ext);
                        field_axyz_ext_refs.add_obj(p.id_patch, std::ref(field));
                    });
                field_axyz_ext_edge.set_refs(field_axyz_ext_refs);
            });
        set_field_axyz_ext.set_edges(field_axyz_ext);

        auto sizes = shamrock::solvergraph::Indexes<u32>::make_shared("", "");

        shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::Indexes<u32>> set_sizes(
            [&](shamrock::solvergraph::Indexes<u32> &sizes) {
                sizes.indexes = {};
                scheduler().for_each_patchdata_nonempty(
                    [&](const shamrock::patch::Patch p, shamrock::patch::PatchDataLayer &pdat) {
                        sizes.indexes.add_obj(p.id_patch, pdat.get_obj_cnt());
                    });
            });
        set_sizes.set_edges(sizes);

        auto gpart_mass = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("", "");

        shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::IDataEdge<Tscal>> set_gpart_mass(
            [&](shamrock::solvergraph::IDataEdge<Tscal> &gpart_mass) {
                gpart_mass.data = solver_config.gpart_mass;
            });

        set_gpart_mass.set_edges(gpart_mass);

        std::shared_ptr<shamrock::solvergraph::INode> sg_inode = build_self_gravity_node<Tvec>(
            solver_config.self_grav_config,
            sizes,
            gpart_mass,
            constant_G,
            field_xyz,
            field_axyz_ext);

        solver_graph.register_node(
            "self gravity sequence",
            OperationSequence(
                "self gravity",
                {
                    shambase::to_shared(std::move(set_gpart_mass)),
                    shambase::to_shared(std::move(set_constant_G)),
                    shambase::to_shared(std::move(set_field_xyz)),
                    shambase::to_shared(std::move(set_field_axyz_ext)),
                    shambase::to_shared(std::move(set_sizes)),
                    sg_inode,
                }));
    }
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::init_sink_sph_forces_graph() {

    using namespace shamrock::solvergraph;

    PatchScheduler &sched = scheduler();

    SolverGraph &solver_graph = storage.solver_graph;
    auto &sync_data           = sched.synchronized_data;

    shamrock::patch::PatchDataLayerLayout &pdl = sched.pdl_old();

    solver_graph.register_edge("constant_G", IDataEdge<Tscal>("constant_G", "G"));
    solver_graph.register_edge("axyz_ext", FieldRefs<Tvec>("axyz_ext", "\\mathbf{a}_{\\rm ext}"));

    auto set_constant_G = solver_graph.register_node(
        "set_constant_G", NodeSetEdge<IDataEdge<Tscal>>([&](IDataEdge<Tscal> &constant_G) {
            constant_G.data = solver_config.get_constant_G();
        }));
    shambase::get_check_ref(set_constant_G)
        .set_edges(solver_graph.get_edge_ptr<IDataEdge<Tscal>>("constant_G"));

    auto attach_axyz_ext = solver_graph.register_node(
        "attach_axyz_ext", GetFieldRefFromLayer<Tvec>(pdl, "axyz_ext"));
    shambase::get_check_ref(attach_axyz_ext)
        .set_edges(
            solver_graph.get_edge_ptr<PatchDataLayerRefs>("scheduler_patchdata"),
            solver_graph.get_edge_ptr<FieldRefs<Tvec>>("axyz_ext"));

    auto add_sph_forces = solver_graph.register_node(
        "sink_add_sph_forces", modules::SinkParticlesAddSPHForces<Tvec>{});
    shambase::get_check_ref(add_sph_forces)
        .set_edges(
            solver_graph.get_edge_ptr<IDataEdge<Tscal>>("constant_G"),
            solver_graph.get_edge_ptr<IDataEdge<Tscal>>("gpart_mass"),
            solver_graph.get_edge_ptr<Indexes<u32>>("part_counts"),
            solver_graph.get_edge_ptr<FieldRefs<Tvec>>("xyz"),
            sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>("sink_pos"),
            sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tscal>>>("sink_mass"),
            sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tscal>>>(
                "sink_accretion_radius"),
            solver_graph.get_edge_ptr<FieldRefs<Tvec>>("axyz_ext"),
            sync_data.get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>("sink_acc_sph"));

    // the field refs are re-attached on every evaluation since the patchdata may have changed
    // since the last one (particles moved, patches split/merged, ...)
    auto sph_forces_body = solver_graph.register_node(
        "sink_sph_forces_body",
        OperationSequence(
            "sink sph forces body",
            {
                set_constant_G,
                solver_graph.get_node_ptr_base("set_gpart_mass"),
                solver_graph.get_node_ptr_base("set_scheduler_patchdata"),
                solver_graph.get_node_ptr_base("attach_part_counts"),
                solver_graph.get_node_ptr_base("attach_xyz"),
                attach_axyz_ext,
                add_sph_forces,
            }));

    // skip the whole body when there are no sinks
    auto if_has_sinks = solver_graph.register_node(
        "if_has_sinks_sph_forces", OperationIf("if_has_sinks_sph_forces", sph_forces_body));
    shambase::get_check_ref(if_has_sinks)
        .set_edges(solver_graph.get_edge_ptr<IDataEdge<bool>>("has_sinks"));

    // register the actual node that will be used, refreshing the "has_sinks" edge first
    // (set_has_sinks is registered by the "sink accretion" section of init_solver_graph)
    solver_graph.register_node(
        "sink sph forces",
        OperationSequence(
            "sink sph forces",
            {
                solver_graph.get_node_ptr_base("set_has_sinks"),
                if_has_sinks,
            }));
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::vtk_do_dump(
    std::string filename, bool add_patch_world_id) {

    modules::VTKDump(context, solver_config).do_dump(filename, add_patch_world_id);
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// Debug interface dump
////////////////////////////////////////////////////////////////////////////////////////////////////

namespace shammodels::sph {

    template<class Tvec>
    struct Debug_ph_dump {
        using Tscal = shambase::VecComponent<Tvec>;

        u64 nobj;
        f64 gpart_mass;

        sycl::buffer<Tvec> &buf_xyz;
        sycl::buffer<Tscal> &buf_hpart;
        sycl::buffer<Tvec> &buf_vxyz;
    };

    template<class Tvec>
    void fill_blocks(PhantomDumpBlock &block, Debug_ph_dump<Tvec> &info) {

        using Tscal           = shambase::VecComponent<Tvec>;
        std::vector<Tvec> xyz = shamalgs::memory::buf_to_vec(info.buf_xyz, info.nobj);

        u64 xid = block.get_ref_fort_real("x");
        u64 yid = block.get_ref_fort_real("y");
        u64 zid = block.get_ref_fort_real("z");

        for (auto vec : xyz) {
            block.blocks_fort_real[xid].vals.push_back(vec.x());
            block.blocks_fort_real[yid].vals.push_back(vec.y());
            block.blocks_fort_real[zid].vals.push_back(vec.z());
        }

        std::vector<Tscal> h = shamalgs::memory::buf_to_vec(info.buf_hpart, info.nobj);
        u64 hid              = block.get_ref_f32("h");
        for (auto h_ : h) {
            block.blocks_f32[hid].vals.push_back(h_);
        }

        std::vector<Tvec> vxyz = shamalgs::memory::buf_to_vec(info.buf_vxyz, info.nobj);

        u64 vxid = block.get_ref_fort_real("vx");
        u64 vyid = block.get_ref_fort_real("vy");
        u64 vzid = block.get_ref_fort_real("vz");

        for (auto vec : vxyz) {
            block.blocks_fort_real[vxid].vals.push_back(vec.x());
            block.blocks_fort_real[vyid].vals.push_back(vec.y());
            block.blocks_fort_real[vzid].vals.push_back(vec.z());
        }

        block.tot_count = block.blocks_fort_real[xid].vals.size();
    }

    template<class Tvec>
    shammodels::sph::PhantomDump make_interface_debug_phantom_dump(Debug_ph_dump<Tvec> info) {

        using Tscal = shambase::VecComponent<Tvec>;
        PhantomDump dump;

        dump.override_magic_number();
        dump.iversion = 1;
        dump.fileid   = sham::format("{:100s}", "FT:Phantom Shamrock writer");

        u32 Ntot = info.nobj;
        dump.table_header_fort_int.add("nparttot", Ntot);
        dump.table_header_fort_int.add("ntypes", 8);
        dump.table_header_fort_int.add("npartoftype", Ntot);
        dump.table_header_fort_int.add("npartoftype", 0);
        dump.table_header_fort_int.add("npartoftype", 0);
        dump.table_header_fort_int.add("npartoftype", 0);
        dump.table_header_fort_int.add("npartoftype", 0);
        dump.table_header_fort_int.add("npartoftype", 0);
        dump.table_header_fort_int.add("npartoftype", 0);
        dump.table_header_fort_int.add("npartoftype", 0);

        dump.table_header_i64.add("nparttot", Ntot);
        dump.table_header_i64.add("ntypes", 8);
        dump.table_header_i64.add("npartoftype", Ntot);
        dump.table_header_i64.add("npartoftype", 0);
        dump.table_header_i64.add("npartoftype", 0);
        dump.table_header_i64.add("npartoftype", 0);
        dump.table_header_i64.add("npartoftype", 0);
        dump.table_header_i64.add("npartoftype", 0);
        dump.table_header_i64.add("npartoftype", 0);
        dump.table_header_i64.add("npartoftype", 0);

        dump.table_header_fort_int.add("nblocks", 1);
        dump.table_header_fort_int.add("nptmass", 0);
        dump.table_header_fort_int.add("ndustlarge", 0);
        dump.table_header_fort_int.add("ndustsmall", 0);
        dump.table_header_fort_int.add("idust", 7);
        dump.table_header_fort_int.add("idtmax_n", 1);
        dump.table_header_fort_int.add("idtmax_frac", 0);
        dump.table_header_fort_int.add("idumpfile", 0);
        dump.table_header_fort_int.add("majorv", 2023);
        dump.table_header_fort_int.add("minorv", 0);
        dump.table_header_fort_int.add("microv", 0);
        dump.table_header_fort_int.add("isink", 0);

        dump.table_header_i32.add("iexternalforce", 0);
        dump.table_header_i32.add("ieos", 2);
        dump.table_header_fort_real.add("gamma", 1.66667);
        dump.table_header_fort_real.add("RK2", 0);
        dump.table_header_fort_real.add("polyk2", 0);
        dump.table_header_fort_real.add("qfacdisc", 0.75);
        dump.table_header_fort_real.add("qfacdisc2", 0.75);

        dump.table_header_fort_real.add("time", 0);
        dump.table_header_fort_real.add("dtmax", 0.1);

        dump.table_header_fort_real.add("rhozero", 0);
        dump.table_header_fort_real.add("hfact", 1.2);
        dump.table_header_fort_real.add("tolh", 0.0001);
        dump.table_header_fort_real.add("C_cour", 0);
        dump.table_header_fort_real.add("C_force", 0);
        dump.table_header_fort_real.add("alpha", 0);
        dump.table_header_fort_real.add("alphau", 1);
        dump.table_header_fort_real.add("alphaB", 1);

        dump.table_header_fort_real.add("massoftype", info.gpart_mass);
        dump.table_header_fort_real.add("massoftype", 0);
        dump.table_header_fort_real.add("massoftype", 0);
        dump.table_header_fort_real.add("massoftype", 0);
        dump.table_header_fort_real.add("massoftype", 0);
        dump.table_header_fort_real.add("massoftype", 0);
        dump.table_header_fort_real.add("massoftype", 0);
        dump.table_header_fort_real.add("massoftype", 0);

        dump.table_header_fort_real.add("Bextx", 0);
        dump.table_header_fort_real.add("Bexty", 0);
        dump.table_header_fort_real.add("Bextz", 0);
        dump.table_header_fort_real.add("dum", 0);

        dump.table_header_fort_real.add("get_conserv", -1);
        dump.table_header_fort_real.add("etot_in", 0.59762);
        dump.table_header_fort_real.add("angtot_in", 0.0189694);
        dump.table_header_fort_real.add("totmom_in", 0.0306284);

        dump.table_header_f64.add("udist", 1);
        dump.table_header_f64.add("umass", 1);
        dump.table_header_f64.add("utime", 1);
        dump.table_header_f64.add("umagfd", 3.54491);

        PhantomDumpBlock block_part;

        fill_blocks(block_part, info);

        dump.blocks.push_back(std::move(block_part));

        return dump;
    }

} // namespace shammodels::sph

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::gen_serial_patch_tree() {
    StackEntry stack_loc{};

    SerialPatchTree<Tvec> _sptree = SerialPatchTree<Tvec>::build(scheduler());
    _sptree.attach_buf();
    storage.serial_patch_tree.set(std::move(_sptree));
}

/**
 * @brief Applies position boundary conditions to the particles.
 *
 * @param time_val the current time value
 */
template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::apply_position_boundary(Tscal time_val) {

    StackEntry stack_loc{};

    shamlog_debug_ln("SphSolver", "apply position boundary");

    PatchScheduler &sched = scheduler();

    shamrock::SchedulerUtility integrators(sched);
    shamrock::ReattributeDataUtility reatrib(sched);

    auto &pdl = sched.pdl_old();

    const u32 ixyz    = pdl.get_field_idx<Tvec>("xyz");
    const u32 ivxyz   = pdl.get_field_idx<Tvec>("vxyz");
    auto [bmin, bmax] = sched.get_box_volume<Tvec>();

    using SolverConfigBC           = typename Config::BCConfig;
    using SolverBCFree             = typename SolverConfigBC::Free;
    using SolverBCPeriodic         = typename SolverConfigBC::Periodic;
    using SolverBCShearingPeriodic = typename SolverConfigBC::ShearingPeriodic;
    if (SolverBCFree *c = std::get_if<SolverBCFree>(&solver_config.boundary_config.config)) {
        if (shamcomm::world_rank() == 0) {
            logger::info_ln("PositionUpdated", "free boundaries skipping geometry update");
        }
    } else if (
        SolverBCPeriodic *c
        = std::get_if<SolverBCPeriodic>(&solver_config.boundary_config.config)) {
        integrators.fields_apply_periodicity(ixyz, std::pair{bmin, bmax});
    } else if (
        SolverBCShearingPeriodic *c
        = std::get_if<SolverBCShearingPeriodic>(&solver_config.boundary_config.config)) {
        integrators.fields_apply_shearing_periodicity(
            ixyz,
            ivxyz,
            std::pair{bmin, bmax},
            c->shear_base,
            c->shear_dir,
            c->shear_speed * time_val,
            c->shear_speed);
    }

    reatrib.reatribute_patch_objects(storage.serial_patch_tree.get(), "xyz");
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::build_ghost_cache(Tscal time_val) {

    StackEntry stack_loc{};

    using namespace shamrock::patch;
    using namespace shamrock::solvergraph;

    using InterfaceBuildInfos = typename GhostHandle::InterfaceBuildInfos;
    using InterfaceIdTable    = typename GhostHandle::InterfaceIdTable;

    using BCConfig           = typename Config::BCConfig;
    using BCFree             = typename BCConfig::Free;
    using BCPeriodic         = typename BCConfig::Periodic;
    using BCShearingPeriodic = typename BCConfig::ShearingPeriodic;

    const auto &bc_config = solver_config.boundary_config.config;

    // ----------------------------------------------------------------------------------------
    // Generate the ghost handler
    // ----------------------------------------------------------------------------------------

    storage.ghost_handler.set(
        GhostHandle{scheduler(), storage.patch_rank_owner, storage.xyzh_ghost_layout});

    // ----------------------------------------------------------------------------------------
    // Build the ghost cache
    // ----------------------------------------------------------------------------------------

    PatchScheduler &sched         = scheduler();
    SerialPatchTree<Tvec> &sptree = storage.serial_patch_tree.get();
    const Tscal h_evol_max        = solver_config.htol_up_coarse_cycle;

    const u32 ihpart = sched.pdl_old().template get_field_idx<Tscal>("hpart");

    PatchField<Tscal> interactR_patch = sched.map_owned_to_patch_field_simple<Tscal>(
        [&](const Patch p, PatchDataLayer &pdat) -> Tscal {
            if (!pdat.is_empty()) {
                Tscal rghost = pdat.get_field<Tscal>(ihpart).compute_max() * h_evol_max * Rkern;
                shamlog_debug_ln("Ghost", "patch", p.id_patch, "Rghost =", rghost);
                return rghost;
            } else {
                return shambase::VectorProperties<Tscal>::get_min();
            }
        });

    PatchtreeField<Tscal> interactR_mpi_tree = sptree.make_patch_tree_field(
        sched,
        shamsys::instance::get_compute_queue(),
        interactR_patch,
        [](Tscal h0, Tscal h1, Tscal h2, Tscal h3, Tscal h4, Tscal h5, Tscal h6, Tscal h7) {
            return sham::max_8points(h0, h1, h2, h3, h4, h5, h6, h7);
        });

    // ----------------------------------------------------------------------------------------
    // Edges
    // ----------------------------------------------------------------------------------------

    auto sim_box_edge         = std::make_shared<ScalarEdge<shammath::AABB<Tvec>>>("", "");
    auto patch_tree_edge      = std::make_shared<SerialPatchTreeRefEdge<Tvec>>("", "");
    auto interact_radius_tree = std::make_shared<PatchtreeFieldEdge<Tscal>>("", "");
    auto interact_radius      = std::make_shared<ScalarsEdge<Tscal>>("", "");
    auto local_patch_boxes    = std::make_shared<ScalarsEdge<shammath::CoordRange<Tvec>>>("", "");
    auto shear_value          = IDataEdge<Tscal>::make_shared("", "");
    auto positions            = std::make_shared<FieldRefs<Tvec>>("", "");
    auto interface_infos      = std::make_shared<DDSharedScalar<InterfaceBuildInfos>>("", "");
    auto interface_id_table   = std::make_shared<DDSharedScalar<InterfaceIdTable>>("", "");

    // ----------------------------------------------------------------------------------------
    // Nodes
    // ----------------------------------------------------------------------------------------

    std::vector<std::shared_ptr<INode>> build_ghost_cache_sequence;

    std::visit(
        shambase::overloaded{
            [&](const BCFree &) {
                auto node = std::make_shared<modules::FindGhostInterfacesFree<Tvec>>();
                node->set_edges(
                    sim_box_edge,
                    patch_tree_edge,
                    interact_radius_tree,
                    interact_radius,
                    local_patch_boxes,
                    interface_infos);
                build_ghost_cache_sequence.push_back(node);
            },
            [&](const BCPeriodic &) {
                auto node = std::make_shared<modules::FindGhostInterfacesPeriodic<Tvec>>();
                node->set_edges(
                    sim_box_edge,
                    patch_tree_edge,
                    interact_radius_tree,
                    interact_radius,
                    local_patch_boxes,
                    interface_infos);
                build_ghost_cache_sequence.push_back(node);
            },
            [&](const BCShearingPeriodic &cfg) {
                auto node = std::make_shared<modules::FindGhostInterfacesShearingPeriodic<Tvec>>(
                    cfg.shear_base, cfg.shear_dir, cfg.shear_speed);
                node->set_edges(
                    sim_box_edge,
                    patch_tree_edge,
                    interact_radius_tree,
                    interact_radius,
                    local_patch_boxes,
                    shear_value,
                    interface_infos);
                build_ghost_cache_sequence.push_back(node);
            },
        },
        bc_config);

    using GeneratorMap = shambase::DistributedDataShared<InterfaceBuildInfos>;

    if (solver_config.has_filter_empty_patch_gz()) {
        auto filter_empty_patch_gz
            = std::make_shared<NodeSetEdge<DDSharedScalar<InterfaceBuildInfos>>>(
                [&](DDSharedScalar<InterfaceBuildInfos> &interface_infos_edge) {
                    GeneratorMap &interf_map = interface_infos_edge.values;

                    PatchField<u32> patchdata_obj_cnt = sched.map_owned_to_patch_field_simple<u32>(
                        [&](const Patch p, PatchDataLayer &pdat) -> u32 {
                            return pdat.get_obj_cnt();
                        });

                    GeneratorMap filtered_interf_map = {};

                    interf_map.for_each([&](u64 sender, u64 receiver, InterfaceBuildInfos &build) {
                        u32 sender_obj_cnt   = patchdata_obj_cnt.get(sender);
                        u32 receiver_obj_cnt = patchdata_obj_cnt.get(receiver);

                        if (sender_obj_cnt == 0 || receiver_obj_cnt == 0) {
                            shamlog_debug_ln(
                                "Ghost", "patch", sender, "->", receiver, "is empty, skipping");
                            return;
                        }

                        filtered_interf_map.add_obj(sender, receiver, InterfaceBuildInfos{build});
                    });
                    interf_map = std::move(filtered_interf_map);
                });
        filter_empty_patch_gz->set_edges(interface_infos);
        build_ghost_cache_sequence.push_back(filter_empty_patch_gz);
    }

    auto build_id_table = std::make_shared<modules::BuildGhostInterfaceIdTable<Tvec>>();
    build_id_table->set_edges(positions, interface_infos, interface_id_table);
    build_ghost_cache_sequence.push_back(build_id_table);

    OperationSequence build_ghost_cache_seq(
        "build ghost cache", std::move(build_ghost_cache_sequence));

    // ----------------------------------------------------------------------------------------
    // Set edges
    // ----------------------------------------------------------------------------------------

    SimulationBoxInfo &sim_box                   = sched.get_sim_box();
    PatchCoordTransform<Tvec> patch_coord_transf = sim_box.get_patch_transform<Tvec>();
    auto [bmin, bmax]                            = sim_box.get_bounding_box<Tvec>();

    sim_box_edge->value = shammath::AABB<Tvec>(bmin, bmax);

    patch_tree_edge->patch_tree = std::ref(sptree);

    interact_radius_tree->patchtree_field = std::move(interactR_mpi_tree);

    // interactR_patch is not used afterwards, so move it (O(1)) instead of copying over all
    // global patches
    interact_radius->values = std::move(interactR_patch.field_all);

    sched.for_each_local_patch([&](const Patch &p) {
        local_patch_boxes->values.add_obj(p.id_patch, patch_coord_transf.to_obj_coord(p));
    });

    if (const BCShearingPeriodic *cfg = std::get_if<BCShearingPeriodic>(&bc_config)) {
        shear_value->data = cfg->shear_speed * time_val;
    }

    DDPatchDataFieldRef<Tvec> positions_refs = {};
    sched.for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
        positions_refs.add_obj(p.id_patch, std::ref(pdat.get_field<Tvec>(0)));
    });
    positions->set_refs(positions_refs);

    // ----------------------------------------------------------------------------------------
    // Evaluate
    // ----------------------------------------------------------------------------------------

    build_ghost_cache_seq.evaluate();

    // ----------------------------------------------------------------------------------------

    u32 total          = 0;
    u32 empty_receiver = 0;
    u32 empty_sender   = 0;
    u32 empty_either   = 0;
    interface_infos->values.for_each([&](u64 sender, u64 receiver, InterfaceBuildInfos &build) {
        bool receiver_empty = sched.get_patch(receiver).load_value == 0;
        bool sender_empty   = sched.get_patch(sender).load_value == 0;
        total++;
        if (receiver_empty) {
            empty_receiver++;
        }
        if (sender_empty) {
            empty_sender++;
        }
        if (receiver_empty || sender_empty) {
            empty_either++;
        }
    });
    shamlog_debug_ln(
        "Ghost",
        "total:",
        total,
        "empty_receiver:",
        empty_receiver,
        "empty_sender:",
        empty_sender,
        "empty_either:",
        empty_either);

    storage.ghost_patch_cache.set(std::move(interface_id_table->values));

    // storage.ghost_handler.get().gen_debug_patch_ghost(storage.ghost_patch_cache.get());
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::clear_ghost_cache() {
    StackEntry stack_loc{};
    storage.ghost_patch_cache.reset();
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::merge_position_ghost() {

    StackEntry stack_loc{};

    storage.merged_xyzh.set(storage.ghost_handler.get().build_comm_merge_positions(
        storage.ghost_patch_cache.get(),
        storage.exchange_gz_positions,
        solver_config.show_ghost_zone_graph));

    { // set element counts
        shambase::get_check_ref(storage.part_counts).indexes
            = storage.merged_xyzh.get().template map<u32>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return scheduler().patch_data.get_pdat(id).get_obj_cnt();
                });
    }

    { // set element counts
        shambase::get_check_ref(storage.part_counts_with_ghost).indexes
            = storage.merged_xyzh.get().template map<u32>(
                [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                    return mpdat.get_obj_cnt();
                });
    }

    { // Attach spans to block coords
        shambase::get_check_ref(storage.positions_with_ghosts)
            .set_refs(storage.merged_xyzh.get()
                          .template map<std::reference_wrapper<PatchDataField<Tvec>>>(
                              [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                                  return std::ref(mpdat.get_field<Tvec>(0));
                              }));

        shambase::get_check_ref(storage.hpart_with_ghosts)
            .set_refs(storage.merged_xyzh.get()
                          .template map<std::reference_wrapper<PatchDataField<Tscal>>>(
                              [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                                  return std::ref(mpdat.get_field<Tscal>(1));
                              }));
    }
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::build_merged_pos_trees() {
    modules::BuildTrees(context, solver_config, storage).build_merged_pos_trees();
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::clear_merged_pos_trees() {
    StackEntry stack_loc{};
    storage.merged_pos_trees.reset();
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::sph_prestep(Tscal time_val, Tscal dt) {
    StackEntry stack_loc{};

    using namespace shamrock;
    using namespace shamrock::patch;

    using RTree = shamtree::CompressedLeafBVH<u_morton, Tvec, 3>;
    shamrock::SchedulerUtility utility(scheduler());

    PatchDataLayerLayout &pdl = scheduler().pdl_old();
    const u32 ihpart          = pdl.get_field_idx<Tscal>("hpart");

    ComputeField<Tscal> _epsilon_h, _h_old;

    auto should_set_omega_mask = std::make_shared<shamrock::solvergraph::Field<u32>>(
        1, "should_set_omega_mask", "should_set_omega_mask");

    u32 hstep_cnt = 0;
    u32 hstep_max = solver_config.h_max_subcycles_count;
    for (; hstep_cnt < hstep_max; hstep_cnt++) {

        build_ghost_cache(time_val + dt);
        merge_position_ghost();
        build_merged_pos_trees();
        compute_presteps_rint();
        start_neighbors_cache();

        _epsilon_h = utility.make_compute_field<Tscal>("epsilon_h", 1, Tscal(100));
        _h_old     = utility.save_field<Tscal>(ihpart, "h_old");

        Tscal max_eps_h;

        if (solver_config.gpart_mass == 0) {
            shambase::throw_with_loc<std::runtime_error>(sham::format(
                "invalid gpart_mass {}, this configuration can not converge.\n"
                "Please set it using either model.set_particle_mass(pmass) or "
                "cfg.set_particle_mass(pmass)",
                solver_config.gpart_mass));
        }

        // sizes
        std::shared_ptr<shamrock::solvergraph::Indexes<u32>> sizes
            = std::make_shared<shamrock::solvergraph::Indexes<u32>>("", "");
        scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
            sizes->indexes.add_obj(p.id_patch, pdat.get_obj_cnt());
        });

        // neigh cache
        auto &neigh_cache = storage.neigh_cache;

        // positions
        auto &pos_merged = storage.positions_with_ghosts;

        // old smoothing length field
        std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> hold
            = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("", "");
        shamrock::solvergraph::DDPatchDataFieldRef<Tscal> hold_refs = {};
        scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
            auto &field = _h_old.get_field(p.id_patch);
            hold_refs.add_obj(p.id_patch, std::ref(field));
        });
        hold->set_refs(hold_refs);

        // new smoothing length field
        std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> hnew
            = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("", "");
        shamrock::solvergraph::DDPatchDataFieldRef<Tscal> hnew_refs = {};
        scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
            auto &field = pdat.get_field<Tscal>(ihpart);
            hnew_refs.add_obj(p.id_patch, std::ref(field));
        });
        hnew->set_refs(hnew_refs);

        // epsilon field
        std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> eps_h
            = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("", "");
        shamrock::solvergraph::DDPatchDataFieldRef<Tscal> eps_h_refs = {};
        scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
            auto &field = _epsilon_h.get_field(p.id_patch);
            eps_h_refs.add_obj(p.id_patch, std::ref(field));
        });
        eps_h->set_refs(eps_h_refs);

        std::shared_ptr<shamrock::solvergraph::INode> smth_h_iter_ptr;

        using h_conf_density_based = typename SmoothingLengthConfig::DensityBased;
        using h_conf_neigh_lim     = typename SmoothingLengthConfig::DensityBasedNeighLim;
        using h_conf_bisect_nr     = typename SmoothingLengthConfig::DensityBasedBisectingNR;

        if (h_conf_density_based *conf
            = std::get_if<h_conf_density_based>(&solver_config.smoothing_length_config.config)) {
            std::shared_ptr<shammodels::sph::modules::IterateSmoothingLengthDensity<Tvec, Kernel>>
                smth_h_iter = std::make_shared<
                    shammodels::sph::modules::IterateSmoothingLengthDensity<Tvec, Kernel>>(
                    solver_config.gpart_mass,
                    solver_config.htol_up_coarse_cycle,
                    solver_config.htol_up_fine_cycle,
                    solver_config.epsilon_h);
            smth_h_iter->set_edges(sizes, neigh_cache, pos_merged, hold, hnew, eps_h);
            smth_h_iter_ptr = smth_h_iter;
        } else if (
            h_conf_neigh_lim *conf
            = std::get_if<h_conf_neigh_lim>(&solver_config.smoothing_length_config.config)) {
            std::shared_ptr<
                shammodels::sph::modules::IterateSmoothingLengthDensityNeighLim<Tvec, Kernel>>
                smth_h_iter_neigh_lim = std::make_shared<
                    shammodels::sph::modules::IterateSmoothingLengthDensityNeighLim<Tvec, Kernel>>(
                    solver_config.gpart_mass,
                    solver_config.htol_up_coarse_cycle,
                    solver_config.htol_up_fine_cycle,
                    conf->max_neigh_count,
                    solver_config.epsilon_h);
            smth_h_iter_neigh_lim->set_edges(
                sizes, neigh_cache, pos_merged, hold, hnew, eps_h, should_set_omega_mask);
            smth_h_iter_ptr = smth_h_iter_neigh_lim;
        } else if (
            h_conf_bisect_nr *conf
            = std::get_if<h_conf_bisect_nr>(&solver_config.smoothing_length_config.config)) {

            if (!storage.h_bisect_lo) {
                storage.h_bisect_lo = std::make_shared<shamrock::solvergraph::Field<Tscal>>(
                    1, "h_bisect_lo", "h_{\\rm lo}");
            }
            if (!storage.h_bisect_hi) {
                storage.h_bisect_hi = std::make_shared<shamrock::solvergraph::Field<Tscal>>(
                    1, "h_bisect_hi", "h_{\\rm hi}");
            }
            storage.h_bisect_lo->ensure_sizes(sizes->indexes);
            storage.h_bisect_hi->ensure_sizes(sizes->indexes);

            if (hstep_cnt == 0) {
                // fresh bisection bracket for this call to sph_prestep, mirrors the Python
                // bisect_NR_iterate_new_h init (lo=0, hi=+inf); NOT reset on ghost-rebuild
                // retries of the hstep_cnt loop.
                scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                    storage.h_bisect_lo->get(p.id_patch).override(Tscal(0));
                    storage.h_bisect_hi->get(p.id_patch).override(shambase::get_infty<Tscal>());
                });
            }

            std::shared_ptr<
                shammodels::sph::modules::IterateSmoothingLengthDensityBisectingNR<Tvec, Kernel>>
                smth_h_iter_bisect_nr
                = std::make_shared<shammodels::sph::modules::
                                       IterateSmoothingLengthDensityBisectingNR<Tvec, Kernel>>(
                    solver_config.gpart_mass,
                    solver_config.htol_up_coarse_cycle,
                    solver_config.htol_up_fine_cycle,
                    solver_config.epsilon_h);
            smth_h_iter_bisect_nr->set_edges(
                sizes,
                neigh_cache,
                pos_merged,
                hold,
                hnew,
                eps_h,
                storage.h_bisect_lo,
                storage.h_bisect_hi);
            smth_h_iter_ptr = smth_h_iter_bisect_nr;
        } else {
            shambase::throw_with_loc<std::runtime_error>("Invalid smoothing length configuration");
        }
        // iterate smoothing length

        std::shared_ptr<shamrock::solvergraph::IDataEdge<bool>> is_converged
            = shamrock::solvergraph::IDataEdge<bool>::make_shared("", "");

        shammodels::sph::modules::LoopSmoothingLengthIter<Tvec> loop_smth_h_iter(
            smth_h_iter_ptr, solver_config.epsilon_h, solver_config.h_iter_per_subcycles, false);
        loop_smth_h_iter.set_edges(eps_h, is_converged);

        loop_smth_h_iter.evaluate();

        if (!is_converged->data) {

            Tscal largest_h = 0;

            scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                largest_h = sham::max(largest_h, pdat.get_field<Tscal>(ihpart).compute_max());
            });
            Tscal global_largest_h = shamalgs::collective::allreduce_max(largest_h);

            std::string add_info = "";
            u64 cnt_unconverged  = 0;
            scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                sham::DeviceBuffer<u32> idx_err
                    = _epsilon_h.get_field(p.id_patch).get_ids_where([](auto access, u32 id) {
                          return access[id] == -1;
                      });

                if (hstep_cnt == hstep_max - 1) {
                    if (idx_err.get_size() > 0) {
                        add_info += "\n    patch " + std::to_string(p.id_patch) + " ";
                        add_info += "errored parts : \n";

                        sham::DeviceBuffer<Tvec> &xyz    = pdat.get_field_buf_ref<Tvec>(0);
                        sham::DeviceBuffer<Tscal> &hpart = pdat.get_field_buf_ref<Tscal>(ihpart);

                        auto pos = xyz.copy_to_stdvec();
                        auto h   = hpart.copy_to_stdvec();

                        for (u32 i : idx_err.copy_to_stdvec()) {
                            add_info
                                += sham::format("{} - pos : {}, hpart : {}\n", i, pos[i], h[i]);
                        }
                    }
                }

                cnt_unconverged += idx_err.get_size();
            });

            u64 global_cnt_unconverged = shamalgs::collective::allreduce_sum(cnt_unconverged);

            if (shamcomm::world_rank() == 0) {
                logger::warn_ln(
                    "Smoothinglength",
                    "smoothing length is not converged, rerunning the iterator ...\n     largest h "
                    "=",
                    global_largest_h,
                    "unconverged cnt =",
                    global_cnt_unconverged,
                    add_info);
            }

            reset_ghost_handler();
            clear_ghost_cache();

            shambase::get_check_ref(storage.part_counts).free_alloc();
            shambase::get_check_ref(storage.part_counts_with_ghost).free_alloc();
            shambase::get_check_ref(storage.positions_with_ghosts).free_alloc();
            shambase::get_check_ref(storage.hpart_with_ghosts).free_alloc();

            storage.merged_xyzh.reset();

            clear_merged_pos_trees();
            reset_presteps_rint();
            reset_neighbors_cache();

            // scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchData &pdat) {
            //     pdat.synchronize_buf();
            // });

            continue;
        }

        // The hpart is not valid anymore in ghost zones since we iterated it's value
        shambase::get_check_ref(storage.hpart_with_ghosts).free_alloc();

        _epsilon_h.reset();
        _h_old.reset();
        break;
    }

    if (hstep_cnt == hstep_max) {
        logger::err_ln("SPH", "the h iterator is not converged after", hstep_cnt, "iterations");
    }

    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> hnew_edge
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("", "");
    shamrock::solvergraph::DDPatchDataFieldRef<Tscal> hnew_refs = {};
    scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
        auto &field = pdat.get_field<Tscal>(ihpart);
        hnew_refs.add_obj(p.id_patch, std::ref(field));
    });
    hnew_edge->set_refs(hnew_refs);

    modules::NodeComputeOmega<Tvec, Kern> compute_omega{solver_config.gpart_mass};
    compute_omega.set_edges(
        storage.part_counts,
        storage.neigh_cache,
        storage.positions_with_ghosts,
        hnew_edge,
        storage.omega);
    compute_omega.evaluate();

    if (solver_config.smoothing_length_config.is_density_based_neigh_lim()) {
        // if the h limiter is triggered, omega does not hold it's sense of dh/dr anymore
        // so we set it to 1, this effectively is equivalent of disabling the energy correction
        // term corresponding to dh/dr
        modules::SetWhenMask<Tscal> set_omega_mask{1};
        set_omega_mask.set_edges(storage.part_counts, should_set_omega_mask, storage.omega);
        set_omega_mask.evaluate();
    }
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::init_ghost_layout() {

    storage.ghost_layout = std::make_shared<shamrock::patch::PatchDataLayerLayout>();

    shamrock::patch::PatchDataLayerLayout &ghost_layout
        = shambase::get_check_ref(storage.ghost_layout);

    solver_config.set_ghost_layout(ghost_layout);

    storage.xyzh_ghost_layout = std::make_shared<shamrock::patch::PatchDataLayerLayout>();
    storage.xyzh_ghost_layout->template add_field<Tvec>("xyz", 1);
    storage.xyzh_ghost_layout->template add_field<Tscal>("hpart", 1);
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::compute_presteps_rint() {

    StackEntry stack_loc{};

    auto &xyzh_merged = storage.merged_xyzh.get();
    auto dev_sched    = shamsys::instance::get_compute_scheduler_ptr();

    storage.rtree_rint_field.set(
        storage.merged_pos_trees.get().template map<shamtree::KarrasRadixTreeField<Tscal>>(
            [&](u64 id, RTree &rtree) -> shamtree::KarrasRadixTreeField<Tscal> {
                shamrock::patch::PatchDataLayer &tmp = xyzh_merged.get(id);
                auto &buf                            = tmp.get_field_buf_ref<Tscal>(1);
                auto buf_int = shamtree::new_empty_karras_radix_tree_field<Tscal>();

                auto ret = shamtree::compute_tree_field_max_field<Tscal>(
                    rtree.structure,
                    rtree.reduced_morton_set.get_leaf_cell_iterator(),
                    std::move(buf_int),
                    buf);

                // the old tree used to increase the size of the hmax of the tree nodes by the
                // tolerance so we do it also with the new tree, maybe we should move that somewhere
                // else.
                sham::kernel_call(
                    dev_sched->get_queue(),
                    sham::MultiRef{},
                    sham::MultiRef{ret.buf_field},
                    ret.buf_field.get_size(),
                    [htol = solver_config.htol_up_coarse_cycle](u32 i, Tscal *h_tree) {
                        h_tree[i] *= htol;
                    });

                return std::move(ret);
            }));
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::reset_presteps_rint() {
    storage.rtree_rint_field.reset();
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::start_neighbors_cache() {
    shammodels::sph::modules::NeighbourCache<Tvec, u_morton, Kern> neigh_cache_builder(
        context, solver_config, storage);

    switch (solver_config.neigh_cache_strategy) {
    case NeighCacheStrategy::SingleStage: neigh_cache_builder.start_neighbors_cache(); break;
    case NeighCacheStrategy::TwoStage: neigh_cache_builder.start_neighbors_cache_2stages(); break;
    case NeighCacheStrategy::SingleStageSharedOffload:
        neigh_cache_builder.start_neighbors_cache_shared_offload();
        break;
    case NeighCacheStrategy::TwoStageSharedOffload:
        neigh_cache_builder.start_neighbors_cache_2stages_shared_offload();
        break;
    default: shambase::throw_unimplemented("unknown neighbours cache strategy");
    }

    if (solver_config.show_neigh_stats) {
        auto &pos_merged        = storage.positions_with_ghosts;
        auto &neigh_cache       = storage.neigh_cache;
        auto &hpart_with_ghosts = storage.hpart_with_ghosts;
        auto &part_counts       = storage.part_counts;

        modules::ComputeNeighStats<Tvec> compute_neigh_stats(Kernel::Rkern);

        compute_neigh_stats.set_edges(part_counts, neigh_cache, pos_merged, hpart_with_ghosts);
        compute_neigh_stats.evaluate();
    }
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::reset_neighbors_cache() {
    // storage.neighbors_cache.reset();
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::communicate_merge_ghosts_fields() {

    StackEntry stack_loc{};

    shambase::Timer timer_interf;
    timer_interf.start();

    using namespace shamrock;
    using namespace shamrock::patch;

    bool has_alphaAV_field    = solver_config.has_field_alphaAV();
    bool has_soundspeed_field = solver_config.ghost_has_soundspeed();

    bool has_b_field       = solver_config.has_field_b_on_rho();
    bool has_psi_field     = solver_config.has_field_psi_on_ch();
    bool has_curl_b_field  = solver_config.has_field_curl_b();
    bool has_epsilon_field = solver_config.dust_config.has_epsilon_field();
    bool has_deltav_field  = solver_config.dust_config.has_deltav_field();
    bool has_s_j_field     = solver_config.dust_config.has_s_j_field();
    bool has_eta_field     = solver_config.has_field_eta();

    PatchDataLayerLayout &pdl = scheduler().pdl_old();
    const u32 ixyz            = pdl.get_field_idx<Tvec>("xyz");
    const u32 ivxyz           = pdl.get_field_idx<Tvec>("vxyz");
    const u32 iaxyz           = pdl.get_field_idx<Tvec>("axyz");
    const u32 iuint           = pdl.get_field_idx<Tscal>("uint");
    const u32 iduint          = pdl.get_field_idx<Tscal>("duint");
    const u32 ihpart          = pdl.get_field_idx<Tscal>("hpart");

    const u32 ialpha_AV   = (has_alphaAV_field) ? pdl.get_field_idx<Tscal>("alpha_AV") : 0;
    const u32 isoundspeed = (has_soundspeed_field) ? pdl.get_field_idx<Tscal>("soundspeed") : 0;

    const u32 iB_on_rho   = (has_b_field) ? pdl.get_field_idx<Tvec>("B/rho") : 0;
    const u32 idB_on_rho  = (has_b_field) ? pdl.get_field_idx<Tvec>("dB/rho") : 0;
    const u32 ipsi_on_ch  = (has_psi_field) ? pdl.get_field_idx<Tscal>("psi/ch") : 0;
    const u32 idpsi_on_ch = (has_psi_field) ? pdl.get_field_idx<Tscal>("dpsi/ch") : 0;
    const u32 icurlB      = (has_curl_b_field) ? pdl.get_field_idx<Tvec>("curlB") : 0;

    bool do_MHD_debug       = solver_config.do_MHD_debug();
    const u32 imag_pressure = (do_MHD_debug) ? pdl.get_field_idx<Tvec>("mag_pressure") : -1;
    const u32 imag_tension  = (do_MHD_debug) ? pdl.get_field_idx<Tvec>("mag_tension") : -1;
    const u32 igas_pressure = (do_MHD_debug) ? pdl.get_field_idx<Tvec>("gas_pressure") : -1;
    const u32 itensile_corr = (do_MHD_debug) ? pdl.get_field_idx<Tvec>("tensile_corr") : -1;
    const u32 ipsi_propag   = (do_MHD_debug) ? pdl.get_field_idx<Tscal>("psi_propag") : -1;
    const u32 ipsi_diff     = (do_MHD_debug) ? pdl.get_field_idx<Tscal>("psi_diff") : -1;
    const u32 ipsi_cons     = (do_MHD_debug) ? pdl.get_field_idx<Tscal>("psi_cons") : -1;
    const u32 iu_mhd        = (do_MHD_debug) ? pdl.get_field_idx<Tscal>("u_mhd") : -1;

    const u32 iepsilon = (has_epsilon_field) ? pdl.get_field_idx<Tscal>("epsilon") : 0;
    const u32 ideltav  = (has_deltav_field) ? pdl.get_field_idx<Tvec>("deltav") : 0;
    const u32 is_j     = (has_s_j_field) ? pdl.get_field_idx<Tscal>("s_j") : 0;

    const u32 ieta_o  = (has_eta_field) ? pdl.get_field_idx<Tscal>("eta_o") : 0;
    const u32 ieta_h  = (has_eta_field) ? pdl.get_field_idx<Tscal>("eta_h") : 0;
    const u32 ieta_ad = (has_eta_field) ? pdl.get_field_idx<Tscal>("eta_ad") : 0;

    auto &ghost_layout_ptr                              = storage.ghost_layout;
    shamrock::patch::PatchDataLayerLayout &ghost_layout = shambase::get_check_ref(ghost_layout_ptr);
    u32 ihpart_interf = ghost_layout.get_field_idx<Tscal>("hpart");
    u32 iuint_interf  = ghost_layout.get_field_idx<Tscal>("uint");
    u32 ivxyz_interf  = ghost_layout.get_field_idx<Tvec>("vxyz");
    u32 iomega_interf = ghost_layout.get_field_idx<Tscal>("omega");

    const u32 iaxyz_interf
        = (solver_config.has_axyz_in_ghost()) ? ghost_layout.get_field_idx<Tvec>("axyz") : 0;

    const u32 isoundspeed_interf
        = (has_soundspeed_field) ? ghost_layout.get_field_idx<Tscal>("soundspeed") : 0;

    const u32 iB_interf     = (has_b_field) ? ghost_layout.get_field_idx<Tvec>("B/rho") : 0;
    const u32 ipsi_interf   = (has_psi_field) ? ghost_layout.get_field_idx<Tscal>("psi/ch") : 0;
    const u32 icurlB_interf = (has_curl_b_field) ? ghost_layout.get_field_idx<Tvec>("curlB") : 0;

    const u32 iepsilon_interf
        = (has_epsilon_field) ? ghost_layout.get_field_idx<Tscal>("epsilon") : 0;
    const u32 ideltav_interf = (has_deltav_field) ? ghost_layout.get_field_idx<Tvec>("deltav") : 0;
    const u32 is_j_interf    = (has_s_j_field) ? ghost_layout.get_field_idx<Tscal>("s_j") : 0;

    const u32 ieta_o_interf  = (has_eta_field) ? ghost_layout.get_field_idx<Tscal>("eta_o") : 0;
    const u32 ieta_h_interf  = (has_eta_field) ? ghost_layout.get_field_idx<Tscal>("eta_h") : 0;
    const u32 ieta_ad_interf = (has_eta_field) ? ghost_layout.get_field_idx<Tscal>("eta_ad") : 0;

    using InterfaceBuildInfos = typename sph::BasicSPHGhostHandler<Tvec>::InterfaceBuildInfos;

    sph::BasicSPHGhostHandler<Tvec> &ghost_handle = storage.ghost_handler.get();
    shamrock::solvergraph::Field<Tscal> &omega    = shambase::get_check_ref(storage.omega);

    // The acceleration in the ghosts is used for d(div v)/dt, which needs the total acceleration.
    // With substepping axyz only holds the slow one, so send axyz_total instead.
    const bool ghost_axyz_total
        = solver_config.has_axyz_in_ghost() && solver_config.do_substepping();
    if (ghost_axyz_total) {
        storage.solver_graph.get_node_ref_base("substep_compute_axyz_total").evaluate();
    }
    auto get_axyz_src = [&](u64 id_patch, PatchDataLayer &pdat) -> PatchDataField<Tvec> & {
        return ghost_axyz_total ? storage.solver_graph
                                      .template get_edge_ref<shamrock::solvergraph::Field<Tvec>>(
                                          "substep_axyz_total")
                                      .get(id_patch)
                                : pdat.get_field<Tvec>(iaxyz);
    };

    auto pdat_interf = ghost_handle.template build_interface_native<PatchDataLayer>(
        storage.ghost_patch_cache.get(),
        [&](u64 sender, u64, InterfaceBuildInfos binfo, sham::DeviceBuffer<u32> &buf_idx, u32 cnt) {
            PatchDataLayer pdat(ghost_layout_ptr);

            pdat.reserve(cnt);

            return pdat;
        });

    ghost_handle.template modify_interface_native<PatchDataLayer>(
        storage.ghost_patch_cache.get(),
        pdat_interf,
        [&](u64 sender,
            u64,
            InterfaceBuildInfos binfo,
            sham::DeviceBuffer<u32> &buf_idx,
            u32 cnt,
            PatchDataLayer &pdat) {
            PatchDataLayer &sender_patch        = scheduler().patch_data.get_pdat(sender);
            PatchDataField<Tscal> &sender_omega = omega.get(sender);

            sender_patch.get_field<Tscal>(ihpart).append_subset_to(
                buf_idx, cnt, pdat.get_field<Tscal>(ihpart_interf));
            sender_patch.get_field<Tscal>(iuint).append_subset_to(
                buf_idx, cnt, pdat.get_field<Tscal>(iuint_interf));

            if (solver_config.has_axyz_in_ghost()) {
                get_axyz_src(sender, sender_patch)
                    .append_subset_to(buf_idx, cnt, pdat.get_field<Tvec>(iaxyz_interf));
            }

            sender_patch.get_field<Tvec>(ivxyz).append_subset_to(
                buf_idx, cnt, pdat.get_field<Tvec>(ivxyz_interf));

            sender_omega.append_subset_to(buf_idx, cnt, pdat.get_field<Tscal>(iomega_interf));

            if (has_soundspeed_field) {
                sender_patch.get_field<Tscal>(isoundspeed)
                    .append_subset_to(buf_idx, cnt, pdat.get_field<Tscal>(isoundspeed_interf));
            }

            if (has_b_field) {
                sender_patch.get_field<Tvec>(iB_on_rho).append_subset_to(
                    buf_idx, cnt, pdat.get_field<Tvec>(iB_interf));
            }

            if (has_psi_field) {
                sender_patch.get_field<Tscal>(ipsi_on_ch)
                    .append_subset_to(buf_idx, cnt, pdat.get_field<Tscal>(ipsi_interf));
            }

            if (has_curl_b_field) {
                sender_patch.get_field<Tvec>(icurlB).append_subset_to(
                    buf_idx, cnt, pdat.get_field<Tvec>(icurlB_interf));
            }

            if (has_epsilon_field) {
                sender_patch.get_field<Tscal>(iepsilon).append_subset_to(
                    buf_idx, cnt, pdat.get_field<Tscal>(iepsilon_interf));
            }

            if (has_deltav_field) {
                sender_patch.get_field<Tvec>(ideltav).append_subset_to(
                    buf_idx, cnt, pdat.get_field<Tvec>(ideltav_interf));
            }

            if (has_s_j_field) {
                sender_patch.get_field<Tscal>(is_j).append_subset_to(
                    buf_idx, cnt, pdat.get_field<Tscal>(is_j_interf));
            }

            if (has_eta_field) {
                sender_patch.get_field<Tscal>(ieta_o).append_subset_to(
                    buf_idx, cnt, pdat.get_field<Tscal>(ieta_o_interf));
                sender_patch.get_field<Tscal>(ieta_h).append_subset_to(
                    buf_idx, cnt, pdat.get_field<Tscal>(ieta_h_interf));
                sender_patch.get_field<Tscal>(ieta_ad).append_subset_to(
                    buf_idx, cnt, pdat.get_field<Tscal>(ieta_ad_interf));
            }
        });

    ghost_handle.template modify_interface_native<PatchDataLayer>(
        storage.ghost_patch_cache.get(),
        pdat_interf,
        [&](u64 sender,
            u64,
            InterfaceBuildInfos binfo,
            sham::DeviceBuffer<u32> &buf_idx,
            u32 cnt,
            PatchDataLayer &pdat) {
            if (sycl::length(binfo.offset_speed) > 0) {
                pdat.get_field<Tvec>(ivxyz_interf).apply_offset(binfo.offset_speed);
            }
        });

    shambase::DistributedDataShared<PatchDataLayer> interf_pdat = ghost_handle.communicate_pdat(
        ghost_layout_ptr,
        std::move(pdat_interf),
        storage.exchange_gz_node,
        solver_config.show_ghost_zone_graph);

    std::map<u64, u64> sz_interf_map;
    interf_pdat.for_each([&](u64 s, u64 r, PatchDataLayer &pdat_interf) {
        sz_interf_map[r] += pdat_interf.get_obj_cnt();
    });

    storage.merged_patchdata_ghost.set(
        ghost_handle.template merge_native<PatchDataLayer, PatchDataLayer>(
            std::move(interf_pdat),
            [&](const shamrock::patch::Patch p, shamrock::patch::PatchDataLayer &pdat) {
                PatchDataLayer pdat_new(ghost_layout_ptr);

                u32 or_elem = pdat.get_obj_cnt();
                pdat_new.reserve(or_elem + sz_interf_map[p.id_patch]);
                u32 total_elements = or_elem;

                PatchDataField<Tscal> &cur_omega = omega.get(p.id_patch);

                pdat_new.get_field<Tscal>(ihpart_interf).insert(pdat.get_field<Tscal>(ihpart));
                pdat_new.get_field<Tscal>(iuint_interf).insert(pdat.get_field<Tscal>(iuint));
                pdat_new.get_field<Tvec>(ivxyz_interf).insert(pdat.get_field<Tvec>(ivxyz));

                if (solver_config.has_axyz_in_ghost()) {
                    pdat_new.get_field<Tvec>(iaxyz_interf).insert(get_axyz_src(p.id_patch, pdat));
                }

                pdat_new.get_field<Tscal>(iomega_interf).insert(cur_omega);

                if (has_soundspeed_field) {
                    pdat_new.get_field<Tscal>(isoundspeed_interf)
                        .insert(pdat.get_field<Tscal>(isoundspeed));
                }

                if (has_b_field) {
                    pdat_new.get_field<Tvec>(iB_interf).insert(pdat.get_field<Tvec>(iB_on_rho));
                }

                if (has_psi_field) {
                    pdat_new.get_field<Tscal>(ipsi_interf)
                        .insert(pdat.get_field<Tscal>(ipsi_on_ch));
                }

                if (has_curl_b_field) {
                    pdat_new.get_field<Tvec>(icurlB_interf).insert(pdat.get_field<Tvec>(icurlB));
                }

                if (has_epsilon_field) {
                    pdat_new.get_field<Tscal>(iepsilon_interf)
                        .insert(pdat.get_field<Tscal>(iepsilon));
                }

                if (has_deltav_field) {
                    pdat_new.get_field<Tvec>(ideltav_interf).insert(pdat.get_field<Tvec>(ideltav));
                }

                if (has_s_j_field) {
                    pdat_new.get_field<Tscal>(is_j_interf).insert(pdat.get_field<Tscal>(is_j));
                }

                if (has_eta_field) {
                    pdat_new.get_field<Tscal>(ieta_o_interf).insert(pdat.get_field<Tscal>(ieta_o));
                    pdat_new.get_field<Tscal>(ieta_h_interf).insert(pdat.get_field<Tscal>(ieta_h));
                    pdat_new.get_field<Tscal>(ieta_ad_interf)
                        .insert(pdat.get_field<Tscal>(ieta_ad));
                }

                pdat_new.check_field_obj_cnt_match();

                return pdat_new;
            },
            [](PatchDataLayer &pdat, PatchDataLayer &pdat_interf) {
                pdat.insert_elements(pdat_interf);
            }));

    timer_interf.stop();
    storage.timings_details.interface += timer_interf.elapsed_sec();
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::reset_merge_ghosts_fields() {
    storage.merged_patchdata_ghost.reset();
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// start artificial viscosity section //////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::update_artificial_viscosity(Tscal dt) {

    sph::modules::UpdateViscosity<Tvec, Kern>(context, solver_config, storage)
        .update_artificial_viscosity(dt);
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::update_j() {

    using namespace shamrock::patch;
    PatchDataLayerLayout &pdl = scheduler().pdl_old();

    const u32 iB_on_rho = pdl.get_field_idx<Tvec>("B/rho");
    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> B_on_rho_edge
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("", "");

    shamrock::patch::PatchDataLayerLayout &ghost_layout
        = shambase::get_check_ref(storage.ghost_layout.get());
    u32 iB_on_rho_interf = ghost_layout.get_field_idx<Tvec>("B/rho");
    u32 ihpart_interf    = ghost_layout.get_field_idx<Tscal>("hpart");

    shamrock::solvergraph::DDPatchDataFieldRef<Tvec> B_on_rho_refs = {};
    scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
        auto &field = storage.merged_patchdata_ghost.get()
                          .get(p.id_patch)
                          .template get_field<Tvec>(iB_on_rho_interf);
        B_on_rho_refs.add_obj(p.id_patch, std::ref(field));
    });

    B_on_rho_edge->set_refs(B_on_rho_refs);

    // Use the "hpart" field of merged_patchdata_ghost (refreshed every corrector iteration by
    // communicate_merge_ghosts_fields(), same as update_derivs)
    std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> hpart_edge
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("", "");

    shamrock::solvergraph::DDPatchDataFieldRef<Tscal> hpart_refs = {};
    scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
        auto &field = storage.merged_patchdata_ghost.get()
                          .get(p.id_patch)
                          .template get_field<Tscal>(ihpart_interf);
        hpart_refs.add_obj(p.id_patch, std::ref(field));
    });

    hpart_edge->set_refs(hpart_refs);

    Tscal const mu_0 = solver_config.get_constant_mu_0();

    shambase::get_check_ref(storage.MagCurrentJ);
    // use MagCurrenJ: on active particles (no gz)
    modules::NodeComputeJ<Tvec, Kern> computeJ{solver_config.gpart_mass, mu_0};
    computeJ.set_edges(
        storage.part_counts,
        storage.neigh_cache,
        storage.positions_with_ghosts,
        hpart_edge,
        storage.omega,
        B_on_rho_edge,
        storage.MagCurrentJ);

    computeJ.evaluate();
}

////////////////////////////////////////////////////////////////////////////////////////////////////
// end artificial viscosity section ////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::compute_eos_fields() {

    modules::ComputeEos<Tvec, Kern>(context, solver_config, storage).compute_eos();
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::reset_eos_fields() {
    shambase::get_check_ref(storage.pressure).free_alloc();
    shambase::get_check_ref(storage.soundspeed).free_alloc();
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::prepare_corrector() {

    StackEntry stack_loc{};

    using namespace shamrock;
    using namespace shamrock::patch;
    shamrock::SchedulerUtility utility(scheduler());
    PatchDataLayerLayout &pdl = scheduler().pdl_old();

    bool has_b_field       = solver_config.has_field_b_on_rho();
    bool has_psi_field     = solver_config.has_field_psi_on_ch();
    bool has_epsilon_field = solver_config.dust_config.has_epsilon_field();
    bool has_deltav_field  = solver_config.dust_config.has_deltav_field();
    bool has_s_j_field     = solver_config.dust_config.has_s_j_field();

    const u32 iduint      = pdl.get_field_idx<Tscal>("duint");
    const u32 iaxyz       = pdl.get_field_idx<Tvec>("axyz");
    const u32 idB_on_rho  = (has_b_field) ? pdl.get_field_idx<Tvec>("dB/rho") : 0;
    const u32 idpsi_on_ch = (has_psi_field) ? pdl.get_field_idx<Tscal>("dpsi/ch") : 0;

    shamlog_debug_ln("sph::BasicGas", "save old fields");
    storage.old_axyz.set(utility.save_field<Tvec>(iaxyz, "axyz_old"));
    storage.old_duint.set(utility.save_field<Tscal>(iduint, "duint_old"));

    if (has_b_field) {
        storage.old_dB_on_rho.set(utility.save_field<Tvec>(idB_on_rho, "dB/rho_old"));
    }
    if (has_psi_field) {
        storage.old_dpsi_on_ch.set(utility.save_field<Tscal>(idpsi_on_ch, "dpsi/ch_old"));
    }
    if (has_epsilon_field) {
        storage.old_dtepsilon.set(
            utility.save_field<Tscal>(pdl.get_field_idx<Tscal>("dtepsilon"), "dtepsilon_old"));
    }
    if (has_deltav_field) {
        storage.old_dtdeltav.set(
            utility.save_field<Tvec>(pdl.get_field_idx<Tvec>("dtdeltav"), "dtdeltav_old"));
    }
    if (has_s_j_field) {
        storage.old_ds_j_dt.set(
            utility.save_field<Tscal>(pdl.get_field_idx<Tscal>("ds_j_dt"), "ds_j_dt_old"));
    }
}

template<class T>
void map_field_refs(
    PatchScheduler &sched, u32 field_idx, shamrock::solvergraph::FieldRefs<T> &refs) {

    using namespace shamrock::solvergraph;
    using namespace shamrock::patch;

    shamrock::solvergraph::DDPatchDataFieldRef<T> field_refs = {};
    sched.for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
        auto &field = pdat.get_field<T>(field_idx);
        field_refs.add_obj(p.id_patch, std::ref(field));
    });
    refs.set_refs(field_refs);
}

template<class T>
void map_field_refs_ext(
    PatchScheduler &sched,
    shambase::DistributedData<shamrock::patch::PatchDataLayer> &mpdats,
    u32 field_idx,
    shamrock::solvergraph::FieldRefs<T> &refs) {

    using namespace shamrock::solvergraph;
    using namespace shamrock::patch;

    shamrock::solvergraph::DDPatchDataFieldRef<T> field_refs = {};
    sched.for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
        PatchDataLayer &mpdat = mpdats.get(p.id_patch);
        auto &field           = mpdat.get_field<T>(field_idx);
        field_refs.add_obj(p.id_patch, std::ref(field));
    });
    refs.set_refs(field_refs);
}

template<class T>
void map_field_refs_ext(
    PatchScheduler &sched,
    shamrock::ComputeField<T> &field_data,
    shamrock::solvergraph::FieldRefs<T> &refs) {

    using namespace shamrock::solvergraph;
    using namespace shamrock::patch;

    shamrock::solvergraph::DDPatchDataFieldRef<T> field_refs = {};
    sched.for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
        auto &field = field_data.get_field(p.id_patch);
        field_refs.add_obj(p.id_patch, std::ref(field));
    });
    refs.set_refs(field_refs);
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::update_eta_semi_constant() {

    using namespace shamrock::patch;
    PatchDataLayerLayout &pdl = scheduler().pdl_old();

    Cfg_MHD cfg_mhd = solver_config.mhd_config;
    auto &nimhd
        = shambase::get_check_ref(std::get_if<typename Cfg_MHD::NonIdealMHD>(&cfg_mhd.configMHD));

    auto B_on_rho_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("B_on_rho", "B/\\rho");
    auto hpart_refs = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("hpart", "h");
    auto eta_o_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("eta_o", "\\eta_{O}");
    auto eta_h_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("eta_h", "\\eta_{H}");
    auto eta_ad_refs
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("eta_ad", "\\eta_{AD}");

    map_field_refs(scheduler(), pdl.get_field_idx<Tvec>("B/rho"), *B_on_rho_refs);
    map_field_refs(scheduler(), pdl.get_field_idx<Tscal>("hpart"), *hpart_refs);
    map_field_refs(scheduler(), pdl.get_field_idx<Tscal>("eta_o"), *eta_o_refs);
    map_field_refs(scheduler(), pdl.get_field_idx<Tscal>("eta_h"), *eta_h_refs);
    map_field_refs(scheduler(), pdl.get_field_idx<Tscal>("eta_ad"), *eta_ad_refs);

    ComputeEtaSemiConstant<Tvec, Kern> compute_eta{
        solver_config.gpart_mass,
        solver_config.get_constant_mu_0(),
        nimhd.etaO,
        nimhd.etaH,
        nimhd.etaAD};
    compute_eta.set_edges(
        storage.part_counts, B_on_rho_refs, hpart_refs, eta_o_refs, eta_h_refs, eta_ad_refs);
    compute_eta.evaluate();
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::update_derivs(Tscal dt_hydro) {

    // if one fluid is enabled time to compute the stopping times
    if (solver_config.dust_config.has_s_j_field()) {

        auto &cfg = solver_config.dust_config;
        u32 ndust = cfg.get_dust_nvar();

        using DustConfig = typename Config::DustConfig;

        using None                  = typename DustConfig::None;
        using ConstantStoppingTimes = typename DustConfig::ConstantStoppingTimes;
        using EpsteinDrag           = typename DustConfig::EpsteinDrag;

        shamrock::patch::PatchDataLayerLayout &ghost_layout
            = shambase::get_check_ref(storage.ghost_layout.get());
        shamrock::patch::PatchDataLayerLayout &pdl = scheduler().pdl_old();

        u32 ihpart_interf = ghost_layout.get_field_idx<Tscal>("hpart");

        auto &part_counts_with_ghost = storage.part_counts_with_ghost;
        auto &part_counts            = storage.part_counts;

        shambase::DistributedData<shamrock::patch::PatchDataLayer> &mpdats
            = storage.merged_patchdata_ghost.get();

        std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> hpart_refs
            = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("hpart", "h");
        { // if was just reset before this call
            shambase::get_check_ref(hpart_refs)
                .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                    [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                        return std::ref(mpdat.get_field<Tscal>(ihpart_interf));
                    }));
        }

        auto gpart_mass
            = storage.solver_graph.template get_edge_ptr<shamrock::solvergraph::IDataEdge<Tscal>>(
                "gpart_mass");
        auto t_j_field
            = storage.solver_graph.template get_edge_ptr<shamrock::solvergraph::Field<Tscal>>(
                "Ts_j");

        if (std::holds_alternative<None>(cfg.dust_drag_mode)) {

            throw "bro WTF";

        } else if (
            ConstantStoppingTimes *cfg_drag
            = std::get_if<ConstantStoppingTimes>(&cfg.dust_drag_mode)) {

            std::shared_ptr<shamrock::solvergraph::IDataEdge<std::vector<Tscal>>> input_t_j
                = shamrock::solvergraph::IDataEdge<std::vector<Tscal>>::make_shared("", "");
            input_t_j->data = cfg_drag->stopping_times;

            std::shared_ptr<modules::SetDustStoppingTimeConstant<Tvec>> node_set_tj
                = std::make_shared<modules::SetDustStoppingTimeConstant<Tvec>>(ndust);
            {
                node_set_tj->set_edges(input_t_j, part_counts_with_ghost, t_j_field);
            }
            node_set_tj->evaluate();

        } else if (EpsteinDrag *cfg_drag = std::get_if<EpsteinDrag>(&cfg.dust_drag_mode)) {

            std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> input_gamma
                = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("", "");
            input_gamma->data = cfg_drag->gamma;

            std::shared_ptr<shamrock::solvergraph::IDataEdge<std::vector<Tscal>>> input_sgrain_j
                = shamrock::solvergraph::IDataEdge<std::vector<Tscal>>::make_shared("", "");
            input_sgrain_j->data = cfg_drag->grains_sizes;

            std::shared_ptr<shamrock::solvergraph::IDataEdge<std::vector<Tscal>>> input_rho_grain_j
                = shamrock::solvergraph::IDataEdge<std::vector<Tscal>>::make_shared("", "");
            input_rho_grain_j->data = cfg_drag->grains_densities;

            std::shared_ptr<modules::SetDustStoppingTimeEpstein<Tvec, Kern>> node_set_tj
                = std::make_shared<modules::SetDustStoppingTimeEpstein<Tvec, Kern>>(ndust);
            {
                node_set_tj->set_edges(
                    gpart_mass,
                    input_gamma,
                    input_sgrain_j,
                    input_rho_grain_j,
                    part_counts_with_ghost,
                    hpart_refs,
                    storage.soundspeed,
                    t_j_field);
            }
            node_set_tj->evaluate();
        }

        if (cfg.ballabio_ts_limiter) {
            std::shared_ptr<modules::BallabioTsLimiter<Tvec>> node_ballabio_ts_limiter
                = std::make_shared<modules::BallabioTsLimiter<Tvec>>(ndust);
            {
                node_ballabio_ts_limiter->set_edges(
                    part_counts_with_ghost, hpart_refs, storage.soundspeed, t_j_field);
            }
            node_ballabio_ts_limiter->evaluate();
        }

        // delta v computation (for CFL or other uses e.g. COALA)
        auto &pressure_field = storage.pressure;
        auto &xyz_refs       = storage.positions_with_ghosts;

        std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> omega_refs
            = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("omega", "omega");
        {
            u32 iomega_interf = ghost_layout.get_field_idx<Tscal>("omega");
            shambase::get_check_ref(omega_refs)
                .set_refs(mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                    [iomega_interf](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                        return std::ref(mpdat.get_field<Tscal>(iomega_interf));
                    }));
        }

        std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> s_j_refs
            = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("s_j", "s_j");
        {
            u32 is_j_interf = ghost_layout.get_field_idx<Tscal>("s_j");
            shambase::get_check_ref(s_j_refs).set_refs(
                mpdats.map<std::reference_wrapper<PatchDataField<Tscal>>>(
                    [is_j_interf](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                        return std::ref(mpdat.get_field<Tscal>(is_j_interf));
                    }));
        }

        std::shared_ptr<shamrock::solvergraph::Field<Tvec>> grad_P_on_rho
            = std::make_shared<shamrock::solvergraph::Field<Tvec>>(1, "grad P/rho", "grad P/rho");

        u32 idelta_v = pdl.get_field_idx<Tvec>("delta_v");

        std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> delta_v
            = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("Delta v", "Delta v");
        map_field_refs(scheduler(), idelta_v, *delta_v);

        auto press_grad_node = std::make_shared<modules::NodeComputePressureGrad<Tvec, Kern>>();
        auto delta_v_node    = std::make_shared<modules::MonoFluidTVADeltav<Tvec, Kern>>(ndust);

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

        press_grad_node->evaluate();
        delta_v_node->evaluate();
    }

    modules::UpdateDerivs<Tvec, Kern> derivs(context, solver_config, storage);
    derivs.update_derivs(dt_hydro);

    storage.solver_graph.get_node_ref_base("external_forces").evaluate();

    if (solver_config.has_field_freeze_flag()) {
        // must come after every contribution to the derivatives (hydro, MHD, dust, ext forces)
        storage.solver_graph.get_node_ref_base("freeze boundary particles").evaluate();
    }
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::init_add_ext_forces_graph() {
    ////////////////////////////////////////////////////////////////////////////////////////////
    /// temporary move from modules::ExternalForces::add_ext_forces
    ////////////////////////////////////////////////////////////////////////////////////////////
    {
        using EF_ShearingBoxForce      = typename Config::ExtForceConfig::ShearingBoxForce;
        using EF_VerticalDiscPotential = typename Config::ExtForceConfig::VerticalDiscPotential;
        using EF_VelocityDissipation   = typename Config::ExtForceConfig::VelocityDissipation;

        StackEntry stack_loc{};

        Tscal gpart_mass = solver_config.gpart_mass;

        using namespace shamrock;
        using namespace shamrock::patch;

        PatchDataLayerLayout &pdl = scheduler().pdl_old();

        const u32 iaxyz     = pdl.get_field_idx<Tvec>("axyz");
        const u32 ivxyz     = pdl.get_field_idx<Tvec>("vxyz");
        const u32 iaxyz_ext = pdl.get_field_idx<Tvec>("axyz_ext");

        using SolverConfigExtForce = typename Config::ExtForceConfig;
        using EF_PointMass         = typename SolverConfigExtForce::PointMass;
        using EF_PN_PW             = typename SolverConfigExtForce::PN_PW;
        using EF_LenseThirring     = typename SolverConfigExtForce::LenseThirring;

        using namespace shamrock::solvergraph;
        SolverGraph &solver_graph = storage.solver_graph;

        auto field_xyz = solver_graph.register_edge("ext_force_field_xyz", FieldRefs<Tvec>("", ""));
        auto field_vxyz  = solver_graph.register_edge("field_vxyz", FieldRefs<Tvec>("", ""));
        auto field_axyz  = solver_graph.register_edge("field_axyz", FieldRefs<Tvec>("", ""));
        auto field_sizes = solver_graph.register_edge("field_sizes", Indexes<u32>("", ""));

        auto set_field_xyz = solver_graph.register_node(
            "ext_force_set_field_xyz",
            NodeSetEdge<FieldRefs<Tvec>>([&](FieldRefs<Tvec> &field_xyz_edge) {
                DDPatchDataFieldRef<Tvec> field_xyz_refs = {};
                scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                    auto &field = pdat.get_field<Tvec>(0);
                    field_xyz_refs.add_obj(p.id_patch, std::ref(field));
                });
                field_xyz_edge.set_refs(field_xyz_refs);
            }));
        shambase::get_check_ref(set_field_xyz).set_edges(field_xyz);

        auto set_field_vxyz = solver_graph.register_node(
            "set_field_vxyz",
            NodeSetEdge<FieldRefs<Tvec>>([&, ivxyz](FieldRefs<Tvec> &field_vxyz_edge) {
                DDPatchDataFieldRef<Tvec> field_vxyz_refs = {};
                scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                    auto &field = pdat.get_field<Tvec>(ivxyz);
                    field_vxyz_refs.add_obj(p.id_patch, std::ref(field));
                });
                field_vxyz_edge.set_refs(field_vxyz_refs);
            }));
        shambase::get_check_ref(set_field_vxyz).set_edges(field_vxyz);

        auto set_field_axyz = solver_graph.register_node(
            "set_field_axyz",
            NodeSetEdge<FieldRefs<Tvec>>([&, iaxyz](FieldRefs<Tvec> &field_axyz_edge) {
                DDPatchDataFieldRef<Tvec> field_axyz_refs = {};
                scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                    auto &field = pdat.get_field<Tvec>(iaxyz);
                    field_axyz_refs.add_obj(p.id_patch, std::ref(field));
                });
                field_axyz_edge.set_refs(field_axyz_refs);
            }));
        shambase::get_check_ref(set_field_axyz).set_edges(field_axyz);

        auto set_field_sizes = solver_graph.register_node(
            "set_field_sizes", NodeSetEdge<Indexes<u32>>([&](Indexes<u32> &sizes) {
                sizes.indexes = {};
                scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                    sizes.indexes.add_obj(p.id_patch, pdat.get_obj_cnt());
                });
            }));
        shambase::get_check_ref(set_field_sizes).set_edges(field_sizes);

        auto field_axyz_ext = solver_graph.register_edge(
            "ext_force_field_axyz_ext", FieldRefs<Tvec>("axyz_ext", "\\mathbf{a}_{\\rm ext}"));

        auto set_field_axyz_ext = solver_graph.register_node(
            "ext_force_set_field_axyz_ext",
            NodeSetEdge<FieldRefs<Tvec>>([&, iaxyz_ext](FieldRefs<Tvec> &field_axyz_ext_edge) {
                DDPatchDataFieldRef<Tvec> field_axyz_ext_refs = {};
                scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                    auto &field = pdat.get_field<Tvec>(iaxyz_ext);
                    field_axyz_ext_refs.add_obj(p.id_patch, std::ref(field));
                });
                field_axyz_ext_edge.set_refs(field_axyz_ext_refs);
            }));
        shambase::get_check_ref(set_field_axyz_ext).set_edges(field_axyz_ext);

        // axyz <- axyz + axyz_ext
        auto add_axyz_ext = solver_graph.register_node("add_axyz_ext", NodeXPY<Tvec>{1});
        shambase::get_check_ref(add_axyz_ext)
            .set_edges(solver_graph, "field_sizes", "ext_force_field_axyz_ext", "field_axyz");

        auto add_axyz_ext_seq = solver_graph.register_node(
            "add_axyz_ext_seq",
            OperationSequence(
                "Add axyz_ext to axyz",
                {
                    set_field_axyz,
                    set_field_axyz_ext,
                    set_field_sizes,
                    add_axyz_ext,
                }));

        auto set_has_ext_forces
            = register_constant_set<bool>(solver_graph, "ext_force_has_ext_forces", [&]() {
                  return !solver_config.ext_force_config.ext_forces.empty();
              });

        auto set_constant_G
            = register_constant_set<Tscal>(solver_graph, "ext_force_constant_G", [&]() {
                  return solver_config.get_constant_G();
              });
        auto set_constant_c
            = register_constant_set<Tscal>(solver_graph, "ext_force_constant_c", [&]() {
                  return solver_config.get_constant_c();
              });

        bool is_G_needed = false;
        bool is_c_needed = false;

        for (auto var_force : solver_config.ext_force_config.ext_forces) {
            if (EF_PointMass *ext_force = std::get_if<EF_PointMass>(&var_force.val)) {

            } else if (EF_PN_PW *ext_force = std::get_if<EF_PN_PW>(&var_force.val)) {
                is_G_needed = true;
                is_c_needed = true;
            } else if (
                EF_LenseThirring *ext_force = std::get_if<EF_LenseThirring>(&var_force.val)) {
                is_G_needed = true;
                is_c_needed = true;
            } else if (
                EF_ShearingBoxForce *ext_force = std::get_if<EF_ShearingBoxForce>(&var_force.val)) {
            } else if (
                EF_VerticalDiscPotential *ext_force
                = std::get_if<EF_VerticalDiscPotential>(&var_force.val)) {
            } else if (
                EF_VelocityDissipation *ext_force
                = std::get_if<EF_VelocityDissipation>(&var_force.val)) {
            } else {
                shambase::throw_unimplemented("this force is not handled, yet ...");
            }
        }

        std::vector<std::shared_ptr<shamrock::solvergraph::INode>> add_ext_forces_seq{};

        if (is_G_needed) {
            add_ext_forces_seq.push_back(set_constant_G);
        }
        if (is_c_needed) {
            add_ext_forces_seq.push_back(set_constant_c);
        }

        add_ext_forces_seq.push_back(set_field_xyz);
        add_ext_forces_seq.push_back(set_field_vxyz);
        add_ext_forces_seq.push_back(set_field_axyz);
        add_ext_forces_seq.push_back(set_field_sizes);

        for (u32 i = 0; i < solver_config.ext_force_config.ext_forces.size(); i++) {

            auto &var_force = solver_config.ext_force_config.ext_forces[i];

            std::string prefix = sham::format("ext_force_{}_", i);

            if (EF_PointMass *ext_force = std::get_if<EF_PointMass>(&var_force.val)) {

            } else if (EF_PN_PW *ext_force = std::get_if<EF_PN_PW>(&var_force.val)) {

            } else if (
                EF_LenseThirring *ext_force = std::get_if<EF_LenseThirring>(&var_force.val)) {

                std::string prefix_cmass       = prefix + "cmass_";
                std::string prefix_central_pos = prefix + "central_pos_";
                std::string prefix_central_vel = prefix + "central_vel_";
                std::string prefix_a_spin      = prefix + "a_spin_";
                std::string prefix_dir_spin    = prefix + "dir_spin_";
                std::string prefix_lt          = prefix + "lt_";

                auto set_cmass = register_constant_set<Tscal>(
                    solver_graph, prefix_cmass, [cmass = ext_force->central_mass]() {
                        return cmass;
                    });

                auto set_central_pos = register_constant_set<Tvec>(
                    solver_graph, prefix_central_pos, [cpos = ext_force->central_pos]() {
                        return cpos;
                    });

                auto set_central_vel = register_constant_set<Tvec>(
                    solver_graph, prefix_central_vel, [cvel = ext_force->central_vel]() {
                        return cvel;
                    });

                auto set_a_spin = register_constant_set<Tscal>(
                    solver_graph, prefix_a_spin, [a_spin = ext_force->a_spin]() {
                        return a_spin;
                    });

                auto set_dir_spin = register_constant_set<Tvec>(
                    solver_graph, prefix_dir_spin, [dir_spin = ext_force->dir_spin]() {
                        return dir_spin;
                    });

                auto add_force_lense_thirring = solver_graph.register_node(
                    prefix_lt, shammodels::common::modules::AddForceLenseThirring<Tvec>());
                shambase::get_check_ref(add_force_lense_thirring)
                    .set_edges(
                        solver_graph,
                        "ext_force_constant_G",
                        "ext_force_constant_c",
                        prefix_cmass,
                        prefix_central_pos,
                        prefix_central_vel,
                        prefix_a_spin,
                        prefix_dir_spin,
                        "ext_force_field_xyz",
                        "field_vxyz",
                        "field_sizes",
                        "field_axyz");

                add_ext_forces_seq.push_back(set_cmass);
                add_ext_forces_seq.push_back(set_central_pos);
                add_ext_forces_seq.push_back(set_a_spin);
                add_ext_forces_seq.push_back(set_dir_spin);
                // set_central_vel is intentionally not run: the external force's central object is
                // stationary, so central_vel stays null.
                add_ext_forces_seq.push_back(solver_graph.get_node_ptr_base(prefix_lt));

            } else if (
                EF_ShearingBoxForce *ext_force = std::get_if<EF_ShearingBoxForce>(&var_force.val)) {

                std::string prefix_Omega_0      = prefix + "Omega_0_";
                std::string prefix_q            = prefix + "q_";
                std::string prefix_shearing_box = prefix + "shearing_box_";

                auto set_Omega_0 = register_constant_set<Tscal>(
                    solver_graph, prefix_Omega_0, [Omega_0 = ext_force->Omega_0]() {
                        return Omega_0;
                    });

                auto set_q
                    = register_constant_set<Tscal>(solver_graph, prefix_q, [q = ext_force->q]() {
                          return q;
                      });

                auto add_force_shearing_box_non_inertial = solver_graph.register_node(
                    prefix_shearing_box,
                    shammodels::common::modules::AddForceShearingBoxNonInertial<Tvec>());
                shambase::get_check_ref(add_force_shearing_box_non_inertial)
                    .set_edges(
                        solver_graph,
                        prefix_Omega_0,
                        prefix_q,
                        "ext_force_field_xyz",
                        "field_vxyz",
                        "field_sizes",
                        "field_axyz");

                add_ext_forces_seq.push_back(set_Omega_0);
                add_ext_forces_seq.push_back(set_q);
                add_ext_forces_seq.push_back(solver_graph.get_node_ptr_base(prefix_shearing_box));

            } else if (
                EF_VerticalDiscPotential *ext_force
                = std::get_if<EF_VerticalDiscPotential>(&var_force.val)) {
            } else if (
                EF_VelocityDissipation *ext_force
                = std::get_if<EF_VelocityDissipation>(&var_force.val)) {
                std::string prefix_eta                  = prefix + "eta_";
                std::string prefix_velocity_dissipation = prefix + "velocity_dissipation_";

                auto set_eta = register_constant_set<Tscal>(
                    solver_graph, prefix_eta, [eta = ext_force->eta]() {
                        return eta;
                    });

                auto add_force_velocity_dissipation = solver_graph.register_node(
                    prefix_velocity_dissipation,
                    shammodels::common::modules::AddForceVelocityDissipation<Tvec>());
                shambase::get_check_ref(add_force_velocity_dissipation)
                    .set_edges(solver_graph, prefix_eta, "field_vxyz", "field_sizes", "field_axyz");

                add_ext_forces_seq.push_back(set_eta);
                add_ext_forces_seq.push_back(
                    solver_graph.get_node_ptr_base(prefix_velocity_dissipation));

            } else {
                shambase::throw_unimplemented("this force is not handled, yet ...");
            }
        }

        // skipped when there are no external forces
        auto add_ext_forces_body = solver_graph.register_node(
            "ext_force_add_ext_forces",
            OperationSequence("Add external forces", std::move(add_ext_forces_seq)));

        auto if_has_ext_forces = solver_graph.register_node(
            "ext_force_if_has_ext_forces", OperationIf("if_has_ext_forces", add_ext_forces_body));
        shambase::get_check_ref(if_has_ext_forces)
            .set_edges(solver_graph, "ext_force_has_ext_forces");

        std::vector<std::shared_ptr<INode>> seq_nodes{};
        if (!keep_substep_fast_forces()) {
            // axyz <- axyz + axyz_ext, must come before the velocity dependent forces which
            // are added directly to axyz. A kept axyz_ext holds the fast accelerations, already
            // integrated by the substeps
            seq_nodes.push_back(add_axyz_ext_seq);
        }
        seq_nodes.push_back(set_has_ext_forces);
        if (!solver_config.do_substepping()) {
            // with substepping, the velocity dependent forces are fast: they are integrated by
            // the substep kicks (see SubstepKickExt)
            seq_nodes.push_back(if_has_ext_forces);
        }

        auto seq = solver_graph.register_node(
            "external_forces", OperationSequence("External forces", std::move(seq_nodes)));
    }
}

template<class Tvec, template<class> class Kern>
bool shammodels::sph::Solver<Tvec, Kern>::apply_corrector(Tscal dt, u64 Npart_all) {
    return false;
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::update_sync_load_values() {
    modules::ComputeLoadBalanceValue<Tvec, Kern>(context, solver_config, storage)
        .update_load_balancing();
    scheduler().scheduler_step(false, false);
}

template<class Tvec, template<class> class Kern>
void shammodels::sph::Solver<Tvec, Kern>::init_ext_forces_indep_v_graph() {
    ////////////////////////////////////////////////////////////////////////////////////////////
    /// temporary move from modules::ExternalForces::compute_ext_forces_indep_v
    ////////////////////////////////////////////////////////////////////////////////////////////
    {
        using EF_PointMass             = typename Config::ExtForceConfig::PointMass;
        using EF_PN_PW                 = typename Config::ExtForceConfig::PN_PW;
        using EF_LenseThirring         = typename Config::ExtForceConfig::LenseThirring;
        using EF_ShearingBoxForce      = typename Config::ExtForceConfig::ShearingBoxForce;
        using EF_VerticalDiscPotential = typename Config::ExtForceConfig::VerticalDiscPotential;
        using EF_VelocityDissipation   = typename Config::ExtForceConfig::VelocityDissipation;

        StackEntry stack_loc{};

        using namespace shamrock;
        using namespace shamrock::patch;
        using namespace shamrock::solvergraph;

        SolverGraph &solvergraph = storage.solver_graph;

        PatchDataLayerLayout &pdl = scheduler().pdl_old();

        const u32 iaxyz_ext = pdl.get_field_idx<Tvec>("axyz_ext");

        auto field_xyz
            = solvergraph.register_edge("ext_force_indep_v_field_xyz", FieldRefs<Tvec>("", ""));
        auto field_axyz_ext = solvergraph.register_edge(
            "ext_force_indep_v_field_axyz_ext",
            FieldRefs<Tvec>("axyz_ext", "\\mathbf{a}_{\\rm ext}"));
        auto sizes = solvergraph.register_edge("sizes", Indexes<u32>("", ""));

        auto set_field_xyz = solvergraph.register_node(
            "ext_force_indep_v_set_field_xyz",
            NodeSetEdge<FieldRefs<Tvec>>([&](FieldRefs<Tvec> &field_xyz_edge) {
                DDPatchDataFieldRef<Tvec> field_xyz_refs = {};
                scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                    auto &field = pdat.get_field<Tvec>(0);
                    field_xyz_refs.add_obj(p.id_patch, std::ref(field));
                });
                field_xyz_edge.set_refs(field_xyz_refs);
            }));
        shambase::get_check_ref(set_field_xyz).set_edges(field_xyz);

        auto set_field_axyz_ext = solvergraph.register_node(
            "ext_force_indep_v_set_field_axyz_ext",
            NodeSetEdge<FieldRefs<Tvec>>([&, iaxyz_ext](FieldRefs<Tvec> &field_axyz_ext_edge) {
                DDPatchDataFieldRef<Tvec> field_axyz_ext_refs = {};
                scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                    auto &field = pdat.get_field<Tvec>(iaxyz_ext);
                    field_axyz_ext_refs.add_obj(p.id_patch, std::ref(field));
                });
                field_axyz_ext_edge.set_refs(field_axyz_ext_refs);
            }));
        shambase::get_check_ref(set_field_axyz_ext).set_edges(field_axyz_ext);

        auto set_sizes = solvergraph.register_node(
            "set_sizes", NodeSetEdge<Indexes<u32>>([&](Indexes<u32> &sizes) {
                sizes.indexes = {};
                scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                    sizes.indexes.add_obj(p.id_patch, pdat.get_obj_cnt());
                });
            }));
        shambase::get_check_ref(set_sizes).set_edges(sizes);

        // one value per particle, set to zero
        auto reset_axyz_ext = solvergraph.register_node("reset_axyz_ext", SetFieldValue<Tvec>{1});
        shambase::get_check_ref(reset_axyz_ext)
            .set_edges(solvergraph, "sizes", "ext_force_indep_v_field_axyz_ext");

        auto reset_axyz_ext_seq = solvergraph.register_node(
            "reset_axyz_ext_seq",
            OperationSequence(
                "Reset axyz_ext",
                {
                    set_field_axyz_ext,
                    set_sizes,
                    reset_axyz_ext,
                }));

        auto set_has_ext_forces
            = register_constant_set<bool>(solvergraph, "ext_force_indep_v_has_ext_forces", [&]() {
                  return !solver_config.ext_force_config.ext_forces.empty();
              });
        auto set_constant_G
            = register_constant_set<Tscal>(solvergraph, "ext_force_indep_v_constant_G", [&]() {
                  return solver_config.get_constant_G();
              });
        auto set_constant_c
            = register_constant_set<Tscal>(solvergraph, "ext_force_indep_v_constant_c", [&]() {
                  return solver_config.get_constant_c();
              });

        std::vector<std::shared_ptr<INode>> add_ext_forces_seq{};
        add_ext_forces_seq.push_back(set_field_xyz);
        add_ext_forces_seq.push_back(set_field_axyz_ext);
        add_ext_forces_seq.push_back(set_sizes);
        add_ext_forces_seq.push_back(set_constant_G);
        add_ext_forces_seq.push_back(set_constant_c);

        for (u32 i = 0; i < solver_config.ext_force_config.ext_forces.size(); i++) {

            auto &var_force = solver_config.ext_force_config.ext_forces[i];

            std::string prefix = sham::format("ext_force_{}_", i);

            if (EF_PointMass *ext_force = std::get_if<EF_PointMass>(&var_force.val)) {

                auto set_central_mass = register_constant_set<Tscal>(
                    solvergraph, prefix + "central_mass", [cmass = ext_force->central_mass]() {
                        return cmass;
                    });
                auto set_central_pos = register_constant_set<Tvec>(
                    solvergraph, prefix + "central_pos", [cpos = ext_force->central_pos]() {
                        return cpos;
                    });

                auto add_force_central_grav_potential = solvergraph.register_node(
                    prefix + "add_force", common::modules::AddForceCentralGravPotential<Tvec>{});
                shambase::get_check_ref(add_force_central_grav_potential)
                    .set_edges(
                        solvergraph,
                        "ext_force_indep_v_constant_G",
                        prefix + "central_mass",
                        prefix + "central_pos",
                        "ext_force_indep_v_field_xyz",
                        "sizes",
                        "ext_force_indep_v_field_axyz_ext");

                add_ext_forces_seq.push_back(solvergraph.register_node(
                    prefix + "seq",
                    OperationSequence(
                        "Point mass",
                        {
                            set_central_pos,
                            set_central_mass,
                            add_force_central_grav_potential,
                        })));

            } else if (EF_PN_PW *ext_force = std::get_if<EF_PN_PW>(&var_force.val)) {

                auto set_central_mass = register_constant_set<Tscal>(
                    solvergraph, prefix + "central_mass", [cmass = ext_force->central_mass]() {
                        return cmass;
                    });
                auto set_central_pos = register_constant_set<Tvec>(
                    solvergraph, prefix + "central_pos", [cpos = ext_force->central_pos]() {
                        return cpos;
                    });

                auto add_force_paczynski_wiita = solvergraph.register_node(
                    prefix + "add_force", common::modules::AddForcePaczynskiWiita<Tvec>{});
                shambase::get_check_ref(add_force_paczynski_wiita)
                    .set_edges(
                        solvergraph,
                        "ext_force_indep_v_constant_G",
                        "ext_force_indep_v_constant_c",
                        prefix + "central_mass",
                        prefix + "central_pos",
                        "ext_force_indep_v_field_xyz",
                        "sizes",
                        "ext_force_indep_v_field_axyz_ext");

                add_ext_forces_seq.push_back(solvergraph.register_node(
                    prefix + "seq",
                    OperationSequence(
                        "Pseudo-Newtonian PW",
                        {
                            set_central_pos,
                            set_central_mass,
                            add_force_paczynski_wiita,
                        })));

            } else if (
                EF_LenseThirring *ext_force = std::get_if<EF_LenseThirring>(&var_force.val)) {

                auto set_central_mass = register_constant_set<Tscal>(
                    solvergraph, prefix + "central_mass", [cmass = ext_force->central_mass]() {
                        return cmass;
                    });
                auto set_central_pos = register_constant_set<Tvec>(
                    solvergraph, prefix + "central_pos", [cpos = ext_force->central_pos]() {
                        return cpos;
                    });

                auto add_force_central_grav_potential = solvergraph.register_node(
                    prefix + "add_force", common::modules::AddForceCentralGravPotential<Tvec>{});
                shambase::get_check_ref(add_force_central_grav_potential)
                    .set_edges(
                        solvergraph,
                        "ext_force_indep_v_constant_G",
                        prefix + "central_mass",
                        prefix + "central_pos",
                        "ext_force_indep_v_field_xyz",
                        "sizes",
                        "ext_force_indep_v_field_axyz_ext");

                add_ext_forces_seq.push_back(solvergraph.register_node(
                    prefix + "seq",
                    OperationSequence(
                        "Point mass",
                        {
                            set_central_pos,
                            set_central_mass,
                            add_force_central_grav_potential,
                        })));

            } else if (
                EF_ShearingBoxForce *ext_force = std::get_if<EF_ShearingBoxForce>(&var_force.val)) {

                auto set_eta = register_constant_set<Tscal>(
                    solvergraph, prefix + "eta", [eta = ext_force->eta]() {
                        return eta;
                    });

                auto add_force_shearing_box_inertial_part = solvergraph.register_node(
                    prefix + "add_force", common::modules::AddForceShearingBoxInertialPart<Tvec>{});
                shambase::get_check_ref(add_force_shearing_box_inertial_part)
                    .set_edges(
                        solvergraph,
                        prefix + "eta",
                        "ext_force_indep_v_field_xyz",
                        "sizes",
                        "ext_force_indep_v_field_axyz_ext");

                add_ext_forces_seq.push_back(solvergraph.register_node(
                    prefix + "seq",
                    OperationSequence(
                        "Shearing box force",
                        {
                            set_eta,
                            add_force_shearing_box_inertial_part,
                        })));

            } else if (
                EF_VerticalDiscPotential *ext_force
                = std::get_if<EF_VerticalDiscPotential>(&var_force.val)) {

                auto set_central_mass = register_constant_set<Tscal>(
                    solvergraph, prefix + "central_mass", [cmass = ext_force->central_mass]() {
                        return cmass;
                    });
                auto set_R0 = register_constant_set<Tscal>(
                    solvergraph, prefix + "R0", [r = ext_force->R0]() {
                        return r; // no support for offset yet
                    });

                auto add_force_vertical_disc_potential = solvergraph.register_node(
                    prefix + "add_force", common::modules::AddForceVerticalDiscPotential<Tvec>{});
                shambase::get_check_ref(add_force_vertical_disc_potential)
                    .set_edges(
                        solvergraph,
                        "ext_force_indep_v_constant_G",
                        prefix + "central_mass",
                        prefix + "R0",
                        "ext_force_indep_v_field_xyz",
                        "sizes",
                        "ext_force_indep_v_field_axyz_ext");

                add_ext_forces_seq.push_back(solvergraph.register_node(
                    prefix + "seq",
                    OperationSequence(
                        "Vertical disc potential",
                        {
                            set_R0,
                            set_central_mass,
                            add_force_vertical_disc_potential,
                        })));

            } else if (
                EF_VelocityDissipation *ext_force
                = std::get_if<EF_VelocityDissipation>(&var_force.val)) {

            } else {
                shambase::throw_unimplemented("this force is not handled, yet ...");
            }
        }

        // skipped when there are no external forces
        auto add_ext_forces_body = solvergraph.register_node(
            "ext_force_indep_v_add_ext_forces",
            OperationSequence("Add external forces", std::move(add_ext_forces_seq)));

        auto if_has_ext_forces = solvergraph.register_node(
            "ext_force_indep_v_if_has_ext_forces",
            OperationIf("if_has_ext_forces", add_ext_forces_body));
        shambase::get_check_ref(if_has_ext_forces)
            .set_edges(solvergraph, "ext_force_indep_v_has_ext_forces");

        auto seq = solvergraph.register_node(
            "compute_ext_forces_indep_v",
            OperationSequence(
                "Compute external forces",
                {
                    reset_axyz_ext_seq,
                    // add the sink <-> SPH particles gravitational interaction, skipped when there
                    // are no sinks (see Solver::init_sink_sph_forces_graph)
                    storage.solver_graph.get_node_ptr_base("sink sph forces"),
                    set_has_ext_forces,
                    if_has_ext_forces,
                }));
    }
}

template<class Tvec, template<class> class Kern>
shammodels::sph::TimestepLog shammodels::sph::Solver<Tvec, Kern>::evolve_once() {

    // has to be first since there is a barrier that may mess the other timers
    shamsys::SystemMetrics system_metrics_start = shamsys::get_system_metrics();

    sham::MemPerfInfos mem_perf_infos_start = sham::details::get_mem_perf_info();
    f64 mpi_timer_start                     = shamcomm::mpi::get_timer("total");

    // outside of evolve_until or with callbacks, Python may have modified the particles
    if (!in_evolve_until || !timestep_callbacks.empty()) {
        set_substep_recompute_fast_forces(true);
    }

    for (auto &callbacks : timestep_callbacks) {
        if (callbacks.step_begin_callback) {
            shambase::get_check_ref(callbacks.step_begin_callback)();
        }
    }

    Tscal t_current = get_time();
    Tscal dt        = get_dt_sph();

    StackEntry stack_loc{};

    if (shamcomm::world_rank() == 0) {
        shamcomm::logs::raw_ln(
            sham::format("---------------- t = {}, dt = {} ----------------", t_current, dt));
    }

    shambase::Timer tstep;
    tstep.start();

    // if(shamcomm::world_rank() == 0) std::cout << scheduler().dump_status() << std::endl;
    modules::ComputeLoadBalanceValue<Tvec, Kern>(context, solver_config, storage)
        .update_load_balancing();
    scheduler().scheduler_step(true, true);
    modules::ComputeLoadBalanceValue<Tvec, Kern>(context, solver_config, storage)
        .update_load_balancing();
    // if(shamcomm::world_rank() == 0) std::cout << scheduler().dump_status() << std::endl;
    scheduler().scheduler_step(false, false);
    // if(shamcomm::world_rank() == 0) std::cout << scheduler().dump_status() << std::endl;

    /// patch_rank_owner is automatically updated since it is just a lambda

    using namespace shamrock;
    using namespace shamrock::patch;

    bool has_b_field       = solver_config.has_field_b_on_rho();
    bool has_psi_field     = solver_config.has_field_psi_on_ch();
    bool has_epsilon_field = solver_config.dust_config.has_epsilon_field();
    bool has_deltav_field  = solver_config.dust_config.has_deltav_field();
    bool has_s_j_field     = solver_config.dust_config.has_s_j_field();

    bool do_nimhd = solver_config.do_nimhd();

    PatchDataLayerLayout &pdl = scheduler().pdl_old();

    const u32 ixyz        = pdl.get_field_idx<Tvec>("xyz");
    const u32 ivxyz       = pdl.get_field_idx<Tvec>("vxyz");
    const u32 iaxyz       = pdl.get_field_idx<Tvec>("axyz");
    const u32 iuint       = pdl.get_field_idx<Tscal>("uint");
    const u32 iduint      = pdl.get_field_idx<Tscal>("duint");
    const u32 ihpart      = pdl.get_field_idx<Tscal>("hpart");
    const u32 iB_on_rho   = (has_b_field) ? pdl.get_field_idx<Tvec>("B/rho") : 0;
    const u32 idB_on_rho  = (has_b_field) ? pdl.get_field_idx<Tvec>("dB/rho") : 0;
    const u32 ipsi_on_ch  = (has_psi_field) ? pdl.get_field_idx<Tscal>("psi/ch") : 0;
    const u32 idpsi_on_ch = (has_psi_field) ? pdl.get_field_idx<Tscal>("dpsi/ch") : 0;
    const u32 iepsilon    = (has_epsilon_field) ? pdl.get_field_idx<Tscal>("epsilon") : 0;
    const u32 idtepsilon  = (has_epsilon_field) ? pdl.get_field_idx<Tscal>("dtepsilon") : 0;
    const u32 is_j        = (has_s_j_field) ? pdl.get_field_idx<Tscal>("s_j") : 0;
    const u32 ids_j_dt    = (has_s_j_field) ? pdl.get_field_idx<Tscal>("ds_j_dt") : 0;
    const u32 ideltav     = (has_deltav_field) ? pdl.get_field_idx<Tvec>("deltav") : 0;
    const u32 idtdeltav   = (has_deltav_field) ? pdl.get_field_idx<Tvec>("dtdeltav") : 0;

    shamrock::SchedulerUtility utility(scheduler());

    {
        // beginning of SolverGraph migration

        using namespace shamrock::solvergraph;

        SolverGraph &solver_graph = storage.solver_graph;

        ////////////////////////////////////////////////////////////////////////////////////////
        // Solver evaluation
        ////////////////////////////////////////////////////////////////////////////////////////

        shambase::get_check_ref(storage.solver_sequence).evaluate();
    }

    if (keep_substep_fast_forces()) {
        // axyz_ext holds the fast accelerations at the new positions, for the next step
        set_substep_recompute_fast_forces(has_sinks<Tvec>(scheduler().synchronized_data));
    } else if (!solver_config.do_substepping()) {
        storage.solver_graph.get_node_ref_base("compute_ext_forces_indep_v").evaluate();
    }

    gen_serial_patch_tree();

    apply_position_boundary(t_current + dt);

    u64 Npart_all = scheduler().get_total_obj_count();

    if (solver_config.enable_particle_reordering
        && solve_logs.step_count % solver_config.particle_reordering_step_freq == 0) {
        logger::info_ln("SPH", "Reordering particles at step ", solve_logs.step_count);
        modules::ParticleReordering<Tvec, u_morton, Kern>(context, solver_config, storage)
            .reorder_particles();
    }

    {
        // update part counts and spans since particles have been moved and thus
        // new patch can be non-empty/empty
        using namespace shamrock::solvergraph;
        SolverGraph &solver_graph = storage.solver_graph;
        solver_graph.get_node_ref_base("attach fields to scheduler").evaluate();
    }

    sph_prestep(t_current, dt);

    if (solver_config.do_substepping()) {
        storage.solver_graph.get_node_ref_base("substep_compute_axyz_fast").evaluate();
        if (!keep_substep_fast_forces()) {
            // the fast accelerations were integrated by the substeps of the predictor, axyz_ext
            // now only receives self gravity for the corrector
            storage.solver_graph.get_node_ref_base("reset_axyz_ext_seq").evaluate();
        }
    }

    using RTree = shamtree::CompressedLeafBVH<u_morton, Tvec, 3>;

    // Here we will add self grav to the external forces indep of vel (this will be moved into a
    // sperate module later)
    if (solver_config.self_grav_config.is_sg_on()) {
        using namespace shamrock::solvergraph;
        SolverGraph &solver_graph = storage.solver_graph;
        solver_graph.get_node_ref_base("self gravity sequence").evaluate();
    }

    sph::BasicSPHGhostHandler<Tvec> &ghost_handle = storage.ghost_handler.get();
    auto &merged_xyzh                             = storage.merged_xyzh.get();
    shambase::DistributedData<RTree> &trees       = storage.merged_pos_trees.get();
    // ComputeField<Tscal> &omega                    = storage.omega.get();

    shamrock::patch::PatchDataLayerLayout &ghost_layout
        = shambase::get_check_ref(storage.ghost_layout.get());
    u32 ihpart_interf      = ghost_layout.get_field_idx<Tscal>("hpart");
    u32 iuint_interf       = ghost_layout.get_field_idx<Tscal>("uint");
    u32 ivxyz_interf       = ghost_layout.get_field_idx<Tvec>("vxyz");
    u32 iomega_interf      = ghost_layout.get_field_idx<Tscal>("omega");
    u32 iB_on_rho_interf   = (has_b_field) ? ghost_layout.get_field_idx<Tvec>("B/rho") : 0;
    u32 ipsi_on_rho_interf = (has_psi_field) ? ghost_layout.get_field_idx<Tscal>("psi/ch") : 0;

    using RTreeField = RadixTreeField<Tscal>;
    shambase::DistributedData<RTreeField> rtree_field_h;

    Tscal next_cfl = 0;

    u32 corrector_iter_cnt    = 0;
    bool need_rerun_corrector = false;
    do {

        reset_merge_ghosts_fields();
        reset_eos_fields();

        if (corrector_iter_cnt == 50) {
            throw shambase::make_except_with_loc<std::runtime_error>(
                "the corrector has made over 50 loops, either their is a bug, either you are using "
                "a dt that is too large");
        }

        // the semi-constant etas depend on B and rho, refresh them before they are sent to the
        // ghosts
        if (solver_config.has_eta_semi_constant()) {
            update_eta_semi_constant();
        }

        // communicate fields
        communicate_merge_ghosts_fields();

        if (solver_config.has_field_alphaAV()) {

            std::shared_ptr<shamrock::solvergraph::PatchDataLayerRefs> patchdatas
                = std::make_shared<shamrock::solvergraph::PatchDataLayerRefs>(
                    "patchdata_layer_ref", "patchdata_layer_ref");

            auto node_set_edge = scheduler().get_node_set_edge_patchdata_layer_refs();
            node_set_edge->set_edges(patchdatas);
            node_set_edge->evaluate();

            shamrock::solvergraph::CopyPatchDataFieldFromLayer<Tscal> node_copy(
                scheduler().get_layout_ptr_old(), "alpha_AV");
            node_copy.set_edges(patchdatas, storage.alpha_av_updated);
            node_copy.evaluate();
        }

        if (solver_config.has_field_dtdivv()) {

            if (solver_config.combined_dtdiv_divcurlv_compute) {
                if (solver_config.has_field_dtdivv()) {
                    sph::modules::DiffOperatorDtDivv<Tvec, Kern>(context, solver_config, storage)
                        .update_dtdivv(true);
                }
            } else {

                if (solver_config.has_field_divv()) {
                    sph::modules::DiffOperators<Tvec, Kern>(context, solver_config, storage)
                        .update_divv();
                }

                if (solver_config.has_field_curlv()) {
                    sph::modules::DiffOperators<Tvec, Kern>(context, solver_config, storage)
                        .update_curlv();
                }

                if (solver_config.has_field_dtdivv()) {
                    sph::modules::DiffOperatorDtDivv<Tvec, Kern>(context, solver_config, storage)
                        .update_dtdivv(false);
                }
            }

        } else {
            if (solver_config.has_field_divv()) {
                sph::modules::DiffOperators<Tvec, Kern>(context, solver_config, storage)
                    .update_divv();
            }

            if (solver_config.has_field_curlv()) {
                sph::modules::DiffOperators<Tvec, Kern>(context, solver_config, storage)
                    .update_curlv();
            }
        }

        if (solver_config.has_field_div_b()) {
            sph::modules::DiffOperators<Tvec, Kern>(context, solver_config, storage).update_div_b();
        }

        // if (solver_config.has_field_curl_b()) {
        //     sph::modules::DiffOperatorsB<Tvec, Kern>(context, solver_config, storage)
        //         .update_curlB();
        // }
        update_artificial_viscosity(dt);

        if (solver_config.has_field_alphaAV()) {

            shamrock::solvergraph::Field<Tscal> &comp_field_send
                = shambase::get_check_ref(storage.alpha_av_updated);

            using InterfaceBuildInfos =
                typename sph::BasicSPHGhostHandler<Tvec>::InterfaceBuildInfos;

            shambase::Timer time_interf;
            time_interf.start();

            auto field_interf = ghost_handle.template build_interface_native<PatchDataField<Tscal>>(
                storage.ghost_patch_cache.get(),
                [&](u64 sender,
                    u64 /*receiver*/,
                    InterfaceBuildInfos binfo,
                    sham::DeviceBuffer<u32> &buf_idx,
                    u32 cnt) -> PatchDataField<Tscal> {
                    PatchDataField<Tscal> &sender_field = comp_field_send.get_field(sender);

                    return sender_field.make_new_from_subset(buf_idx, cnt);
                });

            shambase::DistributedDataShared<PatchDataField<Tscal>> interf_pdat
                = ghost_handle.communicate_pdatfield(
                    std::move(field_interf), 1, storage.exchange_gz_alpha);

            shambase::DistributedData<PatchDataField<Tscal>> merged_field
                = ghost_handle.template merge_native<PatchDataField<Tscal>, PatchDataField<Tscal>>(
                    std::move(interf_pdat),
                    [&](const shamrock::patch::Patch p, shamrock::patch::PatchDataLayer &pdat) {
                        PatchDataField<Tscal> &receiver_field
                            = comp_field_send.get_field(p.id_patch);
                        return receiver_field.duplicate();
                    },
                    [](PatchDataField<Tscal> &mpdat, PatchDataField<Tscal> &pdat_interf) {
                        mpdat.insert(pdat_interf);
                    });

            time_interf.stop();
            storage.timings_details.interface += time_interf.elapsed_sec();

            storage.alpha_av_ghost.set(std::move(merged_field));
        }

        if (do_nimhd) {

            // communicate needed fields (B,b, hb): done just before

            // compute J field
            update_j();

            // communicate J field
            shamrock::solvergraph::Field<Tvec> &comp_field_send
                = shambase::get_check_ref(storage.MagCurrentJ);

            using InterfaceBuildInfos =
                typename sph::BasicSPHGhostHandler<Tvec>::InterfaceBuildInfos;

            shambase::Timer time_interf;
            time_interf.start();

            auto field_interf = ghost_handle.template build_interface_native<PatchDataField<Tvec>>(
                storage.ghost_patch_cache.get(),
                [&](u64 sender,
                    u64 /*receiver*/,
                    InterfaceBuildInfos binfo,
                    sham::DeviceBuffer<u32> &buf_idx,
                    u32 cnt) -> PatchDataField<Tvec> {
                    PatchDataField<Tvec> &sender_field = comp_field_send.get_field(sender);

                    return sender_field.make_new_from_subset(buf_idx, cnt);
                });

            shambase::DistributedDataShared<PatchDataField<Tvec>> interf_pdat
                = ghost_handle.communicate_pdatfield(
                    std::move(field_interf), 1, storage.exchange_gz_J);

            shambase::DistributedData<PatchDataField<Tvec>> merged_field
                = ghost_handle.template merge_native<PatchDataField<Tvec>, PatchDataField<Tvec>>(
                    std::move(interf_pdat),
                    [&](const shamrock::patch::Patch p, shamrock::patch::PatchDataLayer &pdat) {
                        PatchDataField<Tvec> &receiver_field
                            = comp_field_send.get_field(p.id_patch);
                        return receiver_field.duplicate();
                    },
                    [](PatchDataField<Tvec> &mpdat, PatchDataField<Tvec> &pdat_interf) {
                        mpdat.insert(pdat_interf);
                    });

            time_interf.stop();
            storage.timings_details.interface += time_interf.elapsed_sec();

            // we get J with ghosts !
            storage.MagCurrentJ_ghost.set(std::move(merged_field));
        }

        // compute pressure
        compute_eos_fields();

        constexpr bool debug_interfaces = false;
        if constexpr (debug_interfaces) {

            if (solver_config.do_debug_dump) {

                shambase::DistributedData<MergedPatchData> &mpdat
                    = storage.merged_patchdata_ghost.get();

                scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
                    MergedPatchData &merged_patch = mpdat.get(cur_p.id_patch);
                    PatchDataLayer &mpdat         = merged_patch.pdat;

                    sycl::buffer<Tvec> &buf_xyz = shambase::get_check_ref(
                        merged_xyzh.get(cur_p.id_patch).field_pos.get_buf());
                    sycl::buffer<Tvec> &buf_vxyz   = mpdat.get_field_buf_ref<Tvec>(ivxyz_interf);
                    sycl::buffer<Tscal> &buf_hpart = mpdat.get_field_buf_ref<Tscal>(ihpart_interf);

                    u32 total_elements = shambase::get_check_ref(storage.part_counts_with_ghost)
                                             .indexes.get(cur_p.id_patch);
                    SHAM_ASSERT(merged_patch.total_elements == total_elements);

                    Debug_ph_dump<Tvec> info{
                        total_elements,
                        solver_config.gpart_mass,

                        buf_xyz,
                        buf_hpart,
                        buf_vxyz};

                    make_interface_debug_phantom_dump(info).gen_file().write_to_file(
                        solver_config.debug_dump_filename);
                    logger::raw_ln("writing : ", solver_config.debug_dump_filename);
                });
            }
        }

        // compute force
        shamlog_debug_ln("sph::BasicGas", "compute force");

        // save old acceleration
        prepare_corrector();

        update_derivs(dt);

        if (solver_config.do_substepping()) {
            // total acceleration for the gravitational waves and the conservation check
            storage.solver_graph.get_node_ref_base("substep_compute_axyz_total").evaluate();
        }

        ////////////////////////////////////////////////////////////////////////////////////////
        // Gravitational Wave emission
        ////////////////////////////////////////////////////////////////////////////////////////
        bool compute_GW = solver_config.compute_gw;

        if (compute_GW) {
            using namespace shamrock::solvergraph;
            using GW = shammodels::common::modules::ComputeGravWave<Tvec>;

            auto central_pos  = IDataEdge<Tvec>::make_shared("x_0", "\\mathbf{x}_0");
            central_pos->data = Tvec{0, 0, 0};

            auto central_vel  = IDataEdge<Tvec>::make_shared("v_0", "\\mathbf{v}_0");
            central_vel->data = Tvec{0, 0, 0};

            auto central_acc  = IDataEdge<Tvec>::make_shared("a_0", "\\mathbf{a}_0");
            central_acc->data = Tvec{0, 0, 0};

            auto gw_prefactor  = IDataEdge<Tscal>::make_shared("gw_prefactor", "gw_prefactor");
            gw_prefactor->data = Tscal(1); // should be G/c^2D

            auto theta_gw  = IDataEdge<Tscal>::make_shared("theta_gw", "\\theta_{\\rm gw}");
            theta_gw->data = Tscal(0);

            auto phi_gw  = IDataEdge<Tscal>::make_shared("phi_gw", "\\phi_{\\rm gw}");
            phi_gw->data = Tscal(0);

            ComputeField<Tscal> gw_mass_field
                = utility.make_compute_field<Tscal>("gw_mass", 1, solver_config.gpart_mass);

            auto spans_masses = std::make_shared<FieldRefs<Tscal>>("m", "m");
            map_field_refs_ext(scheduler(), gw_mass_field, *spans_masses);

            const u32 iaxyz_ext = pdl.get_field_idx<Tvec>("axyz_ext");
            auto spans_accel_ext
                = std::make_shared<FieldRefs<Tvec>>("axyz_ext", "\\mathbf{a}_{\\rm ext}");
            map_field_refs(scheduler(), iaxyz_ext, *spans_accel_ext);

            auto ddq    = IDataEdge<typename GW::Tddq>::make_shared("ddq", "\\ddot{Q}");
            auto ddq_xy = IDataEdge<typename GW::Tddqxy>::make_shared("ddq_xy", "\\ddot{Q}_{xy}");
            auto hx     = IDataEdge<typename GW::Th>::make_shared("hx", "h_x");
            auto hp     = IDataEdge<typename GW::Th>::make_shared("hp", "h_+");

            // with substepping axyz does not contain the external forces
            std::shared_ptr<shamrock::solvergraph::IFieldSpan<Tvec>> spans_accel
                = storage.solver_graph.template get_edge_ptr<FieldRefs<Tvec>>("axyz");
            if (solver_config.do_substepping()) {
                spans_accel
                    = storage.solver_graph.template get_edge_ptr<Field<Tvec>>("substep_axyz_total");
            }

            GW node_computeGW{};
            node_computeGW.set_edges(
                storage.solver_graph.template get_edge_ptr<FieldRefs<Tvec>>("xyz"),
                storage.solver_graph.template get_edge_ptr<FieldRefs<Tvec>>("vxyz"),
                spans_accel,
                spans_masses,
                spans_accel_ext,
                central_pos,
                central_vel,
                central_acc,
                gw_prefactor,
                theta_gw,
                phi_gw,
                storage.part_counts,
                ddq,
                ddq_xy,
                hx,
                hp);

            node_computeGW.evaluate();

            // TODO: send that somewhere rather than doing a print
            logger::raw_ln("################## hx = ", hx->data);
            logger::raw_ln("################## hp = ", hp->data);
            logger::raw_ln("################## ddq = ", ddq->data);
            logger::raw_ln("################## ddq_xy = ", ddq_xy->data);
        }

        bool has_luminosity = solver_config.compute_luminosity;

        if (has_luminosity) {
            const u32 iluminosity = pdl.get_field_idx<Tscal>("luminosity");

            shambase::get_check_ref(storage.hpart_with_ghosts)
                .set_refs(storage.merged_xyzh.get()
                              .template map<std::reference_wrapper<PatchDataField<Tscal>>>(
                                  [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                                      return std::ref(mpdat.get_field<Tscal>(
                                          1)); // hpart is at index 1 in merged_xyzh
                                  }));

            shambase::get_check_ref(storage.hpart_with_ghosts)
                .set_refs(storage.merged_xyzh.get()
                              .template map<std::reference_wrapper<PatchDataField<Tscal>>>(
                                  [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                                      return std::ref(mpdat.get_field<Tscal>(1));
                                  }));

            auto uint_with_ghost = shamrock::solvergraph::FieldRefs<Tscal>::make_shared("", "");
            shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::FieldRefs<Tscal>>
                set_uint_with_ghost_refs(
                    [&](shamrock::solvergraph::FieldRefs<Tscal> &field_uint_with_ghost_edge) {
                        shambase::DistributedData<PatchDataLayer> &mpdats
                            = storage.merged_patchdata_ghost.get();

                        shamrock::solvergraph::DDPatchDataFieldRef<Tscal> field_uint_with_ghost_refs
                            = {};

                        scheduler().for_each_patchdata_nonempty(
                            [&](const Patch p, PatchDataLayer &pdat) {
                                PatchDataLayer &mpdat = mpdats.get(p.id_patch);

                                auto &field = mpdat.get_field<Tscal>(iuint_interf);
                                field_uint_with_ghost_refs.add_obj(p.id_patch, std::ref(field));
                            });

                        field_uint_with_ghost_edge.set_refs(field_uint_with_ghost_refs);
                    });

            set_uint_with_ghost_refs.set_edges(uint_with_ghost);

            auto omega_with_ghost = shamrock::solvergraph::FieldRefs<Tscal>::make_shared("", "");
            shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::FieldRefs<Tscal>>
                set_omega_with_ghost_refs([&](shamrock::solvergraph::FieldRefs<Tscal>
                                                  &field_omega_with_ghost_edge) {
                    shambase::DistributedData<PatchDataLayer> &mpdats
                        = storage.merged_patchdata_ghost.get();

                    shamrock::solvergraph::DDPatchDataFieldRef<Tscal> field_omega_with_ghost_refs
                        = {};

                    scheduler().for_each_patchdata_nonempty(
                        [&](const Patch p, PatchDataLayer &pdat) {
                            PatchDataLayer &mpdat = mpdats.get(p.id_patch);

                            auto &field = mpdat.get_field<Tscal>(iomega_interf);
                            field_omega_with_ghost_refs.add_obj(p.id_patch, std::ref(field));
                        });

                    field_omega_with_ghost_edge.set_refs(field_omega_with_ghost_refs);
                });

            set_omega_with_ghost_refs.set_edges(omega_with_ghost);

            auto luminosity = shamrock::solvergraph::FieldRefs<Tscal>::make_shared("", "");

            shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::FieldRefs<Tscal>>
                set_luminosity_refs(
                    [&](shamrock::solvergraph::FieldRefs<Tscal> &field_luminosity_edge) {
                        shambase::DistributedData<PatchDataLayer> &mpdats
                            = storage.merged_patchdata_ghost.get();

                        shamrock::solvergraph::DDPatchDataFieldRef<Tscal> field_luminosity_refs
                            = {};

                        scheduler().for_each_patchdata_nonempty(
                            [&](const Patch p, PatchDataLayer &pdat) {
                                auto &field = pdat.get_field<Tscal>(iluminosity);
                                field_luminosity_refs.add_obj(p.id_patch, std::ref(field));
                            });
                        field_luminosity_edge.set_refs(field_luminosity_refs);
                    });

            set_luminosity_refs.set_edges(luminosity);

            set_uint_with_ghost_refs.evaluate();
            set_omega_with_ghost_refs.evaluate();
            set_luminosity_refs.evaluate();

            Tscal alpha_u = solver_config.artif_viscosity.get_alpha_u().value();

            modules::NodeComputeLuminosity<Tvec, Kern> compute_luminosity{
                solver_config.gpart_mass, alpha_u};

            compute_luminosity.set_edges(
                storage.part_counts,
                storage.part_counts_with_ghost,
                storage.neigh_cache,
                storage.positions_with_ghosts,
                storage.hpart_with_ghosts,
                omega_with_ghost,
                uint_with_ghost,
                storage.pressure,
                luminosity);

            compute_luminosity.evaluate();
        }

        modules::ConservativeCheck<Tvec, Kern> cv_check(context, solver_config, storage);
        cv_check.check_conservation();

        ComputeField<Tscal> vepsilon_v_sq
            = utility.make_compute_field<Tscal>("vmean epsilon_v^2", 1);
        ComputeField<Tscal> uepsilon_u_sq
            = utility.make_compute_field<Tscal>("umean epsilon_u^2", 1);

        // corrector
        shamlog_debug_ln("sph::BasicGas", "leapfrog corrector");
        utility.fields_leapfrog_corrector<Tvec>(
            ivxyz, iaxyz, storage.old_axyz.get(), vepsilon_v_sq, dt / 2);
        utility.fields_leapfrog_corrector<Tscal>(
            iuint, iduint, storage.old_duint.get(), uepsilon_u_sq, dt / 2);

        if (solver_config.has_field_b_on_rho()) {
            ComputeField<Tscal> BOR_epsilon_BOR_sq
                = utility.make_compute_field<Tscal>("B/rho epsilon_B/rho^2", 1);
            utility.fields_leapfrog_corrector<Tvec>(
                iB_on_rho, idB_on_rho, storage.old_dB_on_rho.get(), BOR_epsilon_BOR_sq, dt / 2);
        }
        if (solver_config.has_field_b_on_rho()) {
            ComputeField<Tscal> POC_epsilon_POC_sq
                = utility.make_compute_field<Tscal>("psi/ch epsilon_psi/ch^2", 1);
            utility.fields_leapfrog_corrector<Tscal>(
                ipsi_on_ch, idpsi_on_ch, storage.old_dpsi_on_ch.get(), POC_epsilon_POC_sq, dt / 2);
        }

        if (solver_config.dust_config.has_epsilon_field()) {
            ComputeField<Tscal> epsilon_epsilon_sq
                = utility.make_compute_field<Tscal>("epsilon epsilon^2", 1);
            utility.fields_leapfrog_corrector<Tscal>(
                iepsilon, idtepsilon, storage.old_dtepsilon.get(), epsilon_epsilon_sq, dt / 2);
        }

        if (solver_config.dust_config.has_deltav_field()) {
            ComputeField<Tscal> epsilon_deltav_sq
                = utility.make_compute_field<Tscal>("deltav deltav^2", 1);
            utility.fields_leapfrog_corrector<Tvec>(
                ideltav, idtdeltav, storage.old_dtdeltav.get(), epsilon_deltav_sq, dt / 2);
        }

        if (solver_config.dust_config.has_s_j_field()) {
            ComputeField<Tscal> s_j_s_j_sq = utility.make_compute_field<Tscal>(
                "s_j s_j^2", solver_config.dust_config.get_dust_nvar());
            bool ensure_positivity
                = solver_config.dust_config.get_monofluid_tva().ensure_s_j_positivity;
            if (ensure_positivity) {
                utility.fields_leapfrog_corrector_positive_only<Tscal>(
                    is_j, ids_j_dt, storage.old_ds_j_dt.get(), s_j_s_j_sq, dt / 2);
            } else {
                utility.fields_leapfrog_corrector<Tscal>(
                    is_j, ids_j_dt, storage.old_ds_j_dt.get(), s_j_s_j_sq, dt / 2);
            }

            auto &monofluid_tva_cfg = solver_config.dust_config.get_monofluid_tva();
            if (monofluid_tva_cfg.should_clamp_dust_density()) {
                auto hfactd_edge
                    = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("hfactd", "hfactd");
                hfactd_edge->data = Kernel::hfactd;

                auto clamp_frac_edge = shamrock::solvergraph::IDataEdge<Tscal>::make_shared(
                    "clamp_frac", "clamp_frac");
                clamp_frac_edge->data = monofluid_tva_cfg.get_clamp_dust_frac();

                shammodels::sph::modules::NodeMonofluidTVADustDensityClamp<Tvec> density_clamp(
                    solver_config.dust_config.get_dust_nvar());
                density_clamp.set_edges(
                    storage.solver_graph.template get_edge_ptr<shamrock::solvergraph::Indexes<u32>>(
                        "part_counts"),
                    storage.solver_graph
                        .template get_edge_ptr<shamrock::solvergraph::IDataEdge<Tscal>>(
                            "gpart_mass"),
                    hfactd_edge,
                    clamp_frac_edge,
                    storage.solver_graph
                        .template get_edge_ptr<shamrock::solvergraph::FieldRefs<Tscal>>("hpart"),
                    storage.solver_graph
                        .template get_edge_ptr<shamrock::solvergraph::FieldRefs<Tscal>>("s_j"));
                density_clamp.evaluate();
            }
        }

        storage.old_axyz.reset();
        storage.old_duint.reset();
        if (solver_config.has_field_b_on_rho()) {
            storage.old_dB_on_rho.reset();
        }
        if (solver_config.has_field_b_on_rho()) {
            storage.old_dpsi_on_ch.reset();
        }

        if (solver_config.dust_config.has_epsilon_field()) {
            storage.old_dtepsilon.reset();
        }

        if (solver_config.dust_config.has_deltav_field()) {
            storage.old_dtdeltav.reset();
        }

        if (solver_config.dust_config.has_s_j_field()) {
            storage.old_ds_j_dt.reset();
        }

        Tscal rank_veps_v = sycl::sqrt(vepsilon_v_sq.compute_rank_max());
        ///////////////////////////////////////////
        // compute means //////////////////////////
        ///////////////////////////////////////////

        Tscal sum_vsq = utility.compute_rank_dot_sum<Tvec>(ivxyz);

        Tscal vmean_sq = shamalgs::collective::allreduce_sum(sum_vsq) / Tscal(Npart_all);

        Tscal vmean = sycl::sqrt(vmean_sq);

        Tscal rank_eps_v = rank_veps_v / vmean;

        if (vmean <= 0) {
            rank_eps_v = 0;
        }

        Tscal eps_v = shamalgs::collective::allreduce_max(rank_eps_v);

        shamlog_debug_ln("BasicGas", "epsilon v :", eps_v);

        if (eps_v > 1e-2) {
            if (shamcomm::world_rank() == 0) {
                logger::warn_ln(
                    "BasicGasSPH",
                    sham::format(
                        "the corrector tolerance are broken the step will "
                        "be re rerunned\n    eps_v = {}",
                        eps_v));
            }
            need_rerun_corrector = true;
            set_cfl_multipler(get_cfl_multipler() / 2);

            if (solver_config.do_substepping()) {
                // the external force timesteps of the next step were computed in the predictor
                // with the previous multiplier, to which they are proportional (exact halving)
                for (const char *name : {"substep_dt_ext_gas", "substep_dt_sink_sink"}) {
                    Tscal &dt_ext
                        = scheduler()
                              .synchronized_data
                              .template get_edge_ref<
                                  shamrock::solvergraph::IDataEdgeSerializable<Tscal>>(name)
                              .data;
                    if (dt_ext != shambase::get_max<Tscal>()) {
                        dt_ext /= 2;
                    }
                }
            }

            // logger::info_ln("rerun corrector ...");
        } else {
            need_rerun_corrector = false;
        }

        if (!need_rerun_corrector) {

            if (!solver_config.do_substepping()) {
                // with substepping the sinks are integrated within the substeps
                storage.solver_graph.get_node_ref_base("sink corrector").evaluate();
            }

            // the corrector changed B/rho, refresh the semi-constant etas so that the NIMHD CFL
            // (and the dumped fields) see the corrected state
            if (solver_config.has_eta_semi_constant()) {
                update_eta_semi_constant();
            }

            // write back alpha av field
            if (solver_config.has_field_alphaAV()) {

                const u32 ialpha_AV = pdl.get_field_idx<Tscal>("alpha_AV");
                shamrock::solvergraph::Field<Tscal> &alpha_av_updated
                    = shambase::get_check_ref(storage.alpha_av_updated);

                scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
                    sham::DeviceBuffer<Tscal> &buf_alpha_av
                        = pdat.get_field<Tscal>(ialpha_AV).get_buf();
                    sham::DeviceBuffer<Tscal> &buf_alpha_av_updated
                        = alpha_av_updated.get_field(cur_p.id_patch).get_buf();

                    auto &q = shamsys::instance::get_compute_scheduler().get_queue();

                    sham::kernel_call(
                        q,
                        sham::MultiRef{buf_alpha_av_updated},
                        sham::MultiRef{buf_alpha_av},
                        pdat.get_obj_cnt(),
                        [](u32 id_a,
                           const Tscal *__restrict alpha_av_updated,
                           Tscal *__restrict alpha_av) {
                            alpha_av[id_a] = alpha_av_updated[id_a];
                        });
                });
            }

            if (do_nimhd) {

                const u32 iJ = pdl.get_field_idx<Tvec>("J");
                shamrock::solvergraph::Field<Tvec> &MagCurrentJ
                    = shambase::get_check_ref(storage.MagCurrentJ);

                scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
                    sham::DeviceBuffer<Tvec> &buf_J = pdat.get_field<Tvec>(iJ).get_buf();

                    sham::DeviceBuffer<Tvec> &buf_MagCurrentJ
                        = MagCurrentJ.get_field(cur_p.id_patch).get_buf();

                    auto &q = shamsys::instance::get_compute_scheduler().get_queue();

                    sham::kernel_call(
                        q,
                        sham::MultiRef{buf_MagCurrentJ},
                        sham::MultiRef{buf_J},
                        pdat.get_obj_cnt(),
                        [](u32 id_a, const Tvec *__restrict MagCurrentJ, Tvec *__restrict J) {
                            J[id_a] = MagCurrentJ[id_a];
                        });
                });
            }

            shamlog_debug_ln("BasicGas", "computing next CFL");

            // Update element counts
            shambase::get_check_ref(storage.part_counts).indexes
                = storage.merged_xyzh.get().template map<u32>(
                    [&](u64 id, shamrock::patch::PatchDataLayer &mpdat) {
                        return scheduler().patch_data.get_pdat(id).get_obj_cnt();
                    });

            std::shared_ptr<shamrock::solvergraph::Field<Tscal>> vsig_max_dt
                = std::make_shared<shamrock::solvergraph::Field<Tscal>>(
                    1, "vsig_a", "v_{\\rm sig}");
            vsig_max_dt->ensure_sizes(shambase::get_check_ref(storage.part_counts).indexes);

            std::shared_ptr<shamrock::solvergraph::Field<Tscal>> vclean_dt;
            if (has_psi_field) {
                vclean_dt = std::make_shared<shamrock::solvergraph::Field<Tscal>>(
                    1, "vclean_a", "v_{\\rm clean}");
                vclean_dt->ensure_sizes(shambase::get_check_ref(storage.part_counts).indexes);
            }

            shambase::DistributedData<PatchDataLayer> &mpdats
                = storage.merged_patchdata_ghost.get();

            scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
                PatchDataLayer &mpdat = mpdats.get(cur_p.id_patch);

                sham::DeviceBuffer<Tvec> &buf_xyz
                    = merged_xyzh.get(cur_p.id_patch).template get_field_buf_ref<Tvec>(0);
                sham::DeviceBuffer<Tvec> &buf_vxyz = mpdat.get_field_buf_ref<Tvec>(ivxyz_interf);
                sham::DeviceBuffer<Tscal> &buf_hpart
                    = mpdat.get_field_buf_ref<Tscal>(ihpart_interf);
                sham::DeviceBuffer<Tscal> &buf_uint = mpdat.get_field_buf_ref<Tscal>(iuint_interf);
                sham::DeviceBuffer<Tscal> &buf_pressure
                    = shambase::get_check_ref(storage.pressure).get_field(cur_p.id_patch).get_buf();
                sham::DeviceBuffer<Tscal> &cs_buf = shambase::get_check_ref(storage.soundspeed)
                                                        .get_field(cur_p.id_patch)
                                                        .get_buf();

                sham::DeviceBuffer<Tscal> &vsig_buf = vsig_max_dt->get_buf(cur_p.id_patch);

                sycl::range range_npart{pdat.get_obj_cnt()};

                tree::ObjectCache &pcache
                    = shambase::get_check_ref(storage.neigh_cache).get_cache(cur_p.id_patch);

                /////////////////////////////////////////////

                {
                    auto &q = shamsys::instance::get_compute_scheduler().get_queue();

                    NamedStackEntry tmppp{"compute vsig"};

                    const Tscal pmass    = solver_config.gpart_mass;
                    const Tscal alpha_AV = 1.0;
                    const Tscal beta_AV  = 2.0;

                    sham::kernel_call(
                        q,
                        sham::MultiRef{
                            pcache, buf_xyz, buf_vxyz, buf_hpart, buf_uint, buf_pressure, cs_buf},
                        sham::MultiRef{vsig_buf},
                        pdat.get_obj_cnt(),
                        [pmass, alpha_AV, beta_AV](
                            u32 id_a,
                            auto ploop_ptrs,
                            const Tvec *__restrict xyz,
                            const Tvec *__restrict vxyz,
                            const Tscal *__restrict hpart,
                            const Tscal *__restrict u,
                            const Tscal *__restrict pressure,
                            const Tscal *__restrict cs,
                            Tscal *__restrict vsig) {
                            using namespace shamrock::sph;

                            tree::ObjectCacheIterator particle_looper(ploop_ptrs);

                            constexpr Tscal Rker2 = Kernel::Rkern * Kernel::Rkern;

                            Tvec sum_axyz  = {0, 0, 0};
                            Tscal sum_du_a = 0;
                            Tscal h_a      = hpart[id_a];

                            Tvec xyz_a  = xyz[id_a];
                            Tvec vxyz_a = vxyz[id_a];

                            Tscal rho_a     = rho_h(pmass, h_a, Kernel::hfactd);
                            Tscal rho_a_sq  = rho_a * rho_a;
                            Tscal rho_a_inv = 1. / rho_a;

                            Tscal P_a = pressure[id_a];

                            const Tscal u_a = u[id_a];

                            Tscal cs_a = cs[id_a];

                            Tscal vsig_max = 0;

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
                                Tvec v_ab       = vxyz_a - vxyz_b;
                                const Tscal u_b = u[id_b];

                                Tvec r_ab_unit = dr / rab;

                                if (rab < 1e-9) {
                                    r_ab_unit = {0, 0, 0};
                                }

                                Tscal rho_b         = rho_h(pmass, h_b, Kernel::hfactd);
                                Tscal P_b           = pressure[id_b];
                                Tscal cs_b          = cs[id_b];
                                Tscal v_ab_r_ab     = sycl::dot(v_ab, r_ab_unit);
                                Tscal abs_v_ab_r_ab = sycl::fabs(v_ab_r_ab);

                                /////////////////
                                // internal energy update
                                //  scalar : f32  | vector : f32_3
                                const Tscal alpha_a = alpha_AV;
                                const Tscal alpha_b = alpha_AV;

                                Tscal vsig_a = alpha_a * cs_a + beta_AV * abs_v_ab_r_ab;

                                vsig_max = sycl::fmax(vsig_max, vsig_a);
                            });

                            vsig[id_a] = vsig_max;
                        });
                }

                if (has_psi_field) {
                    auto &q = shamsys::instance::get_compute_scheduler().get_queue();

                    NamedStackEntry tmppp{"compute vclean"};
                    Tscal const mu_0                      = solver_config.get_constant_mu_0();
                    sham::DeviceBuffer<Tscal> &vclean_buf = vclean_dt->get_buf(cur_p.id_patch);
                    sham::DeviceBuffer<Tvec> &buf_B_on_rho
                        = mpdat.get_field_buf_ref<Tvec>(iB_on_rho_interf);

                    const Tscal pmass = solver_config.gpart_mass;

                    sham::kernel_call(
                        q,
                        sham::MultiRef{buf_hpart, buf_uint, cs_buf, buf_B_on_rho},
                        sham::MultiRef{vclean_buf},
                        pdat.get_obj_cnt(),
                        [pmass, mu_0](
                            u32 id_a,
                            const Tscal *__restrict hpart,
                            const Tscal *__restrict u,
                            const Tscal *__restrict cs,
                            const Tvec *__restrict B_on_rho,
                            Tscal *__restrict vclean) {
                            using namespace shamrock::sph;

                            Tscal h_a       = hpart[id_a];
                            Tscal rho_a     = rho_h(pmass, h_a, Kernel::hfactd);
                            const Tscal u_a = u[id_a];
                            Tscal cs_a      = cs[id_a];
                            Tvec B_a        = B_on_rho[id_a] * rho_a;

                            Tscal vclean_a = shamphys::MHD_physics<Tvec, Tscal>::v_shock(
                                cs_a, B_a, rho_a, mu_0);

                            vclean[id_a] = vclean_a;
                        });
                }
            });

            std::shared_ptr<shamrock::solvergraph::Field<Tscal>> cfl_dt
                = std::make_shared<shamrock::solvergraph::Field<Tscal>>(
                    1, "cfl_dt", "\\Delta t_{cfl}");
            cfl_dt->ensure_sizes(shambase::get_check_ref(storage.part_counts).indexes);

            std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> axyz_refs
                = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("axyz", "\\mathbf{a}");
            std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> hpart_refs
                = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("hpart", "h");

            map_field_refs(scheduler(), iaxyz, *axyz_refs);
            map_field_refs_ext(scheduler(), mpdats, ihpart_interf, *hpart_refs);

            auto &q = shamsys::instance::get_compute_scheduler().get_queue();

            auto reset_dt_part_field = [&]() {
                if (solver_config.should_save_dt_to_fields()) {
                    const u32 idt_part = pdl.get_field_idx<Tscal>("dt_part");
                    scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
                        sham::DeviceBuffer<Tscal> &buf_dt_part
                            = pdat.get_field_buf_ref<Tscal>(idt_part);
                        buf_dt_part.fill(shambase::get_infty<Tscal>());
                    });
                }
            };

            auto save_dt_min_to_dt_part = [&]() {
                if (solver_config.should_save_dt_to_fields()) {
                    const u32 idt_part = pdl.get_field_idx<Tscal>("dt_part");
                    scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
                        sham::DeviceBuffer<Tscal> &buf_dt_part
                            = pdat.get_field_buf_ref<Tscal>(idt_part);
                        sham::DeviceBuffer<Tscal> &buf_dt = cfl_dt->get_buf(cur_p.id_patch);

                        sham::kernel_call(
                            q,
                            sham::MultiRef{buf_dt},
                            sham::MultiRef{buf_dt_part},
                            pdat.get_obj_cnt(),
                            [](u32 id_a, const Tscal *dt, Tscal *dt_part) {
                                dt_part[id_a] = sycl::min(dt_part[id_a], dt[id_a]);
                            });
                    });
                }
            };

            // reset the cfl_dt field
            auto reset_cfl_dt = [&]() {
                scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
                    cfl_dt->get_buf(cur_p.id_patch).fill(shambase::get_infty<Tscal>());
                });
            };

            Tscal C_cour  = solver_config.cfl_config.cfl_cour * get_cfl_multipler();
            Tscal C_force = solver_config.cfl_config.cfl_force * get_cfl_multipler();
            Tscal eta_phi = solver_config.cfl_config.eta_sink;

            std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> C_cour_edge
                = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("C_cour", "C_{cour}");
            C_cour_edge->data = C_cour;
            std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> C_force_edge
                = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("C_force", "C_{force}");
            C_force_edge->data = C_force;
            std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> eta_phi_edge
                = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("eta_phi", "\\eta_{\\phi}");
            eta_phi_edge->data = eta_phi;

            std::shared_ptr<ComputeCFLCourant<Tscal>> compute_cfl_courant
                = std::make_shared<ComputeCFLCourant<Tscal>>();
            compute_cfl_courant->set_edges(
                storage.part_counts, C_cour_edge, hpart_refs, vsig_max_dt, cfl_dt);

            std::shared_ptr<ComputeCFLForce<Tvec>> compute_cfl_force
                = std::make_shared<ComputeCFLForce<Tvec>>();
            compute_cfl_force->set_edges(
                storage.part_counts, C_force_edge, hpart_refs, axyz_refs, cfl_dt);

            std::shared_ptr<shamrock::solvergraph::INode> compute_cfl_NIMHD;
            if (do_nimhd && solver_config.has_field_eta()) {
                // per-particle etas: the constant etaO/etaH/etaAD of the config are unused
                Tscal C_NIMHD = solver_config.cfl_config.cfl_NIMHD * get_cfl_multipler();
                std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> C_NIMHD_edge
                    = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("C_NIMHD", "C_{NIMHD}");
                C_NIMHD_edge->data = C_NIMHD;

                std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> eta_o_refs
                    = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>(
                        "eta_o", "\\eta_{O}");
                std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> eta_h_refs
                    = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>(
                        "eta_h", "\\eta_{H}");
                std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> eta_ad_refs
                    = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>(
                        "eta_ad", "\\eta_{AD}");
                map_field_refs(scheduler(), pdl.get_field_idx<Tscal>("eta_o"), *eta_o_refs);
                map_field_refs(scheduler(), pdl.get_field_idx<Tscal>("eta_h"), *eta_h_refs);
                map_field_refs(scheduler(), pdl.get_field_idx<Tscal>("eta_ad"), *eta_ad_refs);

                auto node = std::make_shared<ComputeCFLNIMHDVaryingEta<Tvec>>();
                node->set_edges(
                    storage.part_counts,
                    C_NIMHD_edge,
                    eta_o_refs,
                    eta_ad_refs,
                    eta_h_refs,
                    hpart_refs,
                    cfl_dt);
                compute_cfl_NIMHD = node;
            } else if (do_nimhd) {
                auto node = std::make_shared<ComputeCFLNIMHD<Tvec>>();

                Tscal C_NIMHD   = solver_config.cfl_config.cfl_NIMHD * get_cfl_multipler();
                Cfg_MHD cfg_mhd = solver_config.mhd_config;
                auto *nimhd     = std::get_if<typename Cfg_MHD::NonIdealMHD>(&cfg_mhd.configMHD);

                Tscal eta_AD = nimhd->etaAD;
                Tscal eta_O  = nimhd->etaO;
                Tscal eta_H  = nimhd->etaH;
                std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> C_NIMHD_edge
                    = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("C_NIMHD", "C_{NIMHD}");
                C_NIMHD_edge->data = C_NIMHD;
                std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> eta_O_edge
                    = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("eta_O", "eta_{O}");
                eta_O_edge->data = eta_O;
                std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> eta_AD_edge
                    = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("eta_AD", "eta_{AD}");
                eta_AD_edge->data = eta_AD;
                std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> eta_H_edge
                    = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("eta_H", "eta_{H}");
                eta_H_edge->data = eta_H;

                node->set_edges(
                    storage.part_counts,
                    C_NIMHD_edge,
                    eta_O_edge,
                    eta_AD_edge,
                    eta_H_edge,
                    hpart_refs,
                    cfl_dt);
                compute_cfl_NIMHD = node;
            }

            // C_cour h / sqrt(cs^2 + vA^2): the cleaning limit, but also the only timestep limit on
            // the fast magnetosonic speed @@@
            std::shared_ptr<ComputeCFLDivBCleaning<Tscal>> compute_cfl_divB_cleaning;
            if (has_psi_field) {
                compute_cfl_divB_cleaning = std::make_shared<ComputeCFLDivBCleaning<Tscal>>();
                compute_cfl_divB_cleaning->set_edges(
                    storage.part_counts, C_cour_edge, hpart_refs, vclean_dt, cfl_dt);
            }

            std::shared_ptr<ComputeCFLDust1Fluid<Tvec>> compute_cfl_dust1_fluid;
            std::shared_ptr<shamrock::solvergraph::FieldRefs<Tscal>> s_j_refs;
            std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> hfactd_edge;

            if (solver_config.dust_config.has_s_j_field()) {
                u32 ndust = solver_config.dust_config.get_dust_nvar();

                compute_cfl_dust1_fluid = std::make_shared<ComputeCFLDust1Fluid<Tvec>>(ndust);

                auto t_j_field
                    = storage.solver_graph
                          .template get_edge_ptr<shamrock::solvergraph::Field<Tscal>>("Ts_j");

                auto pmass_edge
                    = storage.solver_graph
                          .template get_edge_ptr<shamrock::solvergraph::IDataEdge<Tscal>>(
                              "gpart_mass");

                s_j_refs = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("s_j", "s_j");

                hfactd_edge
                    = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("hfactd", "hfactd");
                hfactd_edge->data = Kernel::hfactd;

                map_field_refs(scheduler(), is_j, *s_j_refs);

                std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> C_1fluid_edge
                    = shamrock::solvergraph::IDataEdge<Tscal>::make_shared(
                        "C_1fluid", "C_{1fluid}");
                C_1fluid_edge->data
                    = solver_config.dust_config.get_monofluid_tva().C_1_fluid * get_cfl_multipler();

                compute_cfl_dust1_fluid->set_edges(
                    storage.part_counts,
                    C_1fluid_edge,
                    pmass_edge,
                    hfactd_edge,
                    hpart_refs,
                    storage.soundspeed,
                    s_j_refs,
                    t_j_field,
                    cfl_dt);
            }

            std::shared_ptr<ComputeCFLDustDrift<Tvec>> compute_cfl_dust_drift;
            std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> C_drift_edge;
            std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> cfl_density_threshold_edge;
            std::shared_ptr<shamrock::solvergraph::FieldRefs<Tvec>> delta_v_refs;

            if (solver_config.dust_config.has_s_j_field()) {
                u32 ndust = solver_config.dust_config.get_dust_nvar();

                compute_cfl_dust_drift = std::make_shared<ComputeCFLDustDrift<Tvec>>(ndust);

                delta_v_refs = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>(
                    "delta_v", "delta_v");
                const u32 idelta_v = pdl.get_field_idx<Tvec>("delta_v");
                map_field_refs(scheduler(), idelta_v, *delta_v_refs);

                auto &cfg_monofluid_tva = solver_config.dust_config.get_monofluid_tva();

                C_drift_edge
                    = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("C_drift", "C_{drift}");
                C_drift_edge->data = cfg_monofluid_tva.C_drift * get_cfl_multipler();

                cfl_density_threshold_edge = shamrock::solvergraph::IDataEdge<Tscal>::make_shared(
                    "cfl_density_threshold", "cfl_density_threshold");
                cfl_density_threshold_edge->data = cfg_monofluid_tva.cfl_density_threshold;

                auto pmass_edge
                    = storage.solver_graph
                          .template get_edge_ptr<shamrock::solvergraph::IDataEdge<Tscal>>(
                              "gpart_mass");

                compute_cfl_dust_drift->set_edges(
                    storage.part_counts,
                    C_drift_edge,
                    cfl_density_threshold_edge,
                    pmass_edge,
                    hfactd_edge,
                    hpart_refs,
                    s_j_refs,
                    delta_v_refs,
                    cfl_dt);
            }

            bool show_cfl_detail = solver_config.show_cfl_detail;
            std::vector<std::pair<std::string, Tscal>> cfl_detail;

            auto save_cfl_detail = [&](const char *key) {
                if (show_cfl_detail) {
                    save_dt_min_to_dt_part();
                    cfl_detail.push_back(
                        {std::string(key), cfl_dt->get_native().compute_rank_min()});
                    reset_cfl_dt();
                }
            };

            reset_dt_part_field();
            reset_cfl_dt();

            compute_cfl_courant->evaluate();
            save_cfl_detail("courant");

            compute_cfl_force->evaluate();
            save_cfl_detail("force");

            if (do_nimhd) {
                compute_cfl_NIMHD->evaluate();
                save_cfl_detail("NIMHD");
            }

            if (has_psi_field) {
                compute_cfl_divB_cleaning->evaluate();
                save_cfl_detail("divB_cleaning");
            }

            if (solver_config.dust_config.has_s_j_field()) {
                compute_cfl_dust1_fluid->evaluate();
                save_cfl_detail("dust1_fluid");

                compute_cfl_dust_drift->evaluate();
                save_cfl_detail("dust_drift");
            }

            if (!show_cfl_detail) {
                save_dt_min_to_dt_part();
                cfl_detail.push_back({"all SPH", cfl_dt->get_native().compute_rank_min()});
            }

            auto &sync = scheduler().synchronized_data;
            auto &pos  = get_sink_pos<Tvec>(sync);
            // with substepping, the sinks are integrated within the substeps: their timestep limits
            // the substeps rather than the SPH timestep
            if (!pos.empty() && !solver_config.do_substepping()) {
                // sink sink CFL

                std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> G_edge
                    = shamrock::solvergraph::IDataEdge<Tscal>::make_shared("G", "G");
                G_edge->data = solver_config.get_constant_G();

                std::shared_ptr<shamrock::solvergraph::IDataEdge<Tscal>> sink_sink_cfl
                    = shamrock::solvergraph::IDataEdge<Tscal>::make_shared(
                        "sink_sink_cfl", "\\Delta t_{\\rm sink-sink}");

                using SinkVecEdge = shamrock::solvergraph::IDataEdgeSerializable<std::vector<Tvec>>;
                using SinkScalEdge
                    = shamrock::solvergraph::IDataEdgeSerializable<std::vector<Tscal>>;

                ComputeCFLSinkSink<Tvec> compute_cfl_sink_sink{};
                compute_cfl_sink_sink.set_edges(
                    G_edge,
                    C_force_edge,
                    eta_phi_edge,
                    sync.template get_edge_ptr<SinkVecEdge>("sink_pos"),
                    sync.template get_edge_ptr<SinkScalEdge>("sink_mass"),
                    sync.template get_edge_ptr<SinkVecEdge>("sink_acc_ext"),
                    sink_sink_cfl);
                compute_cfl_sink_sink.evaluate();

                cfl_detail.push_back({"sink_sink", sink_sink_cfl->data});
            }

            if (solver_config.do_substepping()) {
                // the next step can not need more than max_substeps substeps with the external
                // force timestep at its beginning: same expression as in SubstepBegin, with the
                // values that it will use
                auto get_sync_value = [&](const std::string &name) {
                    return sync
                        .template get_edge_ref<shamrock::solvergraph::IDataEdgeSerializable<Tscal>>(
                            name)
                        .data;
                };
                Tscal dt_ext_cfl = sham::min(
                    get_sync_value("substep_dt_ext_gas"), get_sync_value("substep_dt_sink_sink"));

                cfl_detail.push_back(
                    {"max_substeps",
                     sham::min(
                         Tscal(solver_config.substepping_config.max_substeps) * dt_ext_cfl,
                         shambase::get_max<Tscal>())});
            }

            Tscal rank_dt = shambase::get_infty<Tscal>();
            for (auto &[key, value] : cfl_detail) {
                rank_dt = sham::min(rank_dt, value);
            }

            if (show_cfl_detail) {
                for (auto &[key, value] : cfl_detail) {
                    value = shamalgs::collective::allreduce_min(value);
                }

                if (shamcomm::world_rank() == 0) {
                    shambase::table table(2);
                    table.add_double_rule();
                    table.add_data({"key", "value"}, shambase::table::center);
                    table.add_double_rule();
                    for (auto &[key, value] : cfl_detail) {
                        table.add_data(
                            {key, sham::format("{:.2e}", value)}, shambase::table::right);
                    }
                    table.add_rule();
                    logger::info_ln("sph::Model", "CFL detail :", table.render());
                }
            }

            next_cfl = shamalgs::collective::allreduce_min(rank_dt);

            // store the last cfl dt in synchronized edges (values are reduced over all ranks)
            set_cfl_dt_edge_value(cfl_dt_edge_name, next_cfl);
            if (show_cfl_detail) {
                for (auto &[key, value] : cfl_detail) {
                    set_cfl_dt_edge_value(cfl_dt_detail_edge_prefix + key, value);
                }
            }

            if (shamcomm::world_rank() == 0) {
                logger::info_ln(
                    "sph::Model", "cfl dt =", next_cfl, "cfl multiplier :", get_cfl_multipler());
            }

            // this should not be needed idealy, but we need the pressure on the ghosts and
            // we don't want to communicate it as it can be recomputed from the other fields
            // hence we copy the soundspeed at the end of the step to a field in the patchdata
            if (solver_config.has_field_soundspeed()) {

                const u32 isoundspeed = pdl.get_field_idx<Tscal>("soundspeed");

                scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
                    sham::DeviceBuffer<Tscal> &buf_cs = pdat.get_field_buf_ref<Tscal>(isoundspeed);
                    sham::DeviceBuffer<Tscal> &buf_cs_in
                        = shambase::get_check_ref(storage.soundspeed)
                              .get_field(cur_p.id_patch)
                              .get_buf();

                    sycl::range range_npart{pdat.get_obj_cnt()};

                    /////////////////////////////////////////////

                    auto &q = shamsys::instance::get_compute_scheduler().get_queue();
                    sham::EventList depends_list;

                    auto cs_in = buf_cs_in.get_read_access(depends_list);
                    auto cs    = buf_cs.get_write_access(depends_list);

                    auto e = q.submit(depends_list, [&](sycl::handler &cgh) {
                        const Tscal pmass = solver_config.gpart_mass;

                        cgh.parallel_for(
                            sycl::range<1>{pdat.get_obj_cnt()}, [=](sycl::item<1> item) {
                                cs[item] = cs_in[item];
                            });
                    });

                    buf_cs_in.complete_event_state(e);
                    buf_cs.complete_event_state(e);
                });
            }

        } // if (!need_rerun_corrector) {

        corrector_iter_cnt++;

        if (solver_config.has_field_alphaAV()) {
            storage.alpha_av_ghost.reset();
        }

        if (do_nimhd) {
            storage.MagCurrentJ_ghost.reset();
        }

    } while (need_rerun_corrector);

    reset_merge_ghosts_fields();
    reset_eos_fields();

    // if delta too big jump to compute force

    tstep.stop();

    for (auto it = timestep_callbacks.rbegin(); it != timestep_callbacks.rend(); ++it) {
        if (it->step_end_callback) {
            shambase::get_check_ref(it->step_end_callback)();
        }
    }

    f64 delta_mpi_timer                   = shamcomm::mpi::get_timer("total") - mpi_timer_start;
    sham::MemPerfInfos mem_perf_infos_end = sham::details::get_mem_perf_info();

    /// must be after the mpi timer to not count the barrier of the system metrics
    shamsys::SystemMetrics system_metrics_end   = shamsys::get_system_metrics();
    shamsys::SystemMetrics system_metrics_delta = system_metrics_end - system_metrics_start;

    f64 t_dev_alloc
        = (mem_perf_infos_end.time_alloc_device - mem_perf_infos_start.time_alloc_device)
          + (mem_perf_infos_end.time_free_device - mem_perf_infos_start.time_free_device);
    f64 t_host_alloc = (mem_perf_infos_end.time_alloc_host - mem_perf_infos_start.time_alloc_host)
                       + (mem_perf_infos_end.time_free_host - mem_perf_infos_start.time_free_host);

    u64 rank_count = scheduler().get_rank_count();
    f64 rate       = f64(rank_count) / tstep.elapsed_sec();

    u64 npatch = scheduler().patch_list.local.size();

    // number of ghost particles on this rank (sum over patches of with_ghost - without)
    std::optional<u64> nobj_ghost = std::nullopt;
    if (solver_config.show_ghost_stats) {
        u64 cnt_ghost = 0;
        shambase::get_check_ref(storage.part_counts_with_ghost)
            .indexes.for_each([&](u64 id, u32 cnt_with_ghost) {
                cnt_ghost += cnt_with_ghost;
            });
        shambase::get_check_ref(storage.part_counts).indexes.for_each([&](u64 id, u32 cnt) {
            cnt_ghost -= cnt;
        });
        nobj_ghost = cnt_ghost;
    }

    // logger::info_ln("SPHSolver", "process rate : ", rate, "particle.s-1");

    std::string log_step = report_perf_timestep(
        rate,
        rank_count,
        npatch,
        tstep.elapsed_sec(),
        delta_mpi_timer,
        t_dev_alloc,
        t_host_alloc,
        mem_perf_infos_end.max_allocated_byte_device,
        mem_perf_infos_end.max_allocated_byte_host,
        system_metrics_delta,
        shamsys::has_reporter(),
        nobj_ghost);

    if (shamcomm::world_rank() == 0) {
        logger::info_ln("sph::Model", log_step);
        logger::info_ln(
            "sph::Model", "estimated rate :", dt * (3600 / tstep.elapsed_sec()), "(tsim/hr)");
    }

    solve_logs.register_log(
        {t_current,              // f64 solver_t;
         dt,                     // f64 solver_dt;
         shamcomm::world_rank(), // i32 world_rank;
         rank_count,             // u64 rank_count;
         rate,                   // f64 rate;
         tstep.elapsed_sec(),    // f64 elapsed_sec;
         shambase::details::get_wtime(),
         system_metrics_delta});

    storage.timings_details.reset();

    reset_serial_patch_tree();
    reset_ghost_handler();

    shambase::get_check_ref(storage.part_counts).free_alloc();
    shambase::get_check_ref(storage.part_counts_with_ghost).free_alloc();
    shambase::get_check_ref(storage.positions_with_ghosts).free_alloc();
    shambase::get_check_ref(storage.hpart_with_ghosts).free_alloc();
    storage.merged_xyzh.reset();
    shambase::get_check_ref(storage.omega).free_alloc();
    clear_merged_pos_trees();
    clear_ghost_cache();
    reset_presteps_rint();
    reset_neighbors_cache();

    shambase::get_check_ref(storage.neigh_cache).free_alloc();

    set_next_dt(next_cfl);
    set_time(t_current + dt);

    auto get_next_cfl_mult = [&]() {
        Tscal cfl_m = get_cfl_multipler();
        Tscal stiff = solver_config.cfl_config.cfl_multiplier_stiffness;

        return (cfl_m * stiff + 1.) / (stiff + 1.);
    };

    set_cfl_multipler(get_next_cfl_mult());

    TimestepLog log;
    log.rank     = shamcomm::world_rank();
    log.rate     = rate;
    log.npart    = rank_count;
    log.tcompute = tstep.elapsed_sec();

    return log;
}

using namespace shammath;

template class shammodels::sph::Solver<f64_3, M4>;
template class shammodels::sph::Solver<f64_3, M6>;
template class shammodels::sph::Solver<f64_3, M8>;

template class shammodels::sph::Solver<f64_3, C2>;
template class shammodels::sph::Solver<f64_3, C4>;
template class shammodels::sph::Solver<f64_3, C6>;
