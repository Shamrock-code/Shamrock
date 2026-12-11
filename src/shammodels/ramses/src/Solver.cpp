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
 * @author Léodasce Sewanou (leodasce.sewanou@ens-lyon.fr)
 * @author Noé Brucy (noe.brucy@ens-lyon.fr)
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief
 *
 */

#include "shambase/exception.hpp"
#include "shambase/memory.hpp"
#include "shambase/overloaded.hpp"
#include "shamalgs/collective/gather_str.hpp"
#include "shambackends/kernel_call_distrib.hpp"
#include "shamcomm/logs.hpp"
#include "shammodels/common/timestep_report.hpp"
#include "shammodels/ramses/Solver.hpp"
#include "shammodels/ramses/SolverConfig.hpp"
#include "shammodels/ramses/modules/AMRCriterion_JeansLength.hpp"
#include "shammodels/ramses/modules/AMRCriterion_Mass.hpp"
#include "shammodels/ramses/modules/AMRCriterion_PseudoGradient.hpp"
#include "shammodels/ramses/modules/AMRCriterion_Shear.hpp"
#include "shammodels/ramses/modules/AMRGridRefinementHandler.hpp"
#include "shammodels/ramses/modules/AddExtForceConstantGravity.hpp"
#include "shammodels/ramses/modules/AddExtForceField.hpp"
#include "shammodels/ramses/modules/AddExtForcePointMassGravity.hpp"
#include "shammodels/ramses/modules/ApplyDragExpo.hpp"
#include "shammodels/ramses/modules/ApplyDragIRK1.hpp"
#include "shammodels/ramses/modules/ApplyExtForceDust.hpp"
#include "shammodels/ramses/modules/ApplyExtForceDustTrapezoidal.hpp"
#include "shammodels/ramses/modules/ApplyExtForceGas.hpp"
#include "shammodels/ramses/modules/ApplyExtForceGasTrapezoidal.hpp"
#include "shammodels/ramses/modules/BarotropicEnergyReset.hpp"
#include "shammodels/ramses/modules/BlockNeighToCellNeigh.hpp"
#include "shammodels/ramses/modules/ComputeAMRLevel.hpp"
#include "shammodels/ramses/modules/ComputeCFL.hpp"
#include "shammodels/ramses/modules/ComputeCellAABB.hpp"
#include "shammodels/ramses/modules/ComputeCoordinates.hpp"
#include "shammodels/ramses/modules/ComputeLevel0CellSize.hpp"
#include "shammodels/ramses/modules/ComputeMass.hpp"
#include "shammodels/ramses/modules/ComputeNextRho.hpp"
#include "shammodels/ramses/modules/ComputeSumOverV.hpp"
#include "shammodels/ramses/modules/ConsToPrimDust.hpp"
#include "shammodels/ramses/modules/ConsToPrimGasAdiabatic.hpp"
#include "shammodels/ramses/modules/ConsToPrimGasBarotropic.hpp"
#include "shammodels/ramses/modules/EulerTimeDerivativeDust.hpp"
#include "shammodels/ramses/modules/EulerTimeDerivativeGasAdiabatic.hpp"
#include "shammodels/ramses/modules/EulerTimeDerivativeGasBarotropic.hpp"
#include "shammodels/ramses/modules/ExtractGhostLayer.hpp"
#include "shammodels/ramses/modules/FindBlockNeigh.hpp"
#include "shammodels/ramses/modules/FindGhostLayerIndices.hpp"
#include "shammodels/ramses/modules/ForwardEulerDust.hpp"
#include "shammodels/ramses/modules/ForwardEulerGas.hpp"
#include "shammodels/ramses/modules/FuseGhostLayer.hpp"
#include "shammodels/ramses/modules/InterpolateToFace.hpp"
#include "shammodels/ramses/modules/NodeBiCGSTABLoop.hpp"
#include "shammodels/ramses/modules/NodeCGLoop.hpp"
#include "shammodels/ramses/modules/NodeComputeFlux.hpp"
#include "shammodels/ramses/modules/NodeSelfGravityAcceleration.hpp"
#include "shammodels/ramses/modules/SlopeLimitedGradient.hpp"
#include "shammodels/ramses/modules/SumFluxDust.hpp"
#include "shammodels/ramses/modules/SumFluxHydro.hpp"
#include "shammodels/ramses/modules/TransformGhostLayer.hpp"
#include "shammodels/ramses/modules/reorder_amr_blocks_sequence.hpp"
#include "shammodels/ramses/solvegraph/OrientedAMRGraphEdge.hpp"
#include "shamrock/io/LegacyVtkWriter.hpp"
#include "shamrock/solvergraph/CopyPatchDataField.hpp"
#include "shamrock/solvergraph/CopyPatchDataLayerFields.hpp"
#include "shamrock/solvergraph/DistributedBuffers.hpp"
#include "shamrock/solvergraph/ExchangeGhostLayer.hpp"
#include "shamrock/solvergraph/ExtractCounts.hpp"
#include "shamrock/solvergraph/Field.hpp"
#include "shamrock/solvergraph/FieldSpan.hpp"
#include "shamrock/solvergraph/GetFieldRefFromLayer.hpp"
#include "shamrock/solvergraph/PatchDataLayerDDShared.hpp"
#include "shamrock/solvergraph/PatchDataLayerEdge.hpp"
#include "shamrock/solvergraph/RankGetter.hpp"
#include "shamrock/solvergraph/ScalarEdge.hpp"
#include "shamrock/solvergraph/ScalarsEdge.hpp"
#include "shamrock/solvergraph/SetFieldValue.hpp"
#include "shamsolvergraph/SolverGraph.hpp"
#include "shamsolvergraph/node/NodeFreeAlloc.hpp"
#include "shamsolvergraph/node/NodeSetEdge.hpp"
#include "shamsolvergraph/node/OperationSequence.hpp"
#include <memory>

template<class Tvec, class TgridVec>
class PatchDataLayerToVtk : public shamrock::solvergraph::INode {
    bool write_id_patch;
    bool write_world_rank;
    using Tscal = shambase::VecComponent<Tvec>;
    u32 block_size;

    public:
    PatchDataLayerToVtk(bool write_id_patch, bool write_world_rank, u32 block_size)
        : write_id_patch(write_id_patch), write_world_rank(write_world_rank),
          block_size(block_size) {}

    struct Edges {
        // inputs
        const shamrock::solvergraph::IDataEdge<std::string> &filename;
        const shamrock::solvergraph::IPatchDataLayerRefs &patch_data_layers;
    };

    inline void set_edges(
        std::shared_ptr<shamrock::solvergraph::IDataEdge<std::string>> filename,
        std::shared_ptr<shamrock::solvergraph::IPatchDataLayerRefs> patch_data_layers) {
        __internal_set_ro_edges({filename, patch_data_layers});
        __internal_set_rw_edges({});
    }

    inline Edges get_edges() {
        return Edges{
            get_ro_edge<shamrock::solvergraph::IDataEdge<std::string>>(0),
            get_ro_edge<shamrock::solvergraph::IPatchDataLayerRefs>(1),
        };
    }

    void _impl_evaluate_internal() {
        __shamrock_stack_entry();

        auto edges = get_edges();

        auto &filename          = edges.filename;
        auto &patch_data_layers = edges.patch_data_layers;

        // Compute the number of fields to generate
        auto get_field_count = [&]() {
            u32 field_count = 0;

            {
                u64 id_patch = patch_data_layers.get_const_refs().get_ids().front();
                auto &pdat   = patch_data_layers.get(id_patch);

                pdat.for_each_field_any([&](auto &field) {
                    field_count++;
                });
            }

            if (write_id_patch) {
                field_count++;
            }
            if (write_world_rank) {
                field_count++;
            }

            return field_count - 2; // to remove the block infos
        };

        auto get_layout = [&]() -> const shamrock::patch::PatchDataLayerLayout & {
            u64 id_patch = patch_data_layers.get_const_refs().get_ids().front();
            const shamrock::patch::PatchDataLayer &pdat = patch_data_layers.get(id_patch);
            return pdat.pdl();
        };

        shamrock::LegacyVtkWriter writer(filename.data, true, shamrock::UnstructuredGrid);

        u32 field_count = get_field_count();

        auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();
        auto &q        = shambase::get_check_ref(dev_sched).get_queue();

        sham::DeviceBuffer<TgridVec> pos_min_block(0, dev_sched);
        sham::DeviceBuffer<TgridVec> pos_max_block(0, dev_sched);

        patch_data_layers.get_const_refs().for_each_ordered(
            [&](u64 id_patch, const std::reference_wrapper<shamrock::patch::PatchDataLayer> &pdat) {
                auto &pdat_ref    = pdat.get();
                auto &buf_pos_min = pdat_ref.get_field_buf_ref<TgridVec>(0);
                auto &buf_pos_max = pdat_ref.get_field_buf_ref<TgridVec>(1);
                pos_min_block.append(buf_pos_min);
                pos_max_block.append(buf_pos_max);
            });

        u64 num_obj = pos_min_block.get_size();

        sham::DeviceBuffer<Tvec> pos_max_cell(num_obj * block_size, dev_sched);
        sham::DeviceBuffer<Tvec> pos_min_cell(num_obj * block_size, dev_sched);

        if (num_obj > 0) {

            using Block = shammodels::amr::AMRBlock<Tvec, TgridVec, 1>;

            if (Block::block_size != block_size) {
                shambase::throw_with_loc<std::runtime_error>(sham::format(
                    "block_size mismatch, got {} expected {}", Block::block_size, block_size));
            }

            sham::kernel_call(
                q,
                sham::MultiRef{pos_min_block, pos_max_block},
                sham::MultiRef{pos_min_cell, pos_max_cell},
                num_obj,
                [](u32 id_a,
                   const TgridVec *__restrict ptr_block_min,
                   const TgridVec *__restrict ptr_block_max,
                   Tvec *cell_min,
                   Tvec *cell_max) {
                    Tvec block_min = ptr_block_min[id_a].template convert<Tscal>();
                    Tvec block_max = ptr_block_max[id_a].template convert<Tscal>();

                    Tvec delta_cell = (block_max - block_min) / Block::side_size;
                    for (u32 ix = 0; ix < Block::side_size; ix++) {
                        for (u32 iy = 0; iy < Block::side_size; iy++) {
                            for (u32 iz = 0; iz < Block::side_size; iz++) {
                                u32 i          = Block::get_index({ix, iy, iz});
                                Tvec delta_val = delta_cell * Tvec{ix, iy, iz};
                                cell_min[id_a * Block::block_size + i] = block_min + delta_val;
                                cell_max[id_a * Block::block_size + i]
                                    = block_min + (delta_cell) + delta_val;
                            }
                        }
                    }
                });
        }

        auto pos_min_cell_buf = pos_min_cell.copy_to_sycl_buffer();
        auto pos_max_cell_buf = pos_max_cell.copy_to_sycl_buffer();
        writer.write_voxel_cells(pos_min_cell_buf, pos_max_cell_buf, num_obj * block_size);

        writer.add_cell_data_section();
        writer.add_field_data_section(field_count);

        const shamrock::patch::PatchDataLayerLayout &layout = get_layout();

        layout.for_each_field_any([&](auto &field_desc) {
            using f_t = typename std::remove_reference<decltype(field_desc)>::type::field_T;
            u32 nvar  = field_desc.nvar;
            std::string field_name = field_desc.name;

            u32 idx = layout.get_field_idx<f_t>(field_name);

            if (nvar == 1) {
                // this the block info and i'll skip it for now
            } else if (nvar != block_size) {
                shambase::throw_unimplemented();
            } else {
                sham::DeviceBuffer<f_t> data(0, dev_sched);

                patch_data_layers.get_const_refs().for_each_ordered(
                    [&](u64 id_patch,
                        const std::reference_wrapper<shamrock::patch::PatchDataLayer> &pdat) {
                        auto &pdat_ref  = pdat.get();
                        auto &buf_field = pdat_ref.get_field_buf_ref<f_t>(idx);
                        data.append(buf_field);
                    });

                auto tmp_buf = data.copy_to_sycl_buffer();
                writer.write_field(field_name, tmp_buf, num_obj * block_size);
            }
        });

        if (write_id_patch) {
            using f_t = u32;
            sham::DeviceBuffer<f_t> data(0, dev_sched);

            patch_data_layers.get_const_refs().for_each_ordered(
                [&](u64 id_patch,
                    const std::reference_wrapper<shamrock::patch::PatchDataLayer> &pdat) {
                    auto buf_field
                        = sham::DeviceBuffer<f_t>(pdat.get().get_obj_cnt() * block_size, dev_sched);
                    buf_field.fill(id_patch);
                    data.append(buf_field);
                });

            auto tmp_buf = data.copy_to_sycl_buffer();
            writer.write_field("id_patch", tmp_buf, num_obj * block_size);
        }
        if (write_world_rank) {
            using f_t = u32;
            sham::DeviceBuffer<f_t> data(0, dev_sched);

            patch_data_layers.get_const_refs().for_each_ordered(
                [&](u64 id_patch,
                    const std::reference_wrapper<shamrock::patch::PatchDataLayer> &pdat) {
                    auto buf_field
                        = sham::DeviceBuffer<f_t>(pdat.get().get_obj_cnt() * block_size, dev_sched);
                    buf_field.fill(shamcomm::world_rank());
                    data.append(buf_field);
                });
            auto tmp_buf = data.copy_to_sycl_buffer();
            writer.write_field("world_rank", tmp_buf, num_obj * block_size);
        }
    }

    std::string _impl_get_label() { return "PatchDataLayerToVtk"; }

    std::string _impl_get_tex() { return "TODO"; }
};

template<class Tvec, class TgridVec>
void shammodels::basegodunov::Solver<Tvec, TgridVec>::init_solver_graph() {

    ////////////////////////////////////////////////////////////////////////////////
    /// synchronized edges
    ////////////////////////////////////////////////////////////////////////////////

    auto &sync_data = scheduler().synchronized_data;

    // register a synchronized edge only if missing, as it may have been restored from a dump
    auto ensure_sync_edge
        = [&](const std::string &name, const std::string &tex_symbol, auto init_value) {
              using T = decltype(init_value);
              if (!sync_data.has_edge(name)) {
                  auto edge = sync_data.register_edge(
                      name, shamrock::solvergraph::IDataEdgeSerializable<T>(name, tex_symbol));
                  edge->data = std::move(init_value);
              }
          };

    ensure_sync_edge("time", "t", Tscal{0});
    ensure_sync_edge("dt", "dt", Tscal{0});

    ////////////////////////////////////////////////////////////////////////////////
    /// main solver graph
    ////////////////////////////////////////////////////////////////////////////////

    bool enable_mem_free = false;

    auto get_optional_free_mem = [&](auto &bind_to, auto &add_to) {
        if (enable_mem_free) {
            shamrock::solvergraph::NodeFreeAlloc node;
            node.set_edges(bind_to);
            add_to.push_back(std::make_shared<decltype(node)>(std::move(node)));
        }
    };

    {
        storage.ghost_layout = std::make_shared<shamrock::patch::PatchDataLayerLayout>();
        shamrock::patch::PatchDataLayerLayout &ghost_layout
            = shambase::get_check_ref(storage.ghost_layout);

        ghost_layout.add_field<TgridVec>("cell_min", 1);
        ghost_layout.add_field<TgridVec>("cell_max", 1);
        ghost_layout.add_field<Tscal>("rho", AMRBlock::block_size);
        ghost_layout.add_field<Tscal>("rhoetot", AMRBlock::block_size);
        ghost_layout.add_field<Tvec>("rhovel", AMRBlock::block_size);

        if (solver_config.is_dust_on()) {
            auto ndust = solver_config.dust_config.ndust;
            ghost_layout.add_field<Tscal>("rho_dust", ndust * AMRBlock::block_size);
            ghost_layout.add_field<Tvec>("rhovel_dust", ndust * AMRBlock::block_size);
        }

        if (solver_config.is_gravity_on()) {
            ghost_layout.add_field<Tscal>("phi", AMRBlock::block_size);
            ghost_layout.add_field<Tscal>("phi_old", AMRBlock::block_size);
            if (solver_config.gravity_config.predictor) {
                ghost_layout.add_field<Tvec>("g_pred", AMRBlock::block_size);
            }
        }

        if (solver_config.is_gas_passive_scalar_on()) {
            u32 npscal_gas = solver_config.npscal_gas_config.npscal_gas;
            ghost_layout.add_field<Tscal>("rho_gas_pscal", npscal_gas * AMRBlock::block_size);
        }
    }

    ////////////////////////////////////////////////////////////////////////////////
    /// Edges
    ////////////////////////////////////////////////////////////////////////////////

    using namespace shamrock::solvergraph;

    SolverGraph &graph = storage.solver_graph;

    graph.register_edge("sptree", SerialPatchTreeRefEdge<TgridVec>("sptree", "sptree"));

    graph.register_edge(
        "global_patch_boxes",
        ScalarsEdge<shammath::AABB<TgridVec>>("global_patch_boxes", "global_patch_boxes"));

    graph.register_node(
        "set_sptree",
        NodeSetEdge<SerialPatchTreeRefEdge<TgridVec>>([&](SerialPatchTreeRefEdge<TgridVec> &edge) {
            edge.patch_tree = std::ref(storage.serial_patch_tree.get());
        }));

    graph.get_node_ref<NodeSetEdge<SerialPatchTreeRefEdge<TgridVec>>>("set_sptree")
        .set_edges(graph.get_edge_ptr<SerialPatchTreeRefEdge<TgridVec>>("sptree"));

    storage.local_patch_ids
        = std::make_shared<shamrock::solvergraph::IDataEdge<std::vector<u64>>>("", "");

    storage.sim_box_edge
        = std::make_shared<shamrock::solvergraph::ScalarEdge<shammath::AABB<TgridVec>>>(
            "sim_box", "sim_box");

    storage.exchange_gz_edge = std::make_shared<shamrock::solvergraph::PatchDataLayerDDShared>(
        "exchange_gz_edge", "exchange_gz_edge");

    storage.idx_in_ghost = std::make_shared<shamrock::solvergraph::DDSharedBuffers<u32>>(
        "idx_in_ghost", "idx_in_ghost");

    storage.ghost_layers_candidates_edge = std::make_shared<
        shamrock::solvergraph::DDSharedScalar<modules::GhostLayerCandidateInfos>>(
        "ghost_layers_candidates", "ghost_layers_candidates");

    storage.patch_rank_owner = std::make_shared<shamrock::solvergraph::RankGetter>(
        [&](u64 patch_id) -> u32 {
            return scheduler().get_patch_rank_owner(patch_id);
        },
        "patch_rank_owner",
        "rank");

    storage.source_patches = std::make_shared<shamrock::solvergraph::PatchDataLayerRefs>(
        "source_patches", "P_{\\rm source}");

    storage.merged_patchdata_ghost = std::make_shared<shamrock::solvergraph::PatchDataLayerEdge>(
        "merged_patchdata_ghost", "patchdata_{\\rm ghost}", storage.ghost_layout);

    storage.block_counts
        = std::make_shared<shamrock::solvergraph::Indexes<u32>>("block_count", "N_{\\rm block}");

    storage.block_counts_with_ghost = std::make_shared<shamrock::solvergraph::Indexes<u32>>(
        "block_count_with_ghost", "N_{\\rm block, with ghost}");

    // merged ghost spans
    storage.refs_block_min = std::make_shared<shamrock::solvergraph::FieldRefs<TgridVec>>(
        "block_min", "\\mathbf{r}_{\\rm block, min}");
    storage.refs_block_max = std::make_shared<shamrock::solvergraph::FieldRefs<TgridVec>>(
        "block_max", "\\mathbf{r}_{\\rm block, max}");

    storage.refs_rho = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("rho", "\\rho");
    storage.refs_rhov
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("rhovel", "(\\rho \\mathbf{v})");
    storage.refs_rhoe
        = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("rhoetot", "(\\rho E)");

    if (solver_config.is_dust_on()) {
        storage.refs_rho_dust = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>(
            "rho_dust", "\\rho_{\\rm dust}");
        storage.refs_rhov_dust = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>(
            "rhovel_dust", "(\\rho_{\\rm dust} \\mathbf{v}_{\\rm dust})");
    }

    // will be filled by NodeConsToPrimGasAdiabatic or NodeConsToPrimGasBarotropic
    storage.vel = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
        AMRBlock::block_size, "vel", "\\mathbf{v}");
    storage.press
        = std::make_shared<shamrock::solvergraph::Field<Tscal>>(AMRBlock::block_size, "P", "P");

    if (!solver_config.amr_mode.old_amr) { // TODO disable also if amr is none
        storage.rho_primitive = std::make_shared<shamrock::solvergraph::Field<Tscal>>(
            AMRBlock::block_size, "rho-prim", "rho-prim");
    }

    // will be filled only if valid refinement criterion is provided
    using AMRmode_None = typename AMRMode<Tvec, TgridVec>::None;
    if (std::get_if<AMRmode_None>(&solver_config.amr_mode.config) == nullptr) {
        storage.rho_snap = std::make_shared<shamrock::solvergraph::Field<Tscal>>(
            AMRBlock::block_size, "rho_snap", "rho_snap");
        storage.rhoe_snap = std::make_shared<shamrock::solvergraph::Field<Tscal>>(
            AMRBlock::block_size, "rhoe_snap", "rhoe_snap");
        storage.rho_vel_snap = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
            AMRBlock::block_size, "rhov_snap", "rhov_snap");
    }

    if (solver_config.is_dust_on()) {
        u32 ndust = solver_config.dust_config.ndust;

        // will be filled by NodeConsToPrimDust
        storage.vel_dust = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
            AMRBlock::block_size * ndust, "vel_dust", "{\\mathbf{v}_{\\rm dust}}");
    }

    storage.trees
        = std::make_shared<solvergraph::TreeEdge<u_morton, TgridVec>>("trees", "\\text{trees}");

    storage.block_graph_edge = std::make_shared<
        shammodels::basegodunov::solvergraph::OrientedAMRGraphEdge<Tvec, TgridVec>>(
        "block_graph_edge", "\\text{block graph edge}");

    storage.cell_graph_edge = std::make_shared<
        shammodels::basegodunov::solvergraph::OrientedAMRGraphEdge<Tvec, TgridVec>>(
        "cell_graph_edge", "\\text{cell graph edge}");

    // will be filled by NodeComputeCellAABB
    storage.block_cell_sizes = std::make_shared<shamrock::solvergraph::Field<Tscal>>(
        1, "block_cell_sizes", "s_{\\rm cell}");
    storage.cell0block_aabb_lower = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
        1, "cell0block_aabb_lower", "\\mathbf{s}_{\\rm inf,block}");

    if (solver_config.is_coordinate_field_required()) {
        // will be filled by NodeComputeCoordinates
        storage.coordinates = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
            AMRBlock::block_size, "coordinates", "\\mathbf{r}");
    }

    if (solver_config.amr_mode.need_level_zero_compute()) {
        // get blocks at level0 sizes for all patches
        storage.level0_size = std::make_shared<shamrock::solvergraph::ScalarsEdge<TgridVec>>(
            "level0_amr", "level0_amr");
    }

    if (solver_config.amr_mode.need_amr_level_compute()) {
        using TgridUint = typename std::make_unsigned<shambase::VecComponent<TgridVec>>::type;
        storage.amr_block_levels
            = std::make_shared<shamrock::solvergraph::Field<TgridUint>>(1, "", "");
    }

    storage.grad_rho = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
        AMRBlock::block_size, "grad_rho", "\\nabla \\rho");
    storage.dx_v = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
        AMRBlock::block_size, "dx_v", "\\nabla_x \\mathbf{v}");
    storage.dy_v = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
        AMRBlock::block_size, "dy_v", "\\nabla_y \\mathbf{v}");
    storage.dz_v = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
        AMRBlock::block_size, "dz_v", "\\nabla_z \\mathbf{v}");
    storage.grad_P = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
        AMRBlock::block_size, "grad_P", "\\nabla P");

    // will be filled by NodeEulerTimeDerivativeGasAdiabatic or NodeEulerTimeDerivativeGasBarotropic
    // euler_dt_press exists only for an adiabatic hydro step (Adiabatic EOS):
    // with the Barotropic EOS the face pressure is recomputed from the face density, so no
    // pressure time derivative is needed
    storage.euler_dt_rho = std::make_shared<shamrock::solvergraph::Field<Tscal>>(
        AMRBlock::block_size, "euler_dt_rho", "\\partial_t \\rho");
    storage.euler_dt_vel = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
        AMRBlock::block_size, "euler_dt_vel", "\\partial_t \\mathbf{v}");
    if (solver_config.eos_config.is_hydro_adiabatic()) {
        storage.euler_dt_press = std::make_shared<shamrock::solvergraph::Field<Tscal>>(
            AMRBlock::block_size, "euler_dt_press", "\\partial_t P");
    }

    if (solver_config.is_dust_on()) {
        u32 ndust             = solver_config.dust_config.ndust;
        storage.grad_rho_dust = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
            AMRBlock::block_size * ndust, "grad_rho_dust", "\\nabla \\rho_{\\rm dust}");
        storage.dx_v_dust = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
            AMRBlock::block_size * ndust, "dx_v_dust", "\\nabla_x \\mathbf{v}_{\\rm dust}");
        storage.dy_v_dust = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
            AMRBlock::block_size * ndust, "dy_v_dust", "\\nabla_y \\mathbf{v}_{\\rm dust}");
        storage.dz_v_dust = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
            AMRBlock::block_size * ndust, "dz_v_dust", "\\nabla_z \\mathbf{v}_{\\rm dust}");

        // will be filled by NodeEulerTimeDerivativeDust
        storage.euler_dt_rho_dust = std::make_shared<shamrock::solvergraph::Field<Tscal>>(
            AMRBlock::block_size * ndust, "euler_dt_rho_dust", "\\partial_t \\rho_{\\rm dust}");
        storage.euler_dt_vel_dust = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
            AMRBlock::block_size * ndust,
            "euler_dt_vel_dust",
            "\\partial_t \\mathbf{v}_{\\rm dust}");
    }

    {

        storage.rho_face_xp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tscal, 2>>>(
                "rho_face_xp", "rho_face_xp", 1);
        storage.rho_face_xm
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tscal, 2>>>(
                "rho_face_xm", "rho_face_xm", 1);
        storage.rho_face_yp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tscal, 2>>>(
                "rho_face_yp", "rho_face_yp", 1);
        storage.rho_face_ym
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tscal, 2>>>(
                "rho_face_ym", "rho_face_ym", 1);
        storage.rho_face_zp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tscal, 2>>>(
                "rho_face_zp", "rho_face_zp", 1);
        storage.rho_face_zm
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tscal, 2>>>(
                "rho_face_zm", "rho_face_zm", 1);

        storage.vel_face_xp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tvec, 2>>>(
                "vel_face_xp", "vel_face_xp", 1);
        storage.vel_face_xm
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tvec, 2>>>(
                "vel_face_xm", "vel_face_xm", 1);
        storage.vel_face_yp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tvec, 2>>>(
                "vel_face_yp", "vel_face_yp", 1);
        storage.vel_face_ym
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tvec, 2>>>(
                "vel_face_ym", "vel_face_ym", 1);
        storage.vel_face_zp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tvec, 2>>>(
                "vel_face_zp", "vel_face_zp", 1);
        storage.vel_face_zm
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tvec, 2>>>(
                "vel_face_zm", "vel_face_zm", 1);

        storage.press_face_xp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tscal, 2>>>(
                "press_face_xp", "press_face_xp", 1);
        storage.press_face_xm
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tscal, 2>>>(
                "press_face_xm", "press_face_xm", 1);
        storage.press_face_yp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tscal, 2>>>(
                "press_face_yp", "press_face_yp", 1);
        storage.press_face_ym
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tscal, 2>>>(
                "press_face_ym", "press_face_ym", 1);
        storage.press_face_zp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tscal, 2>>>(
                "press_face_zp", "press_face_zp", 1);
        storage.press_face_zm
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tscal, 2>>>(
                "press_face_zm", "press_face_zm", 1);
    }

    if (solver_config.is_dust_on()) {
        u32 ndust = solver_config.dust_config.ndust;

        storage.rho_dust_face_xp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tscal, 2>>>(
                "rho_dust_face_xp", "rho_dust_face_xp", ndust);
        storage.rho_dust_face_xm
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tscal, 2>>>(
                "rho_dust_face_xm", "rho_dust_face_xm", ndust);
        storage.rho_dust_face_yp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tscal, 2>>>(
                "rho_dust_face_yp", "rho_dust_face_yp", ndust);
        storage.rho_dust_face_ym
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tscal, 2>>>(
                "rho_dust_face_ym", "rho_dust_face_ym", ndust);
        storage.rho_dust_face_zp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tscal, 2>>>(
                "rho_dust_face_zp", "rho_dust_face_zp", ndust);
        storage.rho_dust_face_zm
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tscal, 2>>>(
                "rho_dust_face_zm", "rho_dust_face_zm", ndust);

        storage.vel_dust_face_xp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tvec, 2>>>(
                "vel_dust_face_xp", "vel_dust_face_xp", ndust);
        storage.vel_dust_face_xm
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tvec, 2>>>(
                "vel_dust_face_xm", "vel_dust_face_xm", ndust);
        storage.vel_dust_face_yp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tvec, 2>>>(
                "vel_dust_face_yp", "vel_dust_face_yp", ndust);
        storage.vel_dust_face_ym
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tvec, 2>>>(
                "vel_dust_face_ym", "vel_dust_face_ym", ndust);
        storage.vel_dust_face_zp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tvec, 2>>>(
                "vel_dust_face_zp", "vel_dust_face_zp", ndust);
        storage.vel_dust_face_zm
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<std::array<Tvec, 2>>>(
                "vel_dust_face_zm", "vel_dust_face_zm", ndust);
    }

    if (solver_config.should_compute_rho_mean()) {
        storage.cell_mass = std::make_shared<shamrock::solvergraph::Field<Tscal>>(
            AMRBlock::block_size, "cell_mass", "m");
        storage.rho_mean
            = std::make_shared<shamrock::solvergraph::ScalarEdge<Tscal>>("rho_mean", "< \\rho >");
        storage.simulation_volume = std::make_shared<shamrock::solvergraph::ScalarEdge<Tscal>>(
            "simulation_volume", "V_{\\rm sim}");
    }

    storage.dt = std::make_shared<shamrock::solvergraph::ScalarEdge<Tscal>>("dt", "\\Delta t");
    storage.dt_over2
        = std::make_shared<shamrock::solvergraph::ScalarEdge<Tscal>>("dt_half", "dt_{half}");

    {

        storage.flux_rho_face_xm = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tscal>>(
            "flux_rho_face_xm", "flux_rho_face_xm", 1);

        storage.flux_rho_face_xp = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tscal>>(
            "flux_rho_face_xp", "flux_rho_face_xp", 1);

        storage.flux_rho_face_ym = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tscal>>(
            "flux_rho_face_ym", "flux_rho_face_ym", 1);

        storage.flux_rho_face_yp = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tscal>>(
            "flux_rho_face_yp", "flux_rho_face_yp", 1);

        storage.flux_rho_face_zm = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tscal>>(
            "flux_rho_face_zm", "flux_rho_face_zm", 1);

        storage.flux_rho_face_zp = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tscal>>(
            "flux_rho_face_zp", "flux_rho_face_zp", 1);

        storage.flux_rhov_face_xm = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tvec>>(
            "flux_rhov_face_xm", "flux_rhov_face_xm", 1);

        storage.flux_rhov_face_xp = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tvec>>(
            "flux_rhov_face_xp", "flux_rhov_face_xp", 1);

        storage.flux_rhov_face_ym = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tvec>>(
            "flux_rhov_face_ym", "flux_rhov_face_ym", 1);

        storage.flux_rhov_face_yp = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tvec>>(
            "flux_rhov_face_yp", "flux_rhov_face_yp", 1);

        storage.flux_rhov_face_zm = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tvec>>(
            "flux_rhov_face_zm", "flux_rhov_face_zm", 1);

        storage.flux_rhov_face_zp = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tvec>>(
            "flux_rhov_face_zp", "flux_rhov_face_zp", 1);

        storage.flux_rhoe_face_xm = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tscal>>(
            "flux_rhoe_face_xm", "flux_rhoe_face_xm", 1);

        storage.flux_rhoe_face_xp = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tscal>>(
            "flux_rhoe_face_xp", "flux_rhoe_face_xp", 1);

        storage.flux_rhoe_face_ym = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tscal>>(
            "flux_rhoe_face_ym", "flux_rhoe_face_ym", 1);

        storage.flux_rhoe_face_yp = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tscal>>(
            "flux_rhoe_face_yp", "flux_rhoe_face_yp", 1);

        storage.flux_rhoe_face_zm = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tscal>>(
            "flux_rhoe_face_zm", "flux_rhoe_face_zm", 1);

        storage.flux_rhoe_face_zp = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tscal>>(
            "flux_rhoe_face_zp", "flux_rhoe_face_zp", 1);
    }

    if (solver_config.is_dust_on()) {
        u32 ndust = solver_config.dust_config.ndust;

        storage.flux_rho_dust_face_xm
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tscal>>(
                "flux_rho_dust_face_xm", "flux_rho_dust_face_xm", ndust);

        storage.flux_rho_dust_face_xp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tscal>>(
                "flux_rho_dust_face_xp", "flux_rho_dust_face_xp", ndust);

        storage.flux_rho_dust_face_ym
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tscal>>(
                "flux_rho_dust_face_ym", "flux_rho_dust_face_ym", ndust);

        storage.flux_rho_dust_face_yp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tscal>>(
                "flux_rho_dust_face_yp", "flux_rho_dust_face_yp", ndust);

        storage.flux_rho_dust_face_zm
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tscal>>(
                "flux_rho_dust_face_zm", "flux_rho_dust_face_zm", ndust);

        storage.flux_rho_dust_face_zp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tscal>>(
                "flux_rho_dust_face_zp", "flux_rho_dust_face_zp", ndust);

        storage.flux_rhov_dust_face_xm
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tvec>>(
                "flux_rhov_dust_face_xm", "flux_rhov_dust_face_xm", ndust);

        storage.flux_rhov_dust_face_xp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tvec>>(
                "flux_rhov_dust_face_xp", "flux_rhov_dust_face_xp", ndust);

        storage.flux_rhov_dust_face_ym
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tvec>>(
                "flux_rhov_dust_face_ym", "flux_rhov_dust_face_ym", ndust);

        storage.flux_rhov_dust_face_yp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tvec>>(
                "flux_rhov_dust_face_yp", "flux_rhov_dust_face_yp", ndust);

        storage.flux_rhov_dust_face_zm
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tvec>>(
                "flux_rhov_dust_face_zm", "flux_rhov_dust_face_zm", ndust);

        storage.flux_rhov_dust_face_zp
            = std::make_shared<solvergraph::NeighGraphLinkFieldEdge<Tvec>>(
                "flux_rhov_dust_face_zp", "flux_rhov_dust_face_zp", ndust);
    }

    storage.dtrho = std::make_shared<shamrock::solvergraph::Field<Tscal>>(
        AMRBlock::block_size, "dtrho", "dtrho");
    storage.dtrhov = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
        AMRBlock::block_size, "dtrhov", "dtrhov");
    storage.dtrhoe = std::make_shared<shamrock::solvergraph::Field<Tscal>>(
        AMRBlock::block_size, "dtrhoe", "dtrhoe");

    if (solver_config.is_dust_on()) {
        u32 ndust          = solver_config.dust_config.ndust;
        storage.dtrho_dust = std::make_shared<shamrock::solvergraph::Field<Tscal>>(
            AMRBlock::block_size * ndust, "dtrho_dust", "dtrho_dust");
        storage.dtrhov_dust = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
            AMRBlock::block_size * ndust, "dtrhov_dust", "dtrhov_dust");
    }

    ////////////////////////////////////////////////////////////////////////////////
    /// Nodes
    ////////////////////////////////////////////////////////////////////////////////
    std::vector<std::shared_ptr<shamrock::solvergraph::INode>> solver_sequence;

    solver_sequence.push_back(graph.get_node_ptr_base("set_sptree"));

    auto cfg_bc_to_geom = [](BCConfig::GhostType ghost_type) {
        switch (ghost_type) {
        case BCConfig::GhostType::Periodic  : return modules::GhostType::Periodic;
        case BCConfig::GhostType::Reflective: return modules::GhostType::Reflective;
        case BCConfig::GhostType::Outflow   : return modules::GhostType::Reflective;
        default:
            shambase::throw_with_loc<std::runtime_error>(
                "Unsupported ghost type: " + std::to_string(static_cast<int>(ghost_type)));
        }
    };

    modules::GhostLayerGenMode ghost_layer_gen_mode{
        cfg_bc_to_geom(solver_config.bc_config.get_x()),
        cfg_bc_to_geom(solver_config.bc_config.get_y()),
        cfg_bc_to_geom(solver_config.bc_config.get_z())};

    // if outflow we want zero gradient so we skip the vector transformation in TransformGhostLayer
    bool transform_vec_x = solver_config.bc_config.get_x() != BCConfig::GhostType::Outflow;
    bool transform_vec_y = solver_config.bc_config.get_y() != BCConfig::GhostType::Outflow;
    bool transform_vec_z = solver_config.bc_config.get_z() != BCConfig::GhostType::Outflow;

    { // Ghost zone finder

        modules::FindGhostLayerCandidates<TgridVec> find_ghost_layer_candidates(
            ghost_layer_gen_mode);
        find_ghost_layer_candidates.set_edges(
            storage.local_patch_ids,
            storage.sim_box_edge,
            graph.get_edge_ptr<SerialPatchTreeRefEdge<TgridVec>>("sptree"),
            graph.get_edge_ptr<ScalarsEdge<shammath::AABB<TgridVec>>>("global_patch_boxes"),
            storage.ghost_layers_candidates_edge);
        solver_sequence.push_back(
            std::make_shared<decltype(find_ghost_layer_candidates)>(
                std::move(find_ghost_layer_candidates)));

        modules::FindGhostLayerIndices<TgridVec> find_ghost_layer_indices(ghost_layer_gen_mode);
        find_ghost_layer_indices.set_edges(
            storage.sim_box_edge,
            storage.source_patches,
            storage.ghost_layers_candidates_edge,
            graph.get_edge_ptr<ScalarsEdge<shammath::AABB<TgridVec>>>("global_patch_boxes"),
            storage.idx_in_ghost);
        solver_sequence.push_back(
            std::make_shared<decltype(find_ghost_layer_indices)>(
                std::move(find_ghost_layer_indices)));
    }

    { // Ghost zone exchange
        std::vector<std::shared_ptr<shamrock::solvergraph::INode>> gz_xchg_sequence;

        auto &ghost_layout_ptr = storage.ghost_layout;
        {
            auto copy_fields = std::make_shared<shamrock::solvergraph::CopyPatchDataLayerFields>(
                scheduler().get_layout_ptr_old(), ghost_layout_ptr);

            copy_fields->set_edges(storage.source_patches, storage.merged_patchdata_ghost);
            gz_xchg_sequence.push_back(std::move(copy_fields));
        }

        {
            auto extract_gz_node
                = std::make_shared<shammodels::basegodunov::modules::ExtractGhostLayer>(
                    ghost_layout_ptr);

            extract_gz_node->set_edges(
                storage.merged_patchdata_ghost, storage.idx_in_ghost, storage.exchange_gz_edge);
            gz_xchg_sequence.push_back(std::move(extract_gz_node));
        }

        {
            auto transform_gz_node = std::make_shared<
                shammodels::basegodunov::modules::TransformGhostLayer<Tvec, TgridVec>>(
                ghost_layer_gen_mode,
                transform_vec_x,
                transform_vec_y,
                transform_vec_z,
                ghost_layout_ptr);

            transform_gz_node->set_edges(
                storage.sim_box_edge,
                storage.ghost_layers_candidates_edge,
                storage.exchange_gz_edge);
            gz_xchg_sequence.push_back(std::move(transform_gz_node));
        }

        {
            auto exchange_gz_node
                = std::make_shared<shamrock::solvergraph::ExchangeGhostLayer>(ghost_layout_ptr);
            exchange_gz_node->set_edges(storage.patch_rank_owner, storage.exchange_gz_edge);
            gz_xchg_sequence.push_back(std::move(exchange_gz_node));
        }

        {
            auto fuse_gz_node
                = std::make_shared<shammodels::basegodunov::modules::FuseGhostLayer>();
            fuse_gz_node->set_edges(storage.exchange_gz_edge, storage.merged_patchdata_ghost);
            gz_xchg_sequence.push_back(std::move(fuse_gz_node));
        }

        // enable this to debug GZ
        //{
        //    auto filename_edge = std::make_shared<shamrock::solvergraph::IDataEdge<std::string>>(
        //        "debug_fuse.vtk", "debug_fuse.vtk");
        //    filename_edge->data = "debug_fuse.vtk";
        //
        //    auto patch_data_layer_to_vtk_node
        //        = std::make_shared<PatchDataLayerToVtk<Tvec, TgridVec>>(true, true, 8);
        //    patch_data_layer_to_vtk_node->set_edges(filename_edge,
        //    storage.merged_patchdata_ghost);
        //    gz_xchg_sequence.push_back(std::move(patch_data_layer_to_vtk_node));
        //}

        shamrock::solvergraph::OperationSequence seq(
            "Ghost zone exchange", std::move(gz_xchg_sequence));
        solver_sequence.push_back(std::make_shared<decltype(seq)>(std::move(seq)));
    }

    { // attach fields with ghosts

        { // set element counts
            shamrock::solvergraph::ExtractCounts extract_counts_node
                = shamrock::solvergraph::ExtractCounts();
            extract_counts_node.set_edges(storage.source_patches, storage.block_counts);
            solver_sequence.push_back(
                std::make_shared<decltype(extract_counts_node)>(std::move(extract_counts_node)));
        }

        { // set element counts
            shamrock::solvergraph::ExtractCounts extract_counts_node
                = shamrock::solvergraph::ExtractCounts();
            extract_counts_node.set_edges(
                storage.merged_patchdata_ghost, storage.block_counts_with_ghost);
            solver_sequence.push_back(
                std::make_shared<decltype(extract_counts_node)>(std::move(extract_counts_node)));
        }

        { // Attach spans to block coords
            shamrock::solvergraph::GetFieldRefFromLayer<TgridVec> attach_block_min
                = shamrock::solvergraph::GetFieldRefFromLayer<TgridVec>(0);
            attach_block_min.set_edges(storage.merged_patchdata_ghost, storage.refs_block_min);
            solver_sequence.push_back(
                std::make_shared<decltype(attach_block_min)>(std::move(attach_block_min)));

            shamrock::solvergraph::GetFieldRefFromLayer<TgridVec> attach_block_max
                = shamrock::solvergraph::GetFieldRefFromLayer<TgridVec>(1);
            attach_block_max.set_edges(storage.merged_patchdata_ghost, storage.refs_block_max);
            solver_sequence.push_back(
                std::make_shared<decltype(attach_block_max)>(std::move(attach_block_max)));
        }

        { // attach spans to gas field with ghosts
            shamrock::solvergraph::GetFieldRefFromLayer<Tscal> attach_rho
                = shamrock::solvergraph::GetFieldRefFromLayer<Tscal>(storage.ghost_layout, "rho");
            attach_rho.set_edges(storage.merged_patchdata_ghost, storage.refs_rho);
            solver_sequence.push_back(
                std::make_shared<decltype(attach_rho)>(std::move(attach_rho)));

            shamrock::solvergraph::GetFieldRefFromLayer<Tvec> attach_rhov
                = shamrock::solvergraph::GetFieldRefFromLayer<Tvec>(storage.ghost_layout, "rhovel");
            attach_rhov.set_edges(storage.merged_patchdata_ghost, storage.refs_rhov);
            solver_sequence.push_back(
                std::make_shared<decltype(attach_rhov)>(std::move(attach_rhov)));

            shamrock::solvergraph::GetFieldRefFromLayer<Tscal> attach_rhoe
                = shamrock::solvergraph::GetFieldRefFromLayer<Tscal>(
                    storage.ghost_layout, "rhoetot");
            attach_rhoe.set_edges(storage.merged_patchdata_ghost, storage.refs_rhoe);
            solver_sequence.push_back(
                std::make_shared<decltype(attach_rhoe)>(std::move(attach_rhoe)));
        }

        if (solver_config.is_dust_on()) { // attach spans to dust field with ghosts
            shamrock::solvergraph::GetFieldRefFromLayer<Tscal> attach_rho_dust
                = shamrock::solvergraph::GetFieldRefFromLayer<Tscal>(
                    storage.ghost_layout, "rho_dust");
            attach_rho_dust.set_edges(storage.merged_patchdata_ghost, storage.refs_rho_dust);
            solver_sequence.push_back(
                std::make_shared<decltype(attach_rho_dust)>(std::move(attach_rho_dust)));

            shamrock::solvergraph::GetFieldRefFromLayer<Tvec> attach_rhov_dust
                = shamrock::solvergraph::GetFieldRefFromLayer<Tvec>(
                    storage.ghost_layout, "rhovel_dust");
            attach_rhov_dust.set_edges(storage.merged_patchdata_ghost, storage.refs_rhov_dust);
            solver_sequence.push_back(
                std::make_shared<decltype(attach_rhov_dust)>(std::move(attach_rhov_dust)));
        }
    }

    { // build trees

        modules::NodeBuildTrees<u_morton, TgridVec> node{};
        node.set_edges(
            storage.block_counts_with_ghost,
            storage.refs_block_min,
            storage.refs_block_max,
            storage.trees);

        solver_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
    }

    { // build neigh tables
        std::vector<std::shared_ptr<shamrock::solvergraph::INode>> neigh_table_sequence;

        modules::FindBlockNeigh<Tvec, TgridVec, u_morton> node1;
        node1.set_edges(
            storage.block_counts_with_ghost,
            storage.refs_block_min,
            storage.refs_block_max,
            storage.trees,
            storage.block_graph_edge);
        node1.evaluate();

        modules::BlockNeighToCellNeigh<Tvec, TgridVec, u_morton> node2(Config::NsideBlockPow);
        node2.set_edges(
            storage.block_counts_with_ghost,
            storage.refs_block_min,
            storage.refs_block_max,
            storage.block_graph_edge,
            storage.cell_graph_edge);
        node2.evaluate();

        neigh_table_sequence.push_back(std::make_shared<decltype(node1)>(std::move(node1)));
        get_optional_free_mem(storage.trees, neigh_table_sequence);
        neigh_table_sequence.push_back(std::make_shared<decltype(node2)>(std::move(node2)));
        get_optional_free_mem(storage.block_graph_edge, neigh_table_sequence);

        shamrock::solvergraph::OperationSequence seq(
            "Compute neigh table", std::move(neigh_table_sequence));
        solver_sequence.push_back(std::make_shared<decltype(seq)>(std::move(seq)));
    }

    { // Compute cell infos

        modules::NodeComputeCellAABB<Tvec, TgridVec> node{
            AMRBlock::Nside, solver_config.grid_coord_to_pos_fact};

        node.set_edges(
            storage.block_counts_with_ghost,
            storage.refs_block_min,
            storage.refs_block_max,
            storage.block_cell_sizes,
            storage.cell0block_aabb_lower);
        solver_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
    }

    if (solver_config.is_coordinate_field_required()) { // Compute coordinates

        modules::NodeComputeCoordinates<Tvec, TgridVec> node_coordinates{
            AMRBlock::block_size,
            AMRBlock::Nside,
            solver_config.grid_coord_to_pos_fact,
        };

        node_coordinates.set_edges(
            storage.block_counts,
            storage.refs_block_min,
            storage.refs_block_max,
            storage.coordinates);

        solver_sequence.push_back(
            std::make_shared<decltype(node_coordinates)>(std::move(node_coordinates)));
    }

    if (solver_config.amr_mode.need_level_zero_compute()) { // compute level0 sizes in patch (to be
                                                            // enabled later when needed)
        modules::ComputeLevel0CellSize<TgridVec> node_level0_sizes{};
        node_level0_sizes.set_edges(
            graph.get_edge_ptr<ScalarsEdge<shammath::AABB<TgridVec>>>("global_patch_boxes"),
            storage.source_patches,
            storage.level0_size);
        solver_sequence.push_back(
            std::make_shared<decltype(node_level0_sizes)>(std::move(node_level0_sizes)));
    }

    if (solver_config.amr_mode.need_amr_level_compute()) { // compute block amr level in patch
        modules::ComputeAMRLevel<TgridVec> node_amr_level{};
        node_amr_level.set_edges(
            storage.block_counts,
            storage.level0_size,
            storage.refs_block_min,
            storage.refs_block_max,
            storage.amr_block_levels);
        solver_sequence.push_back(
            std::make_shared<decltype(node_amr_level)>(std::move(node_amr_level)));
    }

    if (solver_config.should_compute_rho_mean()) {
        modules::NodeComputeMass<Tvec, TgridVec> node{AMRBlock::block_size};
        node.set_edges(
            storage.block_counts, storage.block_cell_sizes, storage.refs_rho, storage.cell_mass);
        solver_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));

        modules::NodeComputeSumOverV<Tscal> node2{AMRBlock::block_size};
        node2.set_edges(
            storage.block_counts, storage.cell_mass, storage.simulation_volume, storage.rho_mean);
        solver_sequence.push_back(std::make_shared<decltype(node2)>(std::move(node2)));
    }

    { // Build ConsToPrim node
        std::vector<std::shared_ptr<shamrock::solvergraph::INode>> const_to_prim_sequence;

        auto push_adiabatic_node = [&](Tscal gamma) {
            modules::NodeConsToPrimGasAdiabatic<Tvec> node{AMRBlock::block_size, gamma};
            node.set_edges(
                storage.block_counts_with_ghost,
                storage.refs_rho,
                storage.refs_rhov,
                storage.refs_rhoe,
                storage.vel,
                storage.press);

            const_to_prim_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
        };

        using EOS = EOSConfig<Tvec>;
        std::visit(
            shambase::overloaded{
                [&](const typename EOS::Adiabatic &cfg) {
                    push_adiabatic_node(cfg.gamma);
                },
                [&](const typename EOS::Barotropic &cfg) {
                    modules::NodeConsToPrimGasBarotropic<Tvec> node{
                        AMRBlock::block_size, cfg.rho_crit, cfg.cs0, cfg.gamma};
                    node.set_edges(
                        storage.block_counts_with_ghost,
                        storage.refs_rho,
                        storage.refs_rhov,
                        storage.vel,
                        storage.press);

                    const_to_prim_sequence.push_back(
                        std::make_shared<decltype(node)>(std::move(node)));
                },
            },
            solver_config.eos_config.config);

        if (solver_config.is_dust_on()) {
            u32 ndust = solver_config.dust_config.ndust;
            modules::NodeConsToPrimDust<Tvec> node{AMRBlock::block_size, ndust};
            node.set_edges(
                storage.block_counts_with_ghost,
                storage.refs_rho_dust,
                storage.refs_rhov_dust,
                storage.vel_dust);

            const_to_prim_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
        }

        shamrock::solvergraph::OperationSequence seq(
            "Cons to Prim", std::move(const_to_prim_sequence));
        solver_sequence.push_back(std::make_shared<decltype(seq)>(std::move(seq)));
    }

    // Self-gravity in the half time step prediction, as RAMSES (ctoprim adds g dt/2 to the velocity
    // before the slopes and the trace): v += g^n dt/2 on the cells with ghosts, after the
    // conversion to primitive variables. The slopes, the Euler time derivatives and the face states
    // then see the half step velocity, which includes the gravitational acceleration (the face
    // velocities, and the face densities through div v). g^n is the "g_pred" field of the patch
    // data, the g^{n+1} of the trapezoidal kick of the previous step (computed on the patch cells
    // from phi^{n+1}, solved from rho^{n+1} = rho^n + dt drho/dt, the density of this step), and
    // exchanged with the ghost zones as the other fields: a ghost cell has exactly the g of the
    // cell it copies, so that the two sides of a face (patch boundary, periodic box) predict the
    // same states and the fluxes stay conservative. No additional Poisson solve or gradient.
    if (solver_config.is_gravity_on() && solver_config.gravity_config.predictor) {
        std::vector<std::shared_ptr<shamrock::solvergraph::INode>> grav_pred_sequence;

        auto g_pred
            = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>("g_pred", "\\mathbf{g}^{n}");
        {
            shamrock::solvergraph::GetFieldRefFromLayer<Tvec> attach{
                storage.ghost_layout, "g_pred"};
            attach.set_edges(storage.merged_patchdata_ghost, g_pred);
            grav_pred_sequence.push_back(std::make_shared<decltype(attach)>(std::move(attach)));
        }
        {
            // v += g^n dt/2
            auto dt_over2    = storage.dt_over2;
            auto block_count = storage.block_counts_with_ghost;
            auto node        = std::make_shared<
                shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::Field<Tvec>>>(
                [g_pred, dt_over2, block_count](shamrock::solvergraph::Field<Tvec> &vel) {
                    Tscal half_dt = dt_over2->value;
                    shambase::DistributedData<u32> cell_counts
                        = block_count->indexes.template map<u32>([&](u64 id, u32 nblock) {
                              return nblock * AMRBlock::block_size;
                          });
                    sham::distributed_data_kernel_call(
                        shamsys::instance::get_compute_scheduler_ptr(),
                        sham::DDMultiRef{g_pred->get_spans()},
                        sham::DDMultiRef{vel.get_spans()},
                        cell_counts,
                        [half_dt](u32 i, const Tvec *__restrict g, Tvec *__restrict v) {
                            v[i] += half_dt * g[i];
                        });
                });
            node->set_edges(storage.vel);
            grav_pred_sequence.push_back(node);
        }

        shamrock::solvergraph::OperationSequence seq(
            "Self-gravity in the predictor", std::move(grav_pred_sequence));
        solver_sequence.push_back(std::make_shared<decltype(seq)>(std::move(seq)));
    }

    { // Build slope limited gradients

        std::vector<std::shared_ptr<shamrock::solvergraph::INode>> grad_sequence;

        {
            modules::SlopeLimitedScalarGradient<Tvec, TgridVec> node{
                AMRBlock::block_size, 1, solver_config.slope_config};
            node.set_edges(
                storage.block_counts_with_ghost,
                storage.cell_graph_edge,
                storage.block_cell_sizes,
                storage.refs_rho,
                storage.grad_rho);
            grad_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
        }

        {
            modules::SlopeLimitedVectorGradient<Tvec, TgridVec> node{
                AMRBlock::block_size, 1, solver_config.slope_config};
            node.set_edges(
                storage.block_counts_with_ghost,
                storage.cell_graph_edge,
                storage.block_cell_sizes,
                storage.vel,
                storage.dx_v,
                storage.dy_v,
                storage.dz_v);
            grad_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
        }
        {
            modules::SlopeLimitedScalarGradient<Tvec, TgridVec> node{
                AMRBlock::block_size, 1, solver_config.slope_config};
            node.set_edges(
                storage.block_counts_with_ghost,
                storage.cell_graph_edge,
                storage.block_cell_sizes,
                storage.press,
                storage.grad_P);
            grad_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
        }

        if (solver_config.is_dust_on()) {
            u32 ndust = solver_config.dust_config.ndust;
            modules::SlopeLimitedScalarGradient<Tvec, TgridVec> node{
                AMRBlock::block_size, ndust, solver_config.slope_config};
            node.set_edges(
                storage.block_counts_with_ghost,
                storage.cell_graph_edge,
                storage.block_cell_sizes,
                storage.refs_rho_dust,
                storage.grad_rho_dust);
            grad_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));

            modules::SlopeLimitedVectorGradient<Tvec, TgridVec> node2{
                AMRBlock::block_size, ndust, solver_config.slope_config};
            node2.set_edges(
                storage.block_counts_with_ghost,
                storage.cell_graph_edge,
                storage.block_cell_sizes,
                storage.vel_dust,
                storage.dx_v_dust,
                storage.dy_v_dust,
                storage.dz_v_dust);
            grad_sequence.push_back(std::make_shared<decltype(node2)>(std::move(node2)));
        }

        shamrock::solvergraph::OperationSequence seq(
            "Slope limited gradients", std::move(grad_sequence));
        solver_sequence.push_back(std::make_shared<decltype(seq)>(std::move(seq)));
    }

    { // Euler time derivatives of the primitive state
      // Hoisted out of the face interpolation nodes: they only depend on cell
      // local quantities, so computing them once per cell here avoids
      // re-fetching the velocity gradients for every face link.
        std::vector<std::shared_ptr<shamrock::solvergraph::INode>> dt_prim_sequence;

        {
            auto push_adiabatic_node = [&](Tscal gamma) {
                modules::NodeEulerTimeDerivativeGasAdiabatic<Tvec> node{
                    AMRBlock::block_size, gamma};
                node.set_edges(
                    storage.block_counts_with_ghost,
                    storage.refs_rho,
                    storage.vel,
                    storage.press,
                    storage.grad_rho,
                    storage.dx_v,
                    storage.dy_v,
                    storage.dz_v,
                    storage.grad_P,
                    storage.euler_dt_rho,
                    storage.euler_dt_vel,
                    storage.euler_dt_press);
                dt_prim_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
            };

            using EOS = EOSConfig<Tvec>;
            std::visit(
                shambase::overloaded{
                    [&](const typename EOS::Adiabatic &cfg) {
                        push_adiabatic_node(cfg.gamma);
                    },
                    [&](const typename EOS::Barotropic &) {
                        modules::NodeEulerTimeDerivativeGasBarotropic<Tvec> node{
                            AMRBlock::block_size};
                        node.set_edges(
                            storage.block_counts_with_ghost,
                            storage.refs_rho,
                            storage.vel,
                            storage.grad_rho,
                            storage.dx_v,
                            storage.dy_v,
                            storage.dz_v,
                            storage.grad_P,
                            storage.euler_dt_rho,
                            storage.euler_dt_vel);
                        dt_prim_sequence.push_back(
                            std::make_shared<decltype(node)>(std::move(node)));
                    },
                },
                solver_config.eos_config.config);
        }

        if (solver_config.is_dust_on()) {
            u32 ndust = solver_config.dust_config.ndust;
            modules::NodeEulerTimeDerivativeDust<Tvec> node{AMRBlock::block_size, ndust};
            node.set_edges(
                storage.block_counts_with_ghost,
                storage.refs_rho_dust,
                storage.vel_dust,
                storage.grad_rho_dust,
                storage.dx_v_dust,
                storage.dy_v_dust,
                storage.dz_v_dust,
                storage.euler_dt_rho_dust,
                storage.euler_dt_vel_dust);
            dt_prim_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
        }

        shamrock::solvergraph::OperationSequence seq(
            "Euler time derivatives", std::move(dt_prim_sequence));
        solver_sequence.push_back(std::make_shared<decltype(seq)>(std::move(seq)));
    }

    { // interpolate to face
        std::vector<std::shared_ptr<shamrock::solvergraph::INode>> interp_sequence;
        {
            modules::InterpolateToFaceRho<Tvec, TgridVec> node{AMRBlock::block_size};
            node.set_edges(
                storage.dt_over2,
                storage.cell_graph_edge,
                storage.block_cell_sizes,
                storage.cell0block_aabb_lower,
                storage.refs_rho,
                storage.grad_rho,
                storage.euler_dt_rho,
                storage.rho_face_xp,
                storage.rho_face_xm,
                storage.rho_face_yp,
                storage.rho_face_ym,
                storage.rho_face_zp,
                storage.rho_face_zm);
            interp_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
        }

        {
            modules::InterpolateToFaceVel<Tvec, TgridVec> node{AMRBlock::block_size};
            node.set_edges(
                storage.dt_over2,
                storage.cell_graph_edge,
                storage.block_cell_sizes,
                storage.cell0block_aabb_lower,
                storage.vel,
                storage.dx_v,
                storage.dy_v,
                storage.dz_v,
                storage.euler_dt_vel,
                storage.vel_face_xp,
                storage.vel_face_xm,
                storage.vel_face_yp,
                storage.vel_face_ym,
                storage.vel_face_zp,
                storage.vel_face_zm);
            interp_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
        }

        // with the Barotropic EOS the face pressure is recomputed from the face density, so it is
        // not interpolated (and euler_dt_press does not exist)
        if (solver_config.eos_config.is_hydro_adiabatic()) {
            modules::InterpolateToFacePress<Tvec, TgridVec> node{AMRBlock::block_size};
            node.set_edges(
                storage.dt_over2,
                storage.cell_graph_edge,
                storage.block_cell_sizes,
                storage.cell0block_aabb_lower,
                storage.press,
                storage.grad_P,
                storage.euler_dt_press,
                storage.press_face_xp,
                storage.press_face_xm,
                storage.press_face_yp,
                storage.press_face_ym,
                storage.press_face_zp,
                storage.press_face_zm);
            interp_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
        }

        if (solver_config.is_dust_on()) {
            u32 ndust = solver_config.dust_config.ndust;
            modules::InterpolateToFaceRhoDust<Tvec, TgridVec> node{AMRBlock::block_size, ndust};
            node.set_edges(
                storage.dt_over2,
                storage.cell_graph_edge,
                storage.block_cell_sizes,
                storage.cell0block_aabb_lower,
                storage.refs_rho_dust,
                storage.grad_rho_dust,
                storage.euler_dt_rho_dust,
                storage.rho_dust_face_xp,
                storage.rho_dust_face_xm,
                storage.rho_dust_face_yp,
                storage.rho_dust_face_ym,
                storage.rho_dust_face_zp,
                storage.rho_dust_face_zm);
            interp_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
        }

        if (solver_config.is_dust_on()) {
            u32 ndust = solver_config.dust_config.ndust;
            modules::InterpolateToFaceVelDust<Tvec, TgridVec> node{AMRBlock::block_size, ndust};
            node.set_edges(
                storage.dt_over2,
                storage.cell_graph_edge,
                storage.block_cell_sizes,
                storage.cell0block_aabb_lower,
                storage.vel_dust,
                storage.dx_v_dust,
                storage.dy_v_dust,
                storage.dz_v_dust,
                storage.euler_dt_vel_dust,
                storage.vel_dust_face_xp,
                storage.vel_dust_face_xm,
                storage.vel_dust_face_yp,
                storage.vel_dust_face_ym,
                storage.vel_dust_face_zp,
                storage.vel_dust_face_zm);
            interp_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
        }

        shamrock::solvergraph::OperationSequence seq(
            "Interpolate to face", std::move(interp_sequence));
        solver_sequence.push_back(std::make_shared<decltype(seq)>(std::move(seq)));
    }

    { // flux

        std::vector<std::shared_ptr<shamrock::solvergraph::INode>> flux_sequence;

        // Build the gas flux node for the Riemann solver mode carried by `mode_tag`
        auto push_gas_flux_node = [&](auto mode_tag) {
            constexpr modules::RiemannSolverMode mode = decltype(mode_tag)::value;
            modules::NodeComputeFluxGasMode<Tvec, TgridVec, mode> node(
                "Gas flux compute",
                solver_config.get_eos_gamma(),
                storage.cell_graph_edge,
                storage.rho_face_xp,
                storage.rho_face_xm,
                storage.rho_face_yp,
                storage.rho_face_ym,
                storage.rho_face_zp,
                storage.rho_face_zm,
                storage.vel_face_xp,
                storage.vel_face_xm,
                storage.vel_face_yp,
                storage.vel_face_ym,
                storage.vel_face_zp,
                storage.vel_face_zm,
                storage.press_face_xp,
                storage.press_face_xm,
                storage.press_face_yp,
                storage.press_face_ym,
                storage.press_face_zp,
                storage.press_face_zm,
                storage.flux_rho_face_xp,
                storage.flux_rho_face_xm,
                storage.flux_rho_face_yp,
                storage.flux_rho_face_ym,
                storage.flux_rho_face_zp,
                storage.flux_rho_face_zm,
                storage.flux_rhov_face_xp,
                storage.flux_rhov_face_xm,
                storage.flux_rhov_face_yp,
                storage.flux_rhov_face_ym,
                storage.flux_rhov_face_zp,
                storage.flux_rhov_face_zm,
                storage.flux_rhoe_face_xp,
                storage.flux_rhoe_face_xm,
                storage.flux_rhoe_face_yp,
                storage.flux_rhoe_face_ym,
                storage.flux_rhoe_face_zp,
                storage.flux_rhoe_face_zm);
            flux_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
        };

        using RSM = modules::RiemannSolverMode;
        switch (solver_config.riemann_config) {
        case RSM::Rusanov: push_gas_flux_node(std::integral_constant<RSM, RSM::Rusanov>{}); break;
        case RSM::HLL    : push_gas_flux_node(std::integral_constant<RSM, RSM::HLL>{}); break;
        case RSM::HLLC_PVRS:
            push_gas_flux_node(std::integral_constant<RSM, RSM::HLLC_PVRS>{});
            break;
        case RSM::HLLC_Davis:
            push_gas_flux_node(std::integral_constant<RSM, RSM::HLLC_Davis>{});
            break;
        case RSM::HLLC_RAMSES:
            push_gas_flux_node(std::integral_constant<RSM, RSM::HLLC_RAMSES>{});
            break;
        default: shambase::throw_unimplemented("unknown flux mode");
        }

        if (solver_config.is_dust_on()) {
            u32 ndust = solver_config.dust_config.ndust;
            if (solver_config.dust_config.dust_riemann_config == DHLL) {
                modules::
                    NodeComputeFluxDustMode<Tvec, TgridVec, modules::DustRiemannSolverMode::DHLL>
                        node(
                            "Dust flux compute",
                            ndust,
                            storage.cell_graph_edge,
                            storage.rho_dust_face_xp,
                            storage.rho_dust_face_xm,
                            storage.rho_dust_face_yp,
                            storage.rho_dust_face_ym,
                            storage.rho_dust_face_zp,
                            storage.rho_dust_face_zm,
                            storage.vel_dust_face_xp,
                            storage.vel_dust_face_xm,
                            storage.vel_dust_face_yp,
                            storage.vel_dust_face_ym,
                            storage.vel_dust_face_zp,
                            storage.vel_dust_face_zm,
                            storage.flux_rho_dust_face_xp,
                            storage.flux_rho_dust_face_xm,
                            storage.flux_rho_dust_face_yp,
                            storage.flux_rho_dust_face_ym,
                            storage.flux_rho_dust_face_zp,
                            storage.flux_rho_dust_face_zm,
                            storage.flux_rhov_dust_face_xp,
                            storage.flux_rhov_dust_face_xm,
                            storage.flux_rhov_dust_face_yp,
                            storage.flux_rhov_dust_face_ym,
                            storage.flux_rhov_dust_face_zp,
                            storage.flux_rhov_dust_face_zm);
                flux_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
            } else if (solver_config.dust_config.dust_riemann_config == HB) {
                modules::NodeComputeFluxDustMode<Tvec, TgridVec, modules::DustRiemannSolverMode::HB>
                    node(
                        "Dust flux compute",
                        ndust,
                        storage.cell_graph_edge,
                        storage.rho_dust_face_xp,
                        storage.rho_dust_face_xm,
                        storage.rho_dust_face_yp,
                        storage.rho_dust_face_ym,
                        storage.rho_dust_face_zp,
                        storage.rho_dust_face_zm,
                        storage.vel_dust_face_xp,
                        storage.vel_dust_face_xm,
                        storage.vel_dust_face_yp,
                        storage.vel_dust_face_ym,
                        storage.vel_dust_face_zp,
                        storage.vel_dust_face_zm,
                        storage.flux_rho_dust_face_xp,
                        storage.flux_rho_dust_face_xm,
                        storage.flux_rho_dust_face_yp,
                        storage.flux_rho_dust_face_ym,
                        storage.flux_rho_dust_face_zp,
                        storage.flux_rho_dust_face_zm,
                        storage.flux_rhov_dust_face_xp,
                        storage.flux_rhov_dust_face_xm,
                        storage.flux_rhov_dust_face_yp,
                        storage.flux_rhov_dust_face_ym,
                        storage.flux_rhov_dust_face_zp,
                        storage.flux_rhov_dust_face_zm);
                flux_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
            } else {
                shambase::throw_unimplemented("unknown flux mode");
            }
        }

        shamrock::solvergraph::OperationSequence seq("Compute fluxes", std::move(flux_sequence));
        solver_sequence.push_back(std::make_shared<decltype(seq)>(std::move(seq)));
    }

    {
        modules::NodeSumFluxHydro<Tvec, TgridVec> node{
            AMRBlock::block_size, solver_config.grid_coord_to_pos_fact};
        node.set_edges(
            storage.block_counts,
            storage.cell_graph_edge,
            storage.block_cell_sizes,
            storage.cell0block_aabb_lower,
            storage.flux_rho_face_xp,
            storage.flux_rho_face_xm,
            storage.flux_rho_face_yp,
            storage.flux_rho_face_ym,
            storage.flux_rho_face_zp,
            storage.flux_rho_face_zm,
            storage.flux_rhov_face_xp,
            storage.flux_rhov_face_xm,
            storage.flux_rhov_face_yp,
            storage.flux_rhov_face_ym,
            storage.flux_rhov_face_zp,
            storage.flux_rhov_face_zm,
            storage.flux_rhoe_face_xp,
            storage.flux_rhoe_face_xm,
            storage.flux_rhoe_face_yp,
            storage.flux_rhoe_face_ym,
            storage.flux_rhoe_face_zp,
            storage.flux_rhoe_face_zm,
            storage.dtrho,
            storage.dtrhov,
            storage.dtrhoe);
        solver_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
    }

    if (solver_config.is_dust_on()) {
        modules::NodeSumFluxDust<Tvec, TgridVec> node{
            AMRBlock::block_size,
            solver_config.grid_coord_to_pos_fact,
            solver_config.dust_config.ndust};
        node.set_edges(
            storage.block_counts,
            storage.cell_graph_edge,
            storage.block_cell_sizes,
            storage.cell0block_aabb_lower,
            storage.flux_rho_dust_face_xp,
            storage.flux_rho_dust_face_xm,
            storage.flux_rho_dust_face_yp,
            storage.flux_rho_dust_face_ym,
            storage.flux_rho_dust_face_zp,
            storage.flux_rho_dust_face_zm,
            storage.flux_rhov_dust_face_xp,
            storage.flux_rhov_dust_face_xm,
            storage.flux_rhov_dust_face_yp,
            storage.flux_rhov_dust_face_ym,
            storage.flux_rhov_dust_face_zp,
            storage.flux_rhov_dust_face_zm,
            storage.dtrho_dust,
            storage.dtrhov_dust);
        solver_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
    }

    if (solver_config.has_ext_forces() || solver_config.is_gravity_on()) { // external forces

        // The external forces are applied to the state at t^n (patch data without ghosts) before
        // the time integration, so that they are taken into account by every integrator (with or
        // without drag). Self-gravity is one of them.

        using ExtForceConfig   = typename Config::ExtForceConfig;
        using ConstantGravity  = typename ExtForceConfig::ConstantGravity;
        using PointMassGravity = typename ExtForceConfig::PointMassGravity;

        const bool trapezoidal
            = solver_config.ext_force_config.coupling == ExtForceCoupling::Trapezoidal;

        std::vector<std::shared_ptr<shamrock::solvergraph::INode>> ext_force_sequence;

        if (trapezoidal) {
            storage.a_ext = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
                AMRBlock::block_size, "a_ext", "\\mathbf{a}_{\\rm ext}^{n}");
            storage.a_ext_next = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
                AMRBlock::block_size, "a_ext_next", "\\mathbf{a}_{\\rm ext}^{n+1}");
        } else {
            storage.a_ext = std::make_shared<shamrock::solvergraph::Field<Tvec>>(
                AMRBlock::block_size, "a_ext", "\\mathbf{a}_{\\rm ext}");
        }

        // accelerations at the time levels required by the coupling, paired with the time of the
        // level after t^n in units of dt (the state there is U^n + dt_level * dt * dU/dt):
        // t^{n+1/2} for the midpoint rule, t^n and t^{n+1} for the trapezoidal rule
        std::vector<std::pair<std::shared_ptr<shamrock::solvergraph::Field<Tvec>>, Tscal>>
            a_ext_levels;
        if (trapezoidal) {
            a_ext_levels.push_back({storage.a_ext, Tscal{0}});
            a_ext_levels.push_back({storage.a_ext_next, Tscal{1}});
        } else {
            a_ext_levels.push_back({storage.a_ext, Tscal{0.5}});
        }

        // sum of the accelerations of all the forces, at each level
        for (auto &[a_ext_level, dt_level] : a_ext_levels) {
            SetFieldValue<Tvec> node{AMRBlock::block_size};
            node.set_edges(storage.block_counts, a_ext_level);
            ext_force_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
        }

        shamrock::patch::PatchDataLayerLayout &pdl = scheduler().pdl_old();

        // refs to the fields of the patch data without ghosts (the ones that are integrated)
        auto attach_source_field = [&]<class T>(
                                       std::shared_ptr<shamrock::solvergraph::FieldRefs<T>> &refs,
                                       const std::string &field_name) {
            shamrock::solvergraph::GetFieldRefFromLayer<T> attach{pdl, field_name};
            attach.set_edges(storage.source_patches, refs);
            ext_force_sequence.push_back(std::make_shared<decltype(attach)>(std::move(attach)));
        };

        if (solver_config.is_gravity_on()) {
            if (trapezoidal) {
                // Self-gravity scheme of the `new_amr_plus_grav` branch of Léodasce Sewanou (from
                // #1942): g^n is computed from rho^n and g^{n+1} from rho^{n+1} = rho^n + dt
                // drho/dt, known before the kick, then the momentum and energy get the trapezoidal
                // kick of ApplyExtForceGasTrapezoidal (the update of its NodeGetNextConsVar).
                const u32 block_size = AMRBlock::block_size;

                storage.refs_phi     = std::make_shared<FieldRefs<Tscal>>("phi_old", "\\phi^{n}");
                storage.refs_phi_new = std::make_shared<FieldRefs<Tscal>>("phi", "\\phi^{n+1}");
                storage.rho_next
                    = std::make_shared<Field<Tscal>>(block_size, "rho_next", "\\rho^{n+1}");
                storage.phi_g
                    = std::make_shared<Field<Tvec>>(block_size, "phi_g", "\\mathbf{g}_{\\rm sg}");

                auto &work = storage.poisson_work;
                auto field = [&](const std::string &name) {
                    return std::make_shared<Field<Tscal>>(block_size, name, name);
                };
                auto scal = [&](const std::string &name) {
                    return IDataEdge<Tscal>::make_shared(name, name);
                };
                work.res              = field("phi_res");
                work.res_bis          = field("phi_res_bis");
                work.p                = field("phi_p");
                work.a_p              = field("phi_Ap");
                work.s                = field("phi_s");
                work.a_s              = field("phi_As");
                work.z                = field("phi_z");
                work.rhs              = field("phi_rhs");
                work.hadamard_prod    = field("phi_hadamard_prod");
                work.rz_hadamard_prod = field("rz_hadamard_prod");
                work.old_values       = scal("old_values");
                work.new_values       = scal("new_values");
                work.e_norm           = scal("e_norm");
                work.alpha            = scal("alpha");
                work.beta             = scal("beta");
                work.w_stab           = scal("w_stab");
                work.shadow_res_norm  = scal("shadow_res_norm");
                work.rhs_norm         = scal("rhs_norm");
                work.rz_old_values    = scal("rz_old_values");
                work.rz_new_values    = scal("rz_new_values");

                // mean density subtracted from the Poisson source term, zero if the boundaries
                // are not periodic (as in the reference)
                std::shared_ptr<ScalarEdge<Tscal>> rho_mean_n, rho_mean_np1;
                if (solver_config.should_compute_rho_mean()) {
                    storage.rho_mean_next
                        = std::make_shared<ScalarEdge<Tscal>>("rho_mean_next", "< \\rho^{n+1} >");
                    rho_mean_n   = storage.rho_mean;
                    rho_mean_np1 = storage.rho_mean_next;
                } else {
                    rho_mean_n        = std::make_shared<ScalarEdge<Tscal>>("rho_mean_zero", "0");
                    rho_mean_n->value = 0;
                    rho_mean_np1      = rho_mean_n;
                }

                // phi^n and phi^{n+1} with ghosts, they start from the values of the previous step
                // (warm start of the Poisson solvers)
                {
                    GetFieldRefFromLayer<Tscal> attach_phi{storage.ghost_layout, "phi_old"};
                    attach_phi.set_edges(storage.merged_patchdata_ghost, storage.refs_phi);
                    ext_force_sequence.push_back(
                        std::make_shared<decltype(attach_phi)>(std::move(attach_phi)));

                    GetFieldRefFromLayer<Tscal> attach_phi_new{storage.ghost_layout, "phi"};
                    attach_phi_new.set_edges(storage.merged_patchdata_ghost, storage.refs_phi_new);
                    ext_force_sequence.push_back(
                        std::make_shared<decltype(attach_phi_new)>(std::move(attach_phi_new)));
                }

                for (auto &[a_ext_level, dt_level] : a_ext_levels) {

                    std::shared_ptr<IFieldSpan<Tscal>> rho_level;
                    std::shared_ptr<ScalarEdge<Tscal>> rho_mean_level;
                    std::shared_ptr<FieldRefs<Tscal>> phi_level;

                    if (dt_level == 0) {
                        rho_level      = storage.refs_rho;
                        rho_mean_level = rho_mean_n;
                        phi_level      = storage.refs_phi;
                    } else if (dt_level == 1) {
                        // rho^{n+1} = rho^n + dt drho/dt on the patch cells, the ghost cells keep
                        // rho^n (the reference updated rho^n in place on the patch cells only)
                        modules::ComputeNextRho<Tvec> node_rho_next{block_size};
                        node_rho_next.set_edges(
                            storage.dt,
                            storage.block_counts,
                            storage.block_counts_with_ghost,
                            storage.refs_rho,
                            storage.dtrho,
                            storage.rho_next);
                        ext_force_sequence.push_back(
                            std::make_shared<decltype(node_rho_next)>(std::move(node_rho_next)));

                        if (solver_config.should_compute_rho_mean()) {
                            modules::NodeComputeMass<Tvec, TgridVec> node_mass{block_size};
                            node_mass.set_edges(
                                storage.block_counts,
                                storage.block_cell_sizes,
                                storage.rho_next,
                                storage.cell_mass);
                            ext_force_sequence.push_back(
                                std::make_shared<decltype(node_mass)>(std::move(node_mass)));

                            modules::NodeComputeSumOverV<Tscal> node_mean{block_size};
                            node_mean.set_edges(
                                storage.block_counts,
                                storage.cell_mass,
                                storage.simulation_volume,
                                storage.rho_mean_next);
                            ext_force_sequence.push_back(
                                std::make_shared<decltype(node_mean)>(std::move(node_mean)));
                        }

                        rho_level      = storage.rho_next;
                        rho_mean_level = rho_mean_np1;
                        phi_level      = storage.refs_phi_new;
                    } else {
                        shambase::throw_unimplemented(
                            sham::format("self-gravity at the time level t^n + {} dt", dt_level));
                    }

                    // Poisson solve, the solvers end with the ghost exchange of phi
                    switch (solver_config.gravity_config.gravity_mode) {
                    case CG: {
                        modules::NodeCGLoop<Tvec, TgridVec> node{
                            block_size,
                            solver_config.get_constant_4piG(),
                            solver_config.gravity_config.Niter_max,
                            solver_config.get_grav_tol()};
                        node.set_edges(
                            storage.block_counts_with_ghost,
                            storage.block_counts,
                            storage.cell_graph_edge,
                            storage.block_cell_sizes,
                            rho_level,
                            rho_mean_level,
                            storage.idx_in_ghost,
                            storage.patch_rank_owner,
                            phi_level,
                            work.res,
                            work.p,
                            work.a_p,
                            work.hadamard_prod,
                            work.rhs,
                            work.z,
                            work.old_values,
                            work.new_values,
                            work.e_norm,
                            work.alpha,
                            work.beta,
                            work.rhs_norm,
                            work.rz_old_values,
                            work.rz_new_values,
                            work.rz_hadamard_prod);
                        ext_force_sequence.push_back(
                            std::make_shared<decltype(node)>(std::move(node)));
                        break;
                    }
                    case BICGSTAB: {
                        modules::NodeBiCGSTABLoop<Tvec, TgridVec> node{
                            block_size,
                            solver_config.get_constant_4piG(),
                            solver_config.gravity_config.Niter_max,
                            solver_config.get_grav_tol(),
                            solver_config.get_happy_bk_grav_tol()};
                        node.set_edges(
                            storage.block_counts_with_ghost,
                            storage.block_counts,
                            storage.cell_graph_edge,
                            storage.block_cell_sizes,
                            rho_level,
                            rho_mean_level,
                            storage.idx_in_ghost,
                            storage.patch_rank_owner,
                            phi_level,
                            work.res,
                            work.res_bis,
                            work.p,
                            work.a_p,
                            work.s,
                            work.a_s,
                            work.hadamard_prod,
                            work.old_values,
                            work.new_values,
                            work.e_norm,
                            work.alpha,
                            work.beta,
                            work.w_stab,
                            work.shadow_res_norm,
                            work.rhs,
                            work.rhs_norm);
                        ext_force_sequence.push_back(
                            std::make_shared<decltype(node)>(std::move(node)));
                        break;
                    }
                    default:
                        shambase::throw_unimplemented(
                            "self-gravity: only the cg and bicgstab Poisson solvers are "
                            "implemented");
                    }

                    // g = -grad phi on the patch cells (the stencil reads the ghost cells)
                    {
                        modules::NodeSelfGravityAcceleration<Tvec, TgridVec> node{block_size};
                        node.set_edges(
                            storage.block_counts,
                            storage.cell_graph_edge,
                            storage.block_cell_sizes,
                            phi_level,
                            storage.phi_g);
                        ext_force_sequence.push_back(
                            std::make_shared<decltype(node)>(std::move(node)));
                    }

                    {
                        modules::AddExtForceField<Tvec> node{block_size};
                        node.set_edges(storage.block_counts, storage.phi_g, a_ext_level);
                        ext_force_sequence.push_back(
                            std::make_shared<decltype(node)>(std::move(node)));
                    }
                }

                // save phi^n and phi^{n+1} in the patch data, as warm starts for the next step
                {
                    auto refs_phi_source
                        = std::make_shared<FieldRefs<Tscal>>("phi_old_source", "\\phi^{n}");
                    auto refs_phi_new_source
                        = std::make_shared<FieldRefs<Tscal>>("phi_source", "\\phi^{n+1}");
                    attach_source_field(refs_phi_source, "phi_old");
                    attach_source_field(refs_phi_new_source, "phi");

                    CopyPatchDataField<Tscal> copy_phi{};
                    copy_phi.set_edges(storage.refs_phi, refs_phi_source);
                    ext_force_sequence.push_back(
                        std::make_shared<decltype(copy_phi)>(std::move(copy_phi)));

                    CopyPatchDataField<Tscal> copy_phi_new{};
                    copy_phi_new.set_edges(storage.refs_phi_new, refs_phi_new_source);
                    ext_force_sequence.push_back(
                        std::make_shared<decltype(copy_phi_new)>(std::move(copy_phi_new)));
                }

                // save g^{n+1} (storage.phi_g of the last time level, on the patch cells) in the
                // patch data: the g^n of the half time step prediction of the next step
                if (solver_config.gravity_config.predictor) {
                    auto refs_g_pred_source
                        = std::make_shared<FieldRefs<Tvec>>("g_pred_source", "\\mathbf{g}^{n+1}");
                    attach_source_field(refs_g_pred_source, "g_pred");

                    CopyPatchDataField<Tvec> copy_g{};
                    copy_g.set_edges(storage.phi_g, refs_g_pred_source);
                    ext_force_sequence.push_back(
                        std::make_shared<decltype(copy_g)>(std::move(copy_g)));
                }
            } else {
                shambase::throw_unimplemented(
                    "self-gravity requires the trapezoidal coupling of the external forces");
            }
        }

        // Time at which the forces must be evaluated to keep the scheme second order in time:
        //  - midpoint rule: at the half step t^{n+1/2}. This does not matter for a constant
        //    acceleration, but velocity dependent forces would need the half step velocity,
        //    including the half kick of the force itself (e.g. predictor-corrector, or implicit
        //    midpoint for stiff or no-work forces).
        //  - trapezoidal rule: at t^n and t^{n+1}. A force depending on the state at t^{n+1} must
        //    only depend on the density there, which is known before the kick (this is the case
        //    of self-gravity).
        for (const auto &var_force : solver_config.ext_force_config.ext_forces) {
            std::visit(
                shambase::overloaded{
                    [&](const ConstantGravity &cfg) {
                        // time independent, the same g is added at every level
                        for (auto &[a_ext_level, dt_level] : a_ext_levels) {
                            modules::AddExtForceConstantGravity<Tvec> node{
                                AMRBlock::block_size, cfg.g};
                            node.set_edges(storage.block_counts, a_ext_level);
                            ext_force_sequence.push_back(
                                std::make_shared<decltype(node)>(std::move(node)));
                        }
                    },
                    [&](const PointMassGravity &cfg) {
                        for (auto &[a_ext_level, dt_level] : a_ext_levels) {

                            // retrieve the value of G
                            // TODO: move that somewhere else with a unitsystem edge for example
                            auto constant_G
                                = std::make_shared<shamrock::solvergraph::ScalarEdge<Tscal>>(
                                    "G", "G");
                            constant_G->value = solver_config.get_constant_G();

                            modules::AddExtForcePointMassGravity<Tvec> node{
                                AMRBlock::block_size, cfg.mass, cfg.pos, cfg.epsilon_soft};
                            node.set_edges(
                                storage.block_counts, storage.coordinates, constant_G, a_ext_level);
                            ext_force_sequence.push_back(
                                std::make_shared<decltype(node)>(std::move(node)));
                        }
                    },
                },
                var_force);
        }

        { // apply to the gas
            auto refs_rho
                = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>("rho_source", "\\rho");
            auto refs_rhov = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>(
                "rhovel_source", "(\\rho \\mathbf{v})");
            auto refs_rhoe = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>(
                "rhoetot_source", "(\\rho E)");

            attach_source_field(refs_rho, "rho");
            attach_source_field(refs_rhov, "rhovel");
            attach_source_field(refs_rhoe, "rhoetot");

            if (trapezoidal) {
                modules::ApplyExtForceGasTrapezoidal<Tvec> node{AMRBlock::block_size};
                node.set_edges(
                    storage.dt,
                    storage.block_counts,
                    refs_rho,
                    storage.dtrho,
                    storage.dtrhov,
                    storage.a_ext,
                    storage.a_ext_next,
                    refs_rhov,
                    refs_rhoe);
                ext_force_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
            } else {
                modules::ApplyExtForceGas<Tvec> node{AMRBlock::block_size};
                node.set_edges(
                    storage.dt,
                    storage.block_counts,
                    refs_rho,
                    storage.dtrho,
                    storage.dtrhov,
                    storage.a_ext,
                    refs_rhov,
                    refs_rhoe);
                ext_force_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
            }
        }

        if (solver_config.is_dust_on()) { // apply to the dust
            auto refs_rho_dust = std::make_shared<shamrock::solvergraph::FieldRefs<Tscal>>(
                "rho_dust_source", "\\rho_{\\rm dust}");
            auto refs_rhov_dust = std::make_shared<shamrock::solvergraph::FieldRefs<Tvec>>(
                "rhovel_dust_source", "(\\rho_{\\rm dust} \\mathbf{v}_{\\rm dust})");

            attach_source_field(refs_rho_dust, "rho_dust");
            attach_source_field(refs_rhov_dust, "rhovel_dust");

            if (trapezoidal) {
                modules::ApplyExtForceDustTrapezoidal<Tvec> node{
                    AMRBlock::block_size, solver_config.dust_config.ndust};
                node.set_edges(
                    storage.dt,
                    storage.block_counts,
                    refs_rho_dust,
                    storage.dtrho_dust,
                    storage.a_ext,
                    storage.a_ext_next,
                    refs_rhov_dust);
                ext_force_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
            } else {
                modules::ApplyExtForceDust<Tvec> node{
                    AMRBlock::block_size, solver_config.dust_config.ndust};
                node.set_edges(
                    storage.dt,
                    storage.block_counts,
                    refs_rho_dust,
                    storage.dtrho_dust,
                    storage.a_ext,
                    refs_rhov_dust);
                ext_force_sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
            }
        }

        shamrock::solvergraph::OperationSequence seq(
            "External forces", std::move(ext_force_sequence));
        solver_sequence.push_back(std::make_shared<decltype(seq)>(std::move(seq)));
    }

    { // time integration (forward Euler, with or without drag)

        shamrock::patch::PatchDataLayerLayout &pdl = scheduler().pdl_old();

        // refs to the fields of the patch data without ghosts (the ones that are integrated)
        auto attach_source_field = [&]<class T>(
                                       std::vector<std::shared_ptr<INode>> &sequence,
                                       std::shared_ptr<FieldRefs<T>> &refs,
                                       const std::string &field_name) {
            GetFieldRefFromLayer<T> attach{pdl, field_name};
            attach.set_edges(storage.source_patches, refs);
            sequence.push_back(std::make_shared<decltype(attach)>(std::move(attach)));
        };

        // U^{n+1} without drag starts as a copy of the state at t^n (patch data without ghosts),
        // then gets the forward Euler update in place
        auto add_forward_euler_before_drag = [&]() {
            const u32 ndust = solver_config.dust_config.ndust;

            storage.rho_next_no_drag = std::make_shared<Field<Tscal>>(
                AMRBlock::block_size, "rho_next_bf_drag", "\\rho^{n+1}_{\\rm no\\,drag}");
            storage.rhov_next_no_drag = std::make_shared<Field<Tvec>>(
                AMRBlock::block_size,
                "rhov_next_bf_drag",
                "(\\rho \\mathbf{v})^{n+1}_{\\rm no\\,drag}");
            storage.rhoe_next_no_drag = std::make_shared<Field<Tscal>>(
                AMRBlock::block_size, "rhoe_next_bf_drag", "(\\rho E)^{n+1}_{\\rm no\\,drag}");
            storage.rho_d_next_no_drag = std::make_shared<Field<Tscal>>(
                ndust * AMRBlock::block_size,
                "rho_d_next_bf_drag",
                "\\rho^{n+1}_{\\rm dust,\\,no\\,drag}");
            storage.rhov_d_next_no_drag = std::make_shared<Field<Tvec>>(
                ndust * AMRBlock::block_size,
                "rhov_d_next_bf_drag",
                "(\\rho_{\\rm dust} \\mathbf{v}_{\\rm dust})^{n+1}_{\\rm no\\,drag}");

            std::vector<std::shared_ptr<INode>> sequence;

            auto copy_source_field = [&]<class T>(
                                         const std::string &field_name,
                                         const std::string &label,
                                         const std::string &tex,
                                         const std::shared_ptr<Field<T>> &target) {
                auto refs = std::make_shared<FieldRefs<T>>(label, tex);
                attach_source_field(sequence, refs, field_name);

                CopyPatchDataField<T> copy{};
                copy.set_edges(refs, target);
                sequence.push_back(std::make_shared<decltype(copy)>(std::move(copy)));
            };

            copy_source_field("rho", "rho_source", "\\rho", storage.rho_next_no_drag);
            copy_source_field(
                "rhovel", "rhovel_source", "(\\rho \\mathbf{v})", storage.rhov_next_no_drag);
            copy_source_field("rhoetot", "rhoetot_source", "(\\rho E)", storage.rhoe_next_no_drag);
            copy_source_field(
                "rho_dust", "rho_dust_source", "\\rho_{\\rm dust}", storage.rho_d_next_no_drag);
            copy_source_field(
                "rhovel_dust",
                "rhovel_dust_source",
                "(\\rho_{\\rm dust} \\mathbf{v}_{\\rm dust})",
                storage.rhov_d_next_no_drag);

            {
                modules::ForwardEulerGas<Tvec> node{AMRBlock::block_size};
                node.set_edges(
                    storage.dt,
                    storage.block_counts,
                    storage.dtrho,
                    storage.dtrhov,
                    storage.dtrhoe,
                    storage.rho_next_no_drag,
                    storage.rhov_next_no_drag,
                    storage.rhoe_next_no_drag);
                sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
            }

            {
                modules::ForwardEulerDust<Tvec> node{AMRBlock::block_size, ndust};
                node.set_edges(
                    storage.dt,
                    storage.block_counts,
                    storage.dtrho_dust,
                    storage.dtrhov_dust,
                    storage.rho_d_next_no_drag,
                    storage.rhov_d_next_no_drag);
                sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
            }

            OperationSequence seq("Forward Euler before drag", std::move(sequence));
            solver_sequence.push_back(std::make_shared<decltype(seq)>(std::move(seq)));
        };

        // apply the drag to U^{n+1} without drag, the result is written in the patch data
        auto add_drag = [&]<class NodeDrag>(const std::string &name) {
            const u32 ndust = solver_config.dust_config.ndust;

            std::vector<std::shared_ptr<INode>> sequence;

            auto refs_rho = std::make_shared<FieldRefs<Tscal>>("rho_source", "\\rho");
            auto refs_rhov
                = std::make_shared<FieldRefs<Tvec>>("rhovel_source", "(\\rho \\mathbf{v})");
            auto refs_rhoe = std::make_shared<FieldRefs<Tscal>>("rhoetot_source", "(\\rho E)");
            auto refs_rho_dust
                = std::make_shared<FieldRefs<Tscal>>("rho_dust_source", "\\rho_{\\rm dust}");
            auto refs_rhov_dust = std::make_shared<FieldRefs<Tvec>>(
                "rhovel_dust_source", "(\\rho_{\\rm dust} \\mathbf{v}_{\\rm dust})");

            attach_source_field(sequence, refs_rho, "rho");
            attach_source_field(sequence, refs_rhov, "rhovel");
            attach_source_field(sequence, refs_rhoe, "rhoetot");
            attach_source_field(sequence, refs_rho_dust, "rho_dust");
            attach_source_field(sequence, refs_rhov_dust, "rhovel_dust");

            {
                // alphas are dust collision rates
                const auto &alphas = solver_config.drag_config.alphas;

                NodeDrag node{
                    AMRBlock::block_size,
                    ndust,
                    std::vector<Tscal>(alphas.begin(), alphas.end()),
                    solver_config.drag_config.enable_frictional_heating};
                node.set_edges(
                    storage.dt,
                    storage.block_counts,
                    storage.rho_next_no_drag,
                    storage.rhov_next_no_drag,
                    storage.rhoe_next_no_drag,
                    storage.rho_d_next_no_drag,
                    storage.rhov_d_next_no_drag,
                    refs_rho,
                    refs_rhov,
                    refs_rhoe,
                    refs_rho_dust,
                    refs_rhov_dust);
                sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
            }

            OperationSequence seq(name, std::move(sequence));
            solver_sequence.push_back(std::make_shared<decltype(seq)>(std::move(seq)));
        };

        if (solver_config.drag_config.drag_solver_config == DragSolverMode::NoDrag) {

            std::vector<std::shared_ptr<INode>> sequence;

            {
                auto refs_rho = std::make_shared<FieldRefs<Tscal>>("rho_source", "\\rho");
                auto refs_rhov
                    = std::make_shared<FieldRefs<Tvec>>("rhovel_source", "(\\rho \\mathbf{v})");
                auto refs_rhoe = std::make_shared<FieldRefs<Tscal>>("rhoetot_source", "(\\rho E)");

                attach_source_field(sequence, refs_rho, "rho");
                attach_source_field(sequence, refs_rhov, "rhovel");
                attach_source_field(sequence, refs_rhoe, "rhoetot");

                modules::ForwardEulerGas<Tvec> node{AMRBlock::block_size};
                node.set_edges(
                    storage.dt,
                    storage.block_counts,
                    storage.dtrho,
                    storage.dtrhov,
                    storage.dtrhoe,
                    refs_rho,
                    refs_rhov,
                    refs_rhoe);
                sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
            }

            if (solver_config.is_dust_on()) {
                auto refs_rho_dust
                    = std::make_shared<FieldRefs<Tscal>>("rho_dust_source", "\\rho_{\\rm dust}");
                auto refs_rhov_dust = std::make_shared<FieldRefs<Tvec>>(
                    "rhovel_dust_source", "(\\rho_{\\rm dust} \\mathbf{v}_{\\rm dust})");

                attach_source_field(sequence, refs_rho_dust, "rho_dust");
                attach_source_field(sequence, refs_rhov_dust, "rhovel_dust");

                modules::ForwardEulerDust<Tvec> node{
                    AMRBlock::block_size, solver_config.dust_config.ndust};
                node.set_edges(
                    storage.dt,
                    storage.block_counts,
                    storage.dtrho_dust,
                    storage.dtrhov_dust,
                    refs_rho_dust,
                    refs_rhov_dust);
                sequence.push_back(std::make_shared<decltype(node)>(std::move(node)));
            }

            OperationSequence seq("Forward Euler", std::move(sequence));
            solver_sequence.push_back(std::make_shared<decltype(seq)>(std::move(seq)));

        } else if (solver_config.drag_config.drag_solver_config == DragSolverMode::IRK1) {
            add_forward_euler_before_drag();
            add_drag.template operator()<modules::ApplyDragIRK1<Tvec>>("Drag IRK1");
        } else if (solver_config.drag_config.drag_solver_config == DragSolverMode::EXPO) {
            add_forward_euler_before_drag();
            add_drag.template operator()<modules::ApplyDragExpo<Tvec>>("Drag expo");
        } else {
            shambase::throw_unimplemented();
        }
    }

    if (!solver_config.amr_mode.old_amr) {
        // copy rho (with ghosts) into rho_primitive, used by the new AMR refinement pass
        CopyPatchDataField<Tscal> node_copy_rho{};
        node_copy_rho.set_edges(storage.refs_rho, storage.rho_primitive);
        solver_sequence.push_back(
            std::make_shared<decltype(node_copy_rho)>(std::move(node_copy_rho)));
    }

    shamrock::solvergraph::OperationSequence seq("Solver", std::move(solver_sequence));
    storage.solver_sequence = std::make_shared<decltype(seq)>(std::move(seq));

    ////////////////////////////////////////////////////////////////////////////////
    /// AMR blocks reordering
    ////////////////////////////////////////////////////////////////////////////////

    storage.reorder_amr_blocks_sequence
        = modules::create_reorder_amr_blocks_sequence<TgridVec>(graph, context);

    ////////////////////////////////////////////////////////////////////////////////
    /// AMR refinement criterion
    ////////////////////////////////////////////////////////////////////////////////

    {
        // refine and derefine flags of each block, filled by the AMRCriterion_* nodes and consumed
        // by the refinement pass in evolve_once
        auto refine_list = graph.register_edge(
            "refine_list", DistributedBuffers<u32>("refine_list", "refine_list"));
        auto derefine_list = graph.register_edge(
            "derefine_list", DistributedBuffers<u32>("derefine_list", "derefine_list"));

        // nodes computing the refine and derefine flags of the AMR mode
        std::vector<std::shared_ptr<shamrock::solvergraph::INode>> amr_criterion_nodes;

        // refs to the fields of the patch data without ghosts, which hold the state after the
        // time step
        shamrock::patch::PatchDataLayerLayout &pdl = scheduler().pdl_old();

        auto refs_block_min = graph.register_edge(
            "block_min_source",
            FieldRefs<TgridVec>("block_min_source", "\\mathbf{r}_{\\rm block, min}"));
        auto refs_block_max = graph.register_edge(
            "block_max_source",
            FieldRefs<TgridVec>("block_max_source", "\\mathbf{r}_{\\rm block, max}"));

        shamrock::solvergraph::GetFieldRefFromLayer<TgridVec> attach_block_min(0);
        attach_block_min.set_edges(storage.source_patches, refs_block_min);
        amr_criterion_nodes.push_back(
            std::make_shared<decltype(attach_block_min)>(std::move(attach_block_min)));

        shamrock::solvergraph::GetFieldRefFromLayer<TgridVec> attach_block_max(1);
        attach_block_max.set_edges(storage.source_patches, refs_block_max);
        amr_criterion_nodes.push_back(
            std::make_shared<decltype(attach_block_max)>(std::move(attach_block_max)));

        auto refs_rho = graph.register_edge("rho_source", FieldRefs<Tscal>("rho_source", "\\rho"));

        shamrock::solvergraph::GetFieldRefFromLayer<Tscal> attach_rho(pdl, "rho");
        attach_rho.set_edges(storage.source_patches, refs_rho);
        amr_criterion_nodes.push_back(
            std::make_shared<decltype(attach_rho)>(std::move(attach_rho)));

        using AMRmode_None                = typename AMRMode<Tvec, TgridVec>::None;
        using AMRmode_DensityBased        = typename AMRMode<Tvec, TgridVec>::DensityBased;
        using AMRmode_PseudoGradientBased = typename AMRMode<Tvec, TgridVec>::PseudoGradientBased;
        using AMRmode_ShearBased          = typename AMRMode<Tvec, TgridVec>::ShearBased;
        using AMRmode_JeansLengthBased    = typename AMRMode<Tvec, TgridVec>::JeansLengthBased;

        std::visit(
            shambase::overloaded{
                [&](const AMRmode_None &) {
                    // no refinement, the flags are never used
                },
                [&](const AMRmode_DensityBased &cfg) {
                    modules::AMRCriterion_Mass<Tvec, TgridVec> node_crit_mass(
                        solver_config.grid_coord_to_pos_fact, cfg.crit_mass);
                    node_crit_mass.set_edges(
                        storage.block_counts,
                        refs_block_min,
                        refs_block_max,
                        refs_rho,
                        refine_list,
                        derefine_list);
                    amr_criterion_nodes.push_back(
                        std::make_shared<decltype(node_crit_mass)>(std::move(node_crit_mass)));
                },
                [&](const AMRmode_PseudoGradientBased &cfg) {
                    modules::AMRCriterion_PseudoGradient<Tvec, TgridVec> node_crit_pseudo_grad(
                        cfg.error_min, cfg.error_max);
                    node_crit_pseudo_grad.set_edges(
                        storage.block_counts,
                        storage.cell_graph_edge,
                        refs_block_min,
                        refs_block_max,
                        storage.press,
                        refine_list,
                        derefine_list);
                    amr_criterion_nodes.push_back(
                        std::make_shared<decltype(node_crit_pseudo_grad)>(
                            std::move(node_crit_pseudo_grad)));
                },
                [&](const AMRmode_ShearBased &cfg) {
                    modules::AMRCriterion_Shear<Tvec, TgridVec> node_crit_shear(
                        cfg.threshold,
                        solver_config.get_eos_gamma(),
                        solver_config.grid_coord_to_pos_fact);
                    node_crit_shear.set_edges(
                        storage.block_counts,
                        storage.cell_graph_edge,
                        refs_block_min,
                        refs_block_max,
                        storage.rho_primitive,
                        storage.press,
                        storage.vel,
                        refine_list,
                        derefine_list);
                    amr_criterion_nodes.push_back(
                        std::make_shared<decltype(node_crit_shear)>(std::move(node_crit_shear)));
                },
                [&](const AMRmode_JeansLengthBased &cfg) {
                    using CoolingInstantBarotropic =
                        typename CoolingConfig<Tvec>::InstantBarotropic;
                    const auto *baro_cfg = std::get_if<CoolingInstantBarotropic>(
                        &solver_config.cooling_config.config);

                    // the barotrope is unused (only to fill the node) without the
                    // InstantBarotropic cooling
                    bool use_barotrope = baro_cfg != nullptr;
                    shammath::FluidStateBarotropic<Tvec> barotrope
                        = (use_barotrope) ? baro_cfg->get_barotrope()
                                          : shammath::FluidStateBarotropic<Tvec>(1, 1, 5. / 3.);
                    shammath::FluidStateAdiabatic<Tvec> adiabatic{
                        .m_gamma = solver_config.get_eos_gamma()};

                    auto refs_rhovel = graph.register_edge(
                        "rhovel_source", FieldRefs<Tvec>("rhovel_source", "(\\rho \\mathbf{v})"));
                    auto refs_rhoetot = graph.register_edge(
                        "rhoetot_source", FieldRefs<Tscal>("rhoetot_source", "(\\rho E)"));

                    shamrock::solvergraph::GetFieldRefFromLayer<Tvec> attach_rhovel(pdl, "rhovel");
                    attach_rhovel.set_edges(storage.source_patches, refs_rhovel);
                    amr_criterion_nodes.push_back(
                        std::make_shared<decltype(attach_rhovel)>(std::move(attach_rhovel)));

                    shamrock::solvergraph::GetFieldRefFromLayer<Tscal> attach_rhoetot(
                        pdl, "rhoetot");
                    attach_rhoetot.set_edges(storage.source_patches, refs_rhoetot);
                    amr_criterion_nodes.push_back(
                        std::make_shared<decltype(attach_rhoetot)>(std::move(attach_rhoetot)));

                    modules::AMRCriterion_JeansLength<Tvec, TgridVec> node_crit_jeans(
                        solver_config.grid_coord_to_pos_fact,
                        Tscal(cfg.N_J),
                        solver_config.get_constant_G(),
                        use_barotrope,
                        barotrope,
                        adiabatic);
                    node_crit_jeans.set_edges(
                        storage.block_counts,
                        refs_block_min,
                        refs_block_max,
                        refs_rho,
                        refs_rhovel,
                        refs_rhoetot,
                        refine_list,
                        derefine_list);
                    amr_criterion_nodes.push_back(
                        std::make_shared<decltype(node_crit_jeans)>(std::move(node_crit_jeans)));
                }},
            solver_config.amr_mode.config);

        shamrock::solvergraph::OperationSequence seq_amr_criterion(
            "AMR refinement criterion", std::move(amr_criterion_nodes));
        storage.amr_criterion_sequence
            = std::make_shared<decltype(seq_amr_criterion)>(std::move(seq_amr_criterion));
    }

    if (false) {
        logger::raw_ln(" -- tex:\n" + shambase::get_check_ref(storage.solver_sequence).get_tex());
        logger::raw_ln(
            " -- dot:\n" + shambase::get_check_ref(storage.solver_sequence).get_dot_graph());
    }
}

template<class Tvec, class TgridVec>
void shammodels::basegodunov::Solver<Tvec, TgridVec>::evolve_once() {

    StackEntry stack_loc{};

    // has to be first since there is a barrier that may mess the other timers
    shamsys::SystemMetrics system_metrics_start = shamsys::get_system_metrics();

    sham::MemPerfInfos mem_perf_infos_start = sham::details::get_mem_perf_info();
    f64 mpi_timer_start                     = shamcomm::mpi::get_timer("total");

    for (auto &callbacks : timestep_callbacks) {
        if (callbacks.step_begin_callback) {
            shambase::get_check_ref(callbacks.step_begin_callback)();
        }
    }

    Tscal t_current = get_time();
    Tscal dt_input  = get_dt();

    if (shamcomm::world_rank() == 0) {
        logger::normal_ln("amr::Godunov", sham::format("t = {}, dt = {}", t_current, dt_input));
    }

    shambase::get_check_ref(storage.dt).value = dt_input;

    if (solver_config.face_half_time_interpolation) {
        shambase::get_check_ref(storage.dt_over2).value = dt_input / 2.0;
    }

    shambase::Timer tstep;
    tstep.start();

    // Scheduler step
    auto update_load_val = [&]() {
        shamlog_debug_ln("ComputeLoadBalanceValue", "update load balancing");
        scheduler().update_local_load_value([&](shamrock::patch::Patch p) {
            return scheduler().patch_data.owned_data.get(p.id_patch).get_obj_cnt();
        });
    };
    update_load_val();
    scheduler().scheduler_step(true, true);
    update_load_val();
    scheduler().scheduler_step(false, false);

    if (solver_config.should_compute_rho_mean()) {
        auto [bmin, bmax] = scheduler().template get_box_volume<TgridVec>();
        Tscal dxfact      = solver_config.grid_coord_to_pos_fact;
        Tvec dV           = (bmax - bmin).template convert<Tscal>() * dxfact;
        Tscal Vsim        = dV.x() * dV.y() * dV.z();
        shambase::get_check_ref(storage.simulation_volume).value = Vsim;
    }

    /// patch_rank_owner is automatically updated since it is just a lambda

    scheduler().for_each_patchdata_nonempty(
        [&](const shamrock::patch::Patch &p, shamrock::patch::PatchDataLayer &pdat) {
            storage.source_patches->patchdatas.add_obj(p.id_patch, std::ref(pdat));
        });

    {
        shamrock::patch::SimulationBoxInfo &sim_box = scheduler().get_sim_box();
        auto [bmin, bmax]                           = sim_box.get_bounding_box<TgridVec>();

        shambase::get_check_ref(storage.sim_box_edge).value = shammath::AABB<TgridVec>(bmin, bmax);
    }

    SerialPatchTree<TgridVec> _sptree = SerialPatchTree<TgridVec>::build(scheduler());
    _sptree.attach_buf();
    storage.serial_patch_tree.set(std::move(_sptree));

    ////////////////////////////////////////////////////////////////////////////////
    /// Edges init for ghost zones
    ////////////////////////////////////////////////////////////////////////////////

    {
        auto &sim_box = scheduler().get_sim_box();
        auto transf   = sim_box.template get_patch_transform<TgridVec>();

        auto &global_patch_boxes_edge
            = shambase::get_check_ref(storage.solver_graph.template get_edge_ptr<
                                      shamrock::solvergraph::ScalarsEdge<shammath::AABB<TgridVec>>>(
                "global_patch_boxes"));

        global_patch_boxes_edge.values = {};

        scheduler().for_each_global_patch([&](const shamrock::patch::Patch &p) {
            auto pbounds = transf.to_obj_coord(p);
            global_patch_boxes_edge.values.add_obj(
                p.id_patch, shammath::AABB<TgridVec>{pbounds.lower, pbounds.upper});
        });
    }

    {
        auto &sim_box = scheduler().get_sim_box();
        auto transf   = sim_box.template get_patch_transform<TgridVec>();

        auto &local_patch_ids = shambase::get_check_ref(storage.local_patch_ids);

        local_patch_ids.data = {};

        scheduler().for_each_local_patch([&](const shamrock::patch::Patch &p) {
            local_patch_ids.data.push_back(p.id_patch);
        });
    }

    ////////////////////////////////////////////////////////////////////////////////
    ////////////////////////////////////////////////////////////////////////////////
    ////////////////////////////////////////////////////////////////////////////////

    // Solvergraph evaluation
    {
        shambase::get_check_ref(storage.solver_sequence).evaluate();
    }

    // TODO: check if we can drop that
    if (dt_input > 0) {
        // get refine and derefine list
        auto refine_list
            = storage.solver_graph
                  .template get_edge_ptr<shamrock::solvergraph::DistributedBuffers<u32>>(
                      "refine_list");
        auto derefine_list
            = storage.solver_graph
                  .template get_edge_ptr<shamrock::solvergraph::DistributedBuffers<u32>>(
                      "derefine_list");

        // compute the refine and derefine flags of the AMR mode
        shambase::get_check_ref(storage.amr_criterion_sequence).evaluate();

        modules::AMRGridRefinementHandler refinement(context, solver_config, storage);

        // This was not MPI synchronized as it is a local op in each patch
        // TODO on the long run it should be a bool per patch
        bool rank_has_block_order_changed = false;

        if (solver_config.amr_mode.old_amr) {
            rank_has_block_order_changed
                = refinement.update_refinement_old(*refine_list, *derefine_list);
        } else {
            using AMRmode_None = typename AMRMode<Tvec, TgridVec>::None;
            if (std::get_if<AMRmode_None>(&solver_config.amr_mode.config) == nullptr) {
                shamrock::solvergraph::CopyPatchDataField<Tscal> node_cpy_rho_snap{};
                node_cpy_rho_snap.set_edges(storage.refs_rho, storage.rho_snap);
                node_cpy_rho_snap.evaluate();
                shamrock::solvergraph::CopyPatchDataField<Tscal> node_cpy_rhoe_snap{};
                node_cpy_rhoe_snap.set_edges(storage.refs_rhoe, storage.rhoe_snap);
                node_cpy_rhoe_snap.evaluate();
                shamrock::solvergraph::CopyPatchDataField<Tvec> node_cpy_rho_vel_snap{};
                node_cpy_rho_vel_snap.set_edges(storage.refs_rhov, storage.rho_vel_snap);
                node_cpy_rho_vel_snap.evaluate();
            }

            // Then refinement pass
            rank_has_block_order_changed
                = refinement.update_refinement_new(*refine_list, *derefine_list);
        }

        if (rank_has_block_order_changed) {
            // Ensure that the blocks are sorted after refinement
            shambase::get_check_ref(storage.reorder_amr_blocks_sequence).evaluate();
        }

        // the lists are only valid during this refinement pass
        refine_list->free_alloc();
        derefine_list->free_alloc();
    }

    // InstantBarotropic cooling: project the state onto the barotrope before the CFL. Done outside
    // of the dt_input > 0 branch so that the first step (dt_input = 0) also resets the initial
    // state
    if (std::holds_alternative<typename CoolingConfig<Tvec>::InstantBarotropic>(
            solver_config.cooling_config.config)) {
        modules::BarotropicEnergyReset energy_reset(context, solver_config, storage);
        energy_reset.reset_energy();
    }

    modules::ComputeCFL cfl_compute(context, solver_config, storage);
    f64 new_dt = cfl_compute.compute_cfl();

    // if new physics like dust is added then use the smallest dt
    if (solver_config.is_dust_on())
        new_dt = std::min(new_dt, cfl_compute.compute_dust_cfl());

    set_next_dt(new_dt);
    set_time(t_current + dt_input);

    if (solver_config.drag_config.drag_solver_config != DragSolverMode::NoDrag) {
        shambase::get_check_ref(storage.rho_next_no_drag).free_alloc();
        shambase::get_check_ref(storage.rhov_next_no_drag).free_alloc();
        shambase::get_check_ref(storage.rhoe_next_no_drag).free_alloc();
        shambase::get_check_ref(storage.rho_d_next_no_drag).free_alloc();
        shambase::get_check_ref(storage.rhov_d_next_no_drag).free_alloc();
    }

    storage.merge_patch_bounds.reset();

    storage.ghost_zone_infos.reset();

    storage.serial_patch_tree.reset();

    shambase::get_check_ref(storage.source_patches).free_alloc();

    shambase::get_check_ref(storage.exchange_gz_edge).free_alloc();
    shambase::get_check_ref(storage.idx_in_ghost).free_alloc();

    shambase::get_check_ref(storage.ghost_layers_candidates_edge).free_alloc();

    tstep.stop();

    for (auto it = timestep_callbacks.rbegin(); it != timestep_callbacks.rend(); ++it) {
        if (it->step_end_callback) {
            shambase::get_check_ref(it->step_end_callback)();
        }
    }

    sham::MemPerfInfos mem_perf_infos_end = sham::details::get_mem_perf_info();

    shamsys::SystemMetrics system_metrics_end   = shamsys::get_system_metrics();
    shamsys::SystemMetrics system_metrics_delta = system_metrics_end - system_metrics_start;

    f64 delta_mpi_timer = shamcomm::mpi::get_timer("total") - mpi_timer_start;
    f64 t_dev_alloc
        = (mem_perf_infos_end.time_alloc_device - mem_perf_infos_start.time_alloc_device)
          + (mem_perf_infos_end.time_free_device - mem_perf_infos_start.time_free_device);
    f64 t_host_alloc = (mem_perf_infos_end.time_alloc_host - mem_perf_infos_start.time_alloc_host)
                       + (mem_perf_infos_end.time_free_host - mem_perf_infos_start.time_free_host);

    u64 rank_count = scheduler().get_rank_count() * AMRBlock::block_size;
    f64 rate       = f64(rank_count) / tstep.elapsed_sec();

    u64 npatch = scheduler().patch_list.local.size();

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
        shamsys::has_reporter());

    if (shamcomm::world_rank() == 0) {
        logger::info_ln("amr::RAMSES", log_step);
        logger::info_ln(
            "amr::RAMSES",
            "estimated rate :",
            dt_input * (3600 / tstep.elapsed_sec()),
            "(tsim/hr)");
    }

    solve_logs.register_log(
        {t_current,              // f64 solver_t;
         dt_input,               // f64 solver_dt;
         shamcomm::world_rank(), // i32 world_rank;
         rank_count,             // u64 rank_count;
         rate,                   // f64 rate;
         tstep.elapsed_sec(),    // f64 elapsed_sec;
         shambase::details::get_wtime(),
         system_metrics_delta});

    storage.timings_details.reset();
}

template<class Tvec, class TgridVec>
void shammodels::basegodunov::Solver<Tvec, TgridVec>::do_debug_vtk_dump(std::string filename) {

    StackEntry stack_loc{};
    shamrock::LegacyVtkWriter writer(filename, true, shamrock::UnstructuredGrid);

    PatchScheduler &sched = shambase::get_check_ref(context.sched);

    u32 block_size = Solver::AMRBlock::block_size;

    u64 num_obj = sched.get_rank_count();

    std::unique_ptr<sycl::buffer<TgridVec>> pos1 = sched.rankgather_field<TgridVec>(0);
    std::unique_ptr<sycl::buffer<TgridVec>> pos2 = sched.rankgather_field<TgridVec>(1);

    sycl::buffer<Tvec> pos_min_cell(num_obj * block_size);
    sycl::buffer<Tvec> pos_max_cell(num_obj * block_size);

    shamsys::instance::get_compute_queue().submit([&, block_size](sycl::handler &cgh) {
        sycl::accessor acc_p1{shambase::get_check_ref(pos1), cgh, sycl::read_only};
        sycl::accessor acc_p2{shambase::get_check_ref(pos2), cgh, sycl::read_only};
        sycl::accessor cell_min{pos_min_cell, cgh, sycl::write_only, sycl::no_init};
        sycl::accessor cell_max{pos_max_cell, cgh, sycl::write_only, sycl::no_init};

        using Block = typename Solver::AMRBlock;

        shambase::parallel_for(cgh, num_obj, "rescale cells", [=](u64 id_a) {
            Tvec block_min = acc_p1[id_a].template convert<Tscal>();
            Tvec block_max = acc_p2[id_a].template convert<Tscal>();

            Tvec delta_cell = (block_max - block_min) / Block::side_size;
#pragma unroll
            for (u32 ix = 0; ix < Block::side_size; ix++) {
#pragma unroll
                for (u32 iy = 0; iy < Block::side_size; iy++) {
#pragma unroll
                    for (u32 iz = 0; iz < Block::side_size; iz++) {
                        u32 i                           = Block::get_index({ix, iy, iz});
                        Tvec delta_val                  = delta_cell * Tvec{ix, iy, iz};
                        cell_min[id_a * block_size + i] = block_min + delta_val;
                        cell_max[id_a * block_size + i] = block_min + (delta_cell) + delta_val;
                    }
                }
            }
        });
    });

    writer.write_voxel_cells(pos_min_cell, pos_max_cell, num_obj * block_size);

    writer.add_cell_data_section();
    writer.add_field_data_section(3);

    std::unique_ptr<sycl::buffer<Tscal>> fields_rho = sched.rankgather_field<Tscal>(2);
    writer.write_field("rho", fields_rho, num_obj * block_size);

    std::unique_ptr<sycl::buffer<Tvec>> fields_vel = sched.rankgather_field<Tvec>(3);
    writer.write_field("rhovel", fields_vel, num_obj * block_size);

    std::unique_ptr<sycl::buffer<Tscal>> fields_eint = sched.rankgather_field<Tscal>(4);
    writer.write_field("rhoetot", fields_eint, num_obj * block_size);
    /*
        std::unique_ptr<sycl::buffer<Tvec>> grad_rho
            = storage.grad_rho.get().rankgather_computefield(sched);
        writer.write_field("grad_rho", grad_rho, num_obj * block_size);

        std::unique_ptr<sycl::buffer<Tvec>> dx_v =
       storage.dx_v.get().rankgather_computefield(sched); writer.write_field("dx_v", dx_v,
       num_obj * block_size);

        std::unique_ptr<sycl::buffer<Tvec>> dy_v =
       storage.dy_v.get().rankgather_computefield(sched); writer.write_field("dy_v", dy_v,
       num_obj * block_size);

        std::unique_ptr<sycl::buffer<Tvec>> dz_v =
       storage.dz_v.get().rankgather_computefield(sched); writer.write_field("dz_v", dz_v,
       num_obj * block_size);

        std::unique_ptr<sycl::buffer<Tvec>> grad_P
            = storage.grad_P.get().rankgather_computefield(sched);
        writer.write_field("grad_P", grad_P, num_obj * block_size);
    */

    /*
    std::unique_ptr<sycl::buffer<Tscal>> dtrho =
    storage.dtrho.get().rankgather_computefield(sched); writer.write_field("dtrho", dtrho,
    num_obj * block_size);

    std::unique_ptr<sycl::buffer<Tvec>> dtrhov
        = storage.dtrhov.get().rankgather_computefield(sched);
    writer.write_field("dtrhov", dtrhov, num_obj * block_size);

    std::unique_ptr<sycl::buffer<Tscal>> dtrhoe
        = storage.dtrhoe.get().rankgather_computefield(sched);
    writer.write_field("dtrhoe", dtrhoe, num_obj * block_size);
    */
}

template class shammodels::basegodunov::Solver<f64_3, i64_3>;
