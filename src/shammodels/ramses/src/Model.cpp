// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file Model.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambase/integer.hpp"
#include "shambase/memory.hpp"
#include "shambackends/sycl_utils.hpp"
#include "shammodels/ramses/Model.hpp"
#include "shammodels/ramses/modules/AMRSetup.hpp"
#include "shamrock/io/LegacyVtkWriter.hpp"
#include "shamrock/scheduler/PatchScheduler.hpp"
#include "shamsys/NodeInstance.hpp"
#include <string>

template<class Tvec, class TgridVec>
void shammodels::basegodunov::Model<Tvec, TgridVec>::init() {

    if (solver.solver_config.scheduler_conf.split_load_value == 0) {
        throw shambase::make_except_with_loc<std::invalid_argument>(
            "Scheduler load value should be greater than 0");
    }

    solver.init_required_fields();
    // solver.init_ghost_layout();
    ctx.init_sched(
        solver.solver_config.scheduler_conf.split_load_value,
        solver.solver_config.scheduler_conf.merge_load_value);

    using namespace shamrock::patch;

    PatchScheduler &sched = shambase::get_check_ref(ctx.sched);

    // sched.add_root_patch();

    // std::cout << "build local" << std::endl;
    // sched.owned_patch_id = sched.patch_list.build_local();
    // sched.patch_list.build_local_idx_map();
    // sched.update_local_dtcnt_value();
    // sched.update_local_load_value();

    solver.init_solver_graph();
}

template<class Tvec, class TgridVec>
void shammodels::basegodunov::Model<Tvec, TgridVec>::make_base_grid(
    TgridVec bmin, TgridVec cell_size, u32_3 cell_count) {

    if (cell_size.x() < Solver::Config::AMRBlock::Nside) {
        shambase::throw_with_loc<std::invalid_argument>(sham::format(
            "the x block size must be larger than {}, currently : cell_size = {}",
            Solver::Config::AMRBlock::Nside,
            cell_size));
    }
    if (cell_size.y() < Solver::Config::AMRBlock::Nside) {
        shambase::throw_with_loc<std::invalid_argument>(sham::format(
            "the y block size must be larger than {}, currently : cell_size = {}",
            Solver::Config::AMRBlock::Nside,
            cell_size));
    }
    if (cell_size.z() < Solver::Config::AMRBlock::Nside) {
        shambase::throw_with_loc<std::invalid_argument>(sham::format(
            "the z block size must be larger than {}, currently : cell_size = {}",
            Solver::Config::AMRBlock::Nside,
            cell_size));
    }

    // A block extent that is a power of 2 (and >= Nside) stays a multiple of Nside after any
    // refinement (blocks larger than Nside are split in 2), so cell bounds are integer coordinates
    if (!shambase::is_pow_of_two(cell_size.x()) || !shambase::is_pow_of_two(cell_size.y())
        || !shambase::is_pow_of_two(cell_size.z())) {
        shambase::throw_with_loc<std::invalid_argument>(sham::format(
            "the block size must be a power of 2 along each axis, currently : cell_size = {}",
            cell_size));
    }

    modules::AMRSetup<Tvec, TgridVec> setup(ctx, solver.solver_config, solver.storage);
    setup.make_base_grid(bmin, cell_size, {cell_count[0], cell_count[1], cell_count[2]});
    return;

    /* Old cell injection
    shamrock::amr::AMRGrid<TgridVec, 3> grid(shambase::get_check_ref(ctx.sched));
    grid.make_base_grid(bmin, cell_size, {cell_count.x(), cell_count.y(), cell_count.z()});

    PatchScheduler &sched = shambase::get_check_ref(ctx.sched);

    sched.owned_patch_id = sched.patch_list.build_local();
    sched.patch_list.build_local_idx_map();
    sched.update_local_load_value([&](shamrock::patch::Patch p) {
        return sched.patch_data.owned_data.get(p.id_patch).get_obj_cnt();
    });
    sched.scheduler_step(true, true);
    */
}

template<class Tvec, class TgridVec>
void shammodels::basegodunov::Model<Tvec, TgridVec>::dump_vtk(std::string filename) {

    StackEntry stack_loc{};
    shamrock::LegacyVtkWriter writer(filename, true, shamrock::UnstructuredGrid);

    try {

        PatchScheduler &sched = shambase::get_check_ref(ctx.sched);

        u32 block_size = Solver::AMRBlock::block_size;

        u64 num_obj = sched.get_rank_count();

        sham::DeviceBuffer<TgridVec> pos1 = sched.rankgather_field<TgridVec>(0);
        sham::DeviceBuffer<TgridVec> pos2 = sched.rankgather_field<TgridVec>(1);

        auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

        sham::DeviceBuffer<Tvec> pos_min_cell(num_obj * block_size, dev_sched);
        sham::DeviceBuffer<Tvec> pos_max_cell(num_obj * block_size, dev_sched);

        if (num_obj > 0) {
            using Block = typename Solver::AMRBlock;

            sham::kernel_call(
                shambase::get_check_ref(dev_sched).get_queue(),
                sham::MultiRef{pos1, pos2},
                sham::MultiRef{pos_min_cell, pos_max_cell},
                num_obj,
                [block_size](
                    u32 id_a,
                    const TgridVec *__restrict acc_p1,
                    const TgridVec *__restrict acc_p2,
                    Tvec *__restrict cell_min,
                    Tvec *__restrict cell_max) {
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
                                cell_max[id_a * block_size + i]
                                    = block_min + (delta_cell) + delta_val;
                            }
                        }
                    }
                });
        }

        writer.write_voxel_cells(pos_min_cell, pos_max_cell, num_obj * block_size);

        writer.add_cell_data_section();

        u32 fieldnum = 3;
        if (solver.solver_config.is_dust_on()) {
            u32 ndust = solver.solver_config.dust_config.ndust;
            fieldnum += 2 * ndust;
        }
        writer.add_field_data_section(fieldnum);

        sham::DeviceBuffer<Tscal> fields_rho = sched.rankgather_field<Tscal>(2);
        writer.write_field("rho", fields_rho, num_obj * block_size);

        sham::DeviceBuffer<Tvec> fields_vel = sched.rankgather_field<Tvec>(3);
        writer.write_field("rhovel", fields_vel, num_obj * block_size);

        sham::DeviceBuffer<Tscal> fields_eint = sched.rankgather_field<Tscal>(4);
        writer.write_field("rhoetot", fields_eint, num_obj * block_size);

        if (solver.solver_config.is_dust_on()) {
            u32 ndust = solver.solver_config.dust_config.ndust;

            shamrock::patch::PatchDataLayerLayout &pdl = solver.scheduler().pdl_old();
            const u32 irho_dust                        = pdl.get_field_idx<Tscal>("rho_dust");
            const u32 irhovel_dust                     = pdl.get_field_idx<Tvec>("rhovel_dust");

            sham::DeviceBuffer<Tscal> fields_rho_dust = sched.rankgather_field<Tscal>(irho_dust);
            // writer.write_field("rho_dust", fields_rho_dust, ndust*num_obj*block_size);

            {
                u32 nobj   = fields_rho_dust.get_size();
                u32 nsplit = ndust;

                for (u32 off = 0; off < nsplit; off++) {

                    sham::DeviceBuffer<Tscal> partition(nobj / nsplit, dev_sched);

                    if (nobj / nsplit > 0) {
                        sham::kernel_call(
                            shambase::get_check_ref(dev_sched).get_queue(),
                            sham::MultiRef{fields_rho_dust},
                            sham::MultiRef{partition},
                            nobj / nsplit,
                            [off,
                             nsplit](u32 i, const Tscal *__restrict in, Tscal *__restrict out) {
                                out[i] = in[i * nsplit + off];
                            });
                    }

                    writer.write_field(
                        std::string("rho_dust") + std::to_string(off),
                        partition,
                        num_obj * block_size);
                }
            }

            sham::DeviceBuffer<Tvec> fields_vel_dust = sched.rankgather_field<Tvec>(irhovel_dust);

            {
                u32 nobj   = fields_vel_dust.get_size();
                u32 nsplit = ndust;

                for (u32 off = 0; off < nsplit; off++) {

                    sham::DeviceBuffer<Tvec> partition(nobj / nsplit, dev_sched);

                    if (nobj / nsplit > 0) {
                        sham::kernel_call(
                            shambase::get_check_ref(dev_sched).get_queue(),
                            sham::MultiRef{fields_vel_dust},
                            sham::MultiRef{partition},
                            nobj / nsplit,
                            [off, nsplit](u32 i, const Tvec *__restrict in, Tvec *__restrict out) {
                                out[i] = in[i * nsplit + off];
                            });
                    }

                    writer.write_field(
                        std::string("rhovel_dust") + std::to_string(off),
                        partition,
                        num_obj * block_size);
                }
            }
        }

    } catch (std::runtime_error e) {
        logger::err_ln(
            "Godunov",
            "std::runtime_error catched while MPI file open -> unrecoverable\n what():\n",
            e.what());
    } catch (std::exception e) {
        logger::err_ln(
            "Godunov",
            "exception catched while MPI file open -> unrecoverable\n what():\n",
            e.what());
    } catch (...) {
        logger::err_ln("Godunov", "something unknwon catched while MPI file open -> unrecoverable");
    }
}

template class shammodels::basegodunov::Model<f64_3, i64_3>;
