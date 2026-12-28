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
 * @file AMRGrid.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shamalgs/algorithm.hpp"
#include "shamalgs/memory.hpp"
#include "shambackends/sycl_utils.hpp"
#include "shamrock/scheduler/PatchScheduler.hpp"
#include "shamsys/legacy/log.hpp"
#include <vector>

namespace shamrock::amr {

    /**
     * @brief The AMR grid only sees the grid as an integer map
     *
     * @tparam Tcoord
     * @tparam dim
     */
    template<class Tcoord, u32 dim>
    class AMRGrid {
        public:
        PatchScheduler &sched;

        static constexpr u32 dimension = dim;

        void check_amr_main_fields() {

            bool correct_type = true;
            correct_type &= sched.pdl_old().template check_field_type<Tcoord>(0);
            correct_type &= sched.pdl_old().template check_field_type<Tcoord>(1);

            bool correct_names = true;
            correct_names &= sched.pdl_old().template get_field<Tcoord>(0).name == "cell_min";
            correct_names &= sched.pdl_old().template get_field<Tcoord>(1).name == "cell_max";

            if (!correct_type || !correct_names) {
                throw std::runtime_error(
                    "the amr module require a layout in the form :\n"
                    "    0 : cell_min : nvar=1 type : (Coordinate type)\n"
                    "    1 : cell_max : nvar=1 type : (Coordinate type)\n\n"
                    "the current layout is : \n"
                    + sched.pdl_old().get_description_str());
            }
        }

        explicit AMRGrid(PatchScheduler &scheduler) : sched(scheduler) { check_amr_main_fields(); }

        inline void make_base_grid(Tcoord bmin, Tcoord cell_size, std::array<u32, dim> cell_count) {

            Tcoord bmax{
                bmin.x() + cell_size.x() * (cell_count[0]),
                bmin.y() + cell_size.y() * (cell_count[1]),
                bmin.z() + cell_size.z() * (cell_count[2])};

            sched.set_coord_domain_bound(bmin, bmax);

            if ((cell_size.x() != cell_size.y()) || (cell_size.y() != cell_size.z())) {
                logger::warn_ln("AMR Grid", "your cells aren't cube");
            }

            static_assert(dim == 3, "this is not implemented for dim != 3");

            std::array<u32, dim> patch_count;

            constexpr u32 gcd_pow2 = 1U << 31U;
            u32 gcd_cell_count;
            {
                gcd_cell_count = std::gcd(cell_count[0], cell_count[1]);
                gcd_cell_count = std::gcd(gcd_cell_count, cell_count[2]);
                gcd_cell_count = std::gcd(gcd_cell_count, gcd_pow2);
            }

            shamlog_debug_ln(
                "AMRGrid",
                "patch grid :",
                cell_count[0] / gcd_cell_count,
                cell_count[1] / gcd_cell_count,
                cell_count[2] / gcd_cell_count);

            sched.make_patch_base_grid<3>(
                {{cell_count[0] / gcd_cell_count,
                  cell_count[1] / gcd_cell_count,
                  cell_count[2] / gcd_cell_count}});

            sched.for_each_patch([](u64 id_patch, const patch::Patch &p) {
                // TODO implement check to verify that patch a cubes of size 2^n
            });

            u32 cell_tot_count = cell_count[0] * cell_count[1] * cell_count[2];

            std::vector<Tcoord> cell_coord_min(cell_tot_count);
            std::vector<Tcoord> cell_coord_max(cell_tot_count);

            shamlog_debug_sycl_ln(
                "AMRGrid", "building bounds ", cell_count[0], cell_count[1], cell_count[2]);

            u32 cnt_x = cell_count[0];
            u32 cnt_y = cell_count[1];
            u32 cnt_z = cell_count[2];

            u32 cnt_xy = cnt_x * cnt_y;

            Tcoord sz = cell_size;

            for (u64 idx = 0; idx < cell_count[0]; idx++) {
                for (u64 idy = 0; idy < cell_count[1]; idy++) {
                    for (u64 idz = 0; idz < cell_count[2]; idz++) {

                        u64 id_a = idx + cnt_x * idy + cnt_xy * idz;

                        cell_coord_min[id_a] = sz * Tcoord{idx, idy, idz};
                        cell_coord_max[id_a] = sz * Tcoord{idx + 1, idy + 1, idz + 1};
                    }
                }
            }

            shambase::check_queue_state(shamsys::instance::get_compute_queue());

            patch::PatchDataLayer pdat(sched.get_layout_ptr_old());
            pdat.resize(cell_tot_count);

            shambase::check_queue_state(shamsys::instance::get_compute_queue());
            pdat.get_field<Tcoord>(0).override(cell_coord_min, cell_tot_count);

            shambase::check_queue_state(shamsys::instance::get_compute_queue());
            pdat.get_field<Tcoord>(1).override(cell_coord_max, cell_tot_count);

            shambase::check_queue_state(shamsys::instance::get_compute_queue());

            sched.allpush_data(pdat);

            shambase::check_queue_state(shamsys::instance::get_compute_queue());

            shamlog_debug_sycl_ln("AMRGrid", "grid init done");
        }
    };

} // namespace shamrock::amr
