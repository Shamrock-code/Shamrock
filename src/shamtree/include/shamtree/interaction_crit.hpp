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
 * @file interaction_crit.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Cell interaction criteria used in SPH tree traversals
 */

#include "shamtree/kernels/geometry_utils.hpp"

namespace walker {

    namespace interaction_crit {
        template<class vec3, class flt>
        inline bool sph_radix_cell_crit(
            vec3 xyz_a,
            vec3 part_a_box_min,
            vec3 part_a_box_max,
            vec3 cur_cell_box_min,
            vec3 cur_cell_box_max,
            flt box_int_sz) {

            vec3 inter_box_b_min = cur_cell_box_min - box_int_sz;
            vec3 inter_box_b_max = cur_cell_box_max + box_int_sz;

            return BBAA::cella_neigh_b(
                       part_a_box_min, part_a_box_max, cur_cell_box_min, cur_cell_box_max)
                   || BBAA::cella_neigh_b(xyz_a, xyz_a, inter_box_b_min, inter_box_b_max);
        }

        template<class vec3, class flt>
        inline bool sph_cell_cell_crit(
            vec3 cella_min,
            vec3 cella_max,
            vec3 cellb_min,
            vec3 cellb_max,
            flt rint_a,
            flt rint_b) {

            vec3 inter_box_a_min = cella_min - rint_a;
            vec3 inter_box_a_max = cella_max + rint_a;

            vec3 inter_box_b_min = cellb_min - rint_b;
            vec3 inter_box_b_max = cellb_max + rint_b;

            return BBAA::cella_neigh_b(inter_box_a_min, inter_box_a_max, cellb_min, cellb_max)
                   || BBAA::cella_neigh_b(inter_box_b_min, inter_box_b_max, cella_min, cella_max);
        }
    } // namespace interaction_crit

} // namespace walker
