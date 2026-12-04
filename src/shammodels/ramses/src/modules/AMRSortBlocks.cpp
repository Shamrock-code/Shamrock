// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file AMRSortBlocks.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shammodels/ramses/modules/AMRSortBlocks.hpp"
#include "shambackends/math.hpp"
#include "shamtree/MortonCodeSet.hpp"
#include "shamtree/MortonCodeSortedSet.hpp"

namespace {

    /**
     * @brief Sort the blocks of a patch along the Morton curve (USM version of reorder_blocks)
     *
     * @param pdat the patch data whose blocks are reordered (field 0 is the block lower bound)
     * @param patch_box the bounding box of the patch, used to compute the Morton codes
     */
    template<class TgridVec>
    void reorder_blocks(
        shamrock::patch::PatchDataLayer &pdat, std::tuple<TgridVec, TgridVec> patch_box) {

        auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

        u32 obj_cnt = pdat.get_obj_cnt();

        if (obj_cnt > i32_max - 1) {
            throw shambase::make_except_with_loc<std::invalid_argument>(
                "number of element in patch above i32_max-1");
        }

        // same padding as RadixTreeMortonBuilder, the sort requires a power of 2 length
        u32 morton_count = sham::roundup_pow2_clz(obj_cnt);

        shamtree::MortonCodeSortedSet<u64, TgridVec, 3> sorted_set = shamtree::sort_morton_set(
            dev_sched,
            shamtree::morton_code_set_from_positions<u64, TgridVec, 3>(
                dev_sched,
                shammath::AABB<TgridVec>{std::get<0>(patch_box), std::get<1>(patch_box)},
                pdat.get_field<TgridVec>(0).get_buf(),
                obj_cnt,
                morton_count));

        // apply list permut on patch (same as PatchDataLayer::index_remap)
        pdat.for_each_field_any([&](auto &field) {
            field.index_remap(sorted_set.map_morton_id_to_obj_id, obj_cnt);
        });
    }

} // namespace

template<class Tvec, class TgridVec>
void shammodels::basegodunov::modules::AMRSortBlocks<Tvec, TgridVec>::reorder_amr_blocks() {

    using namespace shamrock::patch;

    scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
        reorder_blocks<TgridVec>(
            pdat, scheduler().get_sim_box().template patch_coord_to_domain<TgridVec>(cur_p));
    });
}

template class shammodels::basegodunov::modules::AMRSortBlocks<f64_3, i64_3>;
