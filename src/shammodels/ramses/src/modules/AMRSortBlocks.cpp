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
#include "shamtree/RadixTreeMortonBuilder.hpp"

namespace {

    /**
     * @brief Sort the blocks of a patch along the Morton curve
     *
     * @param pdat the patch data whose blocks are reordered (field 0 is the block lower bound)
     * @param patch_box the bounding box of the patch, used to compute the Morton codes
     */
    template<class TgridVec>
    void reorder_blocks(
        shamrock::patch::PatchDataLayer &pdat, std::tuple<TgridVec, TgridVec> patch_box) {

        using MortonBuilder = RadixTreeMortonBuilder<u64, TgridVec, 3>;

        std::unique_ptr<sycl::buffer<u64>> out_buf_morton;
        std::unique_ptr<sycl::buffer<u32>> out_buf_particle_index_map;

        MortonBuilder::build(
            shamsys::instance::get_compute_scheduler_ptr(),
            patch_box,
            pdat.get_field<TgridVec>(0).get_buf(),
            pdat.get_obj_cnt(),
            out_buf_morton,
            out_buf_particle_index_map);

        // apply list permut on patch

        u32 pre_merge_obj_cnt = pdat.get_obj_cnt();

        pdat.index_remap(*out_buf_particle_index_map, pre_merge_obj_cnt);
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
