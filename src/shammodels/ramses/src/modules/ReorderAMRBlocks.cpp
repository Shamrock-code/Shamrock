// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file ReorderAMRBlocks.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Implementation of the ReorderAMRBlocks solver graph node
 *
 */

#include "shammodels/ramses/modules/ReorderAMRBlocks.hpp"
#include "shambackends/math.hpp"
#include "shamsys/NodeInstance.hpp"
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

namespace shammodels::basegodunov::modules {

    template<class TgridVec>
    void ReorderAMRBlocks<TgridVec>::_impl_evaluate_internal() {
        StackEntry stack_loc{};
        auto edges = get_edges();

        edges.should_reorder_blocks.values.for_each([&](u64 id_patch, const bool &do_reorder) {
            if (!do_reorder) {
                return;
            }

            const shammath::AABB<TgridVec> &patch_box = edges.patch_boxes.values.get(id_patch);

            reorder_blocks<TgridVec>(
                edges.patchdatas.get(id_patch), {patch_box.lower, patch_box.upper});
        });
    }

    template<class TgridVec>
    std::string ReorderAMRBlocks<TgridVec>::_impl_get_tex() const {
        std::string tex = R"tex(
            Reorder AMR blocks along the Morton curve:

            For each patch $p$ where ${should_reorder_blocks}_p$ is true,
            sort the blocks of ${patchdatas}_p$ by Morton code within ${patch_boxes}_p$
        )tex";

        replace_edges_tex_symbols(tex);

        return tex;
    }

} // namespace shammodels::basegodunov::modules

template class shammodels::basegodunov::modules::ReorderAMRBlocks<i64_3>;
