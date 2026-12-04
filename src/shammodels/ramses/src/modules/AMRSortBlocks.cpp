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
#include "shammath/AABB.hpp"
#include "shammodels/ramses/modules/ReorderAMRBlocks.hpp"
#include "shamrock/solvergraph/PatchDataLayerRefs.hpp"
#include "shamrock/solvergraph/ScalarsEdge.hpp"
#include "shamsolvergraph/node/NodeSetEdge.hpp"
#include "shamsolvergraph/node/OperationSequence.hpp"

template<class Tvec, class TgridVec>
void shammodels::basegodunov::modules::AMRSortBlocks<Tvec, TgridVec>::reorder_amr_blocks() {

    using namespace shamrock::patch;
    using namespace shamrock::solvergraph;

    auto should_reorder_blocks
        = std::make_shared<ScalarsEdge<bool>>("should_reorder_blocks", "\\text{reorder}");
    auto patch_boxes = std::make_shared<ScalarsEdge<shammath::AABB<TgridVec>>>(
        "patch_boxes", "\\mathcal{B}_{\\rm patch}");
    auto patchdatas
        = std::make_shared<PatchDataLayerRefs>("patchdatas", "\\mathbb{U}_{\\rm patch}");

    auto set_should_reorder_blocks
        = std::make_shared<NodeSetEdge<ScalarsEdge<bool>>>([&](ScalarsEdge<bool> &edge) {
              edge.free_alloc();
              scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &) {
                  edge.values.add_obj(cur_p.id_patch, true);
              });
          });
    set_should_reorder_blocks->set_edges(should_reorder_blocks);

    auto set_patch_boxes = std::make_shared<NodeSetEdge<ScalarsEdge<shammath::AABB<TgridVec>>>>(
        [&](ScalarsEdge<shammath::AABB<TgridVec>> &edge) {
            edge.free_alloc();
            scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &) {
                auto patch_box
                    = scheduler().get_sim_box().template patch_coord_to_domain<TgridVec>(cur_p);
                edge.values.add_obj(
                    cur_p.id_patch,
                    shammath::AABB<TgridVec>{std::get<0>(patch_box), std::get<1>(patch_box)});
            });
        });
    set_patch_boxes->set_edges(patch_boxes);

    auto set_patchdatas = scheduler().get_node_set_edge_patchdata_layer_refs();
    set_patchdatas->set_edges(patchdatas);

    auto reorder_node = std::make_shared<ReorderAMRBlocks<TgridVec>>();
    reorder_node->set_edges(should_reorder_blocks, patch_boxes, patchdatas);

    OperationSequence seq(
        "Reorder AMR blocks",
        {set_should_reorder_blocks, set_patch_boxes, set_patchdatas, reorder_node});
    seq.evaluate();
}

template class shammodels::basegodunov::modules::AMRSortBlocks<f64_3, i64_3>;
