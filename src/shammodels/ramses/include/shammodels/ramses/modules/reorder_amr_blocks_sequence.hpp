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
 * @file reorder_amr_blocks_sequence.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Registration in a solver graph of the operation sequence reordering the AMR blocks
 * along the Morton curve
 *
 */

#include "shambase/memory.hpp"
#include "shammath/AABB.hpp"
#include "shammodels/ramses/modules/ReorderAMRBlocks.hpp"
#include "shamrock/scheduler/PatchScheduler.hpp"
#include "shamrock/scheduler/ShamrockCtx.hpp"
#include "shamrock/solvergraph/PatchDataLayerRefs.hpp"
#include "shamrock/solvergraph/ScalarsEdge.hpp"
#include "shamsolvergraph/SolverGraph.hpp"
#include "shamsolvergraph/node/NodeSetEdge.hpp"
#include "shamsolvergraph/node/OperationSequence.hpp"
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace shammodels::basegodunov::modules {

    namespace details {

        /// Prefix of the edges and setter nodes created by create_reorder_amr_blocks_sequence
        inline const std::string reorder_amr_blocks_internal_prefix = "internal_reorder_block_";

        /**
         * @brief Get the edge named name from the graph, or, if name is std::nullopt, register a
         * new edge together with a NodeSetEdge filling it, and append that setter to sequence
         *
         * @tparam Tedge type of the edge created when name is std::nullopt
         * @tparam Tref type the edge is returned as (a base of Tedge, or Tedge itself)
         * @param graph the solver graph to look up or register the edge in
         * @param sequence the node list the setter is appended to when one is created
         * @param name name of an existing edge in the graph, or std::nullopt to create one
         * @param internal_name name of the created edge, registered with the internal prefix
         * @param tex tex symbol of the created edge
         * @param fill function filling the created edge, run by its NodeSetEdge
         * @return std::shared_ptr<Tref> the edge
         */
        template<class Tedge, class Tref = Tedge>
        inline std::shared_ptr<Tref> get_or_create_edge(
            shamrock::solvergraph::SolverGraph &graph,
            std::vector<std::shared_ptr<shamrock::solvergraph::INode>> &sequence,
            const std::optional<std::string> &name,
            const std::string &internal_name,
            const std::string &tex,
            std::function<void(Tedge &)> fill) {

            if (name) {
                return graph.get_edge_ptr<Tref>(*name);
            }

            auto edge = graph.register_edge(
                reorder_amr_blocks_internal_prefix + internal_name, Tedge(internal_name, tex));
            auto setter = graph.register_node(
                reorder_amr_blocks_internal_prefix + "set_" + internal_name,
                shamrock::solvergraph::NodeSetEdge<Tedge>(std::move(fill)));
            setter->set_edges(edge);
            sequence.push_back(setter);
            return edge;
        }

    } // namespace details

    /**
     * @brief Register in a solver graph the operation sequence reordering the AMR blocks along
     * the Morton curve, for every patch flagged in should_reorder_blocks
     *
     * Each of should_reorder_blocks, patch_boxes and patchdatas is either the name of an edge
     * already registered in the graph, used as is, or std::nullopt, in which case the edge is
     * registered in the graph together with a NodeSetEdge filling it from the scheduler (one entry
     * per non-empty patch), both named with the "internal_reorder_block_" prefix. These setters
     * run first in the sequence.
     *
     * The scheduler is fetched from ctx each time a setter runs, so the sequence stays valid if
     * the scheduler of ctx is replaced after the registration.
     *
     * @param graph the solver graph in which the edges and nodes are registered
     * @param ctx the context whose patch scheduler fills the internally created edges
     * @param should_reorder_blocks name of a ScalarsEdge<bool> flagging the patches to reorder
     * @param patch_boxes name of a ScalarsEdge<shammath::AABB<TgridVec>> holding the patch boxes
     * @param patchdatas name of an IPatchDataLayerRefs edge referencing the patches
     * @return std::shared_ptr<shamrock::solvergraph::INode> the operation sequence, registered
     * in the graph as "seq_reorder_amr_blocks"
     */
    template<class TgridVec>
    inline std::shared_ptr<shamrock::solvergraph::INode> create_reorder_amr_blocks_sequence(
        shamrock::solvergraph::SolverGraph &graph,
        ShamrockCtx &ctx,
        std::optional<std::string> should_reorder_blocks = std::nullopt,
        std::optional<std::string> patch_boxes           = std::nullopt,
        std::optional<std::string> patchdatas            = std::nullopt) {

        using namespace shamrock::patch;
        using namespace shamrock::solvergraph;

        using Tbox = shammath::AABB<TgridVec>;

        std::vector<std::shared_ptr<INode>> sequence;

        auto should_reorder_blocks_edge = details::get_or_create_edge<ScalarsEdge<bool>>(
            graph,
            sequence,
            should_reorder_blocks,
            "should_reorder_blocks",
            "\\text{reorder}",
            [&ctx](ScalarsEdge<bool> &edge) {
                PatchScheduler &sched = shambase::get_check_ref(ctx.sched);
                edge.free_alloc();
                sched.for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &) {
                    edge.values.add_obj(cur_p.id_patch, true);
                });
            });

        auto patch_boxes_edge = details::get_or_create_edge<ScalarsEdge<Tbox>>(
            graph,
            sequence,
            patch_boxes,
            "patch_boxes",
            "\\mathcal{B}_{\\rm patch}",
            [&ctx](ScalarsEdge<Tbox> &edge) {
                PatchScheduler &sched = shambase::get_check_ref(ctx.sched);
                edge.free_alloc();
                sched.for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &) {
                    auto patch_box
                        = sched.get_sim_box().template patch_coord_to_domain<TgridVec>(cur_p);
                    edge.values.add_obj(
                        cur_p.id_patch, Tbox{std::get<0>(patch_box), std::get<1>(patch_box)});
                });
            });

        auto patchdatas_edge = details::get_or_create_edge<PatchDataLayerRefs, IPatchDataLayerRefs>(
            graph,
            sequence,
            patchdatas,
            "patchdatas",
            "\\mathbb{U}_{\\rm patch}",
            [&ctx](PatchDataLayerRefs &edge) {
                PatchScheduler &sched = shambase::get_check_ref(ctx.sched);
                edge.free_alloc();
                sched.for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
                    edge.patchdatas.add_obj(cur_p.id_patch, std::ref(pdat));
                });
            });

        auto reorder_node = graph.register_node("reorder_amr_blocks", ReorderAMRBlocks<TgridVec>{});
        reorder_node->set_edges(should_reorder_blocks_edge, patch_boxes_edge, patchdatas_edge);
        sequence.push_back(reorder_node);

        return graph.register_node(
            "seq_reorder_amr_blocks", OperationSequence("Reorder AMR blocks", std::move(sequence)));
    }

} // namespace shammodels::basegodunov::modules
