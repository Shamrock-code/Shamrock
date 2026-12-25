// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file FindBlockNeigh.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambase/stacktrace.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/EventList.hpp"
#include "shammath/AABB.hpp"
#include "shammodels/ramses/modules/FindBlockNeigh.hpp"
#include "shammodels/ramses/modules/details/compute_neigh_graph.hpp"
#include "shamrock/patch/PatchDataField.hpp"
#include "shamtree/CLBVHObjectIterator.hpp"

namespace shammodels::basegodunov::modules {

    template<class Tvec, class TgridVec, class Tmorton>
    class FindBlockNeigh<Tvec, TgridVec, Tmorton>::AMRBlockFinder {
        public:
        shamtree::CLBVHObjectIterator<Tmorton, TgridVec, 3> block_looper;
        const sham::DeviceBuffer<TgridVec> &buf_block_min;
        const sham::DeviceBuffer<TgridVec> &buf_block_max;
        TgridVec dir_offset;

        AMRBlockFinder(
            const RTree &tree,
            const sham::DeviceBuffer<TgridVec> &buf_block_min,
            const sham::DeviceBuffer<TgridVec> &buf_block_max,
            TgridVec dir_offset)
            : block_looper(tree.get_object_iterator()), buf_block_min(buf_block_min),
              buf_block_max(buf_block_max), dir_offset(dir_offset) {}

        struct ro_access;
        inline ro_access get_read_access(sham::EventList &deps) const {
            return {
                block_looper.get_read_access(deps),
                buf_block_min.get_read_access(deps),
                buf_block_max.get_read_access(deps),
                dir_offset};
        }

        inline void complete_event_state(sycl::event e) const {
            block_looper.complete_event_state(e);
            buf_block_min.complete_event_state(e);
            buf_block_max.complete_event_state(e);
        }

        struct ro_access {
            typename shamtree::CLBVHObjectIterator<Tmorton, TgridVec, 3>::acc block_looper;

            const TgridVec *acc_block_min;
            const TgridVec *acc_block_max;

            TgridVec dir_offset;

            template<class IndexFunctor>
            void for_each_other_index(u32 id_a, IndexFunctor &&fct) const {

                // current block AABB
                shammath::AABB<TgridVec> block_aabb{acc_block_min[id_a], acc_block_max[id_a]};

                // The wanted AABB (the block we look for)
                shammath::AABB<TgridVec> check_aabb{
                    block_aabb.lower + dir_offset, block_aabb.upper + dir_offset};

                block_looper.rtree_for(
                    [&](u32 node_id, shammath::AABB<TgridVec> node_aabb) -> bool {
                        return node_aabb.get_intersect(check_aabb).is_volume_not_null();
                    },
                    [&](u32 id_b) {
                        bool interact
                            = shammath::AABB<TgridVec>{acc_block_min[id_b], acc_block_max[id_b]}
                                  .get_intersect(check_aabb)
                                  .is_volume_not_null()
                              && id_b != id_a;

                        if (interact) {
                            fct(id_b);
                        }
                    });
            }
        };
    };

    template<class Tvec, class TgridVec, class Tmorton>
    void FindBlockNeigh<Tvec, TgridVec, Tmorton>::_impl_evaluate_internal() {
        __shamrock_stack_entry();

        auto edges = get_edges();

        edges.spans_block_min.check_sizes(edges.sizes.indexes);
        edges.spans_block_max.check_sizes(edges.sizes.indexes);

        shambase::DistributedData<OrientedAMRGraph> graph;

        edges.trees.trees.for_each([&](u64 id, const RTree &tree) {
            OrientedAMRGraph result;

            PatchDataField<TgridVec> &block_min = edges.spans_block_min.get_refs().get(id);
            PatchDataField<TgridVec> &block_max = edges.spans_block_max.get_refs().get(id);

            for (u32 dir = 0; dir < 6; dir++) {

                TgridVec dir_offset = result.offset_check[dir];

                AMRGraph rslt = details::compute_neigh_graph<AMRBlockFinder>(
                    shamsys::instance::get_compute_scheduler_ptr(),
                    edges.sizes.indexes.get(id),
                    tree,
                    block_min.get_buf(),
                    block_max.get_buf(),
                    dir_offset);

                shamlog_debug_ln(
                    "AMR Block Graph", "Patch", id, "direction", dir, "link cnt", rslt.link_count);

                std::unique_ptr<AMRGraph> tmp_graph = std::make_unique<AMRGraph>(std::move(rslt));

                result.graph_links[dir] = std::move(tmp_graph);
            }

            graph.add_obj(id, std::move(result));
        });

        edges.block_neigh_graph.graph = std::move(graph);

        // possible unittest
        /*
        one patch with :
        sz = 1 << 4
        base = 4
        model.make_base_grid((0,0,0),(sz,sz,sz),(base*multx,base*multy,base*multz))

        make a grid of 4^3 blocks, which when merge with interface make 6^3 blocks.
        In each direction one slab will have no links, hence the number of links should always be
        6^3 - 6^2 = 180 which we get here on all directions
        */
    }

    template<class Tvec, class TgridVec, class Tmorton>
    std::string FindBlockNeigh<Tvec, TgridVec, Tmorton>::_impl_get_tex() const {

        std::string sizes             = get_ro_edge_base(0).get_tex_symbol();
        std::string block_min         = get_ro_edge_base(1).get_tex_symbol();
        std::string block_max         = get_ro_edge_base(2).get_tex_symbol();
        std::string trees             = get_ro_edge_base(3).get_tex_symbol();
        std::string block_neigh_graph = get_rw_edge_base(0).get_tex_symbol();

        std::string tex = R"tex(
            Find neighbour blocks

            \begin{align}
            {block_neigh_graph} = \text{FindBlockNeigh}({sizes}, {block_min}, {block_max}, {trees})
            \end{align}
        )tex";

        shambase::replace_all(tex, "{sizes}", sizes);
        shambase::replace_all(tex, "{block_min}", block_min);
        shambase::replace_all(tex, "{block_max}", block_max);
        shambase::replace_all(tex, "{trees}", trees);
        shambase::replace_all(tex, "{block_neigh_graph}", block_neigh_graph);

        return tex;
    }

} // namespace shammodels::basegodunov::modules

template class shammodels::basegodunov::modules::FindBlockNeigh<f64_3, i64_3, u64>;
