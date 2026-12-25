// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file CLBVHAMRBlocksTests.cpp
 * @brief Check CompressedLeafBVH<u64, i64_3, 3> built on integer AMR blocks against the legacy
 * RadixTree, as used by the Ramses and Zeus solvers.
 *
 * The legacy path mirrors the former Ramses `NodeBuildTrees` node: a `RadixTree<u64, i64_3>` built
 * on the block minimums, followed by `compute_cell_ibounding_box`, `convert_bounding_box` and a
 * correction setting every cell AABB to the union of the `[block_min, block_max]` of the blocks
 * it contains. The new path is `CompressedLeafBVH::rebuild_from_position_range`. Both trees are
 * then traversed like the Ramses `FindBlockNeigh` node (one query per face direction) and the
 * resulting neighbour lists are compared.
 */

#include "shambase/integer.hpp"
#include "shambase/memory.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/kernel_call.hpp"
#include "shambackends/math.hpp"
#include "shammath/AABB.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamtest/shamtest.hpp"
#include "shamtree/CLBVHObjectIterator.hpp"
#include "shamtree/CompressedLeafBVH.hpp"
#include "shamtree/RadixTree.hpp"
#include "shamtree/TreeTraversal.hpp"
#include "tests/shamtree/tie_order_utils.hpp"
#include <algorithm>
#include <array>
#include <numeric>
#include <random>
#include <vector>

namespace {

    using Tmorton = u64;
    using Tvec    = i64_3;
    using RTree   = RadixTree<Tmorton, Tvec>;
    using CLBVH   = shamtree::CompressedLeafBVH<Tmorton, Tvec, 3>;

    /// A set of AMR blocks, block i spans [min[i], max[i]]
    struct BlockSet {
        std::vector<Tvec> min;
        std::vector<Tvec> max;
    };

    /// A neighbour query: block a looks for blocks overlapping (with a non null volume)
    /// [min[a] + lo, max[a] + hi]
    struct NeighQuery {
        Tvec lo;
        Tvec hi;
        bool exclude_self;
    };

    /// Neighbour lists in CSR form (per block count, concatenated lists)
    struct NeighLists {
        std::vector<u32> counts;
        std::vector<u32> list;
    };

    /**
     * @brief Make a non uniform AMR block set
     *
     * A 5x3x4 base grid of blocks of side 16 starting at a negative origin, where every block with
     * (i+j+k) % 3 == 0 is refined into 8 blocks of side 8, and the first child of the first base
     * block is refined once more into 8 blocks of side 4. The blocks are then shuffled with a
     * fixed seed so that the morton sort is not the identity.
     */
    BlockSet make_amr_blocks() {
        BlockSet ret;

        auto push_refined = [&](Tvec lo, i64 side, u32 levels, auto &&self) -> void {
            if (levels == 0) {
                ret.min.push_back(lo);
                ret.max.push_back(lo + Tvec{side, side, side});
                return;
            }
            i64 h = side / 2;
            for (u32 c = 0; c < 8; c++) {
                Tvec off{(c & 1) ? h : 0, (c & 2) ? h : 0, (c & 4) ? h : 0};
                // only the first child goes one level deeper
                self(lo + off, h, (c == 0) ? levels - 1 : 0, self);
            }
        };

        const Tvec origin{-40, 16, -8};
        const i64 side = 16;

        for (i64 i = 0; i < 5; i++) {
            for (i64 j = 0; j < 3; j++) {
                for (i64 k = 0; k < 4; k++) {
                    Tvec lo = origin + Tvec{i, j, k} * side;
                    if (i == 0 && j == 0 && k == 0) {
                        push_refined(lo, side, 2, push_refined);
                    } else if ((i + j + k) % 3 == 0) {
                        push_refined(lo, side, 1, push_refined);
                    } else {
                        push_refined(lo, side, 0, push_refined);
                    }
                }
            }
        }

        std::vector<u32> perm(ret.min.size());
        std::iota(perm.begin(), perm.end(), 0);
        std::mt19937 eng(0x5eed);
        std::shuffle(perm.begin(), perm.end(), eng);

        BlockSet shuffled;
        for (u32 p : perm) {
            shuffled.min.push_back(ret.min[p]);
            shuffled.max.push_back(ret.max[p]);
        }
        return shuffled;
    }

    /// Same bounding box as the Ramses NodeBuildCLBVH node (extent rounded up to a power of 2)
    shammath::AABB<Tvec> get_tree_box(const BlockSet &blocks) {
        Tvec bmin = blocks.min[0];
        Tvec bmax = blocks.max[0];
        for (u32 i = 0; i < blocks.min.size(); i++) {
            bmin = sham::min(bmin, blocks.min[i]);
            bmax = sham::max(bmax, blocks.max[i]);
        }

        Tvec diff = bmax - bmin;
        diff.x()  = shambase::roundup_pow2(diff.x());
        diff.y()  = shambase::roundup_pow2(diff.y());
        diff.z()  = shambase::roundup_pow2(diff.z());

        return {bmin, bmin + diff};
    }

    /// Flatten a list of vectors to compare them with REQUIRE_EQUAL
    std::vector<i64> flatten(const std::vector<Tvec> &v) {
        std::vector<i64> ret;
        ret.reserve(v.size() * 3);
        for (const Tvec &e : v) {
            ret.push_back(e.x());
            ret.push_back(e.y());
            ret.push_back(e.z());
        }
        return ret;
    }

    template<class T>
    std::vector<T> sycl_buf_to_vec(sycl::buffer<T> &buf, u32 len) {
        sycl::host_accessor acc{buf, sycl::read_only};
        std::vector<T> ret(len);
        for (u32 i = 0; i < len; i++) {
            ret[i] = acc[i];
        }
        return ret;
    }

    /**
     * @brief Set the legacy tree cell AABBs to the union of the block ranges they contain
     *
     * Host side equivalent of `__internal_correct_tree_bb` in the former Ramses `NodeBuildTrees`
     * and of `AMRTree::correct_bounding_box` in Zeus: leaf AABB = union of its blocks `[min, max]`
     * (starting from the empty box [max_val, min_val], which an empty leaf keeps), internal
     * cells = union of their children.
     */
    void correct_legacy_tree_bb(RTree &tree, const BlockSet &blocks) {
        u32 internal_cell_count = tree.tree_struct.internal_cell_count;
        u32 leaf_count          = tree.tree_reduced_morton_codes.tree_leaf_count;
        u32 tot_count           = internal_cell_count + leaf_count;

        std::vector<u32> particle_index_map = sycl_buf_to_vec(
            shambase::get_check_ref(tree.tree_morton_codes.buf_particle_index_map),
            u32(blocks.min.size()));
        std::vector<u32> reduc_index_map = sycl_buf_to_vec(
            shambase::get_check_ref(tree.tree_reduced_morton_codes.buf_reduc_index_map),
            leaf_count + 1);

        std::vector<u32> lchild_id = sycl_buf_to_vec(
            shambase::get_check_ref(tree.tree_struct.buf_lchild_id), internal_cell_count);
        std::vector<u32> rchild_id = sycl_buf_to_vec(
            shambase::get_check_ref(tree.tree_struct.buf_rchild_id), internal_cell_count);
        std::vector<u8> lchild_flag = sycl_buf_to_vec(
            shambase::get_check_ref(tree.tree_struct.buf_lchild_flag), internal_cell_count);
        std::vector<u8> rchild_flag = sycl_buf_to_vec(
            shambase::get_check_ref(tree.tree_struct.buf_rchild_flag), internal_cell_count);

        std::vector<Tvec> cell_min(tot_count);
        std::vector<Tvec> cell_max(tot_count);

        for (u32 leaf_id = 0; leaf_id < leaf_count; leaf_id++) {
            Tvec min = shambase::VectorProperties<Tvec>::get_max();
            Tvec max = shambase::VectorProperties<Tvec>::get_min();
            // an inverted range (empty second leaf of the one cell mode) has no object
            for (u32 s = reduc_index_map[leaf_id]; s < reduc_index_map[leaf_id + 1]; s++) {
                u32 block_id = particle_index_map[s];
                min          = sham::min(min, blocks.min[block_id]);
                max          = sham::max(max, blocks.max[block_id]);
            }
            cell_min[internal_cell_count + leaf_id] = min;
            cell_max[internal_cell_count + leaf_id] = max;
        }

        auto fill_internal = [&](u32 id, auto &&self) -> void {
            if (id >= internal_cell_count) {
                return;
            }
            u32 lid = lchild_id[id] + internal_cell_count * lchild_flag[id];
            u32 rid = rchild_id[id] + internal_cell_count * rchild_flag[id];
            self(lid, self);
            self(rid, self);
            cell_min[id] = sham::min(cell_min[lid], cell_min[rid]);
            cell_max[id] = sham::max(cell_max[lid], cell_max[rid]);
        };
        fill_internal(0, fill_internal);

        sycl::host_accessor acc_min{
            shambase::get_check_ref(tree.tree_cell_ranges.buf_pos_min_cell_flt), sycl::write_only};
        sycl::host_accessor acc_max{
            shambase::get_check_ref(tree.tree_cell_ranges.buf_pos_max_cell_flt), sycl::write_only};
        for (u32 i = 0; i < tot_count; i++) {
            acc_min[i] = cell_min[i];
            acc_max[i] = cell_max[i];
        }
    }

    /// Build the legacy tree the way the former Ramses NodeBuildTrees node did
    RTree build_legacy_tree(
        const BlockSet &blocks,
        sham::DeviceBuffer<Tvec> &block_min,
        const shammath::AABB<Tvec> &box) {
        auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

        RTree tree(dev_sched, {box.lower, box.upper}, block_min, u32(blocks.min.size()), 0);
        tree.compute_cell_ibounding_box(shamsys::instance::get_compute_queue());
        tree.convert_bounding_box(shamsys::instance::get_compute_queue());
        correct_legacy_tree_bb(tree, blocks);
        return tree;
    }

    /// Host prefix sum of the counts (CSR offsets)
    std::vector<u32> exclusive_scan(const std::vector<u32> &counts) {
        std::vector<u32> offsets(counts.size() + 1, 0);
        for (u32 i = 0; i < counts.size(); i++) {
            offsets[i + 1] = offsets[i] + counts[i];
        }
        return offsets;
    }

    /// Neighbour lists using the legacy ObjectIterator (same traversal as FindBlockNeigh)
    NeighLists neigh_legacy(
        const RTree &tree,
        sham::DeviceBuffer<Tvec> &block_min,
        sham::DeviceBuffer<Tvec> &block_max,
        NeighQuery query) {

        sycl::queue &q = shamsys::instance::get_compute_queue();
        u32 obj_cnt    = u32(block_min.get_size());

        sycl::buffer<Tvec> buf_min = block_min.copy_to_sycl_buffer();
        sycl::buffer<Tvec> buf_max = block_max.copy_to_sycl_buffer();

        // the same kernel runs twice, first to count then to write the neighbours
        auto run = [&](sycl::buffer<u32> &offsets, sycl::buffer<u32> &out, bool write) {
            q.submit([&](sycl::handler &cgh) {
                shamrock::tree::ObjectIterator<Tmorton, Tvec> it(tree, cgh);
                sycl::accessor acc_min{buf_min, cgh, sycl::read_only};
                sycl::accessor acc_max{buf_max, cgh, sycl::read_only};
                sycl::accessor acc_offsets{offsets, cgh, sycl::read_only};
                sycl::accessor acc_out{out, cgh, sycl::read_write};

                shambase::parallel_for(cgh, obj_cnt, "legacy neigh", [=](u64 gid) {
                    u32 id_a = u32(gid);
                    shammath::AABB<Tvec> check{acc_min[id_a] + query.lo, acc_max[id_a] + query.hi};

                    u32 cnt = (write) ? acc_offsets[id_a] : 0;
                    it.rtree_for(
                        [&](u32, Tvec bmin, Tvec bmax) -> bool {
                            return shammath::AABB<Tvec>{bmin, bmax}
                                .get_intersect(check)
                                .is_volume_not_null();
                        },
                        [&](u32 id_b) {
                            bool interact = shammath::AABB<Tvec>{acc_min[id_b], acc_max[id_b]}
                                                .get_intersect(check)
                                                .is_volume_not_null()
                                            && !(query.exclude_self && id_b == id_a);
                            if (interact) {
                                if (write) {
                                    acc_out[cnt] = id_b;
                                }
                                cnt++;
                            }
                        });
                    if (!write) {
                        acc_out[id_a] = cnt;
                    }
                });
            });
        };

        NeighLists ret;

        {
            sycl::buffer<u32> dummy_offsets(1);
            sycl::buffer<u32> counts(obj_cnt);
            run(dummy_offsets, counts, false);
            ret.counts = sycl_buf_to_vec(counts, obj_cnt);
        }

        std::vector<u32> offsets = exclusive_scan(ret.counts);
        u32 total                = offsets.back();

        sycl::buffer<u32> buf_offsets(offsets.data(), offsets.size());
        sycl::buffer<u32> buf_list(std::max<u32>(total, 1));
        run(buf_offsets, buf_list, true);
        ret.list = sycl_buf_to_vec(buf_list, total);

        return ret;
    }

    /// Neighbour lists using the CLBVH object iterator
    NeighLists neigh_clbvh(
        const CLBVH &bvh,
        sham::DeviceBuffer<Tvec> &block_min,
        sham::DeviceBuffer<Tvec> &block_max,
        NeighQuery query) {

        auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();
        auto &q        = dev_sched->get_queue();
        u32 obj_cnt    = u32(block_min.get_size());

        auto obj_it = bvh.get_object_iterator();

        auto for_each_neigh =
            [query](
                u32 id_a, const auto &it, const Tvec *bmin_ptr, const Tvec *bmax_ptr, auto &&fct) {
                shammath::AABB<Tvec> check{bmin_ptr[id_a] + query.lo, bmax_ptr[id_a] + query.hi};
                it.rtree_for(
                    [&](u32, shammath::AABB<Tvec> node_aabb) -> bool {
                        return node_aabb.get_intersect(check).is_volume_not_null();
                    },
                    [&](u32 id_b) {
                        bool interact = shammath::AABB<Tvec>{bmin_ptr[id_b], bmax_ptr[id_b]}
                                            .get_intersect(check)
                                            .is_volume_not_null()
                                        && !(query.exclude_self && id_b == id_a);
                        if (interact) {
                            fct(id_b);
                        }
                    });
            };

        NeighLists ret;

        sham::DeviceBuffer<u32> counts(obj_cnt, dev_sched);
        sham::kernel_call(
            q,
            sham::MultiRef{obj_it, block_min, block_max},
            sham::MultiRef{counts},
            obj_cnt,
            [for_each_neigh](
                u32 id_a, auto it, const Tvec *bmin_ptr, const Tvec *bmax_ptr, u32 *cnt_ptr) {
                u32 cnt = 0;
                for_each_neigh(id_a, it, bmin_ptr, bmax_ptr, [&](u32) {
                    cnt++;
                });
                cnt_ptr[id_a] = cnt;
            });
        ret.counts = counts.copy_to_stdvec();

        std::vector<u32> offsets = exclusive_scan(ret.counts);
        u32 total                = offsets.back();

        sham::DeviceBuffer<u32> buf_offsets(offsets.size(), dev_sched);
        buf_offsets.copy_from_stdvec(offsets);
        sham::DeviceBuffer<u32> buf_list(std::max<u32>(total, 1), dev_sched);

        sham::kernel_call(
            q,
            sham::MultiRef{obj_it, block_min, block_max, buf_offsets},
            sham::MultiRef{buf_list},
            obj_cnt,
            [for_each_neigh](
                u32 id_a,
                auto it,
                const Tvec *bmin_ptr,
                const Tvec *bmax_ptr,
                const u32 *offsets_ptr,
                u32 *list_ptr) {
                u32 next = offsets_ptr[id_a];
                for_each_neigh(id_a, it, bmin_ptr, bmax_ptr, [&](u32 id_b) {
                    list_ptr[next] = id_b;
                    next++;
                });
            });

        ret.list = buf_list.copy_to_stdvec();
        ret.list.resize(total);

        return ret;
    }

    /// Brute force neighbour lists, sorted per block
    NeighLists neigh_brute_force(const BlockSet &blocks, NeighQuery query) {
        NeighLists ret;
        u32 obj_cnt = u32(blocks.min.size());
        for (u32 a = 0; a < obj_cnt; a++) {
            shammath::AABB<Tvec> check{blocks.min[a] + query.lo, blocks.max[a] + query.hi};
            u32 cnt = 0;
            for (u32 b = 0; b < obj_cnt; b++) {
                bool interact = shammath::AABB<Tvec>{blocks.min[b], blocks.max[b]}
                                    .get_intersect(check)
                                    .is_volume_not_null()
                                && !(query.exclude_self && a == b);
                if (interact) {
                    ret.list.push_back(b);
                    cnt++;
                }
            }
            ret.counts.push_back(cnt);
        }
        return ret;
    }

    /// The 6 face directions of FindBlockNeigh, plus a wider overlap query including self
    std::vector<NeighQuery> get_queries() {
        std::vector<NeighQuery> ret;
        const std::array<Tvec, 6> dirs{
            Tvec{1, 0, 0},
            Tvec{-1, 0, 0},
            Tvec{0, 1, 0},
            Tvec{0, -1, 0},
            Tvec{0, 0, 1},
            Tvec{0, 0, -1},
        };
        for (const Tvec &d : dirs) {
            ret.push_back({d, d, true});
        }
        ret.push_back({Tvec{-3, -3, -3}, Tvec{3, 3, 3}, false});
        return ret;
    }

    /// Build both trees on `blocks` and compare cell AABBs and neighbour lists
    void compare_legacy_and_clbvh(const BlockSet &blocks) {
        auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();
        u32 obj_cnt    = u32(blocks.min.size());

        sham::DeviceBuffer<Tvec> block_min(obj_cnt, dev_sched);
        sham::DeviceBuffer<Tvec> block_max(obj_cnt, dev_sched);
        block_min.copy_from_stdvec(blocks.min);
        block_max.copy_from_stdvec(blocks.max);

        shammath::AABB<Tvec> box = get_tree_box(blocks);

        RTree legacy = build_legacy_tree(blocks, block_min, box);

        CLBVH bvh = CLBVH::make_empty(dev_sched);
        bvh.rebuild_from_position_range(block_min, block_max, box, 0);

        u32 legacy_internal = legacy.tree_struct.internal_cell_count;
        u32 legacy_leaf     = legacy.tree_reduced_morton_codes.tree_leaf_count;

        std::vector<Tvec> legacy_aabb_min = sycl_buf_to_vec(
            shambase::get_check_ref(legacy.tree_cell_ranges.buf_pos_min_cell_flt),
            legacy_internal + legacy_leaf);
        std::vector<Tvec> legacy_aabb_max = sycl_buf_to_vec(
            shambase::get_check_ref(legacy.tree_cell_ranges.buf_pos_max_cell_flt),
            legacy_internal + legacy_leaf);

        std::vector<Tvec> clbvh_aabb_min = bvh.aabbs.buf_aabb_min.copy_to_stdvec();
        std::vector<Tvec> clbvh_aabb_max = bvh.aabbs.buf_aabb_max.copy_to_stdvec();

        if (obj_cnt == 1) {
            // the legacy tree is in one cell mode (1 internal cell, 1 leaf + 1 empty leaf)
            // while the CLBVH root is a leaf, so only the root boxes can be compared
            REQUIRE(legacy.tree_struct.one_cell_mode);
            REQUIRE(bvh.is_root_leaf());
            REQUIRE_EQUAL(bvh.get_total_cell_count(), 1);
            REQUIRE_EQUAL(flatten({clbvh_aabb_min[0]}), flatten({legacy_aabb_min[0]}));
            REQUIRE_EQUAL(flatten({clbvh_aabb_max[0]}), flatten({legacy_aabb_max[0]}));
            REQUIRE_EQUAL(flatten({clbvh_aabb_min[0]}), flatten({blocks.min[0]}));
            REQUIRE_EQUAL(flatten({clbvh_aabb_max[0]}), flatten({blocks.max[0]}));
        } else {
            // same morton codes and same Karras build => same tree layout
            REQUIRE_EQUAL(bvh.get_internal_cell_count(), legacy_internal);
            REQUIRE_EQUAL(bvh.get_leaf_cell_count(), legacy_leaf);

            REQUIRE_EQUAL(
                bvh.structure.buf_lchild_id.copy_to_stdvec(),
                sycl_buf_to_vec(
                    shambase::get_check_ref(legacy.tree_struct.buf_lchild_id), legacy_internal));
            REQUIRE_EQUAL(
                bvh.structure.buf_rchild_id.copy_to_stdvec(),
                sycl_buf_to_vec(
                    shambase::get_check_ref(legacy.tree_struct.buf_rchild_id), legacy_internal));
            REQUIRE_EQUAL(
                bvh.structure.buf_lchild_flag.copy_to_stdvec(),
                sycl_buf_to_vec(
                    shambase::get_check_ref(legacy.tree_struct.buf_lchild_flag), legacy_internal));
            REQUIRE_EQUAL(
                bvh.structure.buf_rchild_flag.copy_to_stdvec(),
                sycl_buf_to_vec(
                    shambase::get_check_ref(legacy.tree_struct.buf_rchild_flag), legacy_internal));

            // cell AABBs (internal cells then leaves, same indexing in both trees)
            REQUIRE_EQUAL(flatten(clbvh_aabb_min), flatten(legacy_aabb_min));
            REQUIRE_EQUAL(flatten(clbvh_aabb_max), flatten(legacy_aabb_max));
        }

        for (const NeighQuery &query : get_queries()) {
            NeighLists ref    = neigh_brute_force(blocks, query);
            NeighLists old_nl = neigh_legacy(legacy, block_min, block_max, query);
            NeighLists new_nl = neigh_clbvh(bvh, block_min, block_max, query);

            using shamtree::test_utils::sort_segments;

            // the legacy reference itself is right
            REQUIRE_EQUAL(old_nl.counts, ref.counts);
            REQUIRE_EQUAL(sort_segments(old_nl.list, old_nl.counts), ref.list);

            // same neighbour sets
            REQUIRE_EQUAL(new_nl.counts, old_nl.counts);
            REQUIRE_EQUAL(
                sort_segments(new_nl.list, new_nl.counts),
                sort_segments(old_nl.list, old_nl.counts));

            // block_min values are distinct, so there is no morton tie and both trees walk the
            // same DFS order: the lists match before canonicalisation too. Ramses flux summation
            // order follows this order, so this is what keeps its outputs bitwise identical.
            REQUIRE_EQUAL(new_nl.list, old_nl.list);
        }
    }

} // namespace

NEW_TEST(Unittest, "shamtree/CLBVH(amr-blocks)/vs-legacy-RadixTree", 1) {
    BlockSet blocks = make_amr_blocks();
    REQUIRE(blocks.min.size() > 64);
    compare_legacy_and_clbvh(blocks);
}

NEW_TEST(Unittest, "shamtree/CLBVH(amr-blocks)/vs-legacy-RadixTree(single-block)", 1) {
    BlockSet blocks;
    blocks.min.push_back(Tvec{-8, 4, 0});
    blocks.max.push_back(Tvec{0, 12, 8});
    compare_legacy_and_clbvh(blocks);
}
