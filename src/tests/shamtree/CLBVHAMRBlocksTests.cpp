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
 * @brief Check CompressedLeafBVH<u64, i64_3, 3> built on integer AMR blocks, as used by the Ramses
 * and Zeus solvers.
 *
 * The tree is built with `CompressedLeafBVH::rebuild_from_position_range`, then traversed like the
 * Ramses `FindBlockNeigh` node (one query per face direction). The resulting neighbour lists are
 * compared to a brute force search.
 */

#include "shambase/integer.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/kernel_call.hpp"
#include "shambackends/math.hpp"
#include "shammath/AABB.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamtest/shamtest.hpp"
#include "shamtree/CLBVHObjectIterator.hpp"
#include "shamtree/CompressedLeafBVH.hpp"
#include "tests/shamtree/tie_order_utils.hpp"
#include <algorithm>
#include <array>
#include <numeric>
#include <random>
#include <vector>

namespace {

    using Tmorton = u64;
    using Tvec    = i64_3;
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

    /// Host prefix sum of the counts (CSR offsets)
    std::vector<u32> exclusive_scan(const std::vector<u32> &counts) {
        std::vector<u32> offsets(counts.size() + 1, 0);
        for (u32 i = 0; i < counts.size(); i++) {
            offsets[i + 1] = offsets[i] + counts[i];
        }
        return offsets;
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

    /// Build the tree on `blocks` and compare its neighbour lists to the brute force ones
    void check_clbvh(const BlockSet &blocks) {
        auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();
        u32 obj_cnt    = u32(blocks.min.size());

        sham::DeviceBuffer<Tvec> block_min(obj_cnt, dev_sched);
        sham::DeviceBuffer<Tvec> block_max(obj_cnt, dev_sched);
        block_min.copy_from_stdvec(blocks.min);
        block_max.copy_from_stdvec(blocks.max);

        CLBVH bvh = CLBVH::make_empty(dev_sched);
        bvh.rebuild_from_position_range(block_min, block_max, get_tree_box(blocks), 0);

        if (obj_cnt == 1) {
            std::vector<Tvec> clbvh_aabb_min = bvh.aabbs.buf_aabb_min.copy_to_stdvec();
            std::vector<Tvec> clbvh_aabb_max = bvh.aabbs.buf_aabb_max.copy_to_stdvec();

            REQUIRE(bvh.is_root_leaf());
            REQUIRE_EQUAL(bvh.get_total_cell_count(), 1);
            REQUIRE_EQUAL(flatten({clbvh_aabb_min[0]}), flatten({blocks.min[0]}));
            REQUIRE_EQUAL(flatten({clbvh_aabb_max[0]}), flatten({blocks.max[0]}));
        }

        for (const NeighQuery &query : get_queries()) {
            NeighLists ref = neigh_brute_force(blocks, query);
            NeighLists res = neigh_clbvh(bvh, block_min, block_max, query);

            using shamtree::test_utils::sort_segments;

            REQUIRE_EQUAL(res.counts, ref.counts);
            REQUIRE_EQUAL(sort_segments(res.list, res.counts), ref.list);
        }
    }

} // namespace

NEW_TEST(Unittest, "shamtree/CLBVH(amr-blocks)", 1) {
    BlockSet blocks = make_amr_blocks();
    REQUIRE(blocks.min.size() > 64);
    check_clbvh(blocks);
}

NEW_TEST(Unittest, "shamtree/CLBVH(amr-blocks)(single-block)", 1) {
    BlockSet blocks;
    blocks.min.push_back(Tvec{-8, 4, 0});
    blocks.max.push_back(Tvec{0, 12, 8});
    check_clbvh(blocks);
}
