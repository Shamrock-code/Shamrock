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
 * @file ObjectCache.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Per-object neighbour cache (CSR layout) and its device iterator
 */

#include "shambase/logs/loglevels.hpp"
#include "shamalgs/numeric.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/EventList.hpp"
#include "shambackends/sycl.hpp"
#include "shamsys/NodeInstance.hpp"
#include <vector>

namespace shamrock::tree {

    struct HostObjectCache {
        std::vector<u32> cnt_neigh;
        std::vector<u32> scanned_cnt;
        u32 sum_neigh_cnt;
        std::vector<u32> index_neigh_map;

        inline u64 get_memsize() {
            return (cnt_neigh.size() + scanned_cnt.size() + index_neigh_map.size() + 1)
                   * sizeof(u32);
        }
    };

    struct ObjectCache {
        sham::DeviceBuffer<u32> cnt_neigh;
        sham::DeviceBuffer<u32> scanned_cnt;
        u32 sum_neigh_cnt;
        sham::DeviceBuffer<u32> index_neigh_map;

        inline u64 get_memsize() {
            return cnt_neigh.get_mem_usage() + scanned_cnt.get_mem_usage()
                   + index_neigh_map.get_mem_usage() + sizeof(u32);
        }

        inline HostObjectCache copy_to_host() {
            return HostObjectCache{
                .cnt_neigh       = cnt_neigh.copy_to_stdvec(),
                .scanned_cnt     = scanned_cnt.copy_to_stdvec(),
                .sum_neigh_cnt   = sum_neigh_cnt,
                .index_neigh_map = index_neigh_map.copy_to_stdvec(),
            };
        }

        inline static ObjectCache build_from_host(HostObjectCache &cache) {
            sham::DeviceBuffer<u32> cnt_neigh(
                cache.cnt_neigh.size(), shamsys::instance::get_compute_scheduler_ptr());
            sham::DeviceBuffer<u32> scanned_cnt(
                cache.scanned_cnt.size(), shamsys::instance::get_compute_scheduler_ptr());
            u32 sum_neigh_cnt = cache.sum_neigh_cnt;
            sham::DeviceBuffer<u32> index_neigh_map(
                cache.index_neigh_map.size(), shamsys::instance::get_compute_scheduler_ptr());

            cnt_neigh.copy_from_stdvec(cache.cnt_neigh);
            scanned_cnt.copy_from_stdvec(cache.scanned_cnt);
            index_neigh_map.copy_from_stdvec(cache.index_neigh_map);

            return ObjectCache{
                .cnt_neigh       = std::move(cnt_neigh),
                .scanned_cnt     = std::move(scanned_cnt),
                .sum_neigh_cnt   = sum_neigh_cnt,
                .index_neigh_map = std::move(index_neigh_map),
            };
        }

        struct ptrs_read {
            const u32 *cnt_neigh;
            const u32 *scanned_cnt;
            const u32 *index_neigh_map;
        };

        struct ptrs {
            u32 *cnt_neigh;
            u32 *scanned_cnt;
            u32 *index_neigh_map;
        };

        ptrs_read get_read_access(sham::EventList &depends_list) const {
            return ptrs_read{
                .cnt_neigh       = cnt_neigh.get_read_access(depends_list),
                .scanned_cnt     = scanned_cnt.get_read_access(depends_list),
                .index_neigh_map = index_neigh_map.get_read_access(depends_list),
            };
        }

        ptrs get_write_access(sham::EventList &depends_list) {
            return ptrs{
                .cnt_neigh       = cnt_neigh.get_write_access(depends_list),
                .scanned_cnt     = scanned_cnt.get_write_access(depends_list),
                .index_neigh_map = index_neigh_map.get_write_access(depends_list),
            };
        }
        void complete_event_state(sycl::event &e) const {
            cnt_neigh.complete_event_state(e);
            scanned_cnt.complete_event_state(e);
            index_neigh_map.complete_event_state(e);
        }

        void complete_event_state(sham::EventList &resulting_events) const {
            cnt_neigh.complete_event_state(resulting_events);
            scanned_cnt.complete_event_state(resulting_events);
            index_neigh_map.complete_event_state(resulting_events);
        }
    };

    inline ObjectCache prepare_object_cache(sham::DeviceBuffer<u32> &&counts, u32 obj_cnt) {

        shamlog_debug_sycl_ln("Cache", " reading last value ...");
        u32 neigh_last_val = counts.get_val_at_idx(obj_cnt - 1);

        shamlog_debug_sycl_ln("Cache", " last value =", neigh_last_val);

        sham::DeviceBuffer<u32> neigh_scanned_vals = shamalgs::numeric::scan_exclusive(
            shamsys::instance::get_compute_scheduler_ptr(), counts, obj_cnt);

        u32 neigh_sum = neigh_last_val + neigh_scanned_vals.get_val_at_idx(obj_cnt - 1);

        shamlog_debug_sycl_ln("Cache", " cache for N=", obj_cnt, "size() =", neigh_sum);

        sham::DeviceBuffer<u32> particle_neigh_map(
            neigh_sum, shamsys::instance::get_compute_scheduler_ptr());

        tree::ObjectCache pcache{
            .cnt_neigh       = std::move(counts),
            .scanned_cnt     = std::move(neigh_scanned_vals),
            .sum_neigh_cnt   = neigh_sum,
            .index_neigh_map = std::move(particle_neigh_map)};

        return pcache;
    }

    class ObjectCacheIterator {

        const u32 *neigh_cnt;
        const u32 *table_neigh_offset;
        const u32 *table_neigh;

        public:
        // clang-format off
        ObjectCacheIterator(const ObjectCache::ptrs_read & cache):
            neigh_cnt          {cache.cnt_neigh       },
            table_neigh_offset {cache.scanned_cnt     },
            table_neigh        {cache.index_neigh_map }
        {}
        // clang-format on

        template<class Functor_iter>
        inline void for_each_object(u32 idx, Functor_iter &&func_it) const {

            u32 cnt          = neigh_cnt[idx];
            u32 offset_start = table_neigh_offset[idx];
            u32 last_idx     = offset_start + cnt;

            for (u32 i = offset_start; i < last_idx; i++) {
                func_it(table_neigh[i]);
            }
        }

        template<class Functor_iter>
        inline void for_each_object_with_id(u32 idx, Functor_iter &&func_it) const {

            u32 cnt          = neigh_cnt[idx];
            u32 offset_start = table_neigh_offset[idx];
            u32 last_idx     = offset_start + cnt;

            for (u32 i = offset_start; i < last_idx; i++) {
                func_it(table_neigh[i], i);
            }
        }
    };

} // namespace shamrock::tree
