// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file AMRTree.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shammodels/zeus/modules/AMRTree.hpp"
#include "shambackends/kernel_call.hpp"

template<class Tvec, class TgridVec>
void shammodels::zeus::modules::AMRTree<Tvec, TgridVec>::build_trees_clbvh() {

    StackEntry stack_loc{};

    using MergedPDat = shambase::DistributedData<shamrock::MergedPatchData>;
    using CLBVH      = typename Storage::CLBVH;

    MergedPDat &mpdat = storage.merged_patchdata_ghost.get();

    u32 reduc_level = 0;

    auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

    shambase::DistributedData<CLBVH> trees
        = mpdat.map<CLBVH>([&](u64 id, shamrock::MergedPatchData &merged) {
              shamlog_debug_ln("AMR", "compute CLBVH for merged patch", id);

              CLBVH tree = CLBVH::make_empty(dev_sched);

              auto &field_min = merged.pdat.get_field<TgridVec>(0);
              auto &field_max = merged.pdat.get_field<TgridVec>(1);

              u32 obj_cnt = field_min.get_obj_cnt();

              // CLBVH cannot be built on 0 objects, keep the empty tree in that case
              if (obj_cnt == 0) {
                  return tree;
              }

              TgridVec bmin = field_min.compute_min();
              TgridVec bmax = field_max.compute_max();

              TgridVec diff = bmax - bmin;
              diff.x()      = shambase::roundup_pow2(diff.x());
              diff.y()      = shambase::roundup_pow2(diff.y());
              diff.z()      = shambase::roundup_pow2(diff.z());
              bmax          = bmin + diff;

              tree.rebuild_from_position_range(
                  field_min.get_buf(),
                  field_max.get_buf(),
                  obj_cnt,
                  shammath::AABB<TgridVec>{bmin, bmax},
                  reduc_level);

              return tree;
          });

    storage.trees_clbvh.set(std::move(trees));
}

template<class Tvec, class TgridVec>
void shammodels::zeus::modules::AMRTree<Tvec, TgridVec>::build_neigh_cache() {

    using MergedPDat = shamrock::MergedPatchData;
    using CLBVH      = typename Storage::CLBVH;

    shambase::Timer time_neigh;
    time_neigh.start();

    StackEntry stack_loc{};

    // do cache
    storage.neighbors_cache.set(shamrock::tree::ObjectCacheHandler(u64(10e9), [&](u64 patch_id) {
        shamlog_debug_ln("BasicSPH", "build particle cache id =", patch_id);

        NamedStackEntry cache_build_stack_loc{"build cache"};

        MergedPDat &mfield = storage.merged_patchdata_ghost.get().get(patch_id);

        sham::DeviceBuffer<TgridVec> &buf_cell_min = mfield.pdat.get_field_buf_ref<TgridVec>(0);
        sham::DeviceBuffer<TgridVec> &buf_cell_max = mfield.pdat.get_field_buf_ref<TgridVec>(1);

        CLBVH &tree = storage.trees_clbvh.get().get(patch_id);
        auto obj_it = tree.get_object_iterator();

        u32 obj_cnt = mfield.total_elements;

        NamedStackEntry stack_loc1{"init cache"};

        using namespace shamrock;

        sham::DeviceBuffer<u32> neigh_count(
            obj_cnt, shamsys::instance::get_compute_scheduler_ptr());

        shamlog_debug_sycl_ln("Cache", "generate cache for N=", obj_cnt);

        sham::DeviceQueue &q = shamsys::instance::get_compute_scheduler().get_queue();

        sham::kernel_call(
            q,
            sham::MultiRef{buf_cell_min, buf_cell_max, obj_it},
            sham::MultiRef{neigh_count},
            obj_cnt,
            [](u32 id_a,
               const TgridVec *__restrict cell_min,
               const TgridVec *__restrict cell_max,
               auto cell_looper,
               u32 *__restrict neigh_cnt) {
                shammath::AABB<TgridVec> cell_aabb{cell_min[id_a], cell_max[id_a]};

                u32 cnt = 0;

                cell_looper.rtree_for(
                    [&](u32 node_id, shammath::AABB<TgridVec> node_aabb) -> bool {
                        return node_aabb.get_intersect(cell_aabb).is_surface_or_volume();
                    },
                    [&](u32 id_b) {
                        bool no_interact = !shammath::AABB<TgridVec>{cell_min[id_b], cell_max[id_b]}
                                                .get_intersect(cell_aabb)
                                                .is_surface();

                        cnt += (no_interact) ? 0 : 1;
                    });

                neigh_cnt[id_a] = cnt;
            });

        tree::ObjectCache pcache = tree::prepare_object_cache(std::move(neigh_count), obj_cnt);

        NamedStackEntry stack_loc2{"fill cache"};

        sham::kernel_call(
            q,
            sham::MultiRef{buf_cell_min, buf_cell_max, pcache.scanned_cnt, obj_it},
            sham::MultiRef{pcache.index_neigh_map},
            obj_cnt,
            [](u32 id_a,
               const TgridVec *__restrict cell_min,
               const TgridVec *__restrict cell_max,
               const u32 *__restrict scanned_neigh_cnt,
               auto cell_looper,
               u32 *__restrict neigh) {
                shammath::AABB<TgridVec> cell_aabb{cell_min[id_a], cell_max[id_a]};

                u32 cnt = scanned_neigh_cnt[id_a];

                cell_looper.rtree_for(
                    [&](u32 node_id, shammath::AABB<TgridVec> node_aabb) -> bool {
                        return node_aabb.get_intersect(cell_aabb).is_surface_or_volume();
                    },
                    [&](u32 id_b) {
                        bool no_interact = !shammath::AABB<TgridVec>{cell_min[id_b], cell_max[id_b]}
                                                .get_intersect(cell_aabb)
                                                .is_surface();

                        if (!no_interact) {
                            neigh[cnt] = id_b;
                        }
                        cnt += (no_interact) ? 0 : 1;
                    });
            });

        return pcache;
    }));

    using namespace shamrock::patch;
    scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
        storage.neighbors_cache.get().preload(cur_p.id_patch);
    });

    time_neigh.stop();
    storage.timings_details.neighbors += time_neigh.elapsed_sec();
}

template class shammodels::zeus::modules::AMRTree<f64_3, i64_3>;
