// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file NodeBuildCLBVH.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambase/exception.hpp"
#include "shambase/integer.hpp"
#include "shambase/string.hpp"
#include "sham/format/format.hpp"
#include "shammath/AABB.hpp"
#include "shammodels/ramses/modules/NodeBuildCLBVH.hpp"
#include "shamsys/NodeInstance.hpp"

namespace shammodels::basegodunov::modules {

    template<class Umorton, class TgridVec>
    void NodeBuildCLBVH<Umorton, TgridVec>::_impl_evaluate_internal() {
        __shamrock_stack_entry();
        auto edges = get_edges();

        auto &block_min = edges.block_min;
        auto &block_max = edges.block_max;

        const shambase::DistributedData<u32> &indexes_dd = edges.sizes.indexes;

        auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

        shambase::DistributedData<RTree> trees
            = indexes_dd.template map<RTree>([&](u64 id, auto &) {
                  shamlog_debug_ln("AMR", "compute CLBVH for merged patch", id);

                  auto &field_min = block_min.get_field(id);
                  auto &field_max = block_max.get_field(id);

                  u32 obj_cnt = field_min.get_obj_cnt();

                  // same as the legacy NodeBuildTrees: a merged patch without blocks has no
                  // valid bounding box, and the CLBVH cannot be built on 0 objects
                  if (obj_cnt == 0) {
                      throw shambase::make_except_with_loc<std::invalid_argument>(sham::format(
                          "merged patch {} has no AMR block, cannot build its CLBVH", id));
                  }

                  // same box as the legacy NodeBuildTrees: block range, extent rounded up to
                  // a power of 2 on each axis
                  TgridVec bmin = field_min.compute_min();
                  TgridVec bmax = field_max.compute_max();

                  TgridVec diff = bmax - bmin;
                  diff.x()      = shambase::roundup_pow2(diff.x());
                  diff.y()      = shambase::roundup_pow2(diff.y());
                  diff.z()      = shambase::roundup_pow2(diff.z());
                  bmax          = bmin + diff;

                  RTree tree = RTree::make_empty(dev_sched);
                  tree.rebuild_from_position_range(
                      field_min.get_buf(),
                      field_max.get_buf(),
                      obj_cnt,
                      shammath::AABB<TgridVec>{bmin, bmax},
                      reduction_level);

                  return tree;
              });

        edges.trees.trees = std::move(trees);
    }

    template<class Umorton, class TgridVec>
    std::string NodeBuildCLBVH<Umorton, TgridVec>::_impl_get_tex() const {

        std::string sizes     = get_ro_edge_base(0).get_tex_symbol();
        std::string block_min = get_ro_edge_base(1).get_tex_symbol();
        std::string block_max = get_ro_edge_base(2).get_tex_symbol();
        std::string trees     = get_rw_edge_base(0).get_tex_symbol();

        std::string tex = R"tex(
            Build compressed leaf BVHs

            \begin{align}
            {trees}_{\rm patch} &= CLBVH(\{[{block_min}_{\rm patch}, {block_max}_{\rm patch}]\}_{\Omega_i}) \\
            {\Omega_i} &= [0, {sizes}_{\rm patch} )
            \end{align}
        )tex";

        shambase::replace_all(tex, "{sizes}", sizes);
        shambase::replace_all(tex, "{block_min}", block_min);
        shambase::replace_all(tex, "{block_max}", block_max);
        shambase::replace_all(tex, "{trees}", trees);

        return tex;
    }

} // namespace shammodels::basegodunov::modules

template class shammodels::basegodunov::modules::NodeBuildCLBVH<u64, i64_3>;
