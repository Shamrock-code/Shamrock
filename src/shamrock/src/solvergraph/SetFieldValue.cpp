// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file SetFieldValue.cpp
 * @author Léodasce Sewanou (leodasce.sewanou@ens-lyon.fr) --no git blame--
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief
 *
 */

#include "shambase/string.hpp"
#include "shambackends/kernel_call_distrib.hpp"
#include "shamrock/patch/PatchDataField.hpp"
#include "shamrock/solvergraph/SetFieldValue.hpp"
#include "shamsys/NodeInstance.hpp"

namespace shamrock::solvergraph {

    template<class T>
    void SetFieldValue<T>::_impl_evaluate_internal() {
        auto edges = get_edges();

        // (only reallocated if the block counts have changed)
        edges.spans_field.ensure_sizes(edges.sizes.indexes);

        // in SPH, the "block size" is juste 1
        shambase::DistributedData<u32> counts
            = edges.sizes.indexes.template map<u32>([&](u64 id, u32 block_count) {
                  return block_count * block_size;
              });

        sham::distributed_data_kernel_call(
            shamsys::instance::get_compute_scheduler_ptr(),
            sham::DDMultiRef{},
            sham::DDMultiRef{edges.spans_field.get_spans()},
            counts,
            [val = val](u32 i, T *__restrict field) {
                field[i] = val;
            });
    }

    template<class T>
    std::string SetFieldValue<T>::_impl_get_tex() const {
        auto field = get_rw_edge_base(0).get_tex_symbol();

        std::string tex = R"tex(
            Reset external forces acceleration

            \begin{align}
            {field}_i &= 0
            \end{align}
        )tex";

        shambase::replace_all(tex, "{field}", field);

        return tex;
    }

} // namespace shamrock::solvergraph

template class shamrock::solvergraph::SetFieldValue<f64>;
template class shamrock::solvergraph::SetFieldValue<f64_3>;
