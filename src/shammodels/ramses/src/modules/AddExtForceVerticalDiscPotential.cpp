// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file AddExtForceVerticalDiscPotential.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Add the thin disc vertical acceleration of a central mass at cylindrical radius R0 at
 * the center of each cell, a_z = -GMz / (R0^2 sqrt(R0^2 + z^2)).
 */

#include "shambase/string.hpp"
#include "shammodels/ramses/modules/AddExtForceVerticalDiscPotential.hpp"
#include "shambackends/kernel_call_distrib.hpp"
#include "shamrock/patch/PatchDataField.hpp"
#include "shamsys/NodeInstance.hpp"

namespace shammodels::basegodunov::modules {

    template<class Tvec>
    void AddExtForceVerticalDiscPotential<Tvec>::_impl_evaluate_internal() {
        auto edges = get_edges();

        edges.spans_coordinates.check_sizes(edges.sizes.indexes);
        edges.spans_a_ext.check_sizes(edges.sizes.indexes);

        shambase::DistributedData<u32> cell_counts
            = edges.sizes.indexes.template map<u32>([&](u64 id, u32 block_count) {
                  return block_count * block_size;
              });

        const Tscal G = edges.constant_G.value;

        sham::distributed_data_kernel_call(
            shamsys::instance::get_compute_scheduler_ptr(),
            sham::DDMultiRef{edges.spans_coordinates.get_spans()},
            sham::DDMultiRef{edges.spans_a_ext.get_spans()},
            cell_counts,
            [mGM_R02 = -central_mass * G / (R0 * R0),
             R02     = R0 * R0](u32 i, const Tvec *__restrict cell_coor, Tvec *__restrict a_ext) {
                // thin disc approx: a_z = -GM z / (R0^2 sqrt(R0^2 + z^2)) ~ -Omega_K^2 z
                Tscal z = cell_coor[i].z();
                a_ext[i].z() += mGM_R02 * z / sycl::sqrt(R02 + z * z);
            });
    }

    template<class Tvec>
    std::string AddExtForceVerticalDiscPotential<Tvec>::_impl_get_tex() const {
        auto coords = get_ro_edge_base(1).get_tex_symbol();
        auto a_ext  = get_rw_edge_base(0).get_tex_symbol();

        std::string tex = R"tex(
        Add the thin disc vertical gravity of a central mass $M$ at cylindrical radius $R_0$
        to the external forces acceleration

        \begin{align}
        {a_ext}_{z,i} &= {a_ext}_{z,i} - \frac{G M z_i}{R_0^2 \sqrt{R_0^2 + z_i^2}},
        \quad z_i = \left({coords}_i\right)_z
        \end{align}
    )tex";

        shambase::replace_all(tex, "{a_ext}", a_ext);
        shambase::replace_all(tex, "{coords}", coords);

        return tex;
    }

} // namespace shammodels::basegodunov::modules

template class shammodels::basegodunov::modules::AddExtForceVerticalDiscPotential<f64_3>;
