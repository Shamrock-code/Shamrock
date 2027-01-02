// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file ParticleReordering.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief
 *
 */

#include "shammodels/sph/modules/ParticleReordering.hpp"
#include "shambackends/math.hpp"
#include "shammath/AABB.hpp"
#include "shammath/sphkernels.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamtree/MortonCodeSet.hpp"
#include "shamtree/MortonCodeSortedSet.hpp"
#include <stdexcept>

template<class Tvec, class Tmorton, template<class> class SPHKernel>
void shammodels::sph::modules::ParticleReordering<Tvec, Tmorton, SPHKernel>::reorder_particles() {

    using namespace shamrock;
    using namespace shamrock::patch;

    PatchCoordTransform<Tvec> transf
        = scheduler().get_sim_box().template get_patch_transform<Tvec>();

    scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
        u32 obj_count = pdat.get_obj_cnt();

        if (obj_count > 0) {
            PatchDataField<Tvec> &pos_field = pdat.get_field<Tvec>(0);

            shammath::CoordRange<Tvec> box = transf.to_obj_coord(cur_p);

            if (obj_count > i32_max - 1) {
                throw shambase::make_except_with_loc<std::invalid_argument>(
                    "number of element in patch above i32_max-1");
            }

            auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

            // the sort requires a power of 2 length
            u32 morton_count = sham::roundup_pow2_clz(obj_count);

            shamtree::MortonCodeSortedSet<Tmorton, Tvec, dim> sorted_set
                = shamtree::sort_morton_set(
                    dev_sched,
                    shamtree::morton_code_set_from_positions<Tmorton, Tvec, dim>(
                        dev_sched,
                        shammath::AABB<Tvec>{box.lower, box.upper},
                        pos_field.get_buf(),
                        obj_count,
                        morton_count));

            pdat.for_each_field_any([&](auto &field) {
                field.index_remap(sorted_set.map_morton_id_to_obj_id, obj_count);
            });
        }
    });
}

using namespace shammath;
template class shammodels::sph::modules::ParticleReordering<f64_3, u32, M4>;
template class shammodels::sph::modules::ParticleReordering<f64_3, u32, M6>;
template class shammodels::sph::modules::ParticleReordering<f64_3, u32, M8>;

template class shammodels::sph::modules::ParticleReordering<f64_3, u32, C2>;
template class shammodels::sph::modules::ParticleReordering<f64_3, u32, C4>;
template class shammodels::sph::modules::ParticleReordering<f64_3, u32, C6>;
