// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shambackends/vec.hpp"
#include "shamrock/patch/PatchDataLayerLayout.hpp"
#include "shamrock/scheduler/ComputeField.hpp"
#include "shamrock/scheduler/PatchScheduler.hpp"
#include "shamtest/shamtest.hpp"
#include <memory>
#include <vector>

NEW_TEST(Unittest, "shamrock/scheduler/ComputeField::rankgather_computefield(id order)", 1) {
    using namespace shamrock::patch;

    auto layout = std::make_shared<PatchDataLayerLayout>();
    layout->add_field<f64_3>("xyz", 1);

    PatchScheduler sched(layout, 1000, 1);
    sched.make_patch_base_grid<3>({2, 2, 2});

    std::vector<u64> ids;
    sched.for_each_patch_data_ordered([&](u64 id_patch, Patch, PatchDataLayer &) {
        ids.push_back(id_patch);
    });

    // patch i holds i objects (patch 0 stays empty), so that the gathered buffer is in id
    // order only if the patches were concatenated in id order and empty patches skipped
    for (u32 i = 0; i < ids.size(); i++) {
        sched.patch_data.get_pdat(ids[i]).resize(i);
    }

    constexpr u32 nvar = 2;
    shamrock::ComputeField<f64> field;
    field.generate(sched, "test", nvar);

    std::vector<f64> expected;
    for (u32 i = 0; i < ids.size(); i++) {
        u64 id = ids[i];
        std::vector<f64> vals;
        for (u32 j = 0; j < i * nvar; j++) {
            vals.push_back(f64(id) * 1000 + j);
        }
        field.get_buf(id).copy_from_stdvec(vals);
        expected.insert(expected.end(), vals.begin(), vals.end());
    }

    sham::DeviceBuffer<f64> gathered = field.rankgather_computefield(sched);
    REQUIRE_EQUAL(gathered.get_size(), expected.size());
    REQUIRE(gathered.copy_to_stdvec() == expected);
}

NEW_TEST(Unittest, "shamrock/scheduler/ComputeField::rankgather_computefield(empty rank)", 1) {
    auto layout = std::make_shared<shamrock::patch::PatchDataLayerLayout>();
    layout->add_field<f64_3>("xyz", 1);

    PatchScheduler sched(layout, 1000, 1);
    sched.make_patch_base_grid<3>({2, 2, 2});

    shamrock::ComputeField<f64_3> field;
    field.generate(sched, "test", 1);

    sham::DeviceBuffer<f64_3> gathered = field.rankgather_computefield(sched);
    REQUIRE_EQUAL(gathered.get_size(), size_t(0));
}
