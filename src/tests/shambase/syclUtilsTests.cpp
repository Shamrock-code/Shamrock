// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/EventList.hpp"
#include "shambackends/sycl_utils.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamsys/legacy/log.hpp"
#include "shamtest/details/TestResult.hpp"
#include "shamtest/shamtest.hpp"
#include <vector>

NEW_TEST(Unittest, "shambase::parallel_for", 1) {
    u32 len = 10000;
    sham::DeviceBuffer<u64> buf(len, shamsys::instance::get_compute_scheduler_ptr());

    sham::EventList depends_list;
    auto acc = buf.get_write_access(depends_list);

    auto e = shamsys::instance::get_compute_scheduler().get_queue().submit(
        depends_list, [&](sycl::handler &cgh) {
            shambase::parallel_for(cgh, len, "test 1d par for", [=](u64 id) {
                acc[id] = id;
            });
        });

    buf.complete_event_state(e);

    bool correct = true;
    {
        std::vector<u64> acc = buf.copy_to_stdvec();
        for (u32 x = 0; x < len; x++) {
            if (acc[x] != x) {
                correct = false;
            }
        }
    }
    REQUIRE(correct);
}

NEW_TEST(Unittest, "shambase::parallel_for", 1) {
    u64 len_x = 1000;
    u64 len_y = 1000;
    sham::DeviceBuffer<u64> buf(len_x * len_y, shamsys::instance::get_compute_scheduler_ptr());

    sham::EventList depends_list;
    auto acc = buf.get_write_access(depends_list);

    auto e = shamsys::instance::get_compute_scheduler().get_queue().submit(
        depends_list, [&](sycl::handler &cgh) {
            shambase::parallel_for_2d(
                cgh, len_x, len_y, "test 2d par for", [=](u64 id_x, u64 id_y) {
                    acc[id_x * len_y + id_y] = id_x + len_x * id_y;
                });
        });

    buf.complete_event_state(e);

    bool correct = true;
    {
        std::vector<u64> acc = buf.copy_to_stdvec();
        for (u32 x = 0; x < len_x; x++) {
            for (u32 y = 0; y < len_y; y++) {
                if (acc[x * len_y + y] != x + len_x * y) {
                    correct = false;
                    logger::err_ln(
                        "Test", "fail : ", x, y, ":", acc[x * len_y + y], "!=", x + len_x * y);
                    break;
                }
            }
        }
    }
    REQUIRE(correct);
}

NEW_TEST(Unittest, "shambase::parallel_for", 1) {
    u64 len_x = 100;
    u64 len_y = 100;
    u64 len_z = 100;
    sham::DeviceBuffer<u64> buf(
        len_x * len_y * len_z, shamsys::instance::get_compute_scheduler_ptr());

    sham::EventList depends_list;
    auto acc = buf.get_write_access(depends_list);

    auto e = shamsys::instance::get_compute_scheduler().get_queue().submit(
        depends_list, [&](sycl::handler &cgh) {
            shambase::parallel_for_3d(
                cgh, len_x, len_y, len_z, "test 2d par for", [=](u64 id_x, u64 id_y, u64 id_z) {
                    acc[(id_x * len_y + id_y) * len_z + id_z]
                        = id_x + len_x * id_y + len_x * len_y * id_z;
                });
        });

    buf.complete_event_state(e);

    bool correct = true;
    {
        std::vector<u64> acc = buf.copy_to_stdvec();
        for (u32 x = 0; x < len_x; x++) {
            for (u32 y = 0; y < len_y; y++) {
                for (u32 z = 0; z < len_z; z++) {
                    if (acc[(x * len_y + y) * len_z + z] != x + len_x * y + len_x * len_y * z) {
                        correct = false;
                        logger::err_ln(
                            "Test",
                            "fail : ",
                            x,
                            y,
                            z,
                            ":",
                            acc[(x * len_y + y) * len_z + z],
                            "!=",
                            x + len_x * y + len_x * len_y * z);
                        break;
                    }
                }
            }
        }
    }
    REQUIRE(correct);
}
