// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shambackends/USMPtrHolder.hpp"
#include "shambackends/details/internal_alloc.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamtest/shamtest.hpp"
#include <memory>
#include <utility>

NEW_TEST(Unittest, "shambackends/USMPtrHolder:move_assign_on_owning_holder", 1) {
    using Holder = sham::USMPtrHolder<sham::host>;

    std::shared_ptr<sham::DeviceScheduler> sched_a = shamsys::instance::get_compute_scheduler_ptr();
    std::shared_ptr<sham::DeviceScheduler> sched_b = shamsys::instance::get_alt_scheduler_ptr();

    const size_t allocated_before = sham::details::get_mem_perf_info().allocated_byte_host;

    {
        Holder a = Holder::create(1024, sched_a);
        {
            Holder b = Holder::create(64, sched_b);

            void *ptr_a = a.get_raw_ptr();
            void *ptr_b = b.get_raw_ptr();

            a = std::move(b);

            REQUIRE(a.get_raw_ptr() == ptr_b);
            REQUIRE_EQUAL(a.get_bytesize(), 64);
            REQUIRE(a.get_dev_scheduler_ptr() == sched_b);

            // the previous allocation of a must keep its own size and scheduler
            REQUIRE(b.get_raw_ptr() == ptr_a);
            REQUIRE_EQUAL(b.get_bytesize(), 1024);
            REQUIRE(b.get_dev_scheduler_ptr() == sched_a);
        }

        // only the 64 bytes now held by a are left
        REQUIRE_EQUAL(
            sham::details::get_mem_perf_info().allocated_byte_host, allocated_before + 64);
    }

    REQUIRE_EQUAL(sham::details::get_mem_perf_info().allocated_byte_host, allocated_before);
}
