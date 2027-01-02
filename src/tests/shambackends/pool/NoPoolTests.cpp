// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shambackends/EventList.hpp"
#include "shambackends/USMPtrHolder.hpp"
#include "shambackends/details/internal_alloc.hpp"
#include "shambackends/pool/NoPool.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamtest/shamtest.hpp"
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace {

    template<sham::USMKindTarget target>
    size_t allocated() {
        auto infos = sham::details::get_mem_perf_info();
        if constexpr (target == sham::device) {
            return infos.allocated_byte_device;
        } else if constexpr (target == sham::shared) {
            return infos.allocated_byte_shared;
        } else {
            return infos.allocated_byte_host;
        }
    }

    template<sham::USMKindTarget target>
    void test_no_pool() {
        using namespace sham::details;

        auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

        // the size must be a multiple of the alignment, itself a multiple of the device one
        const size_t alignment = dev_sched->get_queue().get_device_prop().mem_base_addr_align;
        const size_t size_b    = 3 * alignment;

        const size_t allocated_before = allocated<target>();

        std::unique_ptr<IUSMPool<target>> pool = std::make_unique<NoPool<target>>("no pool");
        REQUIRE_EQUAL(pool->name, std::string("no pool"));

        // every acquire is a new allocation of the exact size
        std::optional<TrackedUSMPtr<target>> a = pool->try_acquire(1024, dev_sched, std::nullopt);
        std::optional<TrackedUSMPtr<target>> b = pool->try_acquire(size_b, dev_sched, alignment);
        REQUIRE(a.has_value());
        REQUIRE(b.has_value());

        REQUIRE(a->get_hold().get_raw_ptr() != nullptr);
        REQUIRE(b->get_hold().get_raw_ptr() != nullptr);
        REQUIRE(a->get_hold().get_raw_ptr() != b->get_hold().get_raw_ptr());
        REQUIRE(reinterpret_cast<std::uintptr_t>(b->get_hold().get_raw_ptr()) % alignment == 0);
        REQUIRE_EQUAL(a->get_hold().get_bytesize(), 1024);
        REQUIRE_EQUAL(b->get_hold().get_bytesize(), size_b);
        REQUIRE(a->get_hold().get_dev_scheduler_ptr() == dev_sched);
        REQUIRE(a->get_events().is_empty());

        const size_t allocated_both = allocated<target>();
        REQUIRE_EQUAL(allocated_both, allocated_before + 1024 + size_b);

        // memory in use is not touched
        pool->free_idle();
        REQUIRE_EQUAL(allocated<target>(), allocated_both);

        // give back the memory while a kernel is still using it
        constexpr u32 n = 1024 / sizeof(f32);
        f32 *ptr        = a->get_hold().template ptr_cast<f32>();

        sham::EventList depends_list;
        a->get_events().write_access(depends_list);
        sycl::event e = dev_sched->get_queue().submit(depends_list, [&](sycl::handler &h) {
            h.parallel_for(sycl::range<1>(n), [=](sycl::item<1> item) {
                f32 x = f32(item.get_linear_id());
                for (u32 i = 0; i < 10000; i++) {
                    x = sycl::sin(x) + 1;
                }
                ptr[item] = x;
            });
        });
        a->get_events().complete_state(e);

        // the pool waits for the kernel, then frees the memory right away
        REQUIRE(pool->try_give_back(*a));
        REQUIRE(!a->is_valid());
        REQUIRE(
            e.get_info<sycl::info::event::command_execution_status>()
            == sycl::info::event_command_status::complete);
        REQUIRE_EQUAL(allocated<target>(), allocated_both - 1024);

        REQUIRE(pool->try_give_back(*b));
        REQUIRE_EQUAL(allocated<target>(), allocated_before);
    }

} // namespace

NEW_TEST(Unittest, "shambackends/pool/NoPool:device", 1) { test_no_pool<sham::device>(); }
NEW_TEST(Unittest, "shambackends/pool/NoPool:shared", 1) { test_no_pool<sham::shared>(); }
NEW_TEST(Unittest, "shambackends/pool/NoPool:host", 1) { test_no_pool<sham::host>(); }
