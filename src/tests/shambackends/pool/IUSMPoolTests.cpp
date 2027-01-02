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
#include "shambackends/pool/IUSMPool.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamtest/shamtest.hpp"
#include <type_traits>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace {

    using TrackedPtr = sham::details::TrackedUSMPtr<sham::host>;
    using IPool      = sham::details::IUSMPool<sham::host>;

    /// Minimal reusing pool: keeps at most one idle allocation, and never allocates by itself
    class SingleSlotPool final : public IPool {
        std::optional<TrackedPtr> idle;

        public:
        using IPool::IPool;

        std::optional<TrackedPtr> try_acquire(
            size_t size,
            const std::shared_ptr<sham::DeviceScheduler> & /*dev_sched*/,
            std::optional<size_t> /*alignment*/) override {
            if (!idle || idle->get_hold().get_bytesize() != size) {
                return std::nullopt;
            }
            std::optional<TrackedPtr> ret = std::move(idle);
            idle.reset();
            return ret;
        }

        bool try_give_back(TrackedPtr &ptr) override {
            if (idle || !ptr.get_events().up_to_date_events) {
                return false;
            }
            idle.emplace(std::move(ptr));
            return true;
        }

        void free_idle() override { idle.reset(); }
    };

    size_t allocated() { return sham::details::get_mem_perf_info().allocated_byte_host; }

} // namespace

NEW_TEST(Unittest, "shambackends/pool/IUSMPool", 1) {
    static_assert(std::is_abstract_v<IPool>);
    static_assert(std::has_virtual_destructor_v<IPool>);

    auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();
    auto new_ptr   = [&](size_t size) {
        return TrackedPtr(sham::USMPtrHolder<sham::host>::create(size, dev_sched));
    };

    const size_t allocated_before = allocated();

    // only use the pool through its interface
    std::unique_ptr<IPool> pool = std::make_unique<SingleSlotPool>("my pool");
    REQUIRE_EQUAL(pool->name, std::string("my pool"));

    // request not handled
    REQUIRE(!pool->try_acquire(1024, dev_sched, std::nullopt).has_value());

    {
        TrackedPtr a = new_ptr(1024);
        TrackedPtr b = new_ptr(64);
        void *ptr_a  = a.get_hold().get_raw_ptr();
        void *ptr_b  = b.get_hold().get_raw_ptr();

        // accepted: the memory is moved to the pool
        REQUIRE(pool->try_give_back(a));
        REQUIRE(!a.is_valid());

        // declined: the caller keeps the memory
        REQUIRE(!pool->try_give_back(b));
        REQUIRE(b.is_valid());
        REQUIRE(b.get_hold().get_raw_ptr() == ptr_b);

        // the idle memory is reused
        std::optional<TrackedPtr> c = pool->try_acquire(1024, dev_sched, std::nullopt);
        REQUIRE(c.has_value());
        REQUIRE(c->get_hold().get_raw_ptr() == ptr_a);

        // free_idle doesn't touch the memory in use
        pool->free_idle();
        REQUIRE_EQUAL(allocated(), allocated_before + 1024 + 64);

        REQUIRE(pool->try_give_back(*c));
    }
    REQUIRE_EQUAL(allocated(), allocated_before + 1024);

    // free_idle frees the idle memory, and the pool stays usable
    pool->free_idle();
    REQUIRE_EQUAL(allocated(), allocated_before);

    TrackedPtr d = new_ptr(256);
    REQUIRE(pool->try_give_back(d));
    REQUIRE_EQUAL(allocated(), allocated_before + 256);

    // the destructor, called through the interface, frees the idle memory
    pool.reset();
    REQUIRE_EQUAL(allocated(), allocated_before);
}
