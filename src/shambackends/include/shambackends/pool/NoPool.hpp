// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#pragma once

/**
 * @file NoPool.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief USM memory pool that keeps nothing.
 */

#include "shambackends/USMPtrHolder.hpp"
#include "shambackends/details/TrackedUSMPtr.hpp"
#include "shambackends/pool/IUSMPool.hpp"
#include <memory>
#include <optional>
#include <utility>

namespace sham::details {

    /// Pool that keeps nothing: it allocates on acquire and frees on give back
    template<USMKindTarget target>
    class NoPool final : public IUSMPool<target> {
        public:
        using IUSMPool<target>::IUSMPool;

        std::optional<TrackedUSMPtr<target>> try_acquire(
            size_t size,
            const std::shared_ptr<DeviceScheduler> &dev_sched,
            std::optional<size_t> alignment) override {
            return TrackedUSMPtr<target>(USMPtrHolder<target>::create(size, dev_sched, alignment));
        }

        bool try_give_back(TrackedUSMPtr<target> &ptr) override {
            // take ownership, the destructor waits for the events and frees the memory
            TrackedUSMPtr<target> to_free = std::move(ptr);
            return true;
        }

        void free_idle() override {} // no idle memory
    };

} // namespace sham::details
