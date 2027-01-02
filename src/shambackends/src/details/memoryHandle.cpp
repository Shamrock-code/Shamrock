// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file memoryHandle.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambase/aliases_float.hpp"
#include "shambase/profiling/chrome.hpp"
#include "shambase/profiling/profiling.hpp"
#include "shambase/stacktrace.hpp"
#include "shambackends/DeviceScheduler.hpp"
#include "shambackends/MemPerfInfos.hpp"
#include "shambackends/USMPtrHolder.hpp"
#include "shamcomm/worldInfo.hpp"
#include <shambackends/details/memoryHandle.hpp>

namespace sham::details {

    template<USMKindTarget target>
    TrackedUSMPtr<target> acquire_usm_ptr(
        size_t size,
        const std::shared_ptr<DeviceScheduler> &dev_sched,
        std::optional<size_t> alignment,
        [[maybe_unused]] u32 pool_id) {

        __shamrock_stack_entry();

        if (size == 0) {
            return TrackedUSMPtr<target>(USMPtrHolder<target>::create_nullptr(dev_sched));
        }

        return TrackedUSMPtr<target>(USMPtrHolder<target>::create(size, dev_sched, alignment));
    }

    template<USMKindTarget target>
    void release_usm_ptr(TrackedUSMPtr<target> &&tracked_ptr, [[maybe_unused]] u32 pool_id) {

        __shamrock_stack_entry();

        // take ownership, the destructor waits for the events and frees the memory
        TrackedUSMPtr<target> to_free = std::move(tracked_ptr);
    }

#ifndef DOXYGEN
    template TrackedUSMPtr<device> acquire_usm_ptr<device>(
        size_t, const DeviceScheduler_ptr &, std::optional<size_t>, u32);
    template TrackedUSMPtr<shared> acquire_usm_ptr<shared>(
        size_t, const DeviceScheduler_ptr &, std::optional<size_t>, u32);
    template TrackedUSMPtr<host> acquire_usm_ptr<host>(
        size_t, const DeviceScheduler_ptr &, std::optional<size_t>, u32);

    template void release_usm_ptr<device>(TrackedUSMPtr<device> &&tracked_ptr, u32 pool_id);
    template void release_usm_ptr<shared>(TrackedUSMPtr<shared> &&tracked_ptr, u32 pool_id);
    template void release_usm_ptr<host>(TrackedUSMPtr<host> &&tracked_ptr, u32 pool_id);
#endif

} // namespace sham::details
