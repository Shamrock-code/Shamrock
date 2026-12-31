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
#include "shambackends/MemPerfInfos.hpp"
#include "shambackends/USMPtrHolder.hpp"
#include "shamcomm/logs.hpp"
#include "shamcomm/worldInfo.hpp"
#include <shambackends/details/memoryHandle.hpp>

namespace sham::details {

    template<USMKindTarget target>
    TrackedUSMPtr<target>::~TrackedUSMPtr() {
        if (!pending) {
            return; // moved from
        }
        shamcomm::logs::debug_alloc_ln("memoryHandle", "waiting event completion ...");
        pending->wait_all();
        shamcomm::logs::debug_alloc_ln("memoryHandle", "done, freeing memory");
        hold.free_ptr();
    }

    /// Allocate a new tracked USM pointer
    template<USMKindTarget target>
    static TrackedUSMPtr<target> new_tracked_ptr(
        size_t size, std::shared_ptr<DeviceScheduler> dev_sched, std::optional<size_t> alignment) {
        if (size > 0) {
            return TrackedUSMPtr<target>(USMPtrHolder<target>::create(size, dev_sched, alignment));
        } else {
            return TrackedUSMPtr<target>(USMPtrHolder<target>::create_nullptr(dev_sched));
        }
    }

    template<USMKindTarget target>
    TrackedUSMPtr<target> acquire_usm_ptr(
        size_t size, std::shared_ptr<DeviceScheduler> dev_sched, std::optional<size_t> alignment) {

        StackEntry __st{};

        return new_tracked_ptr<target>(size, dev_sched, alignment);
    }

    template<USMKindTarget target>
    void release_usm_ptr(TrackedUSMPtr<target> &&tracked_ptr) {

        StackEntry __st{};

        // take ownership, the destructor waits for the events and frees the memory
        TrackedUSMPtr<target> to_free = std::move(tracked_ptr);
    }

#ifndef DOXYGEN
    template class TrackedUSMPtr<device>;
    template class TrackedUSMPtr<shared>;
    template class TrackedUSMPtr<host>;

    template TrackedUSMPtr<device> acquire_usm_ptr<device>(
        size_t size, std::shared_ptr<DeviceScheduler> dev_sched, std::optional<size_t> alignment);
    template TrackedUSMPtr<shared> acquire_usm_ptr<shared>(
        size_t size, std::shared_ptr<DeviceScheduler> dev_sched, std::optional<size_t> alignment);
    template TrackedUSMPtr<host> acquire_usm_ptr<host>(
        size_t size, std::shared_ptr<DeviceScheduler> dev_sched, std::optional<size_t> alignment);

    template void release_usm_ptr<device>(TrackedUSMPtr<device> &&tracked_ptr);
    template void release_usm_ptr<shared>(TrackedUSMPtr<shared> &&tracked_ptr);
    template void release_usm_ptr<host>(TrackedUSMPtr<host> &&tracked_ptr);
#endif

} // namespace sham::details
