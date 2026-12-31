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
    Block<target>::~Block() {
        if (!pending) {
            return; // moved from
        }
        shamcomm::logs::debug_alloc_ln("memoryHandle", "waiting event completion ...");
        pending->wait_all();
        shamcomm::logs::debug_alloc_ln("memoryHandle", "done, freeing memory");
        hold.free_ptr();
    }

    /// Allocate a new block of memory
    template<USMKindTarget target>
    static Block<target> new_block(
        size_t size, std::shared_ptr<DeviceScheduler> dev_sched, std::optional<size_t> alignment) {
        if (size > 0) {
            return Block<target>(USMPtrHolder<target>::create(size, dev_sched, alignment));
        } else {
            return Block<target>(USMPtrHolder<target>::create_nullptr(dev_sched));
        }
    }

    template<USMKindTarget target>
    Block<target> acquire_usm_ptr(
        size_t size, std::shared_ptr<DeviceScheduler> dev_sched, std::optional<size_t> alignment) {

        StackEntry __st{};

        return new_block<target>(size, dev_sched, alignment);
    }

    template<USMKindTarget target>
    void release_usm_ptr(Block<target> &&block) {

        StackEntry __st{};

        // take ownership, the destructor waits for the events and frees the memory
        Block<target> to_free = std::move(block);
    }

#ifndef DOXYGEN
    template class Block<device>;
    template class Block<shared>;
    template class Block<host>;

    template Block<device> acquire_usm_ptr<device>(
        size_t size, std::shared_ptr<DeviceScheduler> dev_sched, std::optional<size_t> alignment);
    template Block<shared> acquire_usm_ptr<shared>(
        size_t size, std::shared_ptr<DeviceScheduler> dev_sched, std::optional<size_t> alignment);
    template Block<host> acquire_usm_ptr<host>(
        size_t size, std::shared_ptr<DeviceScheduler> dev_sched, std::optional<size_t> alignment);

    template void release_usm_ptr<device>(Block<device> &&block);
    template void release_usm_ptr<shared>(Block<shared> &&block);
    template void release_usm_ptr<host>(Block<host> &&block);
#endif

} // namespace sham::details
