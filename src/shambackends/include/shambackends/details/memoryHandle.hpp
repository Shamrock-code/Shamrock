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
 * @file memoryHandle.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief This file contains the declaration of the memory handling and its methods.
 *
 * The memoryHandle class is used to allocate SYCL memory. It provides a way to safely allocate,
 * use, and deallocate memory in SYCL. This file should always be used to allocate SYCL memory, as
 * it ensures correct memory management (including memory pooling).
 *
 * @section Usage
 *
 * To allocate SYCL memory, use the `acquire_usm_ptr` method . Here is an example:
 *
 * @code{.cpp}
 * // Allocate 1024 bytes of SYCL device memory
 * auto tracked_ptr = sham::details::acquire_usm_ptr<device>(1024, device_scheduler);
 * @endcode
 *
 * The returned `TrackedUSMPtr` holds both the memory and the events still using it. After using the
 * SYCL memory, give it back using the `release_usm_ptr` method.
 *
 * @code{.cpp}
 * // Give memory back to the memory manager (potentially pooling memory)
 * sham::details::release_usm_ptr(std::move(tracked_ptr));
 * @endcode
 *
 * @section Implementation details
 *
 * The memoryHandle class uses the USMPtrHolder class to manage the memory. The USMPtrHolder class
 * is a smart pointer that manages the memory allocated using SYCL unified shared memory (USM). It
 * provides a way to safely allocate, use, and deallocate memory in USM.
 */

#include "shambase/memory.hpp"
#include "shambackends/MemPerfInfos.hpp"
#include "shambackends/USMPtrHolder.hpp"
#include "shambackends/details/BufferEventHandler.hpp"
#include "shambackends/details/internal_alloc.hpp"
#include "shamcomm/logs.hpp"
#include <memory>
#include <optional>
#include <utility>

namespace sham::details {

    /**
     * @brief A USM allocation together with the events that are still using it
     *
     * This is a move-only object, the memory and its event handler always move together.
     *
     * @tparam target The target of the USM pointer.
     */
    template<USMKindTarget target>
    class TrackedUSMPtr {
        USMPtrHolder<target> hold;                   ///< The held memory
        std::unique_ptr<BufferEventHandler> pending; ///< Events using it, null only if moved from

        public:
        /**
         * @brief Construct a tracked pointer from a USM pointer holder, with no pending events
         *
         * @param h The holder of the memory, no work should be using it
         */
        explicit TrackedUSMPtr(USMPtrHolder<target> &&h)
            : hold(std::move(h)), pending(std::make_unique<BufferEventHandler>()) {}

        /// Move constructor, the other tracked pointer is left empty (see is_valid)
        TrackedUSMPtr(TrackedUSMPtr &&) noexcept = default;

        /// Move assignment, swap both members such that the memory is never separated from its
        /// events
        TrackedUSMPtr &operator=(TrackedUSMPtr &&other) noexcept {
            std::swap(hold, other.hold);
            std::swap(pending, other.pending);
            return *this;
        }

        /// Wait for the pending events then free the memory (does nothing if moved from)
        ~TrackedUSMPtr() {
            if (!pending) {
                return; // moved from
            }
            shamcomm::logs::debug_alloc_ln("memoryHandle", "waiting event completion ...");
            pending->wait_all();
            shamcomm::logs::debug_alloc_ln("memoryHandle", "done, freeing memory");
            hold.free_ptr();
        }

        /// Get the holder of the USM pointer
        [[nodiscard]] const USMPtrHolder<target> &get_hold() const { return hold; }

        /// Get the event handler of the memory (throws if the tracked pointer was moved from)
        [[nodiscard]] BufferEventHandler &get_events() const {
            return shambase::get_check_ref(pending);
        }

        /// Is the tracked pointer holding an allocation (possibly of size 0), false if it was moved
        /// from
        [[nodiscard]] bool is_valid() const { return bool(pending); }

        /**
         * @brief Wait for the pending events and take the USM pointer holder out of the tracked
         * pointer
         *
         * The tracked pointer is left in the same state as if it was moved from. Throws if it
         * already was.
         */
        [[nodiscard]] USMPtrHolder<target> extract_holder() {
            get_events().wait_all();
            pending.reset();
            return std::move(hold);
        }
    };

    /**
     * @brief Acquire a tracked USM pointer with at least the given size in bytes.
     *
     * @note The USM pointer may have a larger allocation than the required size.
     *
     * @tparam target The target of the USM pointer.
     * @param size The size of the pointer in bytes.
     * @param dev_sched Pointer to the device scheduler.
     * @param alignment The alignment of the USM pointer (optional).
     *
     * @return TrackedUSMPtr<target> The acquired memory and its event handler.
     */
    template<USMKindTarget target>
    TrackedUSMPtr<target> acquire_usm_ptr(
        size_t size,
        std::shared_ptr<DeviceScheduler> dev_sched,
        std::optional<size_t> alignment = std::nullopt);

    /**
     * @brief Release a tracked USM pointer.
     *
     * @tparam target The target of the USM pointer.
     * @param tracked_ptr The pointer to release, its pending events are waited for before freeing.
     */
    template<USMKindTarget target>
    void release_usm_ptr(TrackedUSMPtr<target> &&tracked_ptr);

} // namespace sham::details
