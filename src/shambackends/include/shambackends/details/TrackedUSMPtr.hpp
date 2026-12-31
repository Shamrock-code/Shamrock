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
 * @file TrackedUSMPtr.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief This file contains the class definition for TrackedUSMPtr.
 */

#include "shambase/memory.hpp"
#include "shambackends/USMPtrHolder.hpp"
#include "shambackends/details/BufferEventHandler.hpp"
#include "shamcomm/logs.hpp"
#include <memory>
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
        /// The held memory
        USMPtrHolder<target> hold;
        /// Events using the memory, null only if moved from
        std::unique_ptr<BufferEventHandler> pending_events;

        public:
        /**
         * @brief Construct a tracked pointer from a USM pointer holder, with no pending events
         *
         * @param h The holder of the memory, no work should be using it
         */
        explicit TrackedUSMPtr(USMPtrHolder<target> &&h)
            : hold(std::move(h)), pending_events(std::make_unique<BufferEventHandler>()) {}

        /// Move constructor, the other tracked pointer is left empty (see is_valid)
        TrackedUSMPtr(TrackedUSMPtr &&) noexcept = default;

        /// Move assignment, swap both members such that the memory is never separated from its
        /// events
        TrackedUSMPtr &operator=(TrackedUSMPtr &&other) noexcept {
            std::swap(hold, other.hold);
            std::swap(pending_events, other.pending_events);
            return *this;
        }

        /// Wait for the pending events then free the memory (does nothing if moved from)
        ~TrackedUSMPtr() {
            if (!pending_events) {
                return; // moved from
            }
            shamcomm::logs::debug_alloc_ln("memoryHandle", "waiting event completion ...");
            pending_events->wait_all();
            shamcomm::logs::debug_alloc_ln("memoryHandle", "done, freeing memory");
            hold.free_ptr();
        }

        /// Get the holder of the USM pointer
        [[nodiscard]] const USMPtrHolder<target> &get_hold() const { return hold; }

        /// Get the event handler of the memory (throws if the tracked pointer was moved from)
        [[nodiscard]] BufferEventHandler &get_events() const {
            return shambase::get_check_ref(pending_events);
        }

        /// Is the tracked pointer holding an allocation (possibly of size 0), false if it was moved
        /// from
        [[nodiscard]] bool is_valid() const { return bool(pending_events); }

        /**
         * @brief Wait for the pending events and take the USM pointer holder out of the tracked
         * pointer
         *
         * The tracked pointer is left in the same state as if it was moved from. Throws if it
         * already was.
         */
        [[nodiscard]] USMPtrHolder<target> extract_holder() {
            get_events().wait_all();
            pending_events.reset();
            return std::move(hold);
        }
    };

} // namespace sham::details
