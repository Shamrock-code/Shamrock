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
 * @file IUSMPool.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Interface of a USM memory pool.
 */

#include "shambackends/USMPtrHolder.hpp"
#include "shambackends/details/TrackedUSMPtr.hpp"
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace sham::details {

    /// Interface of a USM memory pool
    template<USMKindTarget target>
    class IUSMPool {
        public:
        const std::string name;

        explicit IUSMPool(std::string name) : name(std::move(name)) {}
        virtual ~IUSMPool() = default; // frees the idle memory

        /// Reused or newly allocated memory, nullopt if the pool doesn't handle this request
        virtual std::optional<TrackedUSMPtr<target>> try_acquire(
            size_t size,
            const std::shared_ptr<DeviceScheduler> &dev_sched,
            std::optional<size_t> alignment) = 0;

        /// Moves from ptr only if it returns true
        ///
        /// @todo Incomplete buffers: a pool that reuses memory must decline (return false) when
        /// ptr.get_events().up_to_date_events is false. NoPool doesn't need this, since it frees
        /// the memory right away.
        virtual bool try_give_back(TrackedUSMPtr<target> &ptr) = 0;

        /// Wait for the events of the idle memory, then free it. The pool stays usable.
        /// Memory used by live buffers is not touched.
        virtual void free_idle() = 0;
    };

} // namespace sham::details
