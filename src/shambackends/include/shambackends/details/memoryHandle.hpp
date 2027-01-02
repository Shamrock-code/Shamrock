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

#include "shambase/aliases_int.hpp"
#include "shambase/numeric_limits.hpp"
#include "shambackends/MemPerfInfos.hpp"
#include "shambackends/USMPtrHolder.hpp"
#include "shambackends/details/TrackedUSMPtr.hpp"
#include "shambackends/details/internal_alloc.hpp"
#include <memory>
#include <optional>

namespace sham::details {

    /// Id of the default memory pool
    inline constexpr u32 default_pool = 0;
    /// Id to use to bypass the memory pools
    inline constexpr u32 no_pool = u32_max;

    /**
     * @brief Acquire a tracked USM pointer with at least the given size in bytes.
     *
     * @note The USM pointer may have a larger allocation than the required size.
     *
     * @tparam target The target of the USM pointer.
     * @param size The size of the pointer in bytes.
     * @param dev_sched Pointer to the device scheduler.
     * @param alignment The alignment of the USM pointer (optional).
     * @param pool_id The id of the memory pool to acquire from (currently ignored).
     *
     * @return TrackedUSMPtr<target> The acquired memory and its event handler.
     */
    template<USMKindTarget target>
    TrackedUSMPtr<target> acquire_usm_ptr(
        size_t size,
        const std::shared_ptr<DeviceScheduler> &dev_sched,
        std::optional<size_t> alignment = std::nullopt,
        u32 pool_id                     = default_pool);

    /**
     * @brief Release a tracked USM pointer.
     *
     * @tparam target The target of the USM pointer.
     * @param tracked_ptr The pointer to release, its pending events are waited for before freeing.
     * @param pool_id The id of the memory pool to give the memory back to (currently ignored).
     */
    template<USMKindTarget target>
    void release_usm_ptr(TrackedUSMPtr<target> &&tracked_ptr, u32 pool_id = default_pool);

} // namespace sham::details
