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
 * @file is_all_true.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Boolean reduction algorithm for checking if all elements are non-zero
 *
 * This header provides parallel algorithms to check if all elements in a buffer
 * are non-zero (logically true). The functions perform a boolean reduction operation
 * across the entire buffer, returning true only if every element satisfies the
 * non-zero condition.
 *
 * The algorithm works on sham::DeviceBuffer (USM).
 */

#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/sycl.hpp"
#include <vector>

namespace shamalgs::primitives {

    /**
     * @brief Check if all elements in a sham::DeviceBuffer are non-zero
     *
     * Performs a boolean reduction operation to determine if every element in the
     * device buffer is non-zero (logically true). The function returns true only
     * if all elements satisfy the condition `element != 0`.
     *
     * @tparam T Element type - must support comparison with zero
     * @param buf Device buffer containing the elements to check
     * @param cnt Number of elements to check from the beginning of the buffer
     * @return true if all elements are non-zero, false otherwise
     *
     * @note The implementation (on host or on device) is selected through shamalgs::impl_registry
     * @note The function only checks the first `cnt` elements of the buffer
     *
     * @code{.cpp}
     * // Example: Check device buffer elements
     * std::vector<u8> flags = {1, 1, 1, 1};
     * sham::DeviceBuffer<u8> device_buffer(flags.size(), dev_sched);
     * device_buffer.copy_from_stdvec(flags);
     *
     * // Check all flags
     * bool all_set = is_all_true(device_buffer, flags.size());
     * // Result: true (all flags are set)
     *
     * // Example with boolean conditions
     * std::vector<u8> conditions = {5 > 0, 3 > 0, 0 > 0, 1 > 0};
     * sham::DeviceBuffer<u8> cond_buffer(conditions.size(), dev_sched);
     * cond_buffer.copy_from_stdvec(conditions);
     * bool all_conditions_met = is_all_true(cond_buffer, conditions.size());
     * // Result: false (third condition evaluates to 0)
     * @endcode
     */
    template<class T>
    bool is_all_true(sham::DeviceBuffer<T> &buf, u32 cnt);

} // namespace shamalgs::primitives
