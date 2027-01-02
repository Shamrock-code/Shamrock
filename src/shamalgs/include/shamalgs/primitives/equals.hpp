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
 * @file equals.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Element-wise equality comparison algorithms for buffers
 *
 * This header provides parallel algorithms to compare two buffers element-wise
 * for equality. The functions perform element-wise comparisons across entire buffers
 * or specified ranges, returning true only if all corresponding elements are equal.
 *
 * The algorithms work on sham::DeviceBuffer (USM).
 */

#include "shambase/exception.hpp"
#include "shamalgs/primitives/is_all_true.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/kernel_call.hpp"
#include "shambackends/math.hpp"
#include "shambackends/sycl.hpp"

namespace shamalgs::primitives {

    /**
     * @brief Compare elements between two sham::DeviceBuffers for equality
     *
     * Performs element-wise comparison between two device buffers to determine if all
     * corresponding elements are equal. The function compares the first `cnt` elements
     * of each buffer and returns true only if all pairs match. This is the preferred
     * method for USM-based buffer comparisons.
     *
     * @tparam T Element type - must support equality comparison
     * @param dev_sched Device scheduler pointer for execution context
     * @param buf1 First device buffer to compare
     * @param buf2 Second device buffer to compare
     * @param cnt Number of elements to compare from the beginning of each buffer
     * @return true if all compared elements are equal, false otherwise
     *
     * @throws std::invalid_argument if either buffer is smaller than cnt
     *
     * @note Returns true immediately if both buffers are the same object
     * @note Uses parallel device execution for the comparison operation
     *
     * @code{.cpp}
     * // Example: Compare device buffers element-wise
     * auto sched = shamsys::get_compute_Scheduler_ptr();
     * std::vector<f32> data1 = {1.0f, 2.0f, 3.0f, 4.0f};
     * std::vector<f32> data2 = {1.0f, 2.0f, 3.0f, 4.0f};
     *
     * sham::DeviceBuffer<f32> buffer1(data1.size(), sched);
     * sham::DeviceBuffer<f32> buffer2(data2.size(), sched);
     *
     * // Initialize buffers with data
     * buffer1.copy_from_stdvec(data1);
     * buffer2.copy_from_stdvec(data2);
     *
     * // Compare first 4 elements
     * bool are_equal = equals(sched, buffer1, buffer2, 4);
     * // Result: true (all elements match)
     *
     * // Example with tolerance-based comparison
     * std::vector<f32> data3 = {1.0f, 2.0f, 3.1f, 4.0f};
     * sham::DeviceBuffer<f32> buffer3(data3.size(), sched);
     * buffer3.copy_from_stdvec(data3);
     * bool different = equals(sched, buffer1, buffer3, 4);
     * // Result: false (third element differs)
     * @endcode
     */
    template<class T>
    inline bool equals(
        const sham::DeviceScheduler_ptr &dev_sched,
        sham::DeviceBuffer<T> &buf1,
        sham::DeviceBuffer<T> &buf2,
        u32 cnt) {

        // kernel call does not support 0 elements
        if (cnt == 0) {
            return true;
        }

        // if the buffers are the same early return true
        if (&buf1 == &buf2) {
            return true;
        }

        if (buf1.get_size() < cnt) {
            throw shambase::make_except_with_loc<std::invalid_argument>("buf 1 is larger than cnt");
        }

        if (buf2.get_size() < cnt) {
            throw shambase::make_except_with_loc<std::invalid_argument>("buf 2 is larger than cnt");
        }

        sham::DeviceBuffer<u8> res(cnt, dev_sched);

        auto &q = shambase::get_check_ref(dev_sched).get_queue();

        sham::kernel_call(
            q,
            sham::MultiRef{buf1, buf2},
            sham::MultiRef{res},
            cnt,
            [](u32 i, const T *__restrict acc1, const T *__restrict acc2, u8 *__restrict out) {
                out[i] = sham::equals(acc1[i], acc2[i]);
            });

        return shamalgs::primitives::is_all_true(res, cnt);
    }

    /**
     * @brief Compare all elements between two sham::DeviceBuffers for equality
     *
     * Performs element-wise comparison between two device buffers to determine if all
     * corresponding elements are equal. This function automatically compares all elements
     * if both buffers have the same size, or returns false if sizes differ.
     *
     * @tparam T Element type - must support equality comparison
     * @param q Device scheduler pointer for execution context
     * @param buf1 First device buffer to compare
     * @param buf2 Second device buffer to compare
     * @return true if buffers have same size and all elements are equal, false otherwise
     *
     * @note Returns false immediately if buffer sizes differ
     * @note Convenience function that calls equals(q, buf1, buf2, buf1.get_size())
     *
     * @code{.cpp}
     * // Example: Compare entire device buffers
     * auto sched = shamsys::get_compute_Scheduler_ptr();
     * std::vector<i32> keys = {10, 20, 30, 40};
     * std::vector<i32> values = {10, 20, 30, 40};
     *
     * sham::DeviceBuffer<i32> buffer1(keys.size(), sched);
     * sham::DeviceBuffer<i32> buffer2(values.size(), sched);
     *
     * buffer1.copy_from_stdvec(keys);
     * buffer2.copy_from_stdvec(values);
     *
     * // Compare entire buffers
     * bool are_equal = equals(sched, buffer1, buffer2);
     * // Result: true (all elements match)
     *
     * // Example with different sizes
     * std::vector<i32> shorter = {10, 20};
     * sham::DeviceBuffer<i32> buffer3(shorter.size(), sched);
     * buffer3.copy_from_stdvec(shorter);
     * bool size_diff = equals(sched, buffer1, buffer3);
     * // Result: false (different sizes)
     * @endcode
     */
    template<class T>
    inline bool equals(
        const sham::DeviceScheduler_ptr &q,
        sham::DeviceBuffer<T> &buf1,
        sham::DeviceBuffer<T> &buf2) {

        bool same_size = buf1.get_size() == buf2.get_size();
        if (!same_size) {
            return false;
        }

        return equals(q, buf1, buf2, buf1.get_size());
    }
} // namespace shamalgs::primitives
