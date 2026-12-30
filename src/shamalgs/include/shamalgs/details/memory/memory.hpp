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
 * @file memory.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/sycl.hpp"
#include "shambackends/sycl_utils.hpp"
#include "shambackends/typeAliasVec.hpp"
#include "shambackends/vec.hpp"

namespace shamalgs::memory {

    /**
     * @brief Convert a `std::vector` to a `sycl::buffer`
     *
     * @tparam T
     * @param buf
     * @return sycl::buffer<T>
     */
    template<class T>
    sycl::buffer<T> vec_to_buf(const std::vector<T> &buf);

    /**
     * @brief Fill a buffer with a given value (sycl::no_init mode)
     *
     * @tparam T
     * @param q
     * @param buf
     * @param value
     */
    template<class T>
    inline void buf_fill_discard(sycl::queue &q, sycl::buffer<T> &buf, T value) {
        StackEntry stack_loc{};
        q.submit([&, value](sycl::handler &cgh) {
            sycl::accessor acc{buf, cgh, sycl::write_only, sycl::no_init};

            shambase::parallel_for(cgh, buf.size(), "buff_fill_discard", [=](u64 id_a) {
                acc[id_a] = value;
            });
        });
    }

} // namespace shamalgs::memory
