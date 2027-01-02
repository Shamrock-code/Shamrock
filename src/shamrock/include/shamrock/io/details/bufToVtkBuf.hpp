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
 * @file bufToVtkBuf.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambase/endian.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/kernel_call.hpp"
#include "shambackends/sycl.hpp"
#include "shambackends/typeAliasVec.hpp"
#include "shambackends/vec.hpp"

namespace shamrock::details {

    template<class RT, class T>
    RT to_vtk_type(T a) {
        return shambase::get_endian_swap<RT>(a);
    }

    /**
     * @brief Convert the first `len` elements of a buffer to the flat, byte-swapped layout VTK
     * expects (vector components are laid out one after the other)
     *
     * @tparam RT VTK scalar type to convert to
     * @tparam T element type of the input buffer (scalar or sycl::vec)
     * @param buf_in input buffer
     * @param len number of elements of `buf_in` to convert
     * @return a buffer of `len * dimension(T)` elements of type `RT`
     */
    template<class RT, class T>
    inline sham::DeviceBuffer<RT> to_vtk_buf_type(const sham::DeviceBuffer<T> &buf_in, u64 len) {
        static constexpr u32 n = shambase::VectorProperties<T>::dimension;

        sham::DeviceBuffer<RT> ret(len * n, buf_in.get_dev_scheduler_ptr());

        if (len > 0) {
            sham::kernel_call(
                buf_in.get_queue(),
                sham::MultiRef{buf_in},
                sham::MultiRef{ret},
                len,
                [](u32 id, const T *__restrict in, RT *__restrict out) {
                    if constexpr (n == 1) {
                        out[id] = to_vtk_type<RT>(in[id]);
                    } else {
#pragma unroll
                        for (u32 k = 0; k < n; k++) {
                            out[id * n + k] = to_vtk_type<RT>(in[id][k]);
                        }
                    }
                });
        }

        return ret;
    }

} // namespace shamrock::details
