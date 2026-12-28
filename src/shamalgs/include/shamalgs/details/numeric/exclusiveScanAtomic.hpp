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
 * @file exclusiveScanAtomic.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambase/integer.hpp"
#include "shamalgs/memory.hpp"
#include "shambackends/math.hpp"
#include "shambackends/sycl.hpp"

namespace shamalgs::numeric::details {

    template<class T, u32 group_size>
    class KernelExclusivesum_sycl_jointalg;

    template<class T, u32 group_size>
    sycl::buffer<T> exclusive_sum_sycl_jointalg(sycl::queue &q, sycl::buffer<T> &buf1, u32 len) {

        u32 group_cnt = shambase::group_count(len, group_size);

        group_cnt         = group_cnt + (group_cnt % 4);
        u32 corrected_len = group_cnt * group_size;

        // prepare the return buffer by shifting values for the exclusive sum
        sycl::buffer<T> ret_buf(corrected_len);
        sycl::buffer<T> ret_buf2(corrected_len);

        q.submit([&, len](sycl::handler &cgh) {
            sycl::accessor acc_in{buf1, cgh, sycl::read_only};
            sycl::accessor acc_out{ret_buf, cgh, sycl::write_only, sycl::no_init};

            cgh.parallel_for(sycl::range<1>{corrected_len}, [=](sycl::item<1> id) {
                u32 thid    = id.get_linear_id();
                acc_out[id] = (thid > 0 && thid < len) ? acc_in[thid - 1] : 0;
            });
        });

        // logger::raw_ln("shifted : ");
        // shamalgs::memory::print_buf(ret_buf, len, 16,"{:4} ");

        // group aggregates
        sycl::buffer<u64> tile_state(group_cnt);

        constexpr T STATE_X = 0;
        constexpr T STATE_A = 1;
        constexpr T STATE_P = 2;

        shamalgs::memory::buf_fill_discard(q, tile_state, sham::pack32(STATE_X, T(0)));

        q.submit([&, group_cnt, len](sycl::handler &cgh) {
            sycl::accessor acc_in{ret_buf, cgh, sycl::read_write};
            sycl::accessor acc_out{ret_buf2, cgh, sycl::read_write};

            cgh.parallel_for<KernelExclusivesum_sycl_jointalg<T, group_size>>(
                sycl::nd_range<1>{corrected_len, group_size}, [=](sycl::nd_item<1> id) {
                    T *first = &(acc_in[0]);
                    T *last  = first + acc_in.size();

                    T *first_out = &(acc_out[0]);

                    T excl_val;
                    sycl::joint_inclusive_scan(
                        id.get_group(), first, last, first_out, sycl::plus<T>{});
                });
        });

        return ret_buf2;
    }

} // namespace shamalgs::numeric::details
