// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file reduction_alg.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 */

#include "shamtree/kernels/reduction_alg.hpp"
#include "shamalgs/numeric.hpp"
#include "shambackends/DeviceQueue.hpp"
#include "shambackends/DeviceScheduler.hpp"
#include "shambackends/kernel_call.hpp"
#include "shambackends/math.hpp"
#include <utility>

template<class u_morton, class split_int>
void sycl_generate_split_table(
    sham::DeviceQueue &queue,
    u32 morton_count,
    sham::DeviceBuffer<u_morton> &buf_morton,
    sham::DeviceBuffer<split_int> &buf_split_table) {

    sham::kernel_call(
        queue,
        sham::MultiRef{buf_morton},
        sham::MultiRef{buf_split_table},
        morton_count,
        [](u32 i, const u_morton *__restrict m, split_int *__restrict split_out) {
            if (i > 0) {
                if (m[i - 1] != m[i]) {
                    split_out[i] = 1;
                } else {
                    split_out[i] = 0;
                }
            } else {
                split_out[i] = 1;
            }
        });
}

/*
Godbolt snippet for testing

#include <array>
#include <cstdio>

template<int Na, int Nb>
void print(std::array<bool, Na> & foo, std::array<int, Nb> cursors){
    for (int i = 0; i < Na; ++i)
        printf("%d", foo[i]);
    printf("\n");

    for(int i : cursors){
        for(int j = 0 ; j < i ; j++) printf(" ");
        printf("|\n");
    }
}


int main(){
    auto a  = std::array<bool,11>{1,0,1,1,1,0,0,1,0,1,0};

    int i = 7;
    int before1 = i - 1;
    while (!a[before1])
        before1--;

    int before2 = before1 - 1;
    while (!a[before2])
        before2--;


    int next1 = i +1;
    while (!a[next1])
        next1++;

    print<11,4>(a, {next1,i,before1, before2});
}


*/

// #define OLD_BEHAVIOR
#define NEW_BEHAVIOR

#ifdef NEW_BEHAVIOR
    #define OFFSET
#endif

#ifdef OLD_BEHAVIOR
    #define OFFSET +1
#endif

template<class u_morton, class split_int>
void sycl_reduction_iteration(
    sham::DeviceQueue &queue,
    u32 morton_count,
    sham::DeviceBuffer<u_morton> &buf_morton,
    sham::DeviceBuffer<split_int> &buf_split_table_in,
    sham::DeviceBuffer<split_int> &buf_split_table_out) {

    sham::kernel_call(
        queue,
        sham::MultiRef{buf_morton, buf_split_table_in},
        sham::MultiRef{buf_split_table_out},
        morton_count,
        [_morton_cnt = morton_count](
            u32 i,
            const u_morton *__restrict m,
            const split_int *__restrict split_in,
            split_int *__restrict split_out) {
            auto DELTA = [=](i32 x, i32 y) {
                return sham::karras_delta(x, y, _morton_cnt, m);
            };

            // find index of preceding i-1 non duplicate morton code
            u32 before1 = i - 1;
            while (before1 <= _morton_cnt - 1 && !split_in[before1 OFFSET])
                before1--;

            // find index of preceding i-2 non duplicate morton code
            // safe bc delta(before1,before2) return -1 if any of the 2 are -1 because of order
            u32 before2 = before1 - 1;
            while (before2 <= _morton_cnt - 1 && !split_in[before2 OFFSET])
                before2--;

            // find index of next i+1 non duplicate morton code
            u32 next1 = i + 1;
            while (next1 <= _morton_cnt - 1 && !split_in[next1])
                next1++;

            int delt_0  = DELTA(i, next1);
            int delt_m  = DELTA(i, before1);
            int delt_mm = DELTA(before1, before2);

            if (!(delt_0 < delt_m && delt_mm < delt_m) && split_in[i]) {
                split_out[i] = 1;
            } else {
                split_out[i] = 0;
            }
        });
}

void update_morton_buf(
    sham::DeviceQueue &queue,
    u32 len,
    u32 val_ins,
    sham::DeviceBuffer<u32> &buf_src,
    sham::DeviceBuffer<u32> &buf_reduc_index_map) {

    sham::kernel_call(
        queue,
        sham::MultiRef{buf_src},
        sham::MultiRef{buf_reduc_index_map},
        len + 2,
        [_len = len, val = val_ins](u32 i, const u32 *__restrict src, u32 *__restrict dest) {
            if (i < _len) {
                dest[i] = src[i];
            } else if (i == _len) {
                dest[i] = val;
            } else if (i == _len + 1) {
                dest[i] = 0;
            }
        });
}

template<class split_int>
reduc_ret_t<split_int> make_indexmap(
    const sham::DeviceScheduler_ptr &dev_sched,
    u32 morton_count,
    sham::DeviceBuffer<split_int> &buf_split_table) {

    auto buf = shamalgs::numeric::stream_compact(dev_sched, buf_split_table, morton_count);

    u32 morton_leaf_count = buf.get_size();

    sham::DeviceBuffer<u32> buf_reduc_index_map(morton_leaf_count + 2, dev_sched);

    update_morton_buf(
        dev_sched->get_queue(), morton_leaf_count, morton_count, buf, buf_reduc_index_map);

    return {std::move(buf_reduc_index_map), morton_leaf_count};
}

template<class u_morton>
reduc_ret_t<u32> reduction_alg_impl(
    const sham::DeviceScheduler_ptr &dev_sched,
    u32 morton_count,
    sham::DeviceBuffer<u_morton> &buf_morton,
    u32 reduction_level) {

    sham::DeviceBuffer<u32> buf_split_table1(morton_count, dev_sched);
    sham::DeviceBuffer<u32> buf_split_table2(morton_count, dev_sched);

    sycl_generate_split_table<u_morton>(
        dev_sched->get_queue(), morton_count, buf_morton, buf_split_table1);

    for (unsigned int iter = 1; iter <= reduction_level; iter++) {

        if (iter % 2 == 0) {
            sycl_reduction_iteration<u_morton>(
                dev_sched->get_queue(),
                morton_count,
                buf_morton,
                buf_split_table2,
                buf_split_table1);
        } else {
            sycl_reduction_iteration<u_morton>(
                dev_sched->get_queue(),
                morton_count,
                buf_morton,
                buf_split_table1,
                buf_split_table2);
        }
    }

    auto get_correct_buf = [&]() {
        if ((reduction_level) % 2 == 0) {
            return std::move(buf_split_table1);
        } else {
            return std::move(buf_split_table2);
        }
    };

    sham::DeviceBuffer<u32> buf_split_table = get_correct_buf();

    return make_indexmap(dev_sched, morton_count, buf_split_table);
}

template<>
reduc_ret_t<u32> reduction_alg<u32>(
    const sham::DeviceScheduler_ptr &dev_sched,
    u32 morton_count,
    sham::DeviceBuffer<u32> &buf_morton,
    u32 reduction_level) {
    return reduction_alg_impl<u32>(dev_sched, morton_count, buf_morton, reduction_level);
}

template<>
reduc_ret_t<u32> reduction_alg<u64>(
    const sham::DeviceScheduler_ptr &dev_sched,
    u32 morton_count,
    sham::DeviceBuffer<u64> &buf_morton,
    u32 reduction_level) {
    return reduction_alg_impl<u64>(dev_sched, morton_count, buf_morton, reduction_level);
}

template<class u_morton>
void sycl_morton_remap_reduction(
    // in
    sham::DeviceQueue &queue,
    u32 morton_leaf_count,
    sham::DeviceBuffer<u32> &buf_reduc_index_map,
    sham::DeviceBuffer<u_morton> &buf_morton,
    // out
    sham::DeviceBuffer<u_morton> &buf_leaf_morton) {

    sham::kernel_call(
        queue,
        sham::MultiRef{buf_reduc_index_map, buf_morton},
        sham::MultiRef{buf_leaf_morton},
        morton_leaf_count,
        [](u32 i,
           const u32 *__restrict id_remaped,
           const u_morton *__restrict m,
           u_morton *__restrict m_remaped) {
            m_remaped[i] = m[id_remaped[i]];
        });
}

template void sycl_morton_remap_reduction<u32>(
    // in
    sham::DeviceQueue &queue,
    u32 morton_leaf_count,
    sham::DeviceBuffer<u32> &buf_reduc_index_map,
    sham::DeviceBuffer<u32> &buf_morton,
    // out
    sham::DeviceBuffer<u32> &buf_leaf_morton);

template void sycl_morton_remap_reduction<u64>(
    // in
    sham::DeviceQueue &queue,
    u32 morton_leaf_count,
    sham::DeviceBuffer<u32> &buf_reduc_index_map,
    sham::DeviceBuffer<u64> &buf_morton,
    // out
    sham::DeviceBuffer<u64> &buf_leaf_morton);
