// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shambase/integer.hpp"
#include "shambase/memory.hpp"
#include "shambase/stacktrace.hpp"
#include "shambase/time.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/EventList.hpp"
#include "shambackends/sycl.hpp"
#include "shambackends/sycl_utils.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamtest/PyScriptHandle.hpp"
#include "shamtest/details/TestResult.hpp"
#include "shamtest/shamtest.hpp"
#include <vector>

namespace shambase {}

NEW_TEST(Benchmark, "sycl/loop_perfs", 1) {

    std::vector<f64> speed_parfor;

    auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();
    auto &q        = shambase::get_check_ref(dev_sched).get_queue();

    auto fill_buf = [&](u32 sz, sham::DeviceBuffer<f32> &buf) {
        sham::EventList depends_list;
        f32 *acc = buf.get_write_access(depends_list);

        sycl::event e = q.submit(depends_list, [&](sycl::handler &cgh) {
            cgh.parallel_for(sycl::range<1>{sz}, [=](sycl::item<1> id) {
                acc[id] = id.get_linear_id();
            });
        });
        e.wait();
        buf.complete_event_state(e);
    };

    f64 exp_test = 1.2;

    shambase::BenchmarkResult res_parfor = shambase::benchmark_pow_len(
        [&](u32 sz) {
            sham::DeviceBuffer<f32> buf(sz, dev_sched);

            fill_buf(sz, buf);

            return shambase::timeit(
                [&]() {
                    sham::EventList depends_list;
                    f32 *acc = buf.get_write_access(depends_list);

                    sycl::event e = q.submit(depends_list, [&](sycl::handler &cgh) {
                        cgh.parallel_for(sycl::range<1>{sz}, [=](sycl::item<1> id) {
                            auto tmp = acc[id];
                            acc[id]  = tmp * tmp;
                        });
                    });
                    e.wait();
                    buf.complete_event_state(e);
                },
                5);
        },
        10,
        1e9,
        exp_test);

    shambase::BenchmarkResult res_ndrange = shambase::benchmark_pow_len(
        [&](u32 sz) {
            sham::DeviceBuffer<f32> buf(sz, dev_sched);

            fill_buf(sz, buf);

            constexpr u32 gsize = 8;
            u32 group_cnt       = shambase::group_count(sz, gsize);

            u32 len = group_cnt * gsize;

            return shambase::timeit(
                [&]() {
                    sham::EventList depends_list;
                    f32 *acc = buf.get_write_access(depends_list);

                    sycl::event e = q.submit(depends_list, [&](sycl::handler &cgh) {
                        cgh.parallel_for(sycl::nd_range<1>{len, gsize}, [=](sycl::nd_item<1> id) {
                            u32 gid = id.get_global_linear_id();

                            if (gid >= sz)
                                return;

                            auto tmp = acc[gid];
                            acc[gid] = tmp * tmp;
                        });
                    });
                    e.wait();
                    buf.complete_event_state(e);
                },
                5);
        },
        10,
        1e9,
        exp_test);

    shambase::BenchmarkResult res_shampar = shambase::benchmark_pow_len(
        [&](u32 sz) {
            sham::DeviceBuffer<f32> buf(sz, dev_sched);

            fill_buf(sz, buf);

            constexpr u32 gsize = 8;
            u32 group_cnt       = shambase::group_count(sz, gsize);

            u32 len = group_cnt * gsize;

            return shambase::timeit(
                [&]() {
                    sham::EventList depends_list;
                    f32 *acc = buf.get_write_access(depends_list);

                    sycl::event e = q.submit(depends_list, [&](sycl::handler &cgh) {
                        shambase::parallel_for(cgh, sz, "test_kernel", [=](u64 gid) {
                            auto tmp = acc[gid];
                            acc[gid] = tmp * tmp;
                        });
                    });
                    e.wait();
                    buf.complete_event_state(e);
                },
                5);
        },
        10,
        1e9,
        exp_test);

    PyScriptHandle hdnl{};

    hdnl.data()["x"]              = res_parfor.counts;
    hdnl.data()["yparforbuf"]     = res_parfor.times;
    hdnl.data()["yndrangeforbuf"] = res_ndrange.times;
    hdnl.data()["yshamrockpar"]   = res_shampar.times;

    hdnl.exec(R"(
        import matplotlib.pyplot as plt
        import numpy as np

        X = np.array(x)

        Y = np.array(yparforbuf)
        plt.plot(X,Y/X,label = "parallel for (DeviceBuffer) ")

        Y = np.array(yndrangeforbuf)
        plt.plot(X,Y/X,label = "ndrange for (DeviceBuffer) ")

        Y = np.array(yshamrockpar)
        plt.plot(X,Y/X,label = "shamrock parallel for (DeviceBuffer) ")

        plt.xlabel("s")
        plt.ylabel("N/t")

        plt.xscale('log')
        plt.yscale('log')

        plt.legend()

        plt.savefig("tests/figures/perfparfor.pdf")
    )");
}
