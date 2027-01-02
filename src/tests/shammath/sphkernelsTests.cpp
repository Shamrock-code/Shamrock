// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shambase/constants.hpp"
#include "shambase/memory.hpp"
#include "shambase/time.hpp"
#include "shamalgs/details/random/random.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/EventList.hpp"
#include "shambackends/sycl_utils.hpp"
#include "shammath/derivatives.hpp"
#include "shammath/integrator.hpp"
#include "shammath/sphkernels.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamsys/legacy/log.hpp"
#include "shamtest/PyScriptHandle.hpp"
#include "shamtest/details/TestResult.hpp"
#include "shamtest/shamtest.hpp"
#include <cmath>
#include <limits>
#include <vector>

template<class Ker>
inline void validate_kernel_3d(
    typename Ker::Tscal tol, typename Ker::Tscal dx, typename Ker::Tscal dx_int) {

    using namespace shambase::constants;

    using Tscal = typename Ker::Tscal;

    // test finite support
    REQUIRE_EQUAL(Ker::f(Ker::Rkern), 0);
    REQUIRE_EQUAL(Ker::W_3d(Ker::Rkern, 1), 0);

    Tscal gen_norm3d = Ker::Generator::norm_3d;

    // test f <-> W scale relations
    REQUIRE_EQUAL(gen_norm3d * Ker::f(Ker::Rkern), Ker::W_3d(Ker::Rkern, 1));
    REQUIRE_EQUAL(gen_norm3d * Ker::f(Ker::Rkern / 2), Ker::W_3d(Ker::Rkern / 2, 1));
    REQUIRE_EQUAL(gen_norm3d * Ker::f(Ker::Rkern / 3), Ker::W_3d(Ker::Rkern / 3, 1));
    REQUIRE_EQUAL(gen_norm3d * Ker::f(Ker::Rkern / 4), Ker::W_3d(Ker::Rkern / 4, 1));

    REQUIRE_EQUAL(gen_norm3d * Ker::f(Ker::Rkern) / 8, Ker::W_3d(2 * Ker::Rkern, 2));
    REQUIRE_EQUAL(gen_norm3d * Ker::f(Ker::Rkern / 2) / 8, Ker::W_3d(2 * Ker::Rkern / 2, 2));
    REQUIRE_EQUAL(gen_norm3d * Ker::f(Ker::Rkern / 3) / 8, Ker::W_3d(2 * Ker::Rkern / 3, 2));
    REQUIRE_EQUAL(gen_norm3d * Ker::f(Ker::Rkern / 4) / 8, Ker::W_3d(2 * Ker::Rkern / 4, 2));

    // test df <-> dW scale relations
    REQUIRE_EQUAL(gen_norm3d * Ker::df(Ker::Rkern), Ker::dW_3d(Ker::Rkern, 1));
    REQUIRE_EQUAL(gen_norm3d * Ker::df(Ker::Rkern / 2), Ker::dW_3d(Ker::Rkern / 2, 1));
    REQUIRE_EQUAL(gen_norm3d * Ker::df(Ker::Rkern / 3), Ker::dW_3d(Ker::Rkern / 3, 1));
    REQUIRE_EQUAL(gen_norm3d * Ker::df(Ker::Rkern / 4), Ker::dW_3d(Ker::Rkern / 4, 1));

    REQUIRE_EQUAL(gen_norm3d * Ker::df(Ker::Rkern) / 16, Ker::dW_3d(2 * Ker::Rkern, 2));
    REQUIRE_EQUAL(gen_norm3d * Ker::df(Ker::Rkern / 2) / 16, Ker::dW_3d(2 * Ker::Rkern / 2, 2));
    REQUIRE_EQUAL(gen_norm3d * Ker::df(Ker::Rkern / 3) / 16, Ker::dW_3d(2 * Ker::Rkern / 3, 2));
    REQUIRE_EQUAL(gen_norm3d * Ker::df(Ker::Rkern / 4) / 16, Ker::dW_3d(2 * Ker::Rkern / 4, 2));

    // is integral of W == 1 (1d)
    Tscal integ_1d = shammath::integ_riemann_sum<Tscal>(0, Ker::Rkern, dx_int, [](Tscal x) {
        return 2 * Ker::W_1d(x, 1);
    });

    REQUIRE_FLOAT_EQUAL(integ_1d, 1., tol);

    // is integral of W == 1 (2d)

    Tscal integ_2d = shammath::integ_riemann_sum<Tscal>(0, Ker::Rkern, dx_int, [](Tscal x) {
        return 2 * pi<Tscal> * x * Ker::W_2d(x, 1);
    });

    REQUIRE_FLOAT_EQUAL(integ_2d, 1., tol);

    // is integral of W == 1 (3d)

    Tscal integ_3d = shammath::integ_riemann_sum<Tscal>(0, Ker::Rkern, dx_int, [](Tscal x) {
        return 4 * pi<Tscal> * x * x * Ker::W_3d(x, 1);
    });
    REQUIRE_FLOAT_EQUAL(integ_3d, 1., tol);

    // is df = f' ?
    Tscal L2_sum = 0;
    Tscal step   = 0.01;

    const int num_steps = static_cast<int>(std::ceil(Ker::Rkern / step));
    for (int i = 0; i < num_steps; i++) {
        const Tscal x = i * step;
        Tscal diff    = Ker::df(x) - shammath::derivative_upwind<Tscal>(x, dx, [](Tscal x) {
                         return Ker::f(x);
                        });
        diff *= gen_norm3d;
        L2_sum += diff * diff * step;
    }

    REQUIRE_FLOAT_EQUAL(L2_sum, 0, tol);
}

NEW_TEST(Unittest, "shammath/sphkernels/M4", 1) {
    validate_kernel_3d<shammath::M4<f32>>(1e-3, 1e-4, 1e-3);
    validate_kernel_3d<shammath::M4<f64>>(1e-5, 1e-5, 1e-5);
}

NEW_TEST(Unittest, "shammath/sphkernels/M4DH", 1) {
    validate_kernel_3d<shammath::M4DH<f32>>(1e-3, 1e-4, 1e-3);
    validate_kernel_3d<shammath::M4DH<f64>>(1e-5, 1e-5, 1e-5);
}

NEW_TEST(Unittest, "shammath/sphkernels/M4DH3", 1) {
    validate_kernel_3d<shammath::M4DH3<f32>>(1e-3, 1e-4, 1e-3);
    validate_kernel_3d<shammath::M4DH3<f64>>(1e-5, 1e-5, 1e-5);
}

NEW_TEST(Unittest, "shammath/sphkernels/M4DH5", 1) {
    validate_kernel_3d<shammath::M4DH5<f32>>(1e-3, 1e-4, 1e-3);
    validate_kernel_3d<shammath::M4DH5<f64>>(1e-5, 1e-5, 1e-5);
}

NEW_TEST(Unittest, "shammath/sphkernels/M4DH7", 1) {
    validate_kernel_3d<shammath::M4DH7<f32>>(1e-3, 1e-4, 1e-3);
    validate_kernel_3d<shammath::M4DH7<f64>>(1e-5, 1e-5, 1e-5);
}

NEW_TEST(Unittest, "shammath/sphkernels/M4Shift2", 1) {
    validate_kernel_3d<shammath::M4Shift2<f32>>(1e-3, 1e-4, 1e-3);
    validate_kernel_3d<shammath::M4Shift2<f64>>(1e-5, 1e-5, 1e-5);
}

NEW_TEST(Unittest, "shammath/sphkernels/M4Shift4", 1) {
    validate_kernel_3d<shammath::M4Shift4<f32>>(1e-3, 1e-4, 1e-3);
    validate_kernel_3d<shammath::M4Shift4<f64>>(1e-5, 1e-5, 1e-5);
}

NEW_TEST(Unittest, "shammath/sphkernels/M4Shift8", 1) {
    validate_kernel_3d<shammath::M4Shift8<f32>>(1e-3, 1e-4, 1e-3);
    validate_kernel_3d<shammath::M4Shift8<f64>>(1e-5, 1e-5, 1e-5);
}

NEW_TEST(Unittest, "shammath/sphkernels/M4Shift16", 1) {
    validate_kernel_3d<shammath::M4Shift16<f32>>(1e-3, 1e-4, 1e-3);
    validate_kernel_3d<shammath::M4Shift16<f64>>(1e-5, 1e-5, 1e-5);
}

NEW_TEST(Unittest, "shammath/sphkernels/M5", 1) {
    validate_kernel_3d<shammath::M5<f32>>(1e-3, 1e-4, 1e-3);
    validate_kernel_3d<shammath::M5<f64>>(1e-5, 1e-5, 1e-5);
}

NEW_TEST(Unittest, "shammath/sphkernels/M6", 1) {
    validate_kernel_3d<shammath::M6<f32>>(1e-3, 1e-3, 1e-3);
    validate_kernel_3d<shammath::M6<f64>>(1e-5, 1e-5, 1e-5);
}

NEW_TEST(Unittest, "shammath/sphkernels/M7", 1) {
    validate_kernel_3d<shammath::M7<f32>>(1e-3, 1e-3, 1e-3);
    validate_kernel_3d<shammath::M7<f64>>(1e-5, 1e-5, 1e-5);
}

NEW_TEST(Unittest, "shammath/sphkernels/M8", 1) {
    validate_kernel_3d<shammath::M8<f32>>(1e-3, 1e-3, 1e-3);
    // TODO check why do we need to reduce tol for 2D integ, value from T. Tricco 2019
    validate_kernel_3d<shammath::M8<f64>>(1e-3, 1e-5, 1e-6);
}

NEW_TEST(Unittest, "shammath/sphkernels/M9", 1) {
    validate_kernel_3d<shammath::M9<f32>>(1e-3, 1e-3, 1e-3);
    validate_kernel_3d<shammath::M9<f64>>(1e-5, 1e-5, 1e-5);
}

NEW_TEST(Unittest, "shammath/sphkernels/M10", 1) {
    validate_kernel_3d<shammath::M10<f32>>(1e-3, 1e-3, 1e-3);
    validate_kernel_3d<shammath::M10<f64>>(1e-5, 1e-5, 1e-5);
}

NEW_TEST(Unittest, "shammath/sphkernels/C2", 1) {
    validate_kernel_3d<shammath::C2<f32>>(1e-3, 1e-4, 1e-3);
    validate_kernel_3d<shammath::C2<f64>>(1e-5, 1e-5, 1e-5);
}

NEW_TEST(Unittest, "shammath/sphkernels/C4", 1) {
    validate_kernel_3d<shammath::C4<f32>>(1e-3, 1e-4, 1e-3);
    validate_kernel_3d<shammath::C4<f64>>(1e-5, 1e-5, 1e-5);
}

NEW_TEST(Unittest, "shammath/sphkernels/C6", 1) {
    validate_kernel_3d<shammath::C6<f32>>(1e-3, 1e-3, 1e-3);
    validate_kernel_3d<shammath::C6<f64>>(1e-5, 1e-5, 1e-5);
}

NEW_TEST(Unittest, "shammath/sphkernels/TGauss3", 1) {
    validate_kernel_3d<shammath::TGauss3<f32>>(1e-3, 1e-4, 1e-3);
    validate_kernel_3d<shammath::TGauss3<f64>>(1e-5, 1e-5, 1e-5);
}

NEW_TEST(Unittest, "shammath/sphkernels/TGauss5", 1) {
    validate_kernel_3d<shammath::TGauss5<f32>>(1e-3, 1e-4, 1e-3);
    validate_kernel_3d<shammath::TGauss5<f64>>(1e-5, 1e-5, 1e-5);
}

/**
 * @brief Check the symmetric f3d_integ_z against the plain Riemann sum
 *
 * The symmetric version drops the z = -Rkern sample (f(Rkern) == 0), adds each mirrored sample
 * twice and factors out the step, which reorders the floating point sum, hence the few ulp per
 * term tolerance.
 */
template<class Ker, int np>
inline void validate_f3d_integ_z_symmetric() {
    using Tscal = typename Ker::Tscal;

    auto reference = [](Tscal x) {
        return shammath::integ_riemann_sum<Tscal>(
            -Ker::Rkern, Ker::Rkern, Ker::Rkern / np, [&](Tscal z) {
                return Ker::f(sycl::sqrt(sycl::fma(z, z, x * x)));
            });
    };

    const Tscal tol = 4 * (2 * np) * std::numeric_limits<Tscal>::epsilon() * reference(0);

    const int n_samples = 4096;
    u32 mismatch        = 0;
    for (int i = 0; i <= n_samples; i++) {
        Tscal x   = (Tscal(i) / Tscal(n_samples)) * (Ker::Rkern + Tscal(0.5));
        Tscal ref = reference(x);
        mismatch += !(sycl::fabs(Ker::f3d_integ_z(x, np) - ref) <= tol);
        mismatch += !(sycl::fabs(Ker::template f3d_integ_z<np>(x) - ref) <= tol);
    }

    REQUIRE_EQUAL_NAMED("np = " + std::to_string(np), mismatch, 0_u32);
}

template<class Ker>
inline void validate_f3d_integ_z_symmetric_all_np() {
    validate_f3d_integ_z_symmetric<Ker, 4>();
    validate_f3d_integ_z_symmetric<Ker, 8>();
    validate_f3d_integ_z_symmetric<Ker, 16>();
    validate_f3d_integ_z_symmetric<Ker, 32>();
}

template<template<class> class Ker>
inline void validate_f3d_integ_z_symmetric_all_types() {
    validate_f3d_integ_z_symmetric_all_np<Ker<f32>>();
    validate_f3d_integ_z_symmetric_all_np<Ker<f64>>();
}

NEW_TEST(Unittest, "shammath/sphkernels/f3d_integ_z_symmetric", 1) {
    validate_f3d_integ_z_symmetric_all_types<shammath::M4>();
    validate_f3d_integ_z_symmetric_all_types<shammath::M4DH>();
    validate_f3d_integ_z_symmetric_all_types<shammath::M4DH3>();
    validate_f3d_integ_z_symmetric_all_types<shammath::M4DH5>();
    validate_f3d_integ_z_symmetric_all_types<shammath::M4DH7>();
    validate_f3d_integ_z_symmetric_all_types<shammath::M4Shift2>();
    validate_f3d_integ_z_symmetric_all_types<shammath::M4Shift4>();
    validate_f3d_integ_z_symmetric_all_types<shammath::M4Shift8>();
    validate_f3d_integ_z_symmetric_all_types<shammath::M4Shift16>();
    validate_f3d_integ_z_symmetric_all_types<shammath::M5>();
    validate_f3d_integ_z_symmetric_all_types<shammath::M6>();
    validate_f3d_integ_z_symmetric_all_types<shammath::M7>();
    validate_f3d_integ_z_symmetric_all_types<shammath::M8>();
    validate_f3d_integ_z_symmetric_all_types<shammath::M9>();
    validate_f3d_integ_z_symmetric_all_types<shammath::M10>();
    validate_f3d_integ_z_symmetric_all_types<shammath::C2>();
    validate_f3d_integ_z_symmetric_all_types<shammath::C4>();
    validate_f3d_integ_z_symmetric_all_types<shammath::C6>();
    validate_f3d_integ_z_symmetric_all_types<shammath::TGauss3>();
    validate_f3d_integ_z_symmetric_all_types<shammath::TGauss5>();
}

struct Outplot {
    std::vector<f64> val_W1;
    std::vector<f64> val_dW1;
    std::vector<f64> val_dW1_num;
};

template<class Ker>
Outplot gen_plot(std::vector<f64> &xin) {
    Outplot out;

    using Tscal = typename Ker::Tscal;

    for (f64 x : xin) {
        out.val_W1.push_back(Ker::W_3d(x, 1));
        out.val_dW1.push_back(Ker::dW_3d(x, 1));
        out.val_dW1_num.push_back(shammath::derivative_upwind<Tscal>(x, 0.0001, [](Tscal x) {
            return Ker::W_3d(x, 1);
        }));
    }

    return out;
}

NEW_TEST(ValidationTest, "shammath/sphkernels_plotall", 1) {

    std::vector<f64> X;

    f64 step = 0.01;
    for (f64 x = 0; x < 3; x += step) {
        X.push_back(x);
    }

    Outplot m4 = gen_plot<shammath::M4<f64>>(X);
    Outplot m5 = gen_plot<shammath::M5<f64>>(X);
    Outplot m6 = gen_plot<shammath::M6<f64>>(X);

    Outplot c2 = gen_plot<shammath::C2<f64>>(X);
    Outplot c4 = gen_plot<shammath::C4<f64>>(X);
    Outplot c6 = gen_plot<shammath::C6<f64>>(X);

    PyScriptHandle hdnl{};

    hdnl.data()["X"] = X;

    hdnl.data()["m4"]      = m4.val_W1;
    hdnl.data()["m4_d"]    = m4.val_dW1;
    hdnl.data()["m4_dnum"] = m4.val_dW1_num;

    hdnl.data()["m5"]      = m5.val_W1;
    hdnl.data()["m5_d"]    = m5.val_dW1;
    hdnl.data()["m5_dnum"] = m5.val_dW1_num;

    hdnl.data()["m6"]      = m6.val_W1;
    hdnl.data()["m6_d"]    = m6.val_dW1;
    hdnl.data()["m6_dnum"] = m6.val_dW1_num;

    hdnl.data()["c2"]      = c2.val_W1;
    hdnl.data()["c2_d"]    = c2.val_dW1;
    hdnl.data()["c2_dnum"] = c2.val_dW1_num;

    hdnl.data()["c4"]      = c4.val_W1;
    hdnl.data()["c4_d"]    = c4.val_dW1;
    hdnl.data()["c4_dnum"] = c4.val_dW1_num;

    hdnl.data()["c6"]      = c6.val_W1;
    hdnl.data()["c6_d"]    = c6.val_dW1;
    hdnl.data()["c6_dnum"] = c6.val_dW1_num;

    hdnl.exec(R"(
        import numpy as np
        import matplotlib.pyplot as plt

        plt.style.use('custom_style.mplstyle')

        fig,axs = plt.subplots(nrows=2,ncols=3,figsize=(15,6))

        axs[0,0].plot(X,m4,c = 'black',label = "W")
        axs[0,0].plot(X,m4_d,'--',c = 'black',label = "dW")

        axs[0,1].plot(X,m5,c = 'black',label = "W")
        axs[0,1].plot(X,m5_d,'--',c = 'black',label = "dW")

        axs[0,2].plot(X,m6,c = 'black',label = "W")
        axs[0,2].plot(X,m6_d,'--',c = 'black',label = "dW")

        axs[1,0].plot(X,c2,c = 'black',label = "W")
        axs[1,0].plot(X,c2_d,'--',c = 'black',label = "dW")

        axs[1,1].plot(X,c4,c = 'black',label = "W")
        axs[1,1].plot(X,c4_d,'--',c = 'black',label = "dW")

        axs[1,2].plot(X,c6,c = 'black',label = "W")
        axs[1,2].plot(X,c6_d,'--',c = 'black',label = "dW")


        axs[0,0].set_title('M4')
        axs[0,1].set_title('M5')
        axs[0,2].set_title('M6')
        axs[1,0].set_title('C2')
        axs[1,1].set_title('C4')
        axs[1,2].set_title('C6')

        axs[0,0].set_xlabel(r"$x$")
        axs[0,1].set_xlabel(r"$x$")
        axs[0,2].set_xlabel(r"$x$")
        axs[1,0].set_xlabel(r"$x$")
        axs[1,1].set_xlabel(r"$x$")
        axs[1,2].set_xlabel(r"$x$")

        axs[0,0].legend()

        plt.tight_layout()

        plt.savefig("tests/figures/sph_kernels.pdf")

    )");

    TEX_REPORT(R"==(

        \begin{figure}[ht!]
        \center
        \includegraphics[width=0.95\linewidth]{figures/sph_kernels.pdf}
        \caption{SPH kernels implemented in shamrock}
        \end{figure}

    )==")
}

template<class Ker>
f64 benchmark_sph_kernel(u32 N) {

    using Tscal = typename Ker::Tscal;

    auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();
    auto &q        = shambase::get_check_ref(dev_sched).get_queue();

    sham::DeviceBuffer<Tscal> dist
        = shamalgs::random::mock_buffer_usm<Tscal>(dev_sched, 0x111, N, 0, Ker::Rkern);
    sham::DeviceBuffer<Tscal> result(N, dev_sched);

    shamsys::instance::get_compute_queue().wait_and_throw();

    return shambase::timeit(
        [&]() {
            sham::EventList depends_list;
            const Tscal *x = dist.get_read_access(depends_list);
            Tscal *f       = result.get_write_access(depends_list);

            sycl::event e = q.submit(depends_list, [&](sycl::handler &cgh) {
                shambase::parallel_for(cgh, N, "test sph kernel", [=](u32 i) {
                    f[i] = Ker::W_3d(x[i], 1);
                });
            });
            e.wait();

            dist.complete_event_state(e);
            result.complete_event_state(e);
        },
        4);
}

NEW_TEST(Benchmark, "shammath/sphkernels_performance", 1) {
    f64 m6_f32 = benchmark_sph_kernel<shammath::M6<f32>>(10000000);
    f64 m6_f64 = benchmark_sph_kernel<shammath::M6<f64>>(10000000);

    f64 m5_f32 = benchmark_sph_kernel<shammath::M5<f32>>(10000000);
    f64 m5_f64 = benchmark_sph_kernel<shammath::M5<f64>>(10000000);

    f64 m4_f32 = benchmark_sph_kernel<shammath::M4<f32>>(10000000);
    f64 m4_f64 = benchmark_sph_kernel<shammath::M4<f64>>(10000000);

    f64 c2_f32 = benchmark_sph_kernel<shammath::C2<f32>>(10000000);
    f64 c2_f64 = benchmark_sph_kernel<shammath::C2<f64>>(10000000);

    f64 c4_f32 = benchmark_sph_kernel<shammath::C4<f32>>(10000000);
    f64 c4_f64 = benchmark_sph_kernel<shammath::C4<f64>>(10000000);

    f64 c6_f32 = benchmark_sph_kernel<shammath::C6<f32>>(10000000);
    f64 c6_f64 = benchmark_sph_kernel<shammath::C6<f64>>(10000000);

    PyScriptHandle hdnl{};

    hdnl.data()["m6_f32"] = m6_f32;
    hdnl.data()["m6_f64"] = m6_f64;

    hdnl.data()["m5_f32"] = m5_f32;
    hdnl.data()["m5_f64"] = m5_f64;

    hdnl.data()["m4_f32"] = m4_f32;
    hdnl.data()["m4_f64"] = m4_f64;

    hdnl.data()["c2_f32"] = c2_f32;
    hdnl.data()["c2_f64"] = c2_f64;

    hdnl.data()["c4_f32"] = c4_f32;
    hdnl.data()["c4_f64"] = c4_f64;

    hdnl.data()["c6_f32"] = c6_f32;
    hdnl.data()["c6_f64"] = c6_f64;

    hdnl.exec(R"(
        import numpy as np
        import matplotlib.pyplot as plt

        plt.style.use('custom_style.mplstyle')

        data_f32 = [m4_f32,m5_f32,m6_f32,c2_f32,c4_f32,c6_f32]
        data_f64 = [m4_f64,m5_f64,m6_f64,c2_f64,c4_f64,c6_f64]
        labels = ['M4','M5','M6','C2','C4','C6']

        plt.xticks(range(len(labels)), labels)
        plt.xlabel('Kernel')
        plt.ylabel('benchmark time')

        width = 0.3
        plt.bar(np.arange(len(data_f32)), data_f32, width=width)
        plt.bar(np.arange(len(data_f64))+width, data_f64, width=width)

        plt.tight_layout()

        plt.savefig("sph_kernel_performance.pdf")

    )");
}
