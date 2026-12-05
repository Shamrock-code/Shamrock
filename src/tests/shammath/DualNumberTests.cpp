// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shambase/aliases_float.hpp"
#include "shammath/DualNumber.hpp"
#include "shamtest/shamtest.hpp"
#include <cmath>

namespace {
    using D3 = shammath::DualNumber<f64, 3>;

    /// test function exercising every operation: +, -, *, / (dual and scalar), sqrt
    template<class U>
    U test_fn(U x, U y, U z) {
        U a = x * x * y - 3 * z + 0.5;
        U b = (1. + z * z) / (y - 0.25 * x);
        U c = shammath::ad::sqrt(x * y + z * z) / 2;
        U d = 2. / (x + y + z) - (-x);
        return a * b + c - d;
    }
} // namespace

NEW_TEST(Unittest, "shammath/DualNumber/elementary", 1) {

    D3 x = D3::variable(1.7, 0);
    D3 y = D3::variable(-0.4, 1);

    // constants have zero gradient
    D3 c = 3.;
    REQUIRE_EQUAL(c.val, 3.);
    REQUIRE_EQUAL(c.grad[0], 0.);

    // product rule
    D3 p = x * y;
    REQUIRE_FLOAT_EQUAL(p.grad[0], -0.4, 1e-16);
    REQUIRE_FLOAT_EQUAL(p.grad[1], 1.7, 1e-16);
    REQUIRE_EQUAL(p.grad[2], 0.);

    // quotient rule, d(x/y)/dy = -x/y^2
    D3 q = x / y;
    REQUIRE_FLOAT_EQUAL(q.grad[0], 1. / -0.4, 1e-15);
    REQUIRE_FLOAT_EQUAL(q.grad[1], -1.7 / (0.4 * 0.4), 1e-14);

    // d(1/x)/dx = -1/x^2
    D3 inv = 1 / x;
    REQUIRE_FLOAT_EQUAL(inv.val, 1. / 1.7, 1e-16);
    REQUIRE_FLOAT_EQUAL(inv.grad[0], -1. / (1.7 * 1.7), 1e-16);

    // d(sqrt x)/dx = 1 / (2 sqrt x)
    D3 s = shammath::ad::sqrt(x);
    REQUIRE_FLOAT_EQUAL(s.val, std::sqrt(1.7), 1e-16);
    REQUIRE_FLOAT_EQUAL(s.grad[0], 0.5 / std::sqrt(1.7), 1e-16);

    // ad::value and ad::sqrt on plain scalars
    REQUIRE_EQUAL(shammath::ad::value(2.5), 2.5);
    REQUIRE_EQUAL(shammath::ad::value(x), 1.7);
    REQUIRE_FLOAT_EQUAL(shammath::ad::sqrt(2.), std::sqrt(2.), 1e-16);
}

NEW_TEST(Unittest, "shammath/DualNumber/gradient_vs_finite_differences", 1) {

    f64 x0 = 0.8, y0 = 1.3, z0 = -0.6;

    D3 f = test_fn(D3::variable(x0, 0), D3::variable(y0, 1), D3::variable(z0, 2));

    // the dual evaluation gives the same value as the plain one
    REQUIRE_FLOAT_EQUAL(f.val, test_fn(x0, y0, z0), 1e-14);

    // gradient against 4th order centred differences
    f64 h    = 1e-3;
    auto fd4 = [&](int i) {
        auto ev = [&](f64 s) {
            f64 X[3] = {x0, y0, z0};
            X[i] += s;
            return test_fn(X[0], X[1], X[2]);
        };
        return (-ev(2 * h) + 8 * ev(h) - 8 * ev(-h) + ev(-2 * h)) / (12 * h);
    };

    for (int i = 0; i < 3; i++) {
        REQUIRE_FLOAT_EQUAL(f.grad[i], fd4(i), 1e-9);
    }
}
