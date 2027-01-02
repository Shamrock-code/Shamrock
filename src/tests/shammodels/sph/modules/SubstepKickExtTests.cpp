// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shambackends/math.hpp"
#include "shammodels/sph/modules/SubstepKickExt.hpp"
#include "shamtest/shamtest.hpp"

NEW_TEST(Unittest, "shammodels/sph/modules/SubstepKickExt", 1) {

    using Forces = shammodels::sph::modules::LinearVelocityDependentForces<f64_3>;

    f64_3 x = {1, 0.5, -0.3}, v = {0.2, -1, 0.4}, a_ext = {0.1, 0.3, -2};
    f64 h = 0.7;

    Forces forces{};
    forces.eta = 1.5;
    forces.add_lense_thirring({0, 0, 0}, {0.3, 0, 0.8});
    forces.add_lense_thirring({0, 2, 0}, {0, 0.5, 0});

    // on the spin axis, omega = 2 S / r^3 - 6 S / r^3
    {
        Forces axis{};
        axis.add_lense_thirring({0, 0, 1}, {0, 0, 0.5});
        f64_3 expected = {0, 0, -0.25};
        f64 err        = sycl::length(axis.omega({0, 0, 3}) - expected);
        REQUIRE_FLOAT_EQUAL(err, 0., 1e-15);
    }

    // the implicit kick solves v' = v + h (a + a_dep(x, v')) (Liptai & Price 2019, eq. 79)
    f64_3 v_impl = forces.kick_implicit(x, v, a_ext, h);
    f64 err_impl = sycl::length(v_impl - v - h * forces.total_acceleration(x, v_impl, a_ext));
    REQUIRE_FLOAT_EQUAL(err_impl, 0., 1e-14);

    // and the explicit one is its inverse (time reversibility)
    f64 err_inv = sycl::length(forces.kick_explicit(x, v_impl, a_ext, -h) - v);
    REQUIRE_FLOAT_EQUAL(err_inv, 0., 1e-14);
}
