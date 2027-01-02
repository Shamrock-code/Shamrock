// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shambase/numeric_limits.hpp"
#include "shammodels/sph/modules/Substepping.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamtest/shamtest.hpp"
#include <functional>
#include <stdexcept>
#include <vector>

namespace {

    /// Runs the substeps of a SPH step, with an external force timestep depending on the time
    std::vector<f64> get_substeps(
        f64 dt_sph, std::function<f64(f64)> dt_ext_cfl, u32 max_substeps = 1000) {
        using namespace shamrock::solvergraph;

        auto make_edge = [](auto value) {
            auto e  = IDataEdge<decltype(value)>::make_shared("e", "e");
            e->data = value;
            return e;
        };

        auto dt_sph_edge  = make_edge(dt_sph);
        auto dt_ext_gas   = make_edge(dt_ext_cfl(0));
        auto dt_sink_sink = make_edge(shambase::get_max<f64>());
        auto time_left    = make_edge(f64{-1});
        auto n_substeps   = make_edge(u32{42});
        auto do_substep   = make_edge(false);
        auto dt_ext       = make_edge(f64{-1});
        auto dt_ext_half  = make_edge(f64{-1});

        shammodels::sph::modules::SubstepBegin<f64> begin{max_substeps};
        begin.set_edges(dt_sph_edge, dt_ext_gas, dt_sink_sink, time_left, n_substeps, do_substep);

        shammodels::sph::modules::SubstepComputeDt<f64> compute_dt{};
        compute_dt.set_edges(
            dt_ext_gas, dt_sink_sink, time_left, n_substeps, do_substep, dt_ext, dt_ext_half);

        std::vector<f64> ret{};
        f64 t = 0;

        begin.evaluate();
        while (do_substep->data) {
            compute_dt.evaluate();
            ret.push_back(dt_ext->data);
            REQUIRE_EQUAL(dt_ext_half->data, dt_ext->data / 2);
            REQUIRE_EQUAL(n_substeps->data, u32(ret.size()));

            t += dt_ext->data;
            dt_ext_gas->data = dt_ext_cfl(t);
        }
        REQUIRE_EQUAL(time_left->data, f64{0});

        return ret;
    }

} // namespace

NEW_TEST(Unittest, "shammodels/sph/modules/Substepping", 1) {

    // no limit, or zero length step: a single substep, exactly equal to the step
    REQUIRE_EQUAL(
        get_substeps(
            0.3,
            [](f64) {
                return shambase::get_max<f64>();
            }),
        (std::vector<f64>{0.3}));
    REQUIRE_EQUAL(
        get_substeps(
            0,
            [](f64) {
                return 0.1;
            }),
        (std::vector<f64>{0}));

    // constant timestep: m equal substeps (Liptai & Price 2019, eq. 85)
    {
        auto substeps = get_substeps(1, [](f64) {
            return 0.3;
        });
        REQUIRE_EQUAL(substeps.size(), size_t{4});
        for (f64 dt : substeps) {
            REQUIRE_FLOAT_EQUAL(dt, 0.25, 1e-14);
        }
    }

    // varying timestep: every substep satisfies it, and they cover the whole step
    {
        auto dt_cfl = [](f64 t) {
            return 1e-3 + (t - 0.6) * (t - 0.6) * 0.3;
        };
        auto substeps = get_substeps(1, dt_cfl);

        f64 t = 0;
        for (f64 dt : substeps) {
            REQUIRE(dt > 0 && dt <= dt_cfl(t));
            t += dt;
        }
        REQUIRE_FLOAT_EQUAL(t, 1., 1e-13);
        // more than estimated at the beginning of the step
        REQUIRE(substeps.size() > 10);
    }

    // too many substeps at the beginning of the step
    REQUIRE_EXCEPTION_THROW(
        get_substeps(
            1,
            [](f64) {
                return 1e-3;
            },
            10),
        std::runtime_error);

    // the timestep becomes zero during the step
    REQUIRE_EXCEPTION_THROW(
        get_substeps(
            1,
            [](f64 t) {
                return t > 0.5 ? 0. : 0.1;
            }),
        std::runtime_error);
}
