// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shambase/numeric_limits.hpp"
#include "shammodels/sph/modules/ComputeCFLSinkGas.hpp"
#include "shamrock/solvergraph/Field.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamtest/shamtest.hpp"
#include <cmath>
#include <memory>
#include <vector>

namespace {

    /// Runs ComputeCFLSinkGas on a single patch, cfl_dt being dt_init before the call
    std::vector<f64> get_dt(
        std::vector<f64_3> xyz,
        std::vector<f64_3> sink_pos,
        std::vector<f64> sink_mass,
        std::vector<f64> sink_racc,
        f64 dt_init) {
        using namespace shamrock::solvergraph;

        auto make_edge = [](auto value) {
            auto e  = IDataEdge<decltype(value)>::make_shared("e", "e");
            e->data = value;
            return e;
        };

        auto sizes = std::make_shared<Indexes<u32>>("", "");
        sizes->indexes.add_obj(0, u32(xyz.size()));

        auto pos = std::make_shared<Field<f64_3>>(1, "", "");
        pos->ensure_sizes(sizes->indexes);
        pos->get_buf(0).copy_from_stdvec(xyz);

        auto dt = std::make_shared<Field<f64>>(1, "", "");
        dt->ensure_sizes(sizes->indexes);
        dt->get_buf(0).copy_from_stdvec(std::vector<f64>(xyz.size(), dt_init));

        // G = 2, C_force = 0.25, eta_phi = 0.05
        shammodels::sph::modules::ComputeCFLSinkGas<f64_3> node{};
        node.set_edges(
            make_edge(f64{2}),
            make_edge(f64{0.25}),
            make_edge(f64{0.05}),
            make_edge(f64{1e-6}),
            sizes,
            pos,
            make_edge(sink_pos),
            make_edge(sink_mass),
            make_edge(sink_racc),
            dt);
        node.evaluate();

        return dt->get_buf(0).copy_to_stdvec();
    }

} // namespace

NEW_TEST(Unittest, "shammodels/sph/modules/ComputeCFLSinkGas", 1) {

    f64 inf = shambase::get_infty<f64>();

    // a single sink: C_force eta_phi sqrt(r^3 / (G M)), no limit within the accretion radius
    {
        auto dt = get_dt({{2, 0, 0}, {0, 0, 0.5}, {0.05, 0, 0}}, {{0, 0, 0}}, {3}, {0.1}, inf);
        REQUIRE_FLOAT_EQUAL(dt[0], 0.25 * 0.05 * std::sqrt(8. / 6.), 1e-14);
        REQUIRE_FLOAT_EQUAL(dt[1], 0.25 * 0.05 * std::sqrt(0.125 / 6.), 1e-14);
        REQUIRE_EQUAL(dt[2], inf);
    }

    // middle of two equal sinks, no net acceleration: C_force sqrt(r^3 / (G M))
    {
        auto dt = get_dt({{0, 0, 0}}, {{1, 0, 0}, {-1, 0, 0}}, {3, 3}, {0.1, 0.1}, inf);
        REQUIRE_FLOAT_EQUAL(dt[0], 0.25 * std::sqrt(1. / 6.), 1e-14);
    }

    // only lowers the timestep, and does nothing without sinks
    REQUIRE_EQUAL(get_dt({{2, 0, 0}}, {{0, 0, 0}}, {3}, {0.1}, 1e-5)[0], 1e-5);
    REQUIRE_EQUAL(get_dt({{2, 0, 0}}, {}, {}, {}, 1e-5)[0], 1e-5);
}
