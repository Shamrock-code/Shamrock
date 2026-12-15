// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shambackends/typeAliasVec.hpp"
#include "shammath/sphkernels.hpp"
#include "shammodels/sph/SolverConfig.hpp"
#include "shammodels/sph/config/MHDConfig.hpp"
#include "shamtest/shamtest.hpp"
#include <limits>
#include <stdexcept>

using Tvec  = f64_3;
using Tscal = f64;

namespace {
    using MHDCfg  = shammodels::sph::MHDConfig<Tvec>;
    using IMHD    = typename MHDCfg::IdealMhdConstrainedHyperPara;
    using NIMHD   = typename MHDCfg::NonIdealMHD;
    using SolvCfg = shammodels::sph::SolverConfig<Tvec, shammath::M4>;

    MHDCfg ideal_mhd(Tscal sigma_mhd) {
        MHDCfg cfg{};
        IMHD v{};
        v.sigma_mhd = sigma_mhd;
        cfg.set(v);
        return cfg;
    }

    MHDCfg non_ideal_mhd(Tscal sigma_mhd) {
        MHDCfg cfg{};
        NIMHD v{};
        v.sigma_mhd = sigma_mhd;
        cfg.set(v);
        return cfg;
    }

    SolvCfg solver_ideal_mhd(Tscal sigma_mhd, Tscal cfl_cour) {
        SolvCfg cfg{};
        IMHD v{};
        v.sigma_mhd = sigma_mhd;
        cfg.set_ideal_mhd(v);
        cfg.cfl_config.cfl_cour = cfl_cour;
        return cfg;
    }
} // namespace

NEW_TEST(Unittest, "shammodels/sph/mhd/cleaning_sigma_range", 1) {
    // sigma_mhd in [0, 2], as Phantom's psidecayfac
    for (Tscal sigma : {0., 0.1, 1., 2.}) {
        ideal_mhd(sigma).check_config();
    }
    for (Tscal sigma : {-0.1, 2.5, std::numeric_limits<Tscal>::quiet_NaN()}) {
        REQUIRE_EXCEPTION_THROW(ideal_mhd(sigma).check_config(), std::invalid_argument);
    }

    // sigma_mhd = 0 disables the cleaning, no MHD has no cleaning
    REQUIRE(!ideal_mhd(0).do_div_b_cleaning());
    REQUIRE(ideal_mhd(0.1).do_div_b_cleaning());
    REQUIRE(!MHDCfg{}.do_div_b_cleaning());
    REQUIRE_EQUAL(ideal_mhd(0.7).get_sigma_mhd(), 0.7);
    REQUIRE_EQUAL(MHDCfg{}.get_sigma_mhd(), 0.);

    // same bounds with non-ideal MHD (checked before the experimental-feature guard, so valid
    // values cannot be tested here)
    for (Tscal sigma : {-0.1, 2.5}) {
        REQUIRE_EXCEPTION_THROW(non_ideal_mhd(sigma).check_config(), std::invalid_argument);
    }
    REQUIRE(!non_ideal_mhd(0).do_div_b_cleaning());
    REQUIRE(non_ideal_mhd(0.1).do_div_b_cleaning());
    REQUIRE_EQUAL(non_ideal_mhd(0.3).get_sigma_mhd(), 0.3);
}

NEW_TEST(Unittest, "shammodels/sph/mhd/cleaning_cfl_cour_range", 1) {
    // with MHD, cfl_cour in (0, 1] as in Phantom
    solver_ideal_mhd(1, 0.3).check_config();
    solver_ideal_mhd(2, 1).check_config();
    REQUIRE_EXCEPTION_THROW(solver_ideal_mhd(1, 1.5).check_config(), std::invalid_argument);
    REQUIRE_EXCEPTION_THROW(solver_ideal_mhd(1, 0).check_config(), std::invalid_argument);

    // the check used by Model::set_cfl_cour after set_solver_config
    SolvCfg cfg = solver_ideal_mhd(1, 0.3);
    cfg.check_cfl_cour(0.5);
    REQUIRE_EXCEPTION_THROW(cfg.check_cfl_cour(1.5), std::invalid_argument);

    // also without cleaning (sigma_mhd = 0)
    REQUIRE_EXCEPTION_THROW(solver_ideal_mhd(0, 1.5).check_config(), std::invalid_argument);

    // no MHD: no bound from the MHD config
    SolvCfg hydro{};
    hydro.check_cfl_cour(1.5);
}
