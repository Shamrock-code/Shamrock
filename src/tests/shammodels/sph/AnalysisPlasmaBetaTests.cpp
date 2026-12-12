// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shambase/memory.hpp"
#include "shambackends/typeAliasVec.hpp"
#include "shammath/sphkernels.hpp"
#include "shammodels/sph/Model.hpp"
#include "shammodels/sph/math/density.hpp"
#include "shammodels/sph/modules/AnalysisPlasmaBeta.hpp"
#include "shamrock/scheduler/PatchScheduler.hpp"
#include "shamrock/scheduler/ShamrockCtx.hpp"
#include "shamtest/shamtest.hpp"
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

    using Tvec  = f64_3;
    using Tscal = f64;
    template<class T>
    using Kern     = shammath::M4<T>;
    using Model    = shammodels::sph::Model<Tvec, shammath::M4>;
    using Analysis = shammodels::sph::modules::AnalysisPlasmaBeta<Tvec, shammath::M4>;
    using Config   = typename Model::Solver::Config;

    constexpr Tscal gamma_eos = 5. / 3.;
    constexpr Tscal rho0      = 1.;

    enum class Eos { Adiabatic, Isothermal };

    /// FCC lattice filling a periodic box, with the requested MHD and EOS config.
    /// Only the fields are set: the analysis reads uint, hpart and B/rho, so no step is needed.
    std::pair<Tvec, Tvec> init_model(Model &model, bool mhd, Eos eos) {
        Config cfg{};
        cfg.set_units(shamunits::UnitSystem<Tscal>{});
        cfg.set_boundary_periodic();
        if (eos == Eos::Adiabatic) {
            cfg.set_eos_adiabatic(gamma_eos);
        } else {
            cfg.set_eos_isothermal(1.);
        }
        if (mhd) {
            cfg.set_ideal_mhd({});
        }
        model.set_solver_config(cfg);
        model.init_scheduler(u32(1e7), 1);

        constexpr u32 n = 8;
        Tvec dims       = model.get_box_dim_fcc_3d(1, n, n, n);
        Tscal dr        = 1 / dims.x();
        dims            = model.get_box_dim_fcc_3d(dr, n, n, n);

        std::pair<Tvec, Tvec> box = {-dims / 2, dims / 2};
        model.resize_simulation_box(box);
        model.add_cube_fcc_3d(dr, box);

        model.set_particle_mass(
            model.total_mass_to_part_mass(rho0 * dims.x() * dims.y() * dims.z()));
        return box;
    }

    /// host copies of the fields read by the analysis, concatenated over the local patches
    struct HostFields {
        std::vector<Tscal> uint, hpart;
        std::vector<Tvec> b_on_rho;
    };

    HostFields gather_local_fields(Model &model) {
        PatchScheduler &sched = shambase::get_check_ref(model.ctx.sched);
        const u32 iuint       = sched.pdl_old().get_field_idx<Tscal>("uint");
        const u32 ihpart      = sched.pdl_old().get_field_idx<Tscal>("hpart");
        const u32 ib_on_rho   = sched.pdl_old().get_field_idx<Tvec>("B/rho");

        HostFields ret;
        sched.for_each_patchdata_nonempty(
            [&](const shamrock::patch::Patch, shamrock::patch::PatchDataLayer &pdat) {
                auto u = pdat.get_field<Tscal>(iuint).copy_to_stdvec();
                auto h = pdat.get_field<Tscal>(ihpart).copy_to_stdvec();
                auto b = pdat.get_field<Tvec>(ib_on_rho).copy_to_stdvec();
                ret.uint.insert(ret.uint.end(), u.begin(), u.end());
                ret.hpart.insert(ret.hpart.end(), h.begin(), h.end());
                ret.b_on_rho.insert(ret.b_on_rho.end(), b.begin(), b.end());
            });
        return ret;
    }

} // namespace

NEW_TEST(Unittest, "shammodels/sph/AnalysisPlasmaBeta::uniform", 1) {
    ShamrockCtx ctx{};
    ctx.pdata_layout_new();
    Model model{ctx};
    auto box = init_model(model, true, Eos::Adiabatic);

    // B ~ 1 mT gives beta of order unity with the SI mu_0
    const Tscal u0 = 0.7;
    const Tscal h0 = 0.05;
    const Tvec b0  = Tvec{3e-4, -2e-4, 1e-4} / rho0;

    model.set_value_in_a_box<Tscal>("uint", u0, box, 0);
    model.set_value_in_a_box<Tscal>("hpart", h0, box, 0);
    model.set_value_in_a_box<Tvec>("B/rho", b0, box, 0);

    const Tscal pmass = model.solver.solver_config.gpart_mass;
    const Tscal mu_0  = model.solver.solver_config.get_constant_mu_0();
    const Tscal N     = Tscal(model.get_total_part_count());
    const Tscal rho_h = shamrock::sph::rho_h(pmass, h0, Kern<Tscal>::hfactd);
    const Tscal b2    = sham::dot(b0, b0);

    const Tscal eth_ref  = N * pmass * u0;
    const Tscal emag_ref = N * pmass * b2 * rho_h / (2 * mu_0);
    const Tscal beta_ref = (gamma_eos - 1) * u0 * 2 * mu_0 / (b2 * rho_h);

    Analysis analysis(model);
    REQUIRE_FLOAT_EQUAL_NAMED("E_th / (N m u0)", analysis.get_thermal_energy() / eth_ref, 1, 1e-12);
    REQUIRE_FLOAT_EQUAL_NAMED(
        "E_mag / (N m |B/rho|^2 rho_h / 2 mu_0)",
        analysis.get_magnetic_energy() / emag_ref,
        1,
        1e-12);
    REQUIRE_FLOAT_EQUAL_NAMED(
        "beta / ((gamma - 1) u0 2 mu_0 / (|B/rho|^2 rho_h))",
        analysis.get_plasma_beta() / beta_ref,
        1,
        1e-12);
}

NEW_TEST(Unittest, "shammodels/sph/AnalysisPlasmaBeta::nonuniform", 1) {
    ShamrockCtx ctx{};
    ctx.pdata_layout_new();
    Model model{ctx};
    init_model(model, true, Eos::Adiabatic);

    // smooth position dependent fields, so that every particle contributes differently
    model.set_field_value_lambda<Tscal>(
        "uint",
        [](Tvec r) {
            return 1 + 0.5 * sycl::sin(6.28 * r.x()) * sycl::cos(3.14 * r.y());
        },
        0);
    model.set_field_value_lambda<Tscal>(
        "hpart",
        [](Tvec r) {
            return 0.05 * (1 + 0.3 * sycl::cos(6.28 * r.z()));
        },
        0);
    model.set_field_value_lambda<Tvec>(
        "B/rho",
        [](Tvec r) {
            return Tvec{1e-4 * sycl::sin(6.28 * r.y()), 2e-4 * r.x(), 5e-5 + 1e-4 * r.z()};
        },
        0);

    const Tscal pmass = model.solver.solver_config.gpart_mass;
    const Tscal mu_0  = model.solver.solver_config.get_constant_mu_0();

    // reference sums on the host, on a single rank every particle is local
    HostFields f = gather_local_fields(model);
    REQUIRE_EQUAL(f.uint.size(), model.get_total_part_count());

    Tscal eth_ref = 0, emag_ref = 0;
    for (u32 i = 0; i < f.uint.size(); i++) {
        Tscal rho = shamrock::sph::rho_h(pmass, f.hpart[i], Kern<Tscal>::hfactd);
        eth_ref += pmass * f.uint[i];
        emag_ref += pmass * sham::dot(f.b_on_rho[i], f.b_on_rho[i]) * rho / (2 * mu_0);
    }

    Analysis analysis(model);
    REQUIRE_FLOAT_EQUAL_NAMED("E_th / host sum", analysis.get_thermal_energy() / eth_ref, 1, 1e-12);
    REQUIRE_FLOAT_EQUAL_NAMED(
        "E_mag / host sum", analysis.get_magnetic_energy() / emag_ref, 1, 1e-12);
    REQUIRE_FLOAT_EQUAL_NAMED(
        "beta / ((gamma - 1) E_th / E_mag)",
        analysis.get_plasma_beta() / ((gamma_eos - 1) * eth_ref / emag_ref),
        1,
        1e-12);
}

NEW_TEST(Unittest, "shammodels/sph/AnalysisPlasmaBeta::edge_cases", 1) {

    // MHD without magnetic field: beta is infinite
    {
        ShamrockCtx ctx{};
        ctx.pdata_layout_new();
        Model model{ctx};
        auto box = init_model(model, true, Eos::Adiabatic);
        model.set_value_in_a_box<Tscal>("uint", 1., box, 0);
        model.set_value_in_a_box<Tscal>("hpart", 0.05, box, 0);
        model.set_value_in_a_box<Tvec>("B/rho", Tvec{0, 0, 0}, box, 0);

        Analysis analysis(model);
        REQUIRE_EQUAL(analysis.get_magnetic_energy(), 0.);
        REQUIRE_NAMED("beta is +inf when B = 0", std::isinf(analysis.get_plasma_beta()));
        REQUIRE_NAMED("beta is +inf when B = 0", analysis.get_plasma_beta() > 0);
    }

    // no MHD: the magnetic energy, hence beta, are not defined; the thermal energy still is
    {
        ShamrockCtx ctx{};
        ctx.pdata_layout_new();
        Model model{ctx};
        auto box = init_model(model, false, Eos::Adiabatic);
        model.set_value_in_a_box<Tscal>("uint", 2., box, 0);

        Analysis analysis(model);
        const Tscal pmass = model.solver.solver_config.gpart_mass;
        REQUIRE_FLOAT_EQUAL_NAMED(
            "E_th without MHD",
            analysis.get_thermal_energy() / (Tscal(model.get_total_part_count()) * pmass * 2.),
            1,
            1e-12);
        REQUIRE_EXCEPTION_THROW(analysis.get_magnetic_energy(), std::invalid_argument);
        REQUIRE_EXCEPTION_THROW(analysis.get_plasma_beta(), std::invalid_argument);
    }

    // beta is only implemented for an adiabatic EOS
    {
        ShamrockCtx ctx{};
        ctx.pdata_layout_new();
        Model model{ctx};
        init_model(model, true, Eos::Isothermal);

        Analysis analysis(model);
        REQUIRE_EXCEPTION_THROW(analysis.get_plasma_beta(), std::invalid_argument);
    }
}
