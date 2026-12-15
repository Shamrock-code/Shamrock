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
#include "shammodels/common/config/enum_MHDDensityWeighting.hpp"
#include "shammodels/sph/config/MHDConfig.hpp"
#include "shammodels/sph/math/mhd.hpp"
#include "shamtest/shamtest.hpp"
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>
#include <vector>

using Tvec   = f64_3;
using Tscal  = f64;
using Kernel = shammath::M4<Tscal>;

using shammodels::MHDDensityWeighting;

namespace {

    /// A cloud of particles with independent random densities (strong contrasts), smoothing
    /// lengths, grad-h terms, velocities, magnetic fields and cleaning fields. The identities
    /// tested below are algebraic, they do not require rho to be the SPH summation density.
    struct Cloud {
        std::vector<Tvec> xyz, vxyz, B;
        std::vector<Tscal> h, rho, omega, psi, cs;
        u32 n;

        explicit Cloud(u32 n, u64 seed) : n(n) {
            std::mt19937_64 eng(seed);
            std::uniform_real_distribution<Tscal> pos(0, 0.8);
            std::uniform_real_distribution<Tscal> sym(-1, 1);
            std::uniform_real_distribution<Tscal> hdist(0.8, 1.2);
            std::uniform_real_distribution<Tscal> logrho(-2, 1);
            std::uniform_real_distribution<Tscal> odist(0.8, 1.2);
            std::uniform_real_distribution<Tscal> csdist(0.5, 1.5);
            for (u32 i = 0; i < n; i++) {
                xyz.push_back({pos(eng), pos(eng), pos(eng)});
                vxyz.push_back({sym(eng), sym(eng), sym(eng)});
                B.push_back({sym(eng), sym(eng), sym(eng)});
                h.push_back(hdist(eng));
                rho.push_back(sycl::pow(Tscal(10), logrho(eng)));
                omega.push_back(odist(eng));
                psi.push_back(sym(eng));
                cs.push_back(csdist(eng));
            }
        }

        /// nabla_a W_ab(h) = r_ab_unit * dW(r_ab, h)
        Tvec grad_w(u32 a, u32 b, Tscal hh) const {
            Tvec dr   = xyz[a] - xyz[b];
            Tscal r   = sycl::length(dr);
            Tvec unit = dr / r;
            return unit * Kernel::dW_3d(r, hh);
        }
    };

    struct Derivs {
        std::vector<Tvec> dv, dB_on_rho;
        std::vector<Tscal> du, dpsi_on_ch, drho;
    };

    /// Sum add_to_derivs_spmhd over all pairs of the cloud
    template<MHDDensityWeighting weighting>
    Derivs compute_derivs(
        const Cloud &c, Tscal pmass, Tscal mu_0, Tscal alpha_B, Tscal tensile_corr_factor) {
        using namespace shamrock::sph::mhd;

        Derivs d;
        d.dv.assign(c.n, Tvec{0, 0, 0});
        d.dB_on_rho.assign(c.n, Tvec{0, 0, 0});
        d.du.assign(c.n, 0);
        d.dpsi_on_ch.assign(c.n, 0);
        d.drho.assign(c.n, 0);

        for (u32 a = 0; a < c.n; a++) {
            Tvec mag_pressure{}, mag_tension{}, tensile_corr{};
            Tscal psi_propag{}, psi_diff{}, psi_cons{};
            for (u32 b = 0; b < c.n; b++) {
                if (a == b) {
                    continue;
                }
                Tvec dr   = c.xyz[a] - c.xyz[b];
                Tscal rab = sycl::length(dr);
                add_to_derivs_spmhd<Kernel, Tvec, Tscal, Ideal, weighting>(
                    pmass,
                    dr,
                    rab,
                    c.rho[a],
                    c.rho[a] * c.rho[a],
                    c.rho[b],
                    c.omega[a],
                    c.omega[b],
                    Kernel::dW_3d(rab, c.h[a]),
                    Kernel::dW_3d(rab, c.h[b]),
                    c.vxyz[a],
                    c.vxyz[b],
                    c.cs[a],
                    c.cs[b],
                    c.h[a],
                    c.h[b],
                    alpha_B,
                    c.B[a],
                    c.B[b],
                    Tvec{0, 0, 0},
                    Tvec{0, 0, 0},
                    c.psi[a],
                    c.psi[b],
                    mu_0,
                    /*sigma_mhd=*/Tscal(0.1),
                    tensile_corr_factor,
                    /*etaO_a=*/Tscal(0),
                    /*etaH_a=*/Tscal(0),
                    /*etaAD_a=*/Tscal(0),
                    /*etaO_b=*/Tscal(0),
                    /*etaH_b=*/Tscal(0),
                    /*etaAD_b=*/Tscal(0),
                    d.dv[a],
                    d.du[a],
                    d.dB_on_rho[a],
                    d.dpsi_on_ch[a],
                    d.drho[a],
                    mag_pressure,
                    mag_tension,
                    tensile_corr,
                    psi_propag,
                    psi_diff,
                    psi_cons);
            }
        }
        return d;
    }

    /**
     * @brief Check that the momentum and the total energy (kinetic + thermal + magnetic) are
     * conserved by the magnetic forces, the induction equation and the artificial resistivity.
     *
     * The tensile correction is not conservative and psi = 0 (the cleaning energy exchange is
     * checked separately).
     */
    template<MHDDensityWeighting weighting>
    void check_conservation(Tscal mu_0) {
        Cloud c(24, 0x5ea1);
        for (auto &p : c.psi) {
            p = 0;
        }
        const Tscal pmass = 0.7;

        Derivs d = compute_derivs<weighting>(c, pmass, mu_0, /*alpha_B=*/1, /*tensile=*/0);

        // momentum: sum_a m_a dv_a = 0 (pairwise antisymmetric terms)
        Tvec p_rate{0, 0, 0};
        Tscal p_scale = 0;
        for (u32 a = 0; a < c.n; a++) {
            p_rate += pmass * d.dv[a];
            p_scale += pmass * sycl::length(d.dv[a]);
        }
        REQUIRE(p_scale > 0);
        REQUIRE_FLOAT_EQUAL(sycl::length(p_rate) / p_scale, 0.0, 1e-12);

        // energy: E = sum_a m_a (v_a^2/2 + u_a + rho_a (B/rho)_a^2 / (2 mu_0))
        // dE/dt = sum_a m_a [v_a.dv_a + du_a + (drho_a |B_a|^2/rho_a^2 + 2 B_a.d(B/rho)_a)/(2
        // mu_0)]
        Tscal e_kin = 0, e_th = 0, e_mag = 0, e_scale = 0;
        for (u32 a = 0; a < c.n; a++) {
            Tscal kin = pmass * sycl::dot(c.vxyz[a], d.dv[a]);
            Tscal th  = pmass * d.du[a];
            Tscal mag = pmass
                        * (d.drho[a] * sycl::dot(c.B[a], c.B[a]) / (c.rho[a] * c.rho[a])
                           + 2 * sycl::dot(c.B[a], d.dB_on_rho[a]))
                        / (2 * mu_0);
            e_kin += kin;
            e_th += th;
            e_mag += mag;
            e_scale += sycl::fabs(kin) + sycl::fabs(th) + sycl::fabs(mag);
        }
        REQUIRE(e_scale > 0);
        REQUIRE(sycl::fabs(e_th) > 0); // the resistivity does something
        REQUIRE_FLOAT_EQUAL((e_kin + e_th + e_mag) / e_scale, 0.0, 1e-12);
    }

    /**
     * @brief Check that the grad psi term of the induction equation and the -ch^2 div B term of
     * the cleaning equation exchange energy exactly (Tricco & Price 2012), constant ch:
     * sum_a m_a B_a.d(B/rho)_a/mu_0 + sum_a m_a psi_a dpsi_a/dt / (mu_0 rho_a ch^2) = 0
     */
    template<MHDDensityWeighting weighting>
    void check_cleaning_energy() {
        using namespace shamrock::sph::mhd;

        Cloud c(24, 0xc1ea);
        const Tscal pmass = 0.7;
        const Tscal mu_0  = 1.3;
        const Tscal ch    = 2.1;

        Tscal e_mag = 0, e_psi = 0, e_scale = 0;
        for (u32 a = 0; a < c.n; a++) {
            Tvec dB_on_rho{0, 0, 0};
            Tscal dpsi_on_ch = 0;
            for (u32 b = 0; b < c.n; b++) {
                if (a == b) {
                    continue;
                }
                Tvec grad_a = c.grad_w(a, b, c.h[a]);
                Tvec grad_b = c.grad_w(a, b, c.h[b]);

                PairSubFacts<Tscal> sf = pair_sub_facts<weighting>(
                    c.rho[a], c.rho[a] * c.rho[a], c.rho[b], c.omega[a], c.omega[b]);

                dB_on_rho += d_b_on_rho_psi_term<Tvec, Tscal>(
                    pmass, c.psi[a], c.psi[b], grad_a, grad_b, sf.a, sf.b);

                dpsi_on_ch += dpsi_on_ch_parabolic_propag<Tvec, Tscal>(
                    pmass,
                    c.B[a],
                    c.B[b],
                    grad_a,
                    ch,
                    div_b_sub_fact<weighting>(c.rho[a], c.rho[b], c.omega[a]));
            }
            Tscal dpsi = ch * dpsi_on_ch;
            Tscal mag  = pmass * sycl::dot(c.B[a], dB_on_rho) / mu_0;
            Tscal psi  = pmass * c.psi[a] * dpsi / (mu_0 * c.rho[a] * ch * ch);
            e_mag += mag;
            e_psi += psi;
            e_scale += sycl::fabs(mag) + sycl::fabs(psi);
        }
        REQUIRE(e_scale > 0);
        REQUIRE_FLOAT_EQUAL((e_mag + e_psi) / e_scale, 0.0, 1e-12);
    }

} // namespace

NEW_TEST(Unittest, "shammodels/sph/mhd/density_weighting_sub_facts", 1) {
    using namespace shamrock::sph::mhd;
    constexpr auto Std = MHDDensityWeighting::Standard;
    constexpr auto Geo = MHDDensityWeighting::Geometric;

    const Tscal rho_a = 2, rho_b = 8, omega_a = 0.9, omega_b = 1.1;

    // standard: rho_a^2 Omega_a, rho_b^2 Omega_b & rho_a Omega_a
    auto std_sf = pair_sub_facts<Std>(rho_a, rho_a * rho_a, rho_b, omega_a, omega_b);
    REQUIRE_FLOAT_EQUAL(std_sf.a, 4 * 0.9, 1e-14);
    REQUIRE_FLOAT_EQUAL(std_sf.b, 64 * 1.1, 1e-14);
    REQUIRE_FLOAT_EQUAL(div_b_sub_fact<Std>(rho_a, rho_b, omega_a), 2 * 0.9, 1e-14);

    // geometric: rho_a rho_b Omega_a, rho_a rho_b Omega_b & rho_b Omega_a
    auto geo_sf = pair_sub_facts<Geo>(rho_a, rho_a * rho_a, rho_b, omega_a, omega_b);
    REQUIRE_FLOAT_EQUAL(geo_sf.a, 16 * 0.9, 1e-14);
    REQUIRE_FLOAT_EQUAL(geo_sf.b, 16 * 1.1, 1e-14);
    REQUIRE_FLOAT_EQUAL(div_b_sub_fact<Geo>(rho_a, rho_b, omega_a), 8 * 0.9, 1e-14);

    // equal densities: both weightings agree
    auto std_eq = pair_sub_facts<Std>(rho_a, rho_a * rho_a, rho_a, omega_a, omega_b);
    auto geo_eq = pair_sub_facts<Geo>(rho_a, rho_a * rho_a, rho_a, omega_a, omega_b);
    REQUIRE_FLOAT_EQUAL(std_eq.a, geo_eq.a, 1e-14);
    REQUIRE_FLOAT_EQUAL(std_eq.b, geo_eq.b, 1e-14);
    REQUIRE_FLOAT_EQUAL(
        div_b_sub_fact<Std>(rho_a, rho_a, omega_a),
        div_b_sub_fact<Geo>(rho_a, rho_a, omega_a),
        1e-14);
}

NEW_TEST(Unittest, "shammodels/sph/mhd/density_weighting_conservation", 1) {
    // mu_0 != 1 checks the 1/mu_0 factor of the artificial resistivity heating (lambda_artes)
    check_conservation<MHDDensityWeighting::Standard>(1);
    check_conservation<MHDDensityWeighting::Geometric>(1);
    check_conservation<MHDDensityWeighting::Standard>(1.3);
    check_conservation<MHDDensityWeighting::Geometric>(1.3);
}

NEW_TEST(Unittest, "shammodels/sph/mhd/density_weighting_cleaning_energy", 1) {
    check_cleaning_energy<MHDDensityWeighting::Standard>();
    check_cleaning_energy<MHDDensityWeighting::Geometric>();
}

NEW_TEST(Unittest, "shammodels/sph/mhd/density_weighting_differs", 1) {
    // with density contrasts the two weightings must give different derivatives,
    // with a uniform density they must agree
    Cloud c(16, 0xd1ff);

    auto max_diff = [](const Derivs &x, const Derivs &y) {
        Tscal m = 0;
        for (u32 a = 0; a < x.dv.size(); a++) {
            m = sycl::fmax(m, sycl::length(x.dv[a] - y.dv[a]));
            m = sycl::fmax(m, sycl::length(x.dB_on_rho[a] - y.dB_on_rho[a]));
            m = sycl::fmax(m, sycl::fabs(x.du[a] - y.du[a]));
            m = sycl::fmax(m, sycl::fabs(x.dpsi_on_ch[a] - y.dpsi_on_ch[a]));
        }
        return m;
    };

    Derivs s = compute_derivs<MHDDensityWeighting::Standard>(c, 1, 1, 1, 0.5);
    Derivs g = compute_derivs<MHDDensityWeighting::Geometric>(c, 1, 1, 1, 0.5);
    REQUIRE(max_diff(s, g) > 1e-3);

    for (auto &r : c.rho) {
        r = 3.;
    }
    Derivs su = compute_derivs<MHDDensityWeighting::Standard>(c, 1, 1, 1, 0.5);
    Derivs gu = compute_derivs<MHDDensityWeighting::Geometric>(c, 1, 1, 1, 0.5);
    REQUIRE_FLOAT_EQUAL(max_diff(su, gu), 0.0, 1e-12);
}

NEW_TEST(Unittest, "shammodels/sph/mhd/density_weighting_config", 1) {
    using Cfg  = shammodels::sph::MHDConfig<Tvec>;
    using IMHD = typename Cfg::IdealMhdConstrainedHyperPara;
    using NI   = typename Cfg::NonIdealMHD;

    // string conversions
    REQUIRE_EQUAL(
        shammodels::mhd_density_weighting_to_string(MHDDensityWeighting::Standard),
        std::string("standard"));
    REQUIRE_EQUAL(
        shammodels::mhd_density_weighting_to_string(MHDDensityWeighting::Geometric),
        std::string("geometric"));
    REQUIRE(
        shammodels::mhd_density_weighting_from_string("geometric")
        == MHDDensityWeighting::Geometric);
    REQUIRE_EXCEPTION_THROW(
        shammodels::mhd_density_weighting_from_string("wrong"), std::invalid_argument);

    // default is standard, also without MHD
    {
        Cfg cfg{};
        REQUIRE(cfg.get_density_weighting() == MHDDensityWeighting::Standard);
        cfg.set(IMHD{});
        REQUIRE(cfg.get_density_weighting() == MHDDensityWeighting::Standard);
    }

    // json round trip
    {
        Cfg cfg{};
        IMHD v{};
        v.density_weighting = MHDDensityWeighting::Geometric;
        cfg.set(v);

        nlohmann::json j;
        shammodels::sph::to_json(j, cfg);
        REQUIRE_EQUAL(j.at("density_weighting").get<std::string>(), std::string("geometric"));

        Cfg cfg2{};
        shammodels::sph::from_json(j, cfg2);
        REQUIRE(cfg2.get_density_weighting() == MHDDensityWeighting::Geometric);
    }

    // older json without the field -> standard
    {
        nlohmann::json j = {
            {"mhd_type", "ideal_mhd_constrained_hyper_para"},
            {"sigma_mhd", 0.1},
            {"alpha_B", 1.},
            {"tensile_corr", "borve"},
        };
        Cfg cfg{};
        shammodels::sph::from_json(j, cfg);
        REQUIRE(cfg.get_density_weighting() == MHDDensityWeighting::Standard);
    }

    // geometric weighting + non-ideal MHD is unimplemented
    {
        Cfg cfg{};
        NI v{};
        v.density_weighting = MHDDensityWeighting::Geometric;
        cfg.set(v);
        REQUIRE_EXCEPTION_THROW(cfg.check_config(), std::runtime_error);
    }

    // geometric weighting + ideal MHD is fine
    {
        Cfg cfg{};
        IMHD v{};
        v.density_weighting = MHDDensityWeighting::Geometric;
        cfg.set(v);
        cfg.check_config();
        REQUIRE(cfg.get_density_weighting() == MHDDensityWeighting::Geometric);
    }
}
