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
#include "shammath/crystalLattice.hpp"
#include "shammath/sphkernels.hpp"
#include "shammodels/common/config/enum_MHDDensityWeighting.hpp"
#include "shammodels/sph/Model.hpp"
#include "shammodels/sph/config/MHDConfig.hpp"
#include "shammodels/sph/math/mhd.hpp"
#include "shamrock/scheduler/ShamrockCtx.hpp"
#include "shamtest/shamtest.hpp"
#include "shamunits/UnitSystem.hpp"
#include <nlohmann/json.hpp>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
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

    /**
     * @brief Check that the divB diagnostic (sum form of update_div_b, factorised as
     * -div_b_norm(rho_a, Omega_a) * sum_b m_b div_b_weight(rho_b) B_ab.nabla_a W_ab(h_a)) is the
     * divergence used by the cleaning equation, whose propagation term is
     * sum_b m_b ch / div_b_sub_fact(rho_a, rho_b, Omega_a) B_ab.nabla_a W_ab(h_a) = -ch (div B)_a
     */
    template<MHDDensityWeighting weighting>
    void check_div_b_consistency() {
        using namespace shamrock::sph::mhd;

        Cloud c(24, 0xd1b0);
        const Tscal pmass = 0.7;
        const Tscal ch    = 2.1;

        Tscal max_rel = 0;
        for (u32 a = 0; a < c.n; a++) {
            Tscal sum_nabla_B = 0;
            Tscal dpsi_on_ch  = 0;
            for (u32 b = 0; b < c.n; b++) {
                if (a == b) {
                    continue;
                }
                Tvec grad_a = c.grad_w(a, b, c.h[a]);
                Tvec B_ab   = c.B[a] - c.B[b];

                sum_nabla_B += pmass * div_b_weight<weighting>(c.rho[b]) * sycl::dot(B_ab, grad_a);

                dpsi_on_ch += dpsi_on_ch_parabolic_propag<Tvec, Tscal>(
                    pmass,
                    c.B[a],
                    c.B[b],
                    grad_a,
                    ch,
                    div_b_sub_fact<weighting>(c.rho[a], c.rho[b], c.omega[a]));
            }
            Tscal div_b_diag  = -div_b_norm<weighting>(c.rho[a], c.omega[a]) * sum_nabla_B;
            Tscal div_b_clean = -dpsi_on_ch / ch;

            REQUIRE(sycl::fabs(div_b_clean) > 0);
            max_rel = sycl::fmax(
                max_rel, sycl::fabs(div_b_diag - div_b_clean) / sycl::fabs(div_b_clean));
        }
        REQUIRE_FLOAT_EQUAL(max_rel, 0.0, 1e-12);
    }

    /// Per-particle fields of the solver after its first (dt = 0) step
    struct SolverFields {
        std::vector<Tscal> h, div_b, dpsi_on_ch;
        std::vector<Tvec> b_on_rho;
        Tscal pmass, hfact, mu_0, cs;
    };

    /// Concatenate the values of a field over the gathered patches
    template<class T>
    std::vector<T> gather_field(
        std::vector<std::unique_ptr<shamrock::patch::PatchDataLayer>> &pdats,
        const std::string &name) {
        std::vector<T> ret;
        for (auto &pdat_ptr : pdats) {
            shamrock::patch::PatchDataLayer &pdat = shambase::get_check_ref(pdat_ptr);
            std::vector<T> vals = pdat.get_field<T>(name).get_buf().copy_to_stdvec();
            ret.insert(ret.end(), vals.begin(), vals.begin() + pdat.get_obj_cnt());
        }
        return ret;
    }

    /**
     * @brief Run the SPH solver for one dt = 0 step with ideal MHD and the given weighting.
     *
     * Periodic HCP lattice, stretched along x by x -> x + contrast sin(k x) / k, so that the
     * density varies by a factor (1 + contrast) / (1 - contrast). B/rho is not divergence free
     * and psi = 0, so the step evaluates the divB field (DiffOperators::update_div_b) and
     * d(psi/ch)/dt (UpdateDerivs) on the same state, through the runtime weighting dispatch.
     */
    SolverFields run_first_step(MHDDensityWeighting weighting, Tscal contrast) {
        using Model = shammodels::sph::Model<Tvec, shammath::M4>;
        using IMHD  = typename shammodels::sph::MHDConfig<Tvec>::IdealMhdConstrainedHyperPara;
        using HCP   = shammath::LatticeHCP<Tvec>;

        const Tscal cs = 1;

        ShamrockCtx ctx{};
        ctx.pdata_layout_new();
        Model model{ctx};

        typename Model::Solver::Config cfg{};
        // unit of mass chosen so that mu_0 = 1 in code units
        cfg.set_units(shamunits::UnitSystem<Tscal>(1, 1, 1.2566370621219e-06));
        cfg.set_eos_isothermal(cs);
        cfg.set_boundary_periodic();
        // no artificial viscosity (None is not supported by update_derivs)
        cfg.set_artif_viscosity_Constant({0, 0, 0});
        IMHD mhd{};
        mhd.density_weighting = weighting;
        cfg.set_ideal_mhd(mhd);
        cfg.compute_div_b = true; // the divB field is optional
        model.set_solver_config(cfg);

        model.init_scheduler(u32(1e6), 1);

        // 10 x 10 x 10 lattice, rescaled so that the box length along x is 1
        const std::array<i32, 3> lmin{-5, -5, -5}, lmax{5, 5, 5};
        auto box_unit   = HCP::get_periodic_box(1, lmin, lmax);
        const Tscal dr  = 1 / (box_unit.upper[0] - box_unit.lower[0]);
        auto box        = HCP::get_periodic_box(dr, lmin, lmax);
        const Tvec bmin = box.lower, bmax = box.upper;
        model.resize_simulation_box({bmin, bmax});

        auto setup = model.get_setup();
        setup->apply_setup_new(setup->make_generator_lattice_hcp(dr, {bmin, bmax}), true);

        const Tvec len = bmax - bmin;
        model.set_particle_mass(model.total_mass_to_part_mass(len[0] * len[1] * len[2]));

        const Tscal kx = 2 * shambase::constants::pi<Tscal> / len[0];
        const Tscal ky = 2 * shambase::constants::pi<Tscal> / len[1];
        const Tscal kz = 2 * shambase::constants::pi<Tscal> / len[2];

        // monotonic for contrast < 1 and fixes the box edges, the particles stay in the box
        model.remap_positions([&](Tvec r) {
            r[0] += contrast * sycl::sin(kx * (r[0] - bmin[0])) / kx;
            return r;
        });

        // periodic and with div(B/rho) != 0
        model.template set_field_value_lambda<Tvec>(
            "B/rho",
            [&](Tvec r) {
                Tvec s = r - bmin;
                return Tvec{
                    1.5 + sycl::sin(kx * s[0]),
                    sycl::cos(ky * s[1]) + 0.5 * sycl::sin(kx * s[0]),
                    0.5 * sycl::sin(kz * s[2])};
            },
            0);
        model.template set_field_value_lambda<Tscal>(
            "psi/ch",
            [](Tvec) {
                return Tscal(0);
            },
            0);

        // dt = 0: the predictor and corrector leave psi = 0
        model.evolve_once_time_expl(0, 0);

        auto pdats = ctx.allgather_data();

        SolverFields f;
        f.h          = gather_field<Tscal>(pdats, "hpart");
        f.div_b      = gather_field<Tscal>(pdats, "divB");
        f.dpsi_on_ch = gather_field<Tscal>(pdats, "dpsi/ch");
        f.b_on_rho   = gather_field<Tvec>(pdats, "B/rho");
        f.pmass      = model.get_particle_mass();
        f.hfact      = model.get_hfact();
        f.mu_0       = model.solver.solver_config.get_constant_mu_0();
        f.cs         = cs;
        return f;
    }

    /// max_a |x_a - y_a| / max_a |y_a|
    Tscal max_rel_diff(const std::vector<Tscal> &x, const std::vector<Tscal> &y) {
        Tscal diff = 0, scale = 0;
        for (u32 a = 0; a < x.size(); a++) {
            diff  = sycl::fmax(diff, sycl::fabs(x[a] - y[a]));
            scale = sycl::fmax(scale, sycl::fabs(y[a]));
        }
        return diff / scale;
    }

    /**
     * @brief Solver-level check that the divB field is the divergence cleaned by psi: with
     * psi = 0, d(psi/ch)/dt reduces to the propagation term -ch_a (div B)_a, with
     * ch_a = sqrt(cs^2 + |B_a|^2 / (mu_0 rho_a)) as in the derivative kernel
     */
    void check_solver_div_b_consistency(const SolverFields &f, const std::string &name) {
        std::vector<Tscal> minus_ch_div_b(f.h.size());
        for (u32 a = 0; a < f.h.size(); a++) {
            Tscal rho_a       = shamrock::sph::rho_h(f.pmass, f.h[a], f.hfact);
            Tvec B_a          = f.b_on_rho[a] * rho_a;
            Tscal ch_a        = sycl::sqrt(f.cs * f.cs + sycl::dot(B_a, B_a) / (f.mu_0 * rho_a));
            minus_ch_div_b[a] = -ch_a * f.div_b[a];
        }
        Tscal err = max_rel_diff(f.dpsi_on_ch, minus_ch_div_b);
        logger::raw_ln(name, ": max |dpsi/ch + ch divB| / max |ch divB| =", err);
        REQUIRE_FLOAT_EQUAL_NAMED(name, err, 0.0, 1e-10);
    }

    /// Return the message of the std::runtime_error thrown by `f`, or "" if nothing is thrown
    template<class Func>
    std::string runtime_error_message(Func &&f) {
        try {
            f();
        } catch (const std::runtime_error &e) {
            return e.what();
        }
        return "";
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

NEW_TEST(Unittest, "shammodels/sph/mhd/density_weighting_div_b_consistency", 1) {
    check_div_b_consistency<MHDDensityWeighting::Standard>();
    check_div_b_consistency<MHDDensityWeighting::Geometric>();
}

NEW_TEST(Unittest, "shammodels/sph/mhd/density_weighting_solver", 1) {
    constexpr auto std_w = MHDDensityWeighting::Standard;
    constexpr auto geo_w = MHDDensityWeighting::Geometric;

    // density contrast of (1 + 0.5) / (1 - 0.5) = 3
    SolverFields std_c = run_first_step(std_w, 0.5);
    SolverFields geo_c = run_first_step(geo_w, 0.5);

    REQUIRE(std_c.h.size() > 0);
    REQUIRE_EQUAL(std_c.h.size(), geo_c.h.size());

    // the divB field and the cleaning equation use the same divergence, in both modes
    check_solver_div_b_consistency(std_c, "standard, contrast");
    check_solver_div_b_consistency(geo_c, "geometric, contrast");

    // the runtime weighting reaches both kernels: with a density contrast the divB fields
    // differ (same setup, so the same particle order)
    Tscal diff_c = max_rel_diff(geo_c.div_b, std_c.div_b);
    logger::raw_ln("contrast: max |divB_geo - divB_std| / max |divB_std| =", diff_c);
    REQUIRE_NAMED("weightings differ with a density contrast", diff_c > 1e-2);

    // without contrast both weightings give the same divB, up to the round-off of h
    SolverFields std_u = run_first_step(std_w, 0);
    SolverFields geo_u = run_first_step(geo_w, 0);
    check_solver_div_b_consistency(geo_u, "geometric, uniform");
    Tscal diff_u = max_rel_diff(geo_u.div_b, std_u.div_b);
    logger::raw_ln("uniform: max |divB_geo - divB_std| / max |divB_std| =", diff_u);
    REQUIRE_FLOAT_EQUAL_NAMED("weightings agree at uniform density", diff_u, 0.0, 1e-8);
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

    // geometric weighting + non-ideal MHD is unimplemented. Check the message: with
    // experimental features off (the unit test default) the non-ideal MHD experimental check
    // throws a std::runtime_error too, so the type alone does not prove the guard fired.
    {
        Cfg cfg{};
        NI v{};
        v.density_weighting = MHDDensityWeighting::Geometric;
        cfg.set(v);
        std::string msg = runtime_error_message([&]() {
            cfg.check_config();
        });
        REQUIRE(msg.find("Geometric density weighting") != std::string::npos);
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
