// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#pragma once

/**
 * @file mhd.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief file containing formulas for sphmhd forces, evolution of magnetic and divergence cleaning
 * fields.
 */

#include "shambase/numeric_limits.hpp"
#include "shambackends/math.hpp"
#include "shamcomm/logs.hpp"
#include "shammodels/common/config/enum_MHDDensityWeighting.hpp"
#include "shammodels/sph/Solver.hpp"
#include "shammodels/sph/SolverConfig.hpp"
#include "shammodels/sph/math/forces.hpp"
#include "shammodels/sph/math/q_ab.hpp"
#include "shamphys/mhd.hpp"
#include <tuple>

namespace shamrock::sph::mhd {

    enum MHDType { Ideal = 0, NonIdeal = 1 };

    /**
     * @brief Density factors (sub_fact_a, sub_fact_b) of the symmetric magnetic gradient terms
     *
     * A symmetric pair term reads m_b [X_a nabla_a W_ab(h_a) / sub_fact_a + X_b nabla_a
     * W_ab(h_b) / sub_fact_b], with (Narvaez Coral, Tricco & Lapeyre 2026, eq. 14):
     *  - Standard  (xi = rho): sub_fact_a = rho_a^2 Omega_a,     sub_fact_b = rho_b^2 Omega_b
     *  - Geometric (xi = 1)  : sub_fact_a = rho_a rho_b Omega_a, sub_fact_b = rho_a rho_b Omega_b
     */
    template<class Tscal>
    struct PairSubFacts {
        Tscal a; ///< factor dividing the term carried by nabla_a W_ab(h_a)
        Tscal b; ///< factor dividing the term carried by nabla_a W_ab(h_b)
    };

    template<shammodels::MHDDensityWeighting weighting, class Tscal>
    inline PairSubFacts<Tscal> pair_sub_facts(
        Tscal rho_a, Tscal rho_a_sq, Tscal rho_b, Tscal omega_a, Tscal omega_b) {
        if constexpr (weighting == shammodels::MHDDensityWeighting::Geometric) {
            Tscal rho_ab = rho_a * rho_b;
            return {rho_ab * omega_a, rho_ab * omega_b};
        } else {
            return {rho_a_sq * omega_a, rho_b * rho_b * omega_b};
        }
    }

    /**
     * @brief Density factor of the difference form of the divergence of B
     *
     * (div B)_a = -sum_b m_b (B_a - B_b) . nabla_a W_ab(h_a) / sub_fact_a, with (eq. 16):
     *  - Standard  (xi = rho): sub_fact_a = rho_a Omega_a
     *  - Geometric (xi = 1)  : sub_fact_a = rho_b Omega_a
     *
     * It must use the same weighting as the grad psi term of the induction equation so that the
     * divergence cleaning conserves energy (Tricco & Price 2012).
     */
    template<shammodels::MHDDensityWeighting weighting, class Tscal>
    inline Tscal div_b_sub_fact(Tscal rho_a, Tscal rho_b, Tscal omega_a) {
        if constexpr (weighting == shammodels::MHDDensityWeighting::Geometric) {
            return rho_b * omega_a;
        } else {
            return rho_a * omega_a;
        }
    }

    /**
     * @brief Sum form of the divergence of B (diagnostic), the normalisation is factored out:
     * (div B)_a = -div_b_norm(rho_a, Omega_a)
     *             * sum_b m_b div_b_weight(rho_b) (B_a - B_b) . nabla_a W_ab(h_a)
     *  - Standard  (xi = rho): weight = 1,       norm = 1/(rho_a Omega_a)
     *  - Geometric (xi = 1)  : weight = 1/rho_b, norm = 1/Omega_a
     *
     * Apply the weight to m_b first: with a unit weight m_b * 1 * x is exactly m_b * x.
     */
    template<shammodels::MHDDensityWeighting weighting, class Tscal>
    inline Tscal div_b_weight(Tscal rho_b) {
        if constexpr (weighting == shammodels::MHDDensityWeighting::Geometric) {
            return sham::inv_sat_zero(rho_b);
        } else {
            return Tscal(1);
        }
    }

    /// Normalisation of the sum form of the divergence of B, see div_b_weight
    template<shammodels::MHDDensityWeighting weighting, class Tscal>
    inline Tscal div_b_norm(Tscal rho_a, Tscal omega_a) {
        if constexpr (weighting == shammodels::MHDDensityWeighting::Geometric) {
            return sham::inv_sat_zero(omega_a);
        } else {
            return sham::inv_sat_zero(omega_a * rho_a);
        }
    }

    template<class Tvec, class Tscal, MHDType mhd_mode = NonIdeal>
    inline Tvec mag_current_j_sum(
        Tscal m_b, Tvec B_a, Tvec B_b, Tvec nabla_Wab_ha, Tscal sub_fact_a, Tscal mu_0) {

        // J = curl(B)/mu_0 (mu_0 explicit, SI/Heaviside-Lorentz-like convention, not
        // Gaussian-cgs 4*pi/c)

        return m_b * sham::inv_sat_zero(sub_fact_a) * sycl::cross(B_a - B_b, nabla_Wab_ha) / mu_0;
        // return {0., 0., 0.};
    }

    template<class Tvec, class Tscal, MHDType mhd_mode = NonIdeal>
    inline Tvec wurster_d(Tvec B, Tvec J, Tscal etaO, Tscal etaH, Tscal etaAD, Tscal mu_0) {

        Tvec Bhat  = B * sham::inv_sat_zero(sycl::length(B));
        Tvec curlB = mu_0 * J; // diffusivities in L^2/T in any unit system
        Tvec D     = etaO * curlB + etaH * sycl::cross(curlB, Bhat)
                     - etaAD * sycl::cross(sycl::cross(curlB, Bhat), Bhat);

        return D;
    }

    template<class Tvec, class Tscal, MHDType mhd_mode = NonIdeal>
    inline Tscal u_ni_heating(
        Tvec B, Tvec J, Tscal rho, Tscal etaO, Tscal etaH, Tscal etaAD, Tscal mu_0) {

        // return sycl::dot(D, J) * sham::inv_sat_zero(rho);
        // Tscal BdB       = sycl::dot(B, B);
        // Tscal JdJ       = sycl::dot(J, J);
        // Tscal BdJ       = sycl::dot(B, J);
        // Tscal BdJBdJhat = sham::inv_sat_zero(BdB) * BdJ * BdJ;

        // return mu_0 * (etaO * JdJ + etaAD * (JdJ - BdJBdJhat)) * sham::inv_sat_zero(rho);
        Tvec D = wurster_d(B, J, etaO, etaH, etaAD, mu_0);
        return sycl::dot(D, J) * sham::inv_sat_zero(rho);
    }

    template<class Tvec, class Tscal, MHDType mhd_mode = NonIdeal>
    inline Tvec b_ni_terms(
        Tvec D_a,
        Tvec D_b,
        Tscal m_b,
        Tscal rho_a_sq,
        Tscal rho_b_sq,
        Tscal omega_a,
        Tscal omega_b,
        Tvec nabla_Wab_ha,
        Tvec nabla_Wab_hb) {

        Tscal sub_fact_a = rho_a_sq * omega_a;
        Tscal sub_fact_b = rho_b_sq * omega_b;

        Tvec acc_a = sham::inv_sat_zero(sub_fact_a) * (sycl::cross(D_a, nabla_Wab_ha));
        Tvec acc_b = sham::inv_sat_zero(sub_fact_b) * (sycl::cross(D_b, nabla_Wab_hb));
        return m_b * (acc_a + acc_b);
    }

    // not using Whurster D, developping with J. Equivalent to b_ni_terms
    template<class Tvec, class Tscal, MHDType mhd_mode = NonIdeal>
    inline Tvec b_ni_ad(
        Tscal eta_AD,
        Tvec J_a,
        Tvec J_b,
        Tscal m_b,
        Tscal rho_a_sq,
        Tscal rho_b_sq,
        Tvec B_a,
        Tvec B_b,
        Tscal omega_a,
        Tscal omega_b,
        Tvec nabla_Wab_ha,
        Tvec nabla_Wab_hb,
        Tscal mu_0) {

        Tscal sub_fact_a = rho_a_sq * omega_a;
        Tscal sub_fact_b = rho_b_sq * omega_b;

        Tvec curlB_a = mu_0 * J_a;
        Tvec curlB_b = mu_0 * J_b;

        Tvec Bhat_a = B_a * sham::inv_sat_zero(sycl::length(B_a));
        Tvec Bhat_b = B_b * sham::inv_sat_zero(sycl::length(B_b));
        Tvec JcB_a  = sycl::cross(curlB_a, Bhat_a);
        Tvec JcB_b  = sycl::cross(curlB_b, Bhat_b);

        Tvec JcBcB_a = sycl::cross(JcB_a, Bhat_a);
        Tvec JcBcB_b = sycl::cross(JcB_b, Bhat_b);

        Tvec acc_a = sham::inv_sat_zero(sub_fact_a) * eta_AD * sycl::cross(JcBcB_a, nabla_Wab_ha);
        Tvec acc_b = sham::inv_sat_zero(sub_fact_b) * eta_AD * sycl::cross(JcBcB_b, nabla_Wab_hb);
        return -m_b * (acc_a + acc_b);
    }

    // mag tension form the Tricco 2023 formula
    template<class Tvec, class Tscal>
    inline Tvec b_dot_grad_w(
        Tscal m_b,
        Tvec B_a,
        Tvec B_b,
        Tvec nabla_Wab_ha,
        Tvec nabla_Wab_hb,
        Tscal sub_fact_a,
        Tscal sub_fact_b,
        Tscal mu_0) {

        Tscal B_dot_grad_W_a = sycl::dot(B_a, nabla_Wab_ha);
        Tscal B_dot_grad_W_b = sycl::dot(B_b, nabla_Wab_hb);

        Tvec acc_a = ((B_dot_grad_W_a) *sham::inv_sat_zero(sub_fact_a)) * B_a / mu_0;
        Tvec acc_b = ((B_dot_grad_W_b) *sham::inv_sat_zero(sub_fact_b)) * B_b / mu_0;

        return -m_b * (acc_a + acc_b);
    }

    // from the Phantom paper formula
    template<class Tvec, class Tscal, MHDType mhd_mode = Ideal>
    inline Tvec mag_tension(
        Tscal m_b,
        Tvec B_a,
        Tvec B_b,
        Tvec nabla_Wab_ha,
        Tvec nabla_Wab_hb,
        Tscal sub_fact_a,
        Tscal sub_fact_b,
        Tscal mu_0) {
        Tvec magnetic_tension_term;

        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {

                Tscal mag_tension_a     = -(1. / mu_0) * B_a[i] * B_a[j];
                Tscal mag_tension_b     = -(1. / mu_0) * B_b[i] * B_b[j];
                Tscal acc_mag_tension_a = mag_tension_a * sham::inv_sat_zero(sub_fact_a);
                Tscal acc_mag_tension_b = mag_tension_b * sham::inv_sat_zero(sub_fact_b);

                magnetic_tension_term[i] += -m_b
                                            * (acc_mag_tension_a * nabla_Wab_ha[j]
                                               + acc_mag_tension_b * nabla_Wab_hb[j]);
            }
        }

        return magnetic_tension_term;
    }

    /**
     * @brief Tensile instability correction prefactor of Borve et al. (2004): Bhat = B/2.
     */
    template<class Tscal>
    inline constexpr Tscal tensile_corr_factor_borve() {
        return Tscal(0.5);
    }

    /**
     * @brief Plasma-beta dependent tensile instability correction prefactor (Price et al. 2018,
     Phantom paper, eq. 178), Bhat = f(beta)

     * @param P_a gas pressure of particle a
     * @param B_a magnetic field of particle a
     * @param mu_0 vacuum permeability
     */
    template<class Tvec, class Tscal>
    inline Tscal tensile_corr_factor_beta_switch(Tscal P_a, Tvec B_a, Tscal mu_0) {
        Tscal B2_a = sycl::dot(B_a, B_a);
        if (!(B2_a > 0)) {
            return 0;
        }
        Tscal beta_a = 2 * mu_0 * P_a / B2_a;
        if (beta_a < 2) {
            return 1;
        } else if (beta_a < 10) {
            return (10 - beta_a) * Tscal(0.125);
        } else {
            return 0;
        }
    }

    /**
     * @brief Tensile instability correction, -Bhat_a (div B)_a / mu_0 with Bhat_a =
     * tensile_corr_factor_a * B_a, using the symmetric (conservative) divergence of B.
     */
    template<class Tvec, class Tscal, MHDType mhd_mode = Ideal>
    inline Tvec fdiv_b(
        Tscal m_b,
        Tvec B_a,
        Tvec B_b,
        Tvec nabla_Wab_ha,
        Tvec nabla_Wab_hb,
        Tscal sub_fact_a,
        Tscal sub_fact_b,
        Tscal mu_0,
        Tscal tensile_corr_factor_a) {

        Tscal acc_fdivB_a = sycl::dot(B_a, nabla_Wab_ha) * sham::inv_sat_zero(sub_fact_a);
        Tscal acc_fdivB_b = sycl::dot(B_b, nabla_Wab_hb) * sham::inv_sat_zero(sub_fact_b);
        return -tensile_corr_factor_a * B_a * m_b * (acc_fdivB_a + acc_fdivB_b) / mu_0;
    }

    /**
     * @brief Heating by the artificial resistivity, must use the same density factors as the
     * dissipation term of the induction equation for the total energy to be conserved.
     *
     * The magnetic energy is sum_a m_a B_a^2 / (2 mu_0 rho_a), hence the 1/mu_0 factor of the
     * heating: -1/(4 mu_0) sum_b m_b vsig_B (B_a - B_b)^2 [Fab_a/sub_fact_a + Fab_b/sub_fact_b].
     */
    template<class Tvec, class Tscal>
    inline Tscal lambda_artes(
        Tscal m_b,
        Tscal vsigb,
        Tvec B_a,
        Tvec B_b,
        Tscal Fab_a,
        Tscal Fab_b,
        Tscal sub_fact_a,
        Tscal sub_fact_b,
        Tscal mu_0) {

        Tscal B_ab_sq = sycl::dot(B_a - B_b, B_a - B_b);

        Tscal acc_a = Fab_a * sham::inv_sat_zero(sub_fact_a);
        Tscal acc_b = Fab_b * sham::inv_sat_zero(sub_fact_b);

        Tscal artres = -0.25 * m_b * vsigb * (acc_a + acc_b) * B_ab_sq / mu_0;
        return artres;
    }

    template<class Tvec, class Tscal, MHDType mhd_mode = Ideal>
    inline Tscal d_b_on_rho_induction_term(
        Tscal m_b, Tvec B_a, Tvec nabla_Wab_ha, Tscal sub_fact_a) {

        Tscal induction_term_no_vab
            = -sham::inv_sat_zero(sub_fact_a) * m_b * sycl::dot(B_a, nabla_Wab_ha);

        return induction_term_no_vab;
    }

    template<class Tvec, class Tscal, MHDType mhd_mode = Ideal>
    inline Tvec d_b_on_rho_psi_term(
        Tscal m_b,
        Tscal psi_a,
        Tscal psi_b,
        Tvec nabla_Wab_ha,
        Tvec nabla_Wab_hb,
        Tscal sub_fact_a,
        Tscal sub_fact_b) {

        Tvec psisubterm_a = ((psi_a) *sham::inv_sat_zero(sub_fact_a)) * nabla_Wab_ha;
        Tvec psisubterm_b = ((psi_b) *sham::inv_sat_zero(sub_fact_b)) * nabla_Wab_hb;

        Tvec psiterm = -m_b * (psisubterm_a + psisubterm_b);

        return psiterm;
    }

    /**
     * @brief -ch_a (div B)_a contribution of the pair (a,b) to d(psi/ch)_a/dt, sub_fact_a is
     * given by div_b_sub_fact.
     */
    template<class Tvec, class Tscal, MHDType mhd_mode = Ideal>
    inline Tscal dpsi_on_ch_parabolic_propag(
        Tscal m_b, Tvec B_a, Tvec B_b, Tvec nabla_Wab_ha, Tscal ch_a, Tscal sub_fact_a) {

        Tvec B_ab = (B_a - B_b);

        Tscal parabolic_propag = m_b * (ch_a * sham::inv_sat_zero(sub_fact_a))
                                 * sycl::dot(B_ab, nabla_Wab_ha); //-ch_a * divB_a;

        return parabolic_propag;
    }

    template<class Tvec, class Tscal, MHDType mhd_mode = Ideal>
    inline Tscal dpsi_on_ch_parabolic_diff(
        Tscal m_b,
        Tscal rho_a,
        Tvec v_ab,
        Tscal psi_a,
        Tscal omega_a,
        Tvec nabla_Wab_ha,
        Tscal ch_a) {

        Tscal sub_fact_a = 2. * rho_a * omega_a * ch_a;

        Tscal parabolic_diff
            = m_b * (psi_a * sham::inv_sat_zero(sub_fact_a)) * sycl::dot(v_ab, nabla_Wab_ha);

        return parabolic_diff;
    }

    /**
     * @brief Add the pure MHD terms of the pair (a,b) to the derivatives of particle a.
     *
     * The gas pressure, artificial viscosity & artificial conductivity terms are not included
     * here, they are added beforehand by the hydro update derivs (using the MHD signal velocity).
     *
     * @tparam weighting density weighting of the magnetic gradient operators: the magnetic
     * tension, tensile correction, induction, grad psi, artificial resistivity (and its heating)
     * and div B terms. The magnetic pressure always uses the standard weighting.
     */
    template<
        class Kernel,
        class Tvec,
        class Tscal,
        MHDType mhd_mode                          = Ideal,
        shammodels::MHDDensityWeighting weighting = shammodels::MHDDensityWeighting::Standard>
    inline void add_to_derivs_spmhd(
        Tscal pmass,
        Tvec dr,
        Tscal rab,
        Tscal rho_a,
        Tscal rho_a_sq,
        Tscal rho_b,
        Tscal omega_a,
        Tscal omega_b,
        Tscal Fab_a,
        Tscal Fab_b,
        Tvec vxyz_a,
        Tvec vxyz_b,
        Tscal cs_a,
        Tscal cs_b,
        Tscal h_a,
        Tscal h_b,

        Tscal alpha_B,

        Tvec B_a,
        Tvec B_b,

        Tvec J_a,
        Tvec J_b,

        Tscal psi_a,
        Tscal psi_b,

        Tscal mu_0,
        Tscal sigma_mhd,

        Tscal tensile_corr_factor_a,

        Tscal etaO_a,
        Tscal etaH_a,
        Tscal etaAD_a,
        Tscal etaO_b,
        Tscal etaH_b,
        Tscal etaAD_b,

        Tvec &dv_dt,
        Tscal &du_dt,
        Tvec &dB_on_rho_dt,
        Tscal &dpsi_on_ch_dt,
        Tscal &drho_dt,

        Tvec &mag_pressure,
        Tvec &mag_tension,
        Tvec &tensile_corr,

        Tscal &psi_propag,
        Tscal &psi_diff,
        Tscal &psi_cons) {

        using namespace shamrock::sph;

        Tvec v_ab      = vxyz_a - vxyz_b;
        Tvec r_ab_unit = dr * sham::inv_sat_positive(rab);

        Tscal dWab_a = Fab_a;
        Tscal dWab_b = Fab_b;

        // density factors of the anisotropic (magnetic) gradient terms
        PairSubFacts<Tscal> sub_facts
            = pair_sub_facts<weighting>(rho_a, rho_a_sq, rho_b, omega_a, omega_b);
        Tscal sub_fact_a = sub_facts.a;
        Tscal sub_fact_b = sub_facts.b;

        // density factor of the difference form of div B (psi evolution)
        Tscal div_b_sub_fact_a = div_b_sub_fact<weighting>(rho_a, rho_b, omega_a);

        Tscal v_shock_a = shamphys::MHD_physics<Tvec, Tscal>::v_shock(cs_a, B_a, rho_a, mu_0);
        Tscal v_shock_b = shamphys::MHD_physics<Tvec, Tscal>::v_shock(cs_b, B_b, rho_b, mu_0);
        Tscal vsig_B    = shamphys::MHD_physics<Tvec, Tscal>::vsigB(v_ab, r_ab_unit);

        Tvec sum_mag_tension{}, sum_fdivB{};
        Tscal sum_psi_propag{}, sum_psi_diff{};

        // (gas_pressure_pishock, pressure_term, viscous_heating & shock_conductivity are added by
        // the hydro update derivs)
        // dv/dt += magnetic_pressure_term + sum_mag_tension + sum_fdivB;
        // du/dt += artificial_resistivity;
        // d(B/rho)/dt = induction_term + psi_term + dissipation_term
        // d(psi/ch)/dt = psi_propag + psi_diff + psi_cons (not in the SPH sum, hence added in
        // update_derivs)

        // dv/dt terms
        sum_fdivB += fdiv_b(
            pmass,
            B_a,
            B_b,
            r_ab_unit * dWab_a,
            r_ab_unit * dWab_b,
            sub_fact_a,
            sub_fact_b,
            mu_0,
            tensile_corr_factor_a);

        sum_mag_tension += -b_dot_grad_w(
            pmass, B_a, B_b, r_ab_unit * dWab_a, r_ab_unit * dWab_b, sub_fact_a, sub_fact_b, mu_0);

        // isotropic part of the stress, always with the standard weighting
        Tvec magnetic_pressure_term = (1. / (2 * mu_0))
                                      * sph::sph_pressure_symetric(
                                          pmass,
                                          rho_a_sq,
                                          rho_b * rho_b,
                                          sycl::dot(B_a, B_a),
                                          sycl::dot(B_b, B_b),
                                          omega_a,
                                          omega_b,
                                          r_ab_unit * dWab_a,
                                          r_ab_unit * dWab_b);

        dv_dt += magnetic_pressure_term + sum_mag_tension + sum_fdivB;
        // end dv/dt terms

        // get terms for debugging
        mag_pressure += magnetic_pressure_term;
        mag_tension += sum_mag_tension;
        tensile_corr += sum_fdivB;
        // end get terms for debugging

        // du/dt terms
        du_dt
            += alpha_B
               * lambda_artes(pmass, vsig_B, B_a, B_b, Fab_a, Fab_b, sub_fact_a, sub_fact_b, mu_0);

        // end du/dt terms

        // d(B/rho)/dt terms
        Tscal rho_diss_term_a = Fab_a * sham::inv_sat_zero(sub_fact_a);
        Tscal rho_diss_term_b = Fab_b * sham::inv_sat_zero(sub_fact_b);

        Tvec dB_on_rho_dissipation_term
            = 0.5 * pmass * (rho_diss_term_a + rho_diss_term_b) * (B_a - B_b) * vsig_B;

        dB_on_rho_dt += v_ab
                        * d_b_on_rho_induction_term(
                            pmass, B_a, r_ab_unit * dWab_a, sub_fact_a); // @@@ h_a only

        dB_on_rho_dt += d_b_on_rho_psi_term(
            pmass, psi_a, psi_b, r_ab_unit * dWab_a, r_ab_unit * dWab_b, sub_fact_a, sub_fact_b);

        dB_on_rho_dt += alpha_B * dB_on_rho_dissipation_term;

        // end d(B/rho)/dt terms

        // d(psi/ch)/dt terms
        sum_psi_propag = dpsi_on_ch_parabolic_propag(
            pmass, B_a, B_b, r_ab_unit * dWab_a, v_shock_a, div_b_sub_fact_a);

        sum_psi_diff = dpsi_on_ch_parabolic_diff(
            pmass, rho_a, v_ab, psi_a, omega_a, r_ab_unit * dWab_a, v_shock_a);

        dpsi_on_ch_dt += sum_psi_propag;
        dpsi_on_ch_dt += sum_psi_diff;

        // end d(psi/ch)/dt terms

        // get debugging terms
        psi_propag += sum_psi_propag;
        psi_diff += sum_psi_diff;
        // end get debugging terms

        // for conservative checks
        drho_dt += (1. / omega_a) * pmass * sycl::dot(v_ab, r_ab_unit * dWab_a);

        // Non-ideal MHD terms
        if constexpr (mhd_mode == NonIdeal) {

            Tvec D_a = wurster_d<Tvec, Tscal, mhd_mode>(B_a, J_a, etaO_a, etaH_a, etaAD_a, mu_0);
            Tvec D_b = wurster_d<Tvec, Tscal, mhd_mode>(B_b, J_b, etaO_b, etaH_b, etaAD_b, mu_0);

            Tvec B_NI = b_ni_terms<Tvec, Tscal, mhd_mode>(
                D_a,
                D_b,
                pmass,
                rho_a_sq,
                rho_b * rho_b,
                omega_a,
                omega_b,
                r_ab_unit * dWab_a,
                r_ab_unit * dWab_b);

            dB_on_rho_dt += B_NI;

            // Tvec B_NI_ADterm = b_ni_ad<Tvec, Tscal, mhd_mode>(
            //     etaAD,
            //     J_a,
            //     J_b,
            //     pmass,
            //     rho_a_sq,
            //     rho_b * rho_b,
            //     B_a,
            //     B_b,
            //     omega_a,
            //     omega_b,
            //     r_ab_unit * dWab_a,
            //     r_ab_unit * dWab_b,
            //     mu_0);

            // dB_on_rho_dt += B_NI_ADterm;

            // Tscal u_NI = u_ni_heating<Tvec, Tscal, mhd_mode>(B_a, J_a, rho_a, etaO, etaAD) * 0.5
            //              + u_ni_heating<Tvec, Tscal, mhd_mode>(B_b, J_b, rho_b, etaO, etaAD) *
            //              0.5;
        }
    }

} // namespace shamrock::sph::mhd
