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
 * @file MHDConfig.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief
 *
 */

#include "shambase/exception.hpp"
#include "shambase/memory.hpp"
#include "sham/format/format.hpp"
#include "shambackends/vec.hpp"
#include "shamcomm/worldInfo.hpp"
#include "shammodels/common/config/enum_MHDDensityWeighting.hpp"
#include "shammodels/common/config/enum_TensileCorrection.hpp"
#include "shamrock/experimental_features.hpp"
#include "shamsys/legacy/log.hpp"
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <variant>

namespace shammodels::sph {

    template<class Tvec>
    struct MHDConfig;
} // namespace shammodels::sph

template<class Tvec>
struct shammodels::sph::MHDConfig {

    using Tscal              = shambase::VecComponent<Tvec>;
    static constexpr u32 dim = shambase::VectorProperties<Tvec>::dimension;

    struct None {};

    struct IdealMhdConstrainedHyperPara {
        Tscal sigma_mhd                       = 1.; // 0.1
        Tscal alpha_B                         = 1.;
        TensileCorrection tensile_corr        = TensileCorrection::Borve;
        MHDDensityWeighting density_weighting = MHDDensityWeighting::Standard;
    };

    struct NonIdealMHD {
        Tscal sigma_mhd                = 0.1;
        Tscal alpha_B                  = 1.;
        Tscal etaO                     = 1.;
        Tscal etaH                     = 1.;
        Tscal etaAD                    = 1.;
        TensileCorrection tensile_corr = TensileCorrection::Borve;
        bool eta_fields                = false;
        /// If true, etaO/etaH/etaAD are the coefficients C_O/C_H/C_AD of the semi-constant
        /// prescription (Wurster, Price & Bate 2016, NICIL `icnstsemi`), and the per-particle
        /// fields are recomputed every step.
        bool eta_semi_constant = false;
        /// Only Standard is implemented for non-ideal MHD (Geometric is rejected by
        /// check_config). Last member so that positional initialisations stay valid.
        MHDDensityWeighting density_weighting = MHDDensityWeighting::Standard;
    };

    // how to set a new state of a variant as a dummy:
    // a) do everything right
    // b) forget to add the state to the variant
    //-> question your life choices
    using Variant = std::variant<None, IdealMhdConstrainedHyperPara, NonIdealMHD>;

    Variant configMHD = None{};

    void set(Variant v) { configMHD = v; }

    void set_ideal_mhd_constrained_hyper_para(Tscal sigma_mhd, Tscal alpha_B) {
        set(IdealMhdConstrainedHyperPara{sigma_mhd, alpha_B});
    }

    inline bool do_nimhd() {
        bool is_NIMHD = bool(std::get_if<NonIdealMHD>(&configMHD));
        return is_NIMHD;
    }

    inline bool has_b_field() {
        bool is_B = bool(std::get_if<IdealMhdConstrainedHyperPara>(&configMHD))
                    || bool(std::get_if<NonIdealMHD>(&configMHD));
        return is_B;
    }

    inline bool has_psi_field() const {
        bool is_psi = bool(std::get_if<IdealMhdConstrainedHyperPara>(&configMHD))
                      || bool(std::get_if<NonIdealMHD>(&configMHD));
        return is_psi;
    }

    inline Tscal get_sigma_mhd() const {
        if (const IdealMhdConstrainedHyperPara *v
            = std::get_if<IdealMhdConstrainedHyperPara>(&configMHD)) {
            return v->sigma_mhd;
        } else if (const NonIdealMHD *v = std::get_if<NonIdealMHD>(&configMHD)) {
            return v->sigma_mhd;
        }
        return 0;
    }

    inline bool do_div_b_cleaning() const { return has_psi_field() && get_sigma_mhd() > 0; }

    inline bool has_div_b_field() { return has_b_field(); }

    inline bool has_curl_b_field() {
        bool is_curlB = bool(std::get_if<NonIdealMHD>(&configMHD));
        return is_curlB;
    }

    inline MHDDensityWeighting get_density_weighting() const {
        if (const IdealMhdConstrainedHyperPara *v
            = std::get_if<IdealMhdConstrainedHyperPara>(&configMHD)) {
            return v->density_weighting;
        } else if (const NonIdealMHD *v = std::get_if<NonIdealMHD>(&configMHD)) {
            return v->density_weighting;
        }
        return MHDDensityWeighting::Standard;
    }

    inline bool has_dtdiv_b_field() {
        bool is_dtdivB = bool(std::get_if<NonIdealMHD>(&configMHD));
        return is_dtdivB;
    }

    inline bool has_field_eta() {
        NonIdealMHD *v = std::get_if<NonIdealMHD>(&configMHD);
        if (!v)
            return false;
        auto &v_ref = shambase::get_check_ref(v);
        return (v_ref.eta_fields || v_ref.eta_semi_constant);
    }
    inline bool has_eta_semi_constant() {
        NonIdealMHD *v = std::get_if<NonIdealMHD>(&configMHD);
        if (!v)
            return false;
        auto &v_ref = shambase::get_check_ref(v);
        return v_ref.eta_semi_constant;
    }

    inline void print_status() {
        logger::raw_ln("--- MHD configMHD");

        if (None *v = std::get_if<None>(&configMHD)) {
            logger::raw_ln("  Config MHD Type : None (No MHD)");
        } else if (
            IdealMhdConstrainedHyperPara *v
            = std::get_if<IdealMhdConstrainedHyperPara>(&configMHD)) {
            logger::raw_ln("  Config MHD  : Ideal MHD, constrained hyperbolic/parabolic treatment");
            logger::raw_ln("  sigma_mhd    =", v->sigma_mhd);
            logger::raw_ln("  alpha_B      =", v->alpha_B);
            logger::raw_ln("  tensile_corr =", tensile_correction_to_string(v->tensile_corr));
            logger::raw_ln(
                "  density_weighting =", mhd_density_weighting_to_string(v->density_weighting));
        } else if (NonIdealMHD *v = std::get_if<NonIdealMHD>(&configMHD)) {
            logger::raw_ln("  Config MHD Type : Non Ideal MHD");
            logger::raw_ln("  sigma_mhd    =", v->sigma_mhd);
            logger::raw_ln("  alpha_B      =", v->alpha_B);
            if (v->eta_semi_constant) {
                logger::raw_ln("  etaO/etaH/etaAD : semi-constant, recomputed every step");
                logger::raw_ln("  C_O          =", v->etaO);
                logger::raw_ln("  C_H          =", v->etaH);
                logger::raw_ln("  C_AD         =", v->etaAD);
            } else if (v->eta_fields) {
                logger::raw_ln("  etaO/etaH/etaAD : set per-particle (eta_o/eta_h/eta_ad fields)");
            } else {
                logger::raw_ln("  etaO         =", v->etaO);
                logger::raw_ln("  etaH         =", v->etaH);
                logger::raw_ln("  etaAD        =", v->etaAD);
            }
            logger::raw_ln("  tensile_corr =", tensile_correction_to_string(v->tensile_corr));
            logger::raw_ln(
                "  density_weighting =", mhd_density_weighting_to_string(v->density_weighting));
        } else {
            shambase::throw_unimplemented();
        }

        logger::raw_ln("--- MHD configMHD (deduced)");

        logger::raw_ln("-------------");
    }

    inline void check_config() {

        if (has_psi_field()) {
            //  the stability limit of the leapfrog predictor-corrector for d(psi/ch)/dt = -sigma ch
            //  (psi/ch) / h
            Tscal sigma_mhd = get_sigma_mhd();
            if (!(sigma_mhd >= 0 && sigma_mhd <= 2)) {
                shambase::throw_with_loc<std::invalid_argument>(sham::format(
                    "sigma_mhd must be in [0, 2] (0 disables the divergence cleaning), got {}",
                    sigma_mhd));
            }
        }

        if (do_nimhd()) {

            if (get_density_weighting() == MHDDensityWeighting::Geometric) {
                shambase::throw_unimplemented(
                    "Geometric density weighting is not implemented for non-ideal MHD");
            }

            if (!shamrock::are_experimental_features_allowed()) {
                shambase::throw_with_loc<std::runtime_error>("Non Ideal MHD is experimental");
            }

            NonIdealMHD &v = shambase::get_check_ref(std::get_if<NonIdealMHD>(&configMHD));
            if (v.eta_fields && v.eta_semi_constant) {
                ON_RANK_0(
                    logger::warn_ln(
                        "SPH::config",
                        "eta_fields and eta_semi_constant are both set: the semi-constant "
                        "prescription recomputes the eta_o/eta_h/eta_ad fields every step and "
                        "overwrites any user-set values"));
            } else if (v.eta_fields) {
                ON_RANK_0(
                    logger::warn_ln(
                        "SPH::config",
                        "eta_fields is set: the eta_o/eta_h/eta_ad fields must be filled by the "
                        "user (also after a restart), they default to 0 which disables the "
                        "non-ideal terms and the non-ideal MHD timestep limit"));
            }
        }
    }
};

namespace shammodels::sph {

    /**
     * @brief Serialize a MHDConfig to a JSON object
     *
     * @param[out] j  The JSON object to write to
     * @param[in] p  The MHDConfig to serialize
     */
    template<class Tvec>
    inline void to_json(nlohmann::json &j, const MHDConfig<Tvec> &p) {
        using T = MHDConfig<Tvec>;

        using None        = typename T::None;
        using IMHD        = typename T::IdealMhdConstrainedHyperPara;
        using NonIdealMHD = typename T::NonIdealMHD;

        // Write the configMHD type into the JSON object
        if (const None *v = std::get_if<None>(&p.configMHD)) {
            j = {
                {"mhd_type", "none"},
            };
        } else if (const IMHD *v = std::get_if<IMHD>(&p.configMHD)) {
            j = {
                {"mhd_type", "ideal_mhd_constrained_hyper_para"},
                {"sigma_mhd", v->sigma_mhd},
                {"alpha_B", v->alpha_B},
                {"tensile_corr", tensile_correction_to_string(v->tensile_corr)},
                {"density_weighting", mhd_density_weighting_to_string(v->density_weighting)},
            };
        } else if (const NonIdealMHD *v = std::get_if<NonIdealMHD>(&p.configMHD)) {
            // Write the shear base, direction, and speed into the JSON object
            j = {
                {"mhd_type", "non_ideal_mhd"},
                {"sigma_mhd", v->sigma_mhd},
                {"alpha_B", v->alpha_B},
                {"etaO", v->etaO},
                {"etaH", v->etaH},
                {"etaAD", v->etaAD},
                {"tensile_corr", tensile_correction_to_string(v->tensile_corr)},
                {"density_weighting", mhd_density_weighting_to_string(v->density_weighting)},
                {"eta_fields", v->eta_fields},
                {"eta_semi_constant", v->eta_semi_constant},
            };
        } else {
            shambase::throw_unimplemented();
        }
    }

    /**
     * @brief Deserialize a JSON object into a MHDConfig
     *
     * @param[in] j  The JSON object to read from
     * @param[out] p The MHDConfig to deserialize
     */
    template<class Tvec>
    inline void from_json(const nlohmann::json &j, MHDConfig<Tvec> &p) {
        using T = MHDConfig<Tvec>;

        using Tscal = shambase::VecComponent<Tvec>;

        // Check if the JSON object contains the "mhd_type" field
        if (!j.contains("mhd_type")) {
            shambase::throw_with_loc<std::runtime_error>("no field mhd_type is found in this json");
        }

        // Read the configMHD type from the JSON object
        std::string mhd_type;
        j.at("mhd_type").get_to(mhd_type);

        using None        = typename T::None;
        using IMHD        = typename T::IdealMhdConstrainedHyperPara;
        using NonIdealMHD = typename T::NonIdealMHD;

        // older configs have no tensile_corr field, they used the Borve correction
        auto get_tensile_corr = [&](TensileCorrection def) {
            return (j.contains("tensile_corr"))
                       ? tensile_correction_from_string(j.at("tensile_corr").get<std::string>())
                       : def;
        };

        // older configs have no density_weighting field, they used the standard weighting
        auto get_density_weighting = [&](MHDDensityWeighting def) {
            return (j.contains("density_weighting"))
                       ? mhd_density_weighting_from_string(
                             j.at("density_weighting").get<std::string>())
                       : def;
        };

        // Set the BCConfig based on the configMHD type
        if (mhd_type == "none") {
            p.set(None{});
        } else if (mhd_type == "ideal_mhd_constrained_hyper_para") {
            // alpha_u, alpha_AV & beta_AV are now in the artificial viscosity config, they are
            // ignored if present in older configs
            IMHD def{};
            p.set(
                IMHD{
                    j.at("sigma_mhd").get<Tscal>(),
                    j.value("alpha_B", def.alpha_B),
                    get_tensile_corr(def.tensile_corr),
                    get_density_weighting(def.density_weighting),
                });
        } else if (mhd_type == "non_ideal_mhd") {
            // alpha_u, alpha_AV & beta_AV are now in the artificial viscosity config, they are
            // ignored if present in older configs
            NonIdealMHD def{};
            p.set(
                NonIdealMHD{
                    j.at("sigma_mhd").get<Tscal>(),
                    j.value("alpha_B", def.alpha_B),
                    j.value("etaO", def.etaO),
                    j.value("etaH", def.etaH),
                    j.value("etaAD", def.etaAD),
                    get_tensile_corr(def.tensile_corr),
                    j.value("eta_fields", def.eta_fields),
                    j.value("eta_semi_constant", def.eta_semi_constant),
                    get_density_weighting(def.density_weighting),
                });
        } else {
            shambase::throw_unimplemented("wtf !");
        }
    }

} // namespace shammodels::sph
