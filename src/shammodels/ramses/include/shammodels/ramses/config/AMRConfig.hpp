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
 * @file AMRConfig.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief AMR config of the Ramses solver + json serialization/deserialization
 */

#include "shambase/aliases_float.hpp"
#include "shambase/aliases_int.hpp"
#include "shambase/exception.hpp"
#include "shambase/string.hpp"
#include "shamrock/experimental_features.hpp"
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace shammodels::basegodunov {

    struct AMRCrit_Density {
        f64 crit_mass;
    };

    struct AMRCrit_PseudoGradient {
        f64 error_min;
        f64 error_max;
    };

    /**
     * @brief Refine the blocks where the Jeans length is resolved by less than N_J cells
     *
     * A block is refined if one of its cells has \f$ N_J \Delta x > \lambda_J =
     * \sqrt{\pi c_s^2 / (G \rho)} \f$, with the sound speed of the equation of state (of
     * the barotrope with the InstantBarotropic cooling). It is derefined if the coarse cells of
     * size
     * \f$ 2 \Delta x \f$ would still resolve the Jeans length of all its cells by more than
     * \f$ \sqrt{2} N_J \f$ cells (hysteresis margin).
     */
    struct AMRCrit_JeansLength {
        u32 N_J = 4;
    };

    struct AMRCrit_Shear {
        f64 threshold;
    };

    /// Any of the refinement criteria
    using AMRCrit
        = std::variant<AMRCrit_Density, AMRCrit_PseudoGradient, AMRCrit_JeansLength, AMRCrit_Shear>;

    template<class Tvec, class TgridVec>
    struct AMRConfig {

        using mode = AMRCrit;

        /// Refinement criteria, no refinement if empty
        std::vector<mode> config = {};

        bool old_amr = true;

        /// True if at least one refinement criterion is set
        bool is_refinement_on() const { return !config.empty(); }

        bool need_level_zero_compute() const { return !old_amr && is_refinement_on(); }
        bool need_amr_level_compute() const { return !old_amr && is_refinement_on(); }

        /// Remove all the refinement criteria (no refinement)
        void clear_refine_crits() { config.clear(); }

        /// Add a refinement criterion
        void add_refine_crit(mode crit) { config.push_back(std::move(crit)); }

        inline void check_config() const {
            if (!old_amr) {
                shamrock::experimental_feature_check("new AMR is experimental");
            }

            // composition of several criteria is not supported yet
            if (config.size() > 1) {
                shambase::throw_with_loc<std::invalid_argument>(sham::format(
                    "only zero or one AMR refinement criterion is supported for now, got {}",
                    config.size()));
            }

            for (const auto &crit : config) {
                if (old_amr && !std::holds_alternative<AMRCrit_Density>(crit)) {
                    shambase::throw_with_loc<std::invalid_argument>(
                        "the old AMR only implements the AMRCrit_Density refinement criterion, the "
                        "selected one is only implemented in the new AMR "
                        "(cfg.set_amr_mode_old(False))");
                }

                if (const AMRCrit_JeansLength *cfg = std::get_if<AMRCrit_JeansLength>(&crit)) {
                    if (cfg->N_J == 0) {
                        shambase::throw_with_loc<std::invalid_argument>("N_J must be > 0");
                    }
                }
            }
        }
    };

    /// Dump a single refinement criterion, as an object tagged by its "type"
    inline void amr_crit_to_json(nlohmann::json &j, const AMRCrit &crit) {
        if (const auto *cfg = std::get_if<AMRCrit_Density>(&crit)) {
            j = {{"type", "density_based"}, {"crit_mass", cfg->crit_mass}};
        } else if (const auto *cfg = std::get_if<AMRCrit_PseudoGradient>(&crit)) {
            j
                = {{"type", "pseudo_gradient_based"},
                   {"error_min", cfg->error_min},
                   {"error_max", cfg->error_max}};
        } else if (const auto *cfg = std::get_if<AMRCrit_JeansLength>(&crit)) {
            j = {{"type", "jeans_length_based"}, {"N_J", cfg->N_J}};
        } else if (const auto *cfg = std::get_if<AMRCrit_Shear>(&crit)) {
            j = {{"type", "shear_based"}, {"threshold", cfg->threshold}};
        } else {
            shambase::throw_unimplemented();
        }
    }

    /// Load a single refinement criterion dumped by amr_crit_to_json
    inline AMRCrit amr_crit_from_json(const nlohmann::json &j) {
        const std::string type = j.at("type").get<std::string>();
        if (type == "density_based") {
            return AMRCrit_Density{j.at("crit_mass").get<f64>()};
        } else if (type == "pseudo_gradient_based") {
            return AMRCrit_PseudoGradient{
                .error_min = j.at("error_min").get<f64>(),
                .error_max = j.at("error_max").get<f64>()};
        } else if (type == "jeans_length_based") {
            return AMRCrit_JeansLength{j.at("N_J").get<u32>()};
        } else if (type == "shear_based") {
            return AMRCrit_Shear{j.at("threshold").get<f64>()};
        }
        throw shambase::make_except_with_loc<std::runtime_error>("Invalid AMR mode type: " + type);
    }

    /// Dump the refinement criteria as an array (empty without refinement), in order
    inline void amr_config_to_json(nlohmann::json &j, const std::vector<AMRCrit> &config) {
        j = nlohmann::json::array();
        for (const AMRCrit &crit : config) {
            nlohmann::json crit_j;
            amr_crit_to_json(crit_j, crit);
            j.push_back(std::move(crit_j));
        }
    }

    /**
     * @brief Load the refinement criteria
     *
     * Configs dumped before the support of several criteria stored a single object instead of an
     * array: either the only criterion, or {"type": "none"} without refinement. They are
     * recognized by the "type" key, which an array can not have.
     */
    inline std::vector<AMRCrit> amr_config_from_json(const nlohmann::json &j) {
        if (j.contains("type")) { // legacy format
            if (j.at("type") == "none") {
                return {};
            }
            return {amr_crit_from_json(j)};
        }

        if (!j.is_array()) {
            shambase::throw_with_loc<std::runtime_error>(
                "Invalid AMR config, expected an array of refinement criteria, got: " + j.dump());
        }

        std::vector<AMRCrit> config;
        for (const nlohmann::json &crit_j : j) {
            config.push_back(amr_crit_from_json(crit_j));
        }
        return config;
    }

    template<class Tvec, class TgridVec>
    inline void to_json(nlohmann::json &j, const AMRConfig<Tvec, TgridVec> &p) {
        nlohmann::json config_j;
        amr_config_to_json(config_j, p.config);
        j = nlohmann::json{{"old_amr", p.old_amr}, {"config", config_j}};
    }

    template<class Tvec, class TgridVec>
    inline void from_json(const nlohmann::json &j, AMRConfig<Tvec, TgridVec> &p) {
        j.at("old_amr").get_to(p.old_amr);
        p.config = amr_config_from_json(j.at("config"));
    }

} // namespace shammodels::basegodunov
