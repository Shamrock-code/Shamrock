// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file AMRConfigTests.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Unit tests for the RAMSES AMR config JSON (de)serialization
 */

#include "shammodels/ramses/SolverConfig.hpp"
#include "shamtest/shamtest.hpp"
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace {

    using namespace shammodels::basegodunov;

    using Config = SolverConfig<f64_3, i64_3>;
    using AMR    = AMRConfig<f64_3, i64_3>;

    AMR json_roundtrip(const AMR &in) {
        nlohmann::json j = in;
        return nlohmann::json::parse(j.dump(4)).get<AMR>();
    }

    bool same_crit(const AMRCrit &a, const AMRCrit &b) {
        if (a.index() != b.index()) {
            return false;
        }
        if (const auto *c = std::get_if<AMRCrit_Density>(&a)) {
            return c->crit_mass == std::get<AMRCrit_Density>(b).crit_mass;
        }
        if (const auto *c = std::get_if<AMRCrit_PseudoGradient>(&a)) {
            const auto &d = std::get<AMRCrit_PseudoGradient>(b);
            return c->error_min == d.error_min && c->error_max == d.error_max;
        }
        if (const auto *c = std::get_if<AMRCrit_JeansLength>(&a)) {
            return c->N_J == std::get<AMRCrit_JeansLength>(b).N_J;
        }
        if (const auto *c = std::get_if<AMRCrit_Shear>(&a)) {
            return c->threshold == std::get<AMRCrit_Shear>(b).threshold;
        }
        return false; // criterion missing in this comparison
    }

    /// Check that the criteria are the expected ones, in the same order
    void require_same_crits(const std::vector<AMRCrit> &got, const std::vector<AMRCrit> &expected) {
        REQUIRE_EQUAL(got.size(), expected.size());
        if (got.size() == expected.size()) {
            for (size_t i = 0; i < got.size(); i++) {
                REQUIRE(same_crit(got[i], expected[i]));
            }
        }
    }

    const AMRCrit density  = AMRCrit_Density{0.1};
    const AMRCrit gradient = AMRCrit_PseudoGradient{0.05, 0.3};
    const AMRCrit jeans    = AMRCrit_JeansLength{7};
    const AMRCrit shear    = AMRCrit_Shear{1. / 3.};

} // namespace

NEW_TEST(Unittest, "shammodels/ramses/AMRConfig::json", 1) {

    // json roundtrip without criterion, with each one, and with several (order, duplicates)
    const std::vector<std::vector<AMRCrit>> cases
        = {{},
           {density},
           {gradient},
           {jeans},
           {shear},
           {density, gradient, jeans, shear},
           {shear, jeans, gradient, density},
           {density, AMRCrit_Density{0.2}, density}};

    for (const std::vector<AMRCrit> &crits : cases) {
        for (bool old_amr : {true, false}) {
            AMR in{};
            in.config  = crits;
            in.old_amr = old_amr;

            AMR out = json_roundtrip(in);
            REQUIRE_EQUAL(out.old_amr, old_amr);
            require_same_crits(out.config, crits);
        }
    }

    { // the criteria are dumped as an array, even when empty
        nlohmann::json j = AMR{};
        REQUIRE(j.at("config").is_array());
        REQUIRE(j.at("config").empty());
    }

    { // loading replaces the criteria already in the config
        AMR out{};
        out.add_refine_crit(density);
        nlohmann::json j = AMR{};
        j.get_to(out);
        REQUIRE(out.config.empty());
    }

    { // several criteria go through the solver config json
        Config in{};
        in.amr_mode.config  = {jeans, shear};
        in.amr_mode.old_amr = false;
        nlohmann::json j    = in;
        Config out          = nlohmann::json::parse(j.dump(4)).get<Config>();
        REQUIRE_EQUAL(out.amr_mode.old_amr, false);
        require_same_crits(out.amr_mode.config, in.amr_mode.config);
    }

    { // configs dumped with the legacy single criterion format
        auto load_legacy = [](const std::string &config) {
            return nlohmann::json::parse(R"({"old_amr": false, "config": )" + config + "}")
                .get<AMR>();
        };

        AMR none = load_legacy(R"({"type": "none"})");
        REQUIRE_EQUAL(none.old_amr, false);
        require_same_crits(none.config, {});

        require_same_crits(
            load_legacy(R"({"type": "density_based", "crit_mass": 0.1})").config, {density});
        require_same_crits(
            load_legacy(R"({"type": "pseudo_gradient_based", "error_min": 0.05, "error_max": 0.3})")
                .config,
            {gradient});
        require_same_crits(
            load_legacy(R"({"type": "jeans_length_based", "N_J": 7})").config, {jeans});
        require_same_crits(
            load_legacy(R"({"type": "shear_based", "threshold": 0.25})").config,
            {AMRCrit_Shear{0.25}});
    }

    { // invalid configs are rejected
        nlohmann::json j = AMR{};

        j["config"] = {{"type", "not_a_criterion"}};
        REQUIRE_EXCEPTION_THROW(j.get<AMR>(), std::runtime_error);

        j["config"] = nlohmann::json::array({{{"type", "not_a_criterion"}}});
        REQUIRE_EXCEPTION_THROW(j.get<AMR>(), std::runtime_error);

        // neither the legacy format nor an array
        j["config"] = nlohmann::json::object();
        REQUIRE_EXCEPTION_THROW(j.get<AMR>(), std::runtime_error);
    }
}
