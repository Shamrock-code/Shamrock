// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file SolverConfig.cpp
 * @author Anass Serhani (anass.serhani@cnrs.fr) --no git blame--
 * @author Benoit Commercon (benoit.commercon@ens-lyon.fr) --no git blame--
 * @author Léodasce Sewanou (leodasce.sewanou@ens-lyon.fr)
 * @author Noé Brucy (noe.brucy@ens-lyon.fr)
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr) --no git blame--
 * @brief
 *
 */

#include "shammodels/ramses/SolverConfig.hpp"
#include "shamrock/io/json_print_diff.hpp"
#include "shamrock/io/json_std_optional.hpp"
#include "shamrock/io/json_utils.hpp"
#include "shamrock/io/units_json.hpp"

namespace shammodels::basegodunov {

    template<class Tvec, class TgridVec>
    inline void SolverConfig<Tvec, TgridVec>::set_layout(
        shamrock::patch::PatchDataLayerLayout &pdl) {
        pdl.add_field<TgridVec>("cell_min", 1);
        pdl.add_field<TgridVec>("cell_max", 1);
        pdl.add_field<Tscal>("rho", AMRBlock::block_size);
        pdl.add_field<Tvec>("rhovel", AMRBlock::block_size);
        pdl.add_field<Tscal>("rhoetot", AMRBlock::block_size);

        if (is_dust_on()) {
            u32 ndust = dust_config.ndust;
            pdl.add_field<Tscal>("rho_dust", (ndust * AMRBlock::block_size));
            pdl.add_field<Tvec>("rhovel_dust", (ndust * AMRBlock::block_size));
        }

        if (is_gravity_on()) {
            pdl.add_field<Tscal>("phi", AMRBlock::block_size);
            pdl.add_field<Tscal>("phi_old", AMRBlock::block_size);
            if (gravity_config.predictor) {
                // g^{n+1} of the trapezoidal kick of the step, the g^n of the half time step
                // prediction of the next step (exchanged with the ghost zones as the other fields)
                pdl.add_field<Tvec>("g_pred", AMRBlock::block_size);
            }
        }

        if (is_gas_passive_scalar_on()) {
            u32 npscal_gas = npscal_gas_config.npscal_gas;
            pdl.add_field<Tscal>("rho_gas_pscal", (npscal_gas * AMRBlock::block_size));
        }
    }

    template<class Tvec, class TgridVec>
    void to_json(nlohmann::json &j, const SolverConfig<Tvec, TgridVec> &p) {

        j = nlohmann::json{
            {"type_id", shambase::get_type_name<Tvec>()},
            {"scheduler_config", p.scheduler_conf},
            {"courant_safety_factor", p.Csafe},
            {"dust_riemann_solver", p.dust_config.dust_riemann_config},
            {"ndust", p.dust_config.ndust},
            {"eos_config", p.eos_config},
            {"cooling_config", p.cooling_config},
            {"face_half_time_interpolation", p.face_half_time_interpolation},
            {"gravity_solver", p.gravity_config.gravity_mode},
            {"gravity_tol", p.gravity_config.tol},
            {"gravity_tol_happy_breakdown", p.gravity_config.tol_hp_bk},
            {"gravity_Niter_max", p.gravity_config.Niter_max},
            {"gravity_in_predictor", p.gravity_config.predictor},
            {"grid_coord_to_pos_fact", p.grid_coord_to_pos_fact},
            {"grid_coord_offset", p.grid_coord_offset},
            {"hydro_riemann_solver", p.riemann_config},
            {"passive_scalar_mode", p.npscal_gas_config.npscal_gas},
            {"slope_limiter", p.slope_config},
            {"unit_sys", p.unit_sys},
            {"drag_config", p.drag_config},
            {"bc_config", p.bc_config},
            {"amr_mode", p.amr_mode},
            {"amr_interp_mode", p.amr_interp_mode},
            {"ext_force_config", p.ext_force_config}};
    }

    template<class Tvec, class TgridVec>
    void from_json(const nlohmann::json &j, SolverConfig<Tvec, TgridVec> &p) {
        using T = SolverConfig<Tvec, TgridVec>;

        if (j.contains("type_id")) {

            std::string type_id = j.at("type_id").get<std::string>();

            if (type_id != shambase::get_type_name<Tvec>()) {
                shambase::throw_with_loc<std::runtime_error>(
                    "Invalid type to deserialize, wanted " + shambase::get_type_name<Tvec>()
                    + " but got " + type_id);
            }
        }

        bool has_used_defaults  = false;
        bool has_updated_config = false;

        auto _get_to_if_contains = [&](const std::string &key, auto &value) {
            shamrock::get_to_if_contains(j, key, value, has_used_defaults);
        };

        _get_to_if_contains("scheduler_config", p.scheduler_conf);

        // actual data stored in the json
        _get_to_if_contains("courant_safety_factor", p.Csafe);
        _get_to_if_contains("dust_riemann_solver", p.dust_config.dust_riemann_config);
        _get_to_if_contains("ndust", p.dust_config.ndust);
        // configs dumped before the cooling existed stored the instantaneous barotropic cooling as
        // the "reset_barotropic" EOS: the adiabatic EOS of index gamma with the barotrope
        // (rho_crit, cs0, gamma_baro)
        bool is_legacy_reset_barotropic = j.contains("eos_config")
                                          && j.at("eos_config").contains("type")
                                          && j.at("eos_config").at("type") == "reset_barotropic";

        if (is_legacy_reset_barotropic) {
            using Tscal                 = typename T::Tscal;
            const nlohmann::json &j_eos = j.at("eos_config");
            p.eos_config.set_adiabatic(j_eos.at("gamma").get<Tscal>());
            p.cooling_config.set_instant_barotropic(
                j_eos.at("rho_crit").get<Tscal>(),
                j_eos.at("cs0").get<Tscal>(),
                j_eos.at("gamma_baro").get<Tscal>());
            has_updated_config = true;
            if (shamcomm::world_rank() == 0) {
                logger::warn_ln(
                    "Ramses::SolverConfig",
                    "Updating old [eos_config] of type [reset_barotropic] to an adiabatic "
                    "[eos_config] with an [instant_barotropic] [cooling_config] in from_json");
            }
        } else if (j.contains("eos_config")) {
            j.at("eos_config").get_to(p.eos_config);
        } else if (j.contains("eos_gamma")) {
            // legacy configs only stored the adiabatic index
            p.set_eos_gamma(j.at("eos_gamma").get<typename T::Tscal>());
            has_updated_config = true;
            if (shamcomm::world_rank() == 0) {
                logger::warn_ln(
                    "Ramses::SolverConfig",
                    "Updating old key [eos_gamma] to new key [eos_config] in from_json");
            }
        } else {
            has_used_defaults = true;
        }
        if (!is_legacy_reset_barotropic) {
            _get_to_if_contains("cooling_config", p.cooling_config);
        }
        _get_to_if_contains("face_half_time_interpolation", p.face_half_time_interpolation);
        _get_to_if_contains("gravity_solver", p.gravity_config.gravity_mode);
        _get_to_if_contains("gravity_tol", p.gravity_config.tol);
        _get_to_if_contains("gravity_tol_happy_breakdown", p.gravity_config.tol_hp_bk);
        _get_to_if_contains("gravity_Niter_max", p.gravity_config.Niter_max);
        _get_to_if_contains("gravity_in_predictor", p.gravity_config.predictor);
        _get_to_if_contains("grid_coord_to_pos_fact", p.grid_coord_to_pos_fact);
        _get_to_if_contains("grid_coord_offset", p.grid_coord_offset);
        _get_to_if_contains("hydro_riemann_solver", p.riemann_config);
        _get_to_if_contains("passive_scalar_mode", p.npscal_gas_config.npscal_gas);
        _get_to_if_contains("slope_limiter", p.slope_config);
        _get_to_if_contains("unit_sys", p.unit_sys);
        _get_to_if_contains("drag_config", p.drag_config);
        _get_to_if_contains("bc_config", p.bc_config);
        _get_to_if_contains("amr_mode", p.amr_mode);
        _get_to_if_contains("amr_interp_mode", p.amr_interp_mode);
        _get_to_if_contains("ext_force_config", p.ext_force_config);

        if (has_used_defaults || has_updated_config) {
            if (shamcomm::world_rank() == 0) {
                logger::info_ln(
                    "Ramses::SolverConfig",
                    shamrock::log_json_changes(p, j, has_used_defaults, has_updated_config));
            }
        }
    }

    template void to_json<f64_3, i64_3>(nlohmann::json &j, const SolverConfig<f64_3, i64_3> &p);
    template void from_json<f64_3, i64_3>(const nlohmann::json &j, SolverConfig<f64_3, i64_3> &p);

} // namespace shammodels::basegodunov

template class shammodels::basegodunov::SolverConfig<f64_3, i64_3>;
