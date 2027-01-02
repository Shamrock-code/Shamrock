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
 * @file SolverConfig.hpp
 * @author David Fang (david.fang@ikmail.com)
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief
 *
 */

#include "shambase/exception.hpp"
#include "shambase/overloaded.hpp"
#include "config/AVConfig.hpp"
#include "config/BCConfig.hpp"
#include "sham/format/format.hpp"
#include "shambackends/math.hpp"
#include "shambackends/typeAliasVec.hpp"
#include "shambackends/type_traits.hpp"
#include "shambackends/vec.hpp"
#include "shamcomm/worldInfo.hpp"
#include "shammath/sphkernels.hpp"
#include "shammodels/common/EOSConfig.hpp"
#include "shammodels/common/ExtForceConfig.hpp"
#include "shammodels/common/config/enum_NeighCacheStrategy.hpp"
#include "shammodels/sph/config/MHDConfig.hpp"
#include "shamrock/experimental_features.hpp"
#include "shamrock/io/json_print_diff.hpp"
#include "shamrock/io/json_std_optional.hpp"
#include "shamrock/io/json_utils.hpp"
#include "shamrock/io/units_json.hpp"
#include "shamrock/patch/PatchDataLayerLayout.hpp"
#include "shamrock/scheduler/PatchScheduler.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamsys/legacy/log.hpp"
#include "shamtree/CompressedLeafBVH.hpp"
#include <shamunits/UnitSystem.hpp>
#include <shamunits/constant_table.hpp>
#include <stdexcept>
#include <variant>
#include <vector>

namespace shammodels::sph {

    /**
     * @brief The configuration for a sph solver
     *
     * @tparam Tvec the type of the vector used to represent the particles
     * @tparam SPHKernel the type of the SPH kernel
     */
    template<class Tvec, template<class> class SPHKernel>
    struct SolverConfig;

    /**
     * @brief The configuration for the CFL condition
     *
     * @tparam Tscal the type of the scalar used to represent the quantities
     */
    template<class Tscal>
    struct CFLConfig {

        /**
         * @brief The CFL condition for the courant factor
         */
        Tscal cfl_cour = 0.3;

        /**
         * @brief The CFL condition for the force
         */
        Tscal cfl_force = 0.25;

        /**
         * @brief The CFL condition for the non-ideal MHD terms
         */
        Tscal cfl_NIMHD = 1. / (2 * shambase::constants::pi<Tscal>); // as in phantom

        /**
         * @brief The CFL multiplier stiffness
         */
        Tscal cfl_multiplier_stiffness = 2;

        /// eta sink to control the sink integrator
        Tscal eta_sink = 0.05;
    };

    /**
     * @brief The configuration for substepping.
     */
    struct SubsteppingConfig {
        /// Whether the substepping is enabled
        bool enabled = false;

        /// Maximum number of substeps per SPH step, estimated with the external force timestep at
        /// the beginning of the step (caps the SPH timestep, the step throws above)
        u32 max_substeps = 10000;
    };

    template<class Tvec>
    struct ParticleKillingConfig {
        using Tscal = shambase::VecComponent<Tvec>;
        struct Sphere {
            Tvec center;
            Tscal radius;
        };

        using kill_t = std::variant<Sphere>;

        std::vector<kill_t> kill_list;

        inline void add_kill_sphere(const Tvec &center, Tscal radius) {
            kill_list.push_back(Sphere{center, radius});
        }
    };

    template<class Tscal>
    struct DustEvolCoalaCoag {
        /// Dust density floor, must be positive. It also bounds the rate of s_j in a nearly empty
        /// bin (see NodeMonofluidTVAAddSourceTerm).
        Tscal rhodust_eps;

        /// Fragmentation velocity threshold, must be positive (infinity disables it).
        /// In coagulation-only mode, a dust pair whose differential velocity exceeds it gets
        /// dv_ij = 0 ("poor man" fragmentation, not a real fragmentation model).
        Tscal vfrag_threshold;
        std::vector<Tscal> massgrid;
        std::vector<Tscal> tabflux_coag;
    };

    template<class Tscal>
    struct DustConfig {

        struct None {};

        struct MonofluidTVA {
            u32 ndust;
            bool pure_diffusion_mode = false;

            Tscal C_1_fluid             = 0.1;
            Tscal C_drift               = 1.0;
            Tscal cfl_density_threshold = shambase::get_epsilon<Tscal>();

            bool ensure_s_j_positivity = true;

            bool smooth_s_positivity_limiter = false;

            // use the corrected q_AV from Hutchison 2018 & Price Laibe 15
            bool dust_corrected_av = false;

            // Fraction of rho(h) that the dust density (per-species and summed) is clamped to.
            // The clamp runs only when this is set.
            std::optional<Tscal> clamp_dust_frac = std::nullopt;

            static constexpr Tscal default_clamp_dust_frac = 0.99;

            inline bool should_clamp_dust_density() const { return clamp_dust_frac.has_value(); }

            inline Tscal get_clamp_dust_frac() const {
                return clamp_dust_frac.value_or(default_clamp_dust_frac);
            }

            // Symmetrized per-pair (upwind) positivity gate on the TVA flux: the flux of a pair is
            // switched off when its upwind (donor) particle has s_j < 0.
            // With smooth_s_positivity_limiter it replaces the per-particle xi switch (which breaks
            // dust mass conservation when s_j < 0), only the restoring term phi being kept.
            bool pair_gate_s_positivity_limiter = false;

            // Set every dust fluid derivative to zero, such that s_j only evolves through the
            // dust evolution source terms (e.g. COALA coagulation), which are still applied.
            // Meant for validation tests where the dust must not be transported.
            bool disable_dust_fluid_derivatives = false;
        };

        struct MonofluidComplete {
            u32 ndust;
        };

        /// Variant type to store the EOS configuration
        using Variant = std::variant<None, MonofluidTVA, MonofluidComplete>;

        Variant current_mode = None{};

        inline void set_none() { current_mode = None{}; }
        inline void set_monofluid_tva(
            u32 nvar,
            bool pure_diffusion_mode             = false,
            Tscal C_1_fluid                      = 0.1,
            Tscal C_drift                        = 1.0,
            Tscal cfl_density_threshold          = shambase::get_epsilon<Tscal>(),
            bool ensure_s_j_positivity           = true,
            bool smooth_s_positivity_limiter     = false,
            bool dust_corrected_av               = false,
            std::optional<Tscal> clamp_dust_frac = std::nullopt,
            bool pair_gate_s_positivity_limiter  = false,
            bool disable_dust_fluid_derivatives  = false) {
            current_mode = MonofluidTVA{
                nvar,
                pure_diffusion_mode,
                C_1_fluid,
                C_drift,
                cfl_density_threshold,
                ensure_s_j_positivity,
                smooth_s_positivity_limiter,
                dust_corrected_av,
                clamp_dust_frac,
                pair_gate_s_positivity_limiter,
                disable_dust_fluid_derivatives};
        }
        inline void set_monofluid_complete(u32 nvar) { current_mode = MonofluidComplete{nvar}; }

        inline bool is_none() { return std::holds_alternative<None>(current_mode); }
        inline bool is_monofluid_tva() { return bool(std::get_if<MonofluidTVA>(&current_mode)); }
        inline bool is_monofluid_complete() {
            return bool(std::get_if<MonofluidComplete>(&current_mode));
        }

        inline MonofluidTVA &get_monofluid_tva() {
            return shambase::get_check_ref(std::get_if<MonofluidTVA>(&current_mode));
        }

        // s_j machinery shared by the one-fluid modes evolving s_j (see has_s_j_field())

        /// Use the positivity preserving integration of s_j
        inline bool s_j_ensure_positivity() {
            if (is_monofluid_tva()) {
                return get_monofluid_tva().ensure_s_j_positivity;
            }
            throw shambase::make_except_with_loc<std::invalid_argument>(
                "the current dust mode does not evolve s_j");
        }

        /// Dust density clamp fraction, nullopt if the clamp is off
        inline std::optional<Tscal> s_j_clamp_dust_frac() {
            if (is_monofluid_tva()) {
                auto &cfg = get_monofluid_tva();
                return cfg.should_clamp_dust_density()
                           ? std::optional<Tscal>{cfg.get_clamp_dust_frac()}
                           : std::nullopt;
            }
            throw shambase::make_except_with_loc<std::invalid_argument>(
                "the current dust mode does not evolve s_j");
        }

        /// Coefficient of the dust drift CFL
        inline Tscal dust_drift_C() {
            if (is_monofluid_tva()) {
                return get_monofluid_tva().C_drift;
            }
            throw shambase::make_except_with_loc<std::invalid_argument>(
                "the current dust mode does not evolve s_j");
        }

        /// Density threshold below which the dust drift CFL is ignored
        inline Tscal dust_cfl_density_threshold() {
            if (is_monofluid_tva()) {
                return get_monofluid_tva().cfl_density_threshold;
            }
            throw shambase::make_except_with_loc<std::invalid_argument>(
                "the current dust mode does not evolve s_j");
        }

        inline void mode_to_json(nlohmann::json &j) const {
            if (const None *cfg = std::get_if<None>(&current_mode)) {
                j = {{"type", "none"}};
            } else if (const MonofluidTVA *cfg = std::get_if<MonofluidTVA>(&current_mode)) {
                j
                    = {{"type", "monofluid_tva"},
                       {"ndust", cfg->ndust},
                       {"pure_diffusion_mode", cfg->pure_diffusion_mode},
                       {"C_1_fluid", cfg->C_1_fluid},
                       {"C_drift", cfg->C_drift},
                       {"cfl_density_threshold", cfg->cfl_density_threshold},
                       {"ensure_s_j_positivity", cfg->ensure_s_j_positivity},
                       {"smooth_s_positivity_limiter", cfg->smooth_s_positivity_limiter},
                       {"dust_corrected_av", cfg->dust_corrected_av},
                       {"clamp_dust_frac", cfg->clamp_dust_frac},
                       {"pair_gate_s_positivity_limiter", cfg->pair_gate_s_positivity_limiter},
                       {"disable_dust_fluid_derivatives", cfg->disable_dust_fluid_derivatives}};
            } else if (
                const MonofluidComplete *cfg = std::get_if<MonofluidComplete>(&current_mode)) {
                j = {{"type", "monofluid_complete"}, {"ndust", cfg->ndust}};
            } else {
                shambase::throw_unimplemented();
            }
        }

        inline void mode_from_json(const nlohmann::json &j) {
            const std::string type = j.at("type").get<std::string>();
            if (type == "none") {
                set_none();
            } else if (type == "monofluid_tva") {
                set_monofluid_tva(
                    j.at("ndust").get<u32>(),
                    j.at("pure_diffusion_mode").get<bool>(),
                    j.at("C_1_fluid").get<Tscal>(),
                    j.at("C_drift").get<Tscal>(),
                    j.at("cfl_density_threshold").get<Tscal>(),
                    j.at("ensure_s_j_positivity").get<bool>(),
                    j.value("smooth_s_positivity_limiter", false),
                    j.value("dust_corrected_av", false),
                    j.value("clamp_dust_frac", std::optional<Tscal>{}),
                    j.value("pair_gate_s_positivity_limiter", false),
                    j.value("disable_dust_fluid_derivatives", false));
            } else if (type == "monofluid_complete") {
                set_monofluid_complete(j.at("ndust").get<u32>());
            } else {
                shambase::throw_unimplemented();
            }
        }

        inline bool has_s_j_field() {
            return is_monofluid_tva(); // S_j = sqrt(\rho \epsilon_j)
        }

        inline bool should_use_dust_av() {
            if (!is_monofluid_tva()) {
                return false;
            }
            return get_monofluid_tva().dust_corrected_av;
        }

        inline bool has_epsilon_field() {
            return bool(std::get_if<MonofluidComplete>(&current_mode));
        }

        inline bool has_deltav_field() {
            return bool(std::get_if<MonofluidComplete>(&current_mode));
        }

        inline u32 get_dust_nvar() {
            if (None *cfg = std::get_if<None>(&current_mode)) {
                shambase::throw_with_loc<std::invalid_argument>(
                    "Querying a dust nvar with no dust as config is ... discutable ...");
                return 0;
            } else if (MonofluidTVA *cfg = std::get_if<MonofluidTVA>(&current_mode)) {
                return cfg->ndust;
            } else if (MonofluidComplete *cfg = std::get_if<MonofluidComplete>(&current_mode)) {
                return cfg->ndust;
            } else {
                shambase::throw_unimplemented("How did you get here ???");
            }
            return 0;
        }

        struct ConstantStoppingTimes {
            std::vector<Tscal> stopping_times;
        };

        struct EpsteinDrag {
            static constexpr bool supersonic_correction = false;
            Tscal gamma;
            std::vector<Tscal> grains_sizes;
            std::vector<Tscal> grains_densities;
        };

        std::variant<None, ConstantStoppingTimes, EpsteinDrag> dust_drag_mode = None{};

        bool ballabio_ts_limiter = false;

        inline void drag_mode_to_json(nlohmann::json &j) const {
            if (std::holds_alternative<None>(dust_drag_mode)) {
                j = {{"type", "none"}};
            } else if (
                const ConstantStoppingTimes *cfg
                = std::get_if<ConstantStoppingTimes>(&dust_drag_mode)) {
                j = {{"type", "constant_stopping_times"}, {"stopping_times", cfg->stopping_times}};
            } else if (const EpsteinDrag *cfg = std::get_if<EpsteinDrag>(&dust_drag_mode)) {
                j
                    = {{"type", "epstein_drag"},
                       {"gamma", cfg->gamma},
                       {"grains_sizes", cfg->grains_sizes},
                       {"grains_densities", cfg->grains_densities}};
            } else {
                shambase::throw_unimplemented();
            }
        }

        inline void drag_mode_from_json(const nlohmann::json &j) {
            if (j.at("type").get<std::string>() == "none") {
                dust_drag_mode = None{};
            } else if (j.at("type").get<std::string>() == "constant_stopping_times") {
                dust_drag_mode
                    = ConstantStoppingTimes{j.at("stopping_times").get<std::vector<Tscal>>()};
            } else if (j.at("type").get<std::string>() == "epstein_drag") {
                dust_drag_mode = EpsteinDrag{
                    j.at("gamma").get<Tscal>(),
                    j.at("grains_sizes").get<std::vector<Tscal>>(),
                    j.at("grains_densities").get<std::vector<Tscal>>()};
            } else {
                shambase::throw_unimplemented();
            }
        }

        inline void set_drag_constant(ConstantStoppingTimes in) { dust_drag_mode = std::move(in); }

        inline void set_drag_epstein(EpsteinDrag in) { dust_drag_mode = std::move(in); }

        std::variant<None, DustEvolCoalaCoag<Tscal>> dust_evol_config = None{};

        inline void evol_mode_to_json(nlohmann::json &j) const {
            std::visit(
                shambase::overloaded{
                    [&](const None &) {
                        j = {{"type", "none"}};
                    },
                    [&](const DustEvolCoalaCoag<Tscal> &cfg) {
                        j
                            = {{"type", "coala_coag"},
                               {"rhodust_eps", cfg.rhodust_eps},
                               {"vfrag_threshold", cfg.vfrag_threshold},
                               {"massgrid", cfg.massgrid},
                               {"tabflux_coag", cfg.tabflux_coag}};
                    },
                },
                dust_evol_config);
        }

        inline void evol_mode_from_json(const nlohmann::json &j) {
            if (j.at("type").get<std::string>() == "none") {
                dust_evol_config = None{};
            } else if (j.at("type").get<std::string>() == "coala_coag") {
                dust_evol_config = DustEvolCoalaCoag<Tscal>{
                    // older dumps may also contain a "tau_frac" entry, it is no longer used
                    .rhodust_eps     = j.at("rhodust_eps").get<Tscal>(),
                    .vfrag_threshold = j.at("vfrag_threshold").get<Tscal>(),
                    .massgrid        = j.at("massgrid").get<std::vector<Tscal>>(),
                    .tabflux_coag    = j.at("tabflux_coag").get<std::vector<Tscal>>()};
            } else {
                shambase::throw_unimplemented();
            }
        }

        inline void set_dust_evol_coala(DustEvolCoalaCoag<Tscal> cfg) { dust_evol_config = cfg; }

        inline void check_config() {
            bool is_not_none = !is_none();
            if (is_not_none) {

                if (!shamrock::are_experimental_features_allowed()) {
                    shambase::throw_with_loc<std::runtime_error>(
                        "Dust config != None is experimental");
                } else {
                    ON_RANK_0(
                        logger::warn_ln(
                            "SPH::config",
                            "Dust config != None is work in progress, use it at your own risk"));
                }

                if (std::holds_alternative<None>(dust_drag_mode)) {
                    throw shambase::make_except_with_loc<std::runtime_error>(
                        "you must select a drag mode for the dust if the dust is on !");
                } else if (
                    ConstantStoppingTimes *cfg
                    = std::get_if<ConstantStoppingTimes>(&dust_drag_mode)) {
                    if (get_dust_nvar() != cfg->stopping_times.size()) {
                        throw shambase::make_except_with_loc<std::invalid_argument>(
                            "stopping_times size does not match the number of dust bins");
                    }
                } else if (EpsteinDrag *cfg = std::get_if<EpsteinDrag>(&dust_drag_mode)) {
                    if (get_dust_nvar() != cfg->grains_densities.size()) {
                        throw shambase::make_except_with_loc<std::invalid_argument>(
                            "grains_densities size does not match the number of dust bins");
                    }

                    if (get_dust_nvar() != cfg->grains_sizes.size()) {
                        throw shambase::make_except_with_loc<std::invalid_argument>(
                            "grains_sizes size does not match the number of dust bins");
                    }
                }
            }

            if (!std::holds_alternative<None>(dust_evol_config) && is_not_none) {

                if (DustEvolCoalaCoag<Tscal> *cfg
                    = std::get_if<DustEvolCoalaCoag<Tscal>>(&dust_evol_config)) {

                    u32 ndust = get_dust_nvar();

                    if (cfg->massgrid.size() - 1 != ndust) {
                        throw shambase::make_except_with_loc<std::invalid_argument>(
                            "massgrid must have ndust + 1 = " + std::to_string(ndust + 1)
                            + " entries for ndust = " + std::to_string(ndust) + ", got "
                            + std::to_string(cfg->massgrid.size()));
                    }

                    if (cfg->tabflux_coag.size() != ndust * ndust * ndust) {
                        throw shambase::make_except_with_loc<std::invalid_argument>(
                            "tabflux_coag must have ndust^3 = "
                            + std::to_string(ndust * ndust * ndust)
                            + " entries for ndust = " + std::to_string(ndust) + ", got "
                            + std::to_string(cfg->tabflux_coag.size()));
                    }

                    if (cfg->rhodust_eps <= 0) {
                        throw shambase::make_except_with_loc<std::invalid_argument>(
                            "rhodust_eps must be positive, got "
                            + std::to_string(cfg->rhodust_eps));
                    }

                    if (cfg->vfrag_threshold <= 0) {
                        throw shambase::make_except_with_loc<std::invalid_argument>(
                            "vfrag_threshold must be positive, got "
                            + std::to_string(cfg->vfrag_threshold));
                    }

                    // the coagulation source term is converted to a rate of s_j assuming s_j >= 0
                    // (see NodeMonofluidTVAAddSourceTerm), for s_j < 0 it has the wrong sign
                    if (is_monofluid_tva() && !s_j_ensure_positivity()) {
                        if (!shamrock::are_experimental_features_allowed()) {
                            throw shambase::make_except_with_loc<std::invalid_argument>(
                                "COALA dust evolution requires ensure_s_j_positivity=True in "
                                "set_dust_mode_monofluid_tva");
                        } else {
                            ON_RANK_0(
                                logger::warn_ln(
                                    "SPH::config",
                                    "COALA dust evolution is used with ensure_s_j_positivity=False,"
                                    " the coagulation source term is wrong wherever s_j < 0"));
                        }
                    }

                } else {
                    shambase::throw_unimplemented();
                }

            } else if (!std::holds_alternative<None>(dust_evol_config) && is_none()) {
                throw shambase::make_except_with_loc<std::invalid_argument>(
                    "cannot enable dust evolution because the dust mode is 'none', call "
                    "set_dust_mode_* before set_dust_evol_coala");
            }
        }
    };

    struct SmoothingLengthConfig {
        struct DensityBased {};
        struct DensityBasedNeighLim {
            u32 max_neigh_count = 500;
        };
        struct DensityBasedBisectingNR {};

        using mode = std::variant<DensityBased, DensityBasedNeighLim, DensityBasedBisectingNR>;

        mode config = DensityBased{};

        void set_density_based() { config = DensityBased{}; }
        void set_density_based_neigh_lim(u32 max_neigh_count) {
            config = DensityBasedNeighLim{max_neigh_count};
        }
        void set_density_based_bisecting_nr() { config = DensityBasedBisectingNR{}; }

        bool is_density_based_neigh_lim() const {
            return std::holds_alternative<DensityBasedNeighLim>(config);
        }
        bool is_density_based_bisecting_nr() const {
            return std::holds_alternative<DensityBasedBisectingNR>(config);
        }
    };

    struct SelfGravConfig {

        struct SFMM {
            u32 order;
            f64 opening_angle;
            bool leaf_lowering;
            u32 reduction_level;
        };

        struct FMM {
            u32 order;
            f64 opening_angle;
            u32 reduction_level;
        };

        struct MM {
            u32 order;
            f64 opening_angle;
            u32 reduction_level;
        };

        struct Direct {
            bool reference_mode = false;
        };

        struct None {};

        using mode = std::variant<SFMM, FMM, MM, Direct, None>;

        mode config = None{};

        void set_none() { config = None{}; }
        void set_direct(bool reference_mode = false) { config = Direct{reference_mode}; }
        void set_mm(u32 mm_order, f64 opening_angle, u32 reduction_level) {
            config = MM{
                .order           = mm_order,
                .opening_angle   = opening_angle,
                .reduction_level = reduction_level};
        }
        void set_fmm(u32 order, f64 opening_angle, u32 reduction_level) {
            config = FMM{
                .order = order, .opening_angle = opening_angle, .reduction_level = reduction_level};
        }
        void set_sfmm(u32 order, f64 opening_angle, bool leaf_lowering, u32 reduction_level) {
            config = SFMM{
                .order           = order,
                .opening_angle   = opening_angle,
                .leaf_lowering   = leaf_lowering,
                .reduction_level = reduction_level};
        }

        bool is_none() const { return std::holds_alternative<None>(config); }
        bool is_direct() const { return std::holds_alternative<Direct>(config); }
        bool is_mm() const { return std::holds_alternative<MM>(config); }
        bool is_fmm() const { return std::holds_alternative<FMM>(config); }
        bool is_sfmm() const { return std::holds_alternative<SFMM>(config); }

        bool is_sg_on() const { return !is_none(); }
        bool is_sg_off() const { return is_none(); }

        struct SofteningPlummer {
            f64 epsilon;
        };

        using mode_soft          = std::variant<SofteningPlummer>;
        mode_soft softening_mode = SofteningPlummer{1e-9};

        void set_softening_plummer(f64 epsilon) { softening_mode = SofteningPlummer{epsilon}; }
        void set_softening_none() { set_softening_plummer(0.); }

        bool is_softening_plummer() const {
            return std::holds_alternative<SofteningPlummer>(softening_mode);
        }
    };

} // namespace shammodels::sph

template<class Tvec, template<class> class SPHKernel>
struct shammodels::sph::SolverConfig {

    /// The type of the scalar used to represent the quantities
    using Tscal = shambase::VecComponent<Tvec>;
    /// The dimension of the problem
    static constexpr u32 dim = shambase::VectorProperties<Tvec>::dimension;
    /// The type of the kernel used for the SPH interactions
    using Kernel = SPHKernel<Tscal>;
    /// The type of the Morton code for the tree
    using u_morton = u32;

    using RTree = shamtree::CompressedLeafBVH<u_morton, Tvec, 3>;

    /// The radius of the sph kernel
    static constexpr Tscal Rkern = Kernel::Rkern;

    Tscal gpart_mass{0}; ///< The mass of each gas particle (must be set before use)

    bool track_particles_id = false;

    inline void set_particle_tracking(bool state) { track_particles_id = state; }

    /// Skip the ghost interfaces whose sender or receiver patch is empty
    bool filter_empty_patch_gz = false;
    inline void set_filter_empty_patch_gz(bool state) { filter_empty_patch_gz = state; }

    inline bool has_filter_empty_patch_gz() { return filter_empty_patch_gz; }

    /**
     * @brief Use the symmetric ghost interaction criterion
     *
     * When finding the ghost interfaces, expand the receiver patch box by the max of the sender
     * and receiver interaction radii instead of the receiver one only, so that the ghost
     * interaction between two patches is symmetric.
     */
    bool ghost_symmetric_interaction_crit = false;
    inline void set_ghost_symmetric_interaction_crit(bool state) {
        ghost_symmetric_interaction_crit = state;
    }

    inline bool has_ghost_symmetric_interaction_crit() { return ghost_symmetric_interaction_crit; }

    PatchSchedulerConfig scheduler_conf = {};

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Units Config
    //////////////////////////////////////////////////////////////////////////////////////////////

    /// The unit system of the simulation
    std::optional<shamunits::UnitSystem<Tscal>> unit_sys = {};

    /// Set the unit system of the simulation
    inline void set_units(shamunits::UnitSystem<Tscal> new_sys) { unit_sys = new_sys; }

    /// The unit system of the config, or the default one (SI) if it is not set
    inline shamunits::UnitSystem<Tscal> get_unit_sys() {
        if (!unit_sys) {
            ON_RANK_0(logger::warn_ln("sph::Config", "the unit system is not set"));
            return shamunits::UnitSystem<Tscal>{};
        } else {
            return *unit_sys;
        }
    }

    /// Retrieves the value of the constant G based on the unit system.
    inline Tscal get_constant_G() { return get_unit_sys().template get<shamunits::constants::G>(); }

    /// Retrieves the value of the constant c based on the unit system.
    inline Tscal get_constant_c() { return get_unit_sys().template get<shamunits::constants::c>(); }

    /// Retrieves the value of the constant mu_0 based on the unit system.
    inline Tscal get_constant_mu_0() {
        return get_unit_sys().template get<shamunits::constants::mu_0>();
    }

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Units Config (END)
    //////////////////////////////////////////////////////////////////////////////////////////////

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Particle killing config
    //////////////////////////////////////////////////////////////////////////////////////////////

    ParticleKillingConfig<Tvec> particle_killing;

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Particle killing config (END)
    //////////////////////////////////////////////////////////////////////////////////////////////

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Boundary particles config
    //////////////////////////////////////////////////////////////////////////////////////////////

    /**
     * @brief Whether the simulation contains frozen boundary particles
     *
     * When enabled, a `u32` field `freeze_flag` is added to the layout. Particles with a non-zero
     * `freeze_flag` are boundary particles: they interact with their neighbours like gas, but all
     * their time derivatives (acceleration, du/dt, d(B/rho)/dt, ...) are set to zero. They thus
     * keep their velocity, internal energy and magnetic field, and drift at constant velocity.
     *
     * They impose fixed states at the edges of the domain (inflow/outflow, or a closed end next
     * to gas at rest). Their pressure only reacts through their summed density, so a strong
     * compression against them (e.g. a reflected shock) makes the gas leak into them: they are
     * not a reflective hard wall.
     */
    bool use_boundary_particles = false;

    /// Enable or disable the frozen boundary particles (adds the `freeze_flag` field)
    inline void set_boundary_particles(bool enable) { use_boundary_particles = enable; }

    /// Whether the layout holds the `freeze_flag` field
    inline bool has_field_freeze_flag() const { return use_boundary_particles; }

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Boundary particles config (END)
    //////////////////////////////////////////////////////////////////////////////////////////////

    //////////////////////////////////////////////////////////////////////////////////////////////
    // CFL Configuration (config)
    //////////////////////////////////////////////////////////////////////////////////////////////

    CFLConfig<Tscal> cfl_config; ///< The configuration for the CFL condition

    /// Set the CFL multiplier for the stiffness
    inline void set_cfl_mult_stiffness(Tscal cstiff) {
        cfl_config.cfl_multiplier_stiffness = cstiff;
    }

    /// Get the CFL multiplier for the stiffness
    inline Tscal get_cfl_mult_stiffness() { return cfl_config.cfl_multiplier_stiffness; }

    bool show_cfl_detail = false;

    //////////////////////////////////////////////////////////////////////////////////////////////
    // CFL Configuration (END)
    //////////////////////////////////////////////////////////////////////////////////////////////

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Substepping Configuration
    //////////////////////////////////////////////////////////////////////////////////////////////

    /// The configuration of the substepping of the external forces
    SubsteppingConfig substepping_config;

    /// Whether the external forces are substepped.
    inline bool do_substepping() const { return substepping_config.enabled; }

    /**
     * @brief Enable or disable the substepping of the external forces
     *
     * @param enabled Whether to substep the external forces
     * @param max_substeps Maximum number of substeps per SPH step (see SubsteppingConfig)
     */
    inline void set_substepping(bool enabled, u32 max_substeps = 10000) {
        substepping_config = {enabled, max_substeps};
    }

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Substepping Configuration (END)
    //////////////////////////////////////////////////////////////////////////////////////////////

    //////////////////////////////////////////////////////////////////////////////////////////////
    // MHD Config
    //////////////////////////////////////////////////////////////////////////////////////////////

    using MHDConfig      = MHDConfig<Tvec>;
    MHDConfig mhd_config = {};

    /// disable MHD in the SPH solver
    inline void set_noMHD() {
        using Tmp = typename MHDConfig::None;
        mhd_config.set(Tmp{});
    }

    /// Enable the ideal MHD hydro solver
    inline void set_ideal_mhd(typename MHDConfig::IdealMhdConstrainedHyperPara v) {
        mhd_config.set(v);
    }

    inline void set_non_ideal_mhd(typename MHDConfig::NonIdealMHD v) {
        logger::raw_ln("$DANGER$DANGER$DANGER$DANGER$DANGER$DANGER$DANGER$DANGER$");
        logger::raw_ln(" ______   _______  __    _  _______  _______  ______  ");
        logger::raw_ln("|      | |   _   ||  |  | ||       ||       ||    _ | ");
        logger::raw_ln("|  _    ||  |_|  ||   |_| ||    ___||    ___||   | ||");
        logger::raw_ln("| | |   ||       ||       ||   | __ |   |___ |   |_||_");
        logger::raw_ln("| |_|   ||       ||  _    ||   ||  ||    ___||    __  |");
        logger::raw_ln("|       ||   _   || | |   ||   |_| ||   |___ |   |  | |");
        logger::raw_ln("|______| |__| |__||_|  |__||_______||_______||___|  |_|");
        logger::raw_ln("$DANGER$DANGER$DANGER$DANGER$DANGER$DANGER$DANGER$DANGER$");
        logger::raw_ln("The Non-ideal MHD solver is UNDER DEVELOPMENT.");
        logger::raw_ln("It is. NOT. FULLY. TESTED. YET.");
        logger::raw_ln("Use at your own risk.");
        shamrock::experimental_feature_check(
            "Non-ideal MHD is experimental, please enable experimental features to use it");
        mhd_config.set(v);
    }

    //////////////////////////////////////////////////////////////////////////////////////////////
    // MHD Config (END)
    //////////////////////////////////////////////////////////////////////////////////////////////

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Dust config
    //////////////////////////////////////////////////////////////////////////////////////////////

    using DustConfig       = DustConfig<Tscal>;
    DustConfig dust_config = {};

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Dust config (END)
    //////////////////////////////////////////////////////////////////////////////////////////////

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Self gravity config
    //////////////////////////////////////////////////////////////////////////////////////////////

    SelfGravConfig self_grav_config = SelfGravConfig{};

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Self gravity config (END)
    //////////////////////////////////////////////////////////////////////////////////////////////

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Tree config
    //////////////////////////////////////////////////////////////////////////////////////////////

    u32 tree_reduction_level = 3; ///< Reduction level to be used in the tree build

    /// Strategy used to build the neighbours cache out of the tree traversal
    NeighCacheStrategy neigh_cache_strategy = NeighCacheStrategy::TwoStage;

    /// Setter for the tree reduction level
    inline void set_tree_reduction_level(u32 level) { tree_reduction_level = level; }

    /// Setter for the neighbours cache strategy
    inline void set_neigh_cache_strategy(NeighCacheStrategy strategy) {
        neigh_cache_strategy = strategy;
    }

    /**
     * @brief Setter for the two stage search
     * @deprecated Use set_neigh_cache_strategy instead
     */
    inline void set_two_stage_search(bool enable) {
        ON_RANK_0(shamlog_warn_ln(
                      "SPH::SolverConfig",
                      "set_two_stage_search() is deprecated,\n"
                      "    -> use set_neigh_cache_strategy(NeighCacheStrategy.TwoStage) or\n"
                      "       set_neigh_cache_strategy(NeighCacheStrategy.SingleStage) instead"););
        neigh_cache_strategy = neigh_cache_strategy_from_two_stage_search(enable);
    }

    bool show_neigh_stats = false;
    inline void set_show_neigh_stats(bool enable) { show_neigh_stats = enable; }
    //////////////////////////////////////////////////////////////////////////////////////////////
    // Tree config (END)
    //////////////////////////////////////////////////////////////////////////////////////////////

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Solver behavior config
    //////////////////////////////////////////////////////////////////////////////////////////////

    bool combined_dtdiv_divcurlv_compute = false; ///< Use the combined dtdivv and divcurlv compute
    /// Factor applied to the smoothing length for neighbors search (and ghost zone size)
    /// @note This value must be larger or equal to htol_up_fine_cycle
    Tscal htol_up_coarse_cycle = 1.1;
    /// Maximum factor of the smoothing length evolution per subcycles
    Tscal htol_up_fine_cycle  = 1.1;
    Tscal epsilon_h           = 1e-6; ///< Convergence criteria for the smoothing length
    u32 h_iter_per_subcycles  = 50;   ///< Maximum number of iterations per subcycle
    u32 h_max_subcycles_count = 100;  ///< Maximum number of subcycles before solver crash

    SmoothingLengthConfig smoothing_length_config;

    inline void set_smoothing_length_density_based() {
        smoothing_length_config.set_density_based();
    }
    inline void set_smoothing_length_density_based_neigh_lim(u32 max_neigh_count) {
        smoothing_length_config.set_density_based_neigh_lim(max_neigh_count);
    }
    inline void set_smoothing_length_density_based_bisecting_nr() {
        smoothing_length_config.set_density_based_bisecting_nr();
    }

    bool enable_particle_reordering = false;
    inline void set_enable_particle_reordering(bool enable) { enable_particle_reordering = enable; }
    u64 particle_reordering_step_freq = 1000;
    inline void set_particle_reordering_step_freq(u64 freq) {
        if (freq == 0) {
            shambase::throw_with_loc<std::invalid_argument>(
                "particle_reordering_step_freq cannot be zero");
        }
        particle_reordering_step_freq = freq;
    }

    bool save_dt_to_fields = false;
    inline void set_save_dt_to_fields(bool enable) { save_dt_to_fields = enable; }
    inline bool should_save_dt_to_fields() const { return save_dt_to_fields; }

    bool show_ghost_zone_graph = false;
    inline void set_show_ghost_zone_graph(bool enable) { show_ghost_zone_graph = enable; }

    /// Show the ghost particle count (and ratio to the particle count) in the timestep perf report
    bool show_ghost_stats = false;
    inline void set_show_ghost_stats(bool enable) { show_ghost_stats = enable; }

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Solver behavior config (END)
    //////////////////////////////////////////////////////////////////////////////////////////////

    //////////////////////////////////////////////////////////////////////////////////////////////
    // EOS Config
    //////////////////////////////////////////////////////////////////////////////////////////////

    /// Alias to EOSConfig type
    using EOSConfig = shammodels::EOSConfig<Tvec>;

    /// EOS configuration
    EOSConfig eos_config;

    /// Check if the EOS is a locally isothermal equation of state
    inline bool is_eos_locally_isothermal() {
        using T = typename EOSConfig::LocallyIsothermal;
        return bool(std::get_if<T>(&eos_config.config));
    }

    /// Check if the EOS is an adiabatic equation of state
    inline bool is_eos_adiabatic() {
        using T = typename EOSConfig::Adiabatic;
        return bool(std::get_if<T>(&eos_config.config));
    }

    /// Check if the EOS is a polytropic equation of state
    inline bool is_eos_polytropic() {
        using T = typename EOSConfig::Polytropic;
        return bool(std::get_if<T>(&eos_config.config));
    }

    /// Check if the EOS is an isothermal equation of state
    inline bool is_eos_isothermal() {
        using T = typename EOSConfig::Isothermal;
        return bool(std::get_if<T>(&eos_config.config));
    }

    /// Check if the EOS is a Fermi equation of state
    inline bool is_eos_fermi() {
        using T = typename EOSConfig::Fermi;
        return bool(std::get_if<T>(&eos_config.config));
    }

    /// Check if the EOS is a barotropic equation of state
    inline bool is_eos_barotropic() {
        using T = typename EOSConfig::Barotropic;
        return bool(std::get_if<T>(&eos_config.config));
    }

    /**
     * @brief Set the EOS configuration to an isothermal equation of state
     *
     * @param cs The isothermal index
     */
    inline void set_eos_isothermal(Tscal cs) { eos_config.set_isothermal(cs); }

    /**
     * @brief Set the EOS configuration to an adiabatic equation of state
     *
     * @param gamma The adiabatic index
     */
    inline void set_eos_adiabatic(Tscal gamma) { eos_config.set_adiabatic(gamma); }

    /**
     * @brief Set the EOS configuration to an polytropic equation of state
     *
     * @param gamma The adiabatic index
     */
    inline void set_eos_polytropic(Tscal K, Tscal gamma) { eos_config.set_polytropic(K, gamma); }

    /**
     * @brief Set the EOS configuration to a locally isothermal equation of state
     */
    inline void set_eos_locally_isothermal() { eos_config.set_locally_isothermal(); }

    /**
     * @brief Set the EOS configuration to a locally isothermal equation of state from Lodato
     * Price 2007
     *
     * @param cs0 Soundspeed at the reference radius
     * @param q Power exponent of the soundspeed profile
     * @param r0 Reference radius
     */
    inline void set_eos_locally_isothermalLP07(Tscal cs0, Tscal q, Tscal r0) {
        eos_config.set_locally_isothermalLP07(cs0, q, r0);
    }

    /**
     * @brief Set the EOS configuration to a locally isothermal equation of state fromFarris 2014
     *
     * @param cs0 Soundspeed at the reference radius
     * @param q Power exponent of the soundspeed profile
     * @param r0 Reference radius
     */
    inline void set_eos_locally_isothermalFA2014(Tscal h_over_r) {
        eos_config.set_locally_isothermalFA2014(h_over_r);
    }

    /**
     * @brief Set the EOS configuration to a locally isothermal equation of state from Farris 2014
     * extended to q != 1/2
     *
     * @param cs0 Soundspeed at the reference radius
     * @param q Power exponent of the soundspeed profile
     * @param r0 Reference radius
     * @param n_sinks Number of sinks to consider for the equation of state
     */
    inline void set_eos_locally_isothermalFA2014_extended(
        Tscal cs0, Tscal q, Tscal r0, u32 n_sinks) {
        eos_config.set_locally_isothermalFA2014_extended(cs0, q, r0, n_sinks);
    }

    /**
     * @brief Set the EOS configuration to a Fermi equation of state
     *
     * @param mu_e The mean molecular weight
     */
    inline void set_eos_fermi(Tscal mu_e) { eos_config.set_fermi(mu_e); }

    /**
     * @brief Set the EOS configuration to a barotropic equation of state
     *
     * \f$ P = c_{s,0}^2 \rho \left[1 + (\rho / \rho_0)^{\gamma_0 - 1}\right] \f$, with the sound
     * speed \f$ c_s = \sqrt{dP/d\rho} \f$, see shamphys::EOS_Barotropic.
     *
     * @param cs0 Isothermal sound speed of the low density regime
     * @param rho0 Critical density of the isothermal to adiabatic transition
     * @param gamma0 Adiabatic index of the high density regime
     */
    inline void set_eos_barotropic(Tscal cs0, Tscal rho0, Tscal gamma0) {
        eos_config.set_barotropic(cs0, rho0, gamma0);
    }

    //////////////////////////////////////////////////////////////////////////////////////////////
    // EOS Config (END)
    //////////////////////////////////////////////////////////////////////////////////////////////

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Artificial viscosity Config
    //////////////////////////////////////////////////////////////////////////////////////////////

    /**
     * @brief Configuration for the Artificial Viscosity (AV)
     *
     * @details This struct contains the information needed to configure the Artificial Viscosity
     * in the SPH algorithm. It is a variant of two possible types of artificial viscosity:
     * - None: no AV
     * - Constant: AV with a constant value
     * - VaryingMM97: AV with a varying value, using the Monaghan & Gingold 1997 prescription
     * - VaryingCD10: AV with a varying value, using the Cullen & Dehnen 2010 prescription
     * - ConstantDisc: AV with a constant value, but only in the disc plane
     */
    using AVConfig = AVConfig<Tvec>;

    /// Configuration for the Artificial Viscosity (AV)
    AVConfig artif_viscosity;

    /**
     * @brief Set the artificial viscosity configuration to None
     */
    inline void set_artif_viscosity_None() {
        using Tmp = typename AVConfig::None;
        artif_viscosity.set(Tmp{});
    }

    /**
     * @brief Set the artificial viscosity configuration to a constant value
     *
     * @param v Constant value of the artificial viscosity
     */
    inline void set_artif_viscosity_Constant(typename AVConfig::Constant v) {
        artif_viscosity.set(v);
    }

    /**
     * @brief Set the artificial viscosity configuration to a varying value using
     * the prescription of Monaghan & Gingold 1997
     *
     * @param v Configuration of the artificial viscosity (alpha, beta, etc.)
     */
    inline void set_artif_viscosity_VaryingMM97(typename AVConfig::VaryingMM97 v) {
        artif_viscosity.set(v);
    }

    /**
     * @brief Set the artificial viscosity configuration to a varying value using
     * the prescription of Cullen & Dehnen 2010
     *
     * @param v Configuration of the artificial viscosity (alpha, beta, etc.)
     */
    inline void set_artif_viscosity_VaryingCD10(typename AVConfig::VaryingCD10 v) {
        artif_viscosity.set(v);
    }

    /**
     * @brief Set the artificial viscosity configuration to a constant value in the disc plane.
     * @param v Configuration of the artificial viscosity (alpha, beta, etc.)
     */
    inline void set_artif_viscosity_ConstantDisc(typename AVConfig::ConstantDisc v) {
        artif_viscosity.set(v);
    }

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Artificial viscosity Config (END)
    //////////////////////////////////////////////////////////////////////////////////////////////

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Boundary Config
    //////////////////////////////////////////////////////////////////////////////////////////////

    /**
     * @brief Configuration of the boundary conditions
     */
    using BCConfig = BCConfig<Tvec>;

    /**
     * @brief Boundary condition configuration
     *
     * See the documentation of the `BCConfig` struct for more informations.
     */
    BCConfig boundary_config;

    /**
     * @brief Set the boundary condition to free boundary
     */
    inline void set_boundary_free() { boundary_config.set_free(); }

    /**
     * @brief Set the boundary condition to periodic boundary
     */
    inline void set_boundary_periodic() { boundary_config.set_periodic(); }

    /**
     * @brief Set the boundary condition to shearing periodic boundary
     *
     * The particles are periodic in all directions, but with a shear in the direction
     * given by `shear_dir` and a period of `speed`.
     *
     * @param[in] shear_base The base of the scalar product to define the number of shearing
     * periodicity to be applied
     * @param[in] shear_dir The direction of the shear
     * @param[in] speed The speed of the shear
     */
    inline void set_boundary_shearing_periodic(i32_3 shear_base, i32_3 shear_dir, Tscal speed) {
        boundary_config.set_shearing_periodic(shear_base, shear_dir, speed);
    }

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Boundary Config (END)
    //////////////////////////////////////////////////////////////////////////////////////////////

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Ext force Config
    //////////////////////////////////////////////////////////////////////////////////////////////

    /**
     * @brief External force configuration
     *
     * This configuration is used to define the external forces that are applied to the
     * particles in the simulation.
     *
     * The external forces are defined by a variant of different types of forces
     * (i.e., point mass, Lense-Thirring, etc.). The user can add different types
     * of forces using the functions `add_ext_force_point_mass`, `add_ext_force_lense_thirring`,
     * etc.
     */
    using ExtForceConfig = shammodels::ExtForceConfig<Tvec>;

    /**
     * @brief External force configuration
     */
    ExtForceConfig ext_force_config{};

    /**
     * @brief Add a point mass external force
     *
     * @param[in] central_mass The mass of the central object
     * @param[in] Racc The accretion radius of the central object
     * @param[in] central_pos The position of the central object
     */
    inline void add_ext_force_point_mass(
        Tscal central_mass, Tscal Racc, Tvec central_pos = Tvec{}) {
        ext_force_config.add_point_mass(central_mass, Racc, central_pos);
    }

    /**
     * @brief Add a post-newtonian Paczynski-Wiita potential
     *
     * @param[in] central_mass The mass of the central object
     * @param[in] Racc The accretion radius of the central object
     */
    inline void add_ext_force_paczynski_wiita(Tscal central_mass, Tvec central_pos, Tscal Racc) {
        ext_force_config.add_paczynski_wiita(central_mass, central_pos, Racc);
    }

    /**
     * @brief Add a Lense-Thirring external force
     *
     * @param[in] central_mass The mass of the central object
     * @param[in] Racc The accretion radius of the central object
     * @param[in] a_spin The spin of the central object
     * @param[in] dir_spin The direction of the spin of the central object
     * @param[in] central_pos The position of the central object
     */
    inline void add_ext_force_lense_thirring(
        Tscal central_mass, Tscal Racc, Tscal a_spin, Tvec dir_spin, Tvec central_pos = Tvec{}) {
        ext_force_config.add_lense_thirring(central_mass, Racc, a_spin, dir_spin, central_pos);
    }

    /**
     * @brief Add a shearing box external force
     *
     * @param[in] Omega_0 The angular frequency of the shear
     * @param[in] eta The shear rate
     * @param[in] q The power-law index of the shear
     */
    inline void add_ext_force_shearing_box(Tscal Omega_0, Tscal eta, Tscal q) {
        ext_force_config.add_shearing_box(Omega_0, eta, q);
    }

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Ext force Config (END)
    //////////////////////////////////////////////////////////////////////////////////////////////

    /// @brief Whether to add debug fields to the pdl.
    inline constexpr bool do_MHD_debug() { return false; }

    //////////////////////////////////////////////////////////////////////////////////////////////
    // Debug dump config (END)
    //////////////////////////////////////////////////////////////////////////////////////////////

    /// @brief Whether the ghost cells have a sound speed (i.e. the eos is locally isothermal)
    inline bool ghost_has_soundspeed() { return is_eos_locally_isothermal(); }

    /// @brief Whether the solver has a field for the particle's uint
    ///
    /// @note this is always true, even for equations of state where the pressure does not depend on
    /// uint (isothermal, polytropic, barotropic). In those cases uint is still integrated from
    /// du/dt (computed with the EOS pressure) but never read back by the EOS, keeping the energy
    /// conservation check meaningful.
    inline bool has_field_uint() { return true; }

    /// @brief Whether the solver has a field for alpha AV
    inline bool has_field_alphaAV() { return artif_viscosity.has_alphaAV_field(); }

    /// @brief Whether the solver has a field for divv
    inline bool has_field_divv() { return artif_viscosity.has_alphaAV_field(); }

    /// @brief Whether the solver has a field for dt divv
    inline bool has_field_dtdivv() { return artif_viscosity.has_dtdivv_field(); }

    /// @brief Whether the solver has a field for curlv
    inline bool has_field_curlv() { return artif_viscosity.has_curlv_field() && (dim == 3); }

    /// @brief Whether the solver has a field for ax, ay, az in ghost cells
    inline bool has_axyz_in_ghost() { return has_field_dtdivv(); }

    /// @brief Whether the solver has a field for sound speed
    inline bool has_field_soundspeed() {
        return artif_viscosity.has_field_soundspeed() || is_eos_locally_isothermal();
    }

    /// @brief Whether the solver is set for non ideal MHD
    inline bool do_nimhd() { return mhd_config.do_nimhd(); }

    /// @brief Whether the solver has a field for B_on_rho
    inline bool has_field_b_on_rho() { return mhd_config.has_b_field() && (dim == 3); }

    /// @brief Whether the solver has a field for psi_on_ch
    inline bool has_field_psi_on_ch() { return mhd_config.has_psi_field(); }

    /// @brief Whether to compute and store divB
    bool compute_div_b = false;
    inline void use_div_b(bool value) { compute_div_b = value; }

    /// @brief Whether the solver has a field for divB
    inline bool has_field_div_b() { return compute_div_b && mhd_config.has_div_b_field(); }

    /// @brief Whether the solver has a field for curlB
    inline bool has_field_curl_b() { return mhd_config.has_curl_b_field() && (dim == 3); }

    /// @brief Whether the solver has a field for dt divB
    inline bool has_field_dtdiv_b() { return mhd_config.has_dtdiv_b_field(); }

    /// @brief Whether the solver reads etaO/etaH/etaAD from per-particle fields instead of
    /// constants
    inline bool has_field_eta() { return mhd_config.has_field_eta(); }
    /// @brief Whether the per-particle etaO/etaH/etaAD fields are recomputed every step from
    /// the local state (semi-constant prescription)
    inline bool has_eta_semi_constant() { return mhd_config.has_eta_semi_constant(); }

    /// @brief Whether to store luminosity
    bool compute_luminosity = false;
    inline void use_luminosity(bool enable) { compute_luminosity = enable; }

    /// @brief Whether to compute GW
    bool compute_gw = false;
    inline void use_GW(bool enable) {
        shamrock::experimental_feature_check("GW computation is experimental.");
        compute_gw = enable;
    }

    /// Print the current status of the solver config
    inline void print_status() {
        if (shamcomm::world_rank() != 0) {
            return;
        }
        logger::raw_ln("----- SPH Solver configuration -----");
        logger::raw_ln(nlohmann::json{*this}.dump(4));
        logger::raw_ln("------------------------------------");
    }

    /**
     * @brief Check a Courant number against the MHD configuration
     *
     * With MHD, cfl_cour is bounded by 1 as in Phantom: together with sigma_mhd <= 2 this keeps
     * the psi damping step of the divergence cleaning stable.
     */
    inline void check_cfl_cour(Tscal cfl_cour) const {
        if (mhd_config.has_psi_field() && !(cfl_cour > 0 && cfl_cour <= 1)) {
            shambase::throw_with_loc<std::invalid_argument>(
                sham::format("with MHD, cfl_cour must be in (0, 1], got {}", cfl_cour));
        }
    }

    inline void check_config() {
        dust_config.check_config();
        mhd_config.check_config();
        check_cfl_cour(cfl_config.cfl_cour);

        if (track_particles_id && false /*particle injection when added*/) {
            shamrock::experimental_feature_check(
                "particle injection is not yet compatible with particle id tracking");
        }

        if (track_particles_id) {
            shamrock::experimental_feature_check("Particle tracking is experimental");
        }

        if (!self_grav_config.is_none()) {
            shamrock::experimental_feature_check(
                "Self gravity is experimental, please enable experimental features to use it");
        }

        if (mhd_config.do_nimhd()) {
            shamrock::experimental_feature_check(
                "Non-ideal MHD is experimental, please enable experimental features to use it");
        }

        if (do_substepping()) {
            shamrock::experimental_feature_check(
                "Substepping of the external forces is experimental, please enable experimental "
                "features to use it");

            if (substepping_config.max_substeps == 0) {
                shambase::throw_with_loc<std::invalid_argument>(
                    "the maximum number of substeps must be at least 1");
            }

            // @@@ Shearing box is weird, I'm just dropping it for now.
            using EF_ShearingBoxForce = typename ExtForceConfig::ShearingBoxForce;
            for (auto &var_force : ext_force_config.ext_forces) {
                if (std::holds_alternative<EF_ShearingBoxForce>(var_force.val)) {
                    shambase::throw_with_loc<std::invalid_argument>(
                        "the substepping of the external forces is not compatible with the "
                        "shearing box force");
                }
            }
        }

        using EOSBarotropic = typename EOSConfig::Barotropic;
        if (const EOSBarotropic *eos = std::get_if<EOSBarotropic>(&eos_config.config)) {
            if (!(eos->cs0 > 0) || !(eos->rho0 > 0) || !(eos->gamma0 > 1)) {
                shambase::throw_with_loc<std::invalid_argument>(sham::format(
                    "barotropic EOS requires cs0 > 0, rho0 > 0 and gamma0 > 1, got cs0 = {}, "
                    "rho0 = {}, gamma0 = {}",
                    eos->cs0,
                    eos->rho0,
                    eos->gamma0));
            }
        }
    }

    void set_layout(shamrock::patch::PatchDataLayerLayout &pdl);
    void set_ghost_layout(shamrock::patch::PatchDataLayerLayout &ghost_layout);
};

namespace shammodels::sph {

    /**
     * @brief Converts a CFLConfig object to a JSON object.
     *
     * @param j The JSON object to be populated.
     * @param p The CFLConfig object to be converted.
     */
    template<class Tscal>
    inline void to_json(nlohmann::json &j, const CFLConfig<Tscal> &p) {
        j = nlohmann::json{
            {"cfl_cour", p.cfl_cour},
            {"cfl_force", p.cfl_force},
            {"cfl_multiplier_stiffness", p.cfl_multiplier_stiffness},
            {"eta_sink", p.eta_sink}};
    }

    /**
     * @brief Deserializes a CFLConfig object from a JSON object.
     *
     * @param j The JSON object to deserialize from.
     * @param p The CFLConfig object to populate.
     */
    template<class Tscal>
    inline void from_json(const nlohmann::json &j, CFLConfig<Tscal> &p) {
        j.at("cfl_cour").get_to<Tscal>(p.cfl_cour);
        j.at("cfl_force").get_to<Tscal>(p.cfl_force);
        j.at("cfl_multiplier_stiffness").get_to<Tscal>(p.cfl_multiplier_stiffness);

        if (j.contains("eta_sink")) {
            j.at("eta_sink").get_to<Tscal>(p.eta_sink);
        } else {
            // Already set to default value
            ON_RANK_0(shamlog_warn_ln(
                "SPHConfig", "eta_sink not found when deserializing, defaulting to", p.eta_sink));
        }
    }

    /// Serializes a SubsteppingConfig object to a JSON object.
    inline void to_json(nlohmann::json &j, const SubsteppingConfig &p) {
        j = nlohmann::json{{"enabled", p.enabled}, {"max_substeps", p.max_substeps}};
    }

    /// Deserializes a SubsteppingConfig object from a JSON object.
    inline void from_json(const nlohmann::json &j, SubsteppingConfig &p) {
        j.at("enabled").get_to(p.enabled);
        j.at("max_substeps").get_to(p.max_substeps);
    }

    // JSON serialization for ParticleKillingConfig
    template<class Tvec>
    inline void to_json(nlohmann::json &j, const ParticleKillingConfig<Tvec> &p) {
        j = nlohmann::json::array();
        for (const auto &kill : p.kill_list) {
            if (std::holds_alternative<typename ParticleKillingConfig<Tvec>::Sphere>(kill)) {
                const auto &sphere = std::get<typename ParticleKillingConfig<Tvec>::Sphere>(kill);
                j.push_back(
                    {{"type", "sphere"}, {"center", sphere.center}, {"radius", sphere.radius}});
            }
            // If more types are added to kill_t, handle them here
        }
    }

    template<class Tvec>
    inline void from_json(const nlohmann::json &j, ParticleKillingConfig<Tvec> &p) {
        p.kill_list.clear();
        for (const auto &item : j) {
            std::string type = item.at("type").get<std::string>();
            if (type == "sphere") {
                typename ParticleKillingConfig<Tvec>::Sphere sphere;
                item.at("center").get_to(sphere.center);
                item.at("radius").get_to(sphere.radius);
                p.kill_list.push_back(sphere);
            }
            // If more types are added to kill_t, handle them here
        }
    }

    // JSON serialization for SmoothingLengthConfig
    inline void to_json(nlohmann::json &j, const SmoothingLengthConfig &p) {
        if (const SmoothingLengthConfig::DensityBased *conf
            = std::get_if<SmoothingLengthConfig::DensityBased>(&p.config)) {
            j = {
                {"type", "density_based"},
            };

        } else if (
            const SmoothingLengthConfig::DensityBasedNeighLim *conf
            = std::get_if<SmoothingLengthConfig::DensityBasedNeighLim>(&p.config)) {

            j = {
                {"type", "density_based_neigh_lim"},
                {"max_neigh_count", conf->max_neigh_count},
            };
        } else if (
            const SmoothingLengthConfig::DensityBasedBisectingNR *conf
            = std::get_if<SmoothingLengthConfig::DensityBasedBisectingNR>(&p.config)) {
            j = {
                {"type", "density_based_bisecting_nr"},
            };
        } else {
            shambase::throw_unimplemented();
        }
    }

    inline void from_json(const nlohmann::json &j, SmoothingLengthConfig &p) {
        if (j.at("type").get<std::string>() == "density_based") {
            p.config = SmoothingLengthConfig::DensityBased{};
        } else if (j.at("type").get<std::string>() == "density_based_neigh_lim") {
            p.config
                = SmoothingLengthConfig::DensityBasedNeighLim{j.at("max_neigh_count").get<u32>()};
        } else if (j.at("type").get<std::string>() == "density_based_bisecting_nr") {
            p.config = SmoothingLengthConfig::DensityBasedBisectingNR{};
        } else {
            shambase::throw_unimplemented();
        }
    }

    /// JSON serialization for SelfGravConfig
    inline void to_json(nlohmann::json &j, const SelfGravConfig &p) {
        if (const SelfGravConfig::SFMM *conf = std::get_if<SelfGravConfig::SFMM>(&p.config)) {
            j = {
                {"type", "sfmm"},
                {"order", conf->order},
                {"opening_angle", conf->opening_angle},
                {"reduction_level", conf->reduction_level},
                {"leaf_lowering", conf->leaf_lowering},
            };
        } else if (const SelfGravConfig::FMM *conf = std::get_if<SelfGravConfig::FMM>(&p.config)) {
            j = {
                {"type", "fmm"},
                {"order", conf->order},
                {"opening_angle", conf->opening_angle},
                {"reduction_level", conf->reduction_level},
            };
        } else if (const SelfGravConfig::MM *conf = std::get_if<SelfGravConfig::MM>(&p.config)) {
            j = {
                {"type", "mm"},
                {"order", conf->order},
                {"opening_angle", conf->opening_angle},
                {"reduction_level", conf->reduction_level},
            };
        } else if (
            const SelfGravConfig::Direct *conf = std::get_if<SelfGravConfig::Direct>(&p.config)) {
            j = {
                {"type", "direct"},
                {"reference_mode", conf->reference_mode},
            };
        } else if (
            const SelfGravConfig::None *conf = std::get_if<SelfGravConfig::None>(&p.config)) {
            j = {
                {"type", "none"},
            };
        }

        if (const SelfGravConfig::SofteningPlummer *conf
            = std::get_if<SelfGravConfig::SofteningPlummer>(&p.softening_mode)) {
            j["softening_mode"]   = "plummer";
            j["softening_length"] = conf->epsilon;
        } else {
            shambase::throw_unimplemented();
        }
    }

    /// JSON deserialization for SelfGravConfig
    inline void from_json(const nlohmann::json &j, SelfGravConfig &p) {
        if (j.at("type").get<std::string>() == "sfmm") {
            p.config = SelfGravConfig::SFMM{
                .order           = j.at("order").get<u32>(),
                .opening_angle   = j.at("opening_angle").get<f64>(),
                .leaf_lowering   = j.at("leaf_lowering").get<bool>(),
                .reduction_level = j.at("reduction_level").get<u32>()};
        } else if (j.at("type").get<std::string>() == "fmm") {
            p.config = SelfGravConfig::FMM{
                .order           = j.at("order").get<u32>(),
                .opening_angle   = j.at("opening_angle").get<f64>(),
                .reduction_level = j.at("reduction_level").get<u32>()};
        } else if (j.at("type").get<std::string>() == "mm") {
            p.config = SelfGravConfig::MM{
                .order           = j.at("order").get<u32>(),
                .opening_angle   = j.at("opening_angle").get<f64>(),
                .reduction_level = j.at("reduction_level").get<u32>()};
        } else if (j.at("type").get<std::string>() == "direct") {
            p.config = SelfGravConfig::Direct{j.at("reference_mode").get<bool>()};
        } else if (j.at("type").get<std::string>() == "none") {
            p.config = SelfGravConfig::None{};
        } else {
            throw shambase::make_except_with_loc<std::runtime_error>(
                "Invalid self gravity type: " + j.at("type").get<std::string>());
        }

        if (j.contains("softening_mode")) {
            std::string softening_mode = j.at("softening_mode").get<std::string>();
            if (softening_mode == "plummer") {
                p.softening_mode
                    = SelfGravConfig::SofteningPlummer{j.at("softening_length").get<f64>()};
            } else {
                throw shambase::make_except_with_loc<std::runtime_error>(
                    "Invalid softening mode: " + softening_mode);
            }
        }
    }

    // JSON serialization for DustConfig
    template<class Tvec>
    inline void to_json(nlohmann::json &j, const DustConfig<Tvec> &p) {
        j = {};

        p.mode_to_json(j["mode"]);
        p.drag_mode_to_json(j["drag_mode"]);
        p.evol_mode_to_json(j["evol_mode"]);
        j["ballabio_ts_limiter"] = p.ballabio_ts_limiter;
    }

    template<class Tvec>
    inline void from_json(const nlohmann::json &j, DustConfig<Tvec> &p) {
        p.mode_from_json(j.at("mode"));
        p.drag_mode_from_json(j.at("drag_mode"));
        if (j.contains("evol_mode")) {
            p.evol_mode_from_json(j.at("evol_mode"));
        }
        p.ballabio_ts_limiter = j.value("ballabio_ts_limiter", false);
    }

    /**
     * @brief Serializes a SolverConfig object to a JSON object.
     *
     * @param j The JSON object to serialize to.
     * @param p The SolverConfig object to serialize.
     */
    template<class Tvec, template<class> class SPHKernel>
    inline void to_json(nlohmann::json &j, const SolverConfig<Tvec, SPHKernel> &p) {
        using T       = SolverConfig<Tvec, SPHKernel>;
        using Tkernel = typename T::Kernel;

        std::string kernel_id = shambase::get_type_name<Tkernel>();
        std::string type_id   = shambase::get_type_name<Tvec>();

        j = nlohmann::json{
            // used for type checking
            {"kernel_id", kernel_id},
            {"type_id", type_id},
            // scheduler config
            {"scheduler_config", p.scheduler_conf},
            // actual data stored in the json
            {"gpart_mass", p.gpart_mass},
            {"cfl_config", p.cfl_config},
            {"unit_sys", p.unit_sys},
            {"show_cfl_detail", p.show_cfl_detail},
            {"substepping_config", p.substepping_config},
            // mhd config
            {"mhd_config", p.mhd_config},
            // div_B
            {"compute_div_b", p.compute_div_b},
            // dust config
            {"dust_config", p.dust_config},
            // self gravity config
            {"self_grav_config", p.self_grav_config},
            // tree config
            {"tree_reduction_level", p.tree_reduction_level},
            {shammodels::neigh_cache_strategy_json_key, p.neigh_cache_strategy},
            {"show_neigh_stats", p.show_neigh_stats},
            // solver behavior config
            {"combined_dtdiv_divcurlv_compute", p.combined_dtdiv_divcurlv_compute},
            {"htol_up_coarse_cycle", p.htol_up_coarse_cycle},
            {"htol_up_fine_cycle", p.htol_up_fine_cycle},
            {"epsilon_h", p.epsilon_h},
            {"smoothing_length_config", p.smoothing_length_config},
            {"h_iter_per_subcycles", p.h_iter_per_subcycles},
            {"h_max_subcycles_count", p.h_max_subcycles_count},

            {"enable_particle_reordering", p.enable_particle_reordering},
            {"particle_reordering_step_freq", p.particle_reordering_step_freq},

            {"save_dt_to_fields", p.save_dt_to_fields},
            {"show_ghost_zone_graph", p.show_ghost_zone_graph},
            {"show_ghost_stats", p.show_ghost_stats},

            {"eos_config", p.eos_config},

            {"artif_viscosity", p.artif_viscosity},
            {"boundary_config", p.boundary_config},
            {"ext_force_config", p.ext_force_config},

            // particle killing config
            {"particle_killing", p.particle_killing},
            // boundary particles config
            {"use_boundary_particles", p.use_boundary_particles},
        };
    }

    /**
     * @brief Deserializes a SolverConfig object from a JSON object.
     *
     * @param j The JSON object to deserialize from.
     * @param p The SolverConfig object to populate.
     */
    template<class Tvec, template<class> class SPHKernel>
    inline void from_json(const nlohmann::json &j, SolverConfig<Tvec, SPHKernel> &p) {
        using T       = SolverConfig<Tvec, SPHKernel>;
        using Tkernel = typename T::Kernel;

        // type checking
        if (j.contains("kernel_id")) {

            std::string kernel_id = j.at("kernel_id").get<std::string>();

            if (kernel_id != shambase::get_type_name<Tkernel>()) {
                shambase::throw_with_loc<std::runtime_error>(
                    "Invalid type to deserialize, wanted " + shambase::get_type_name<Tvec>()
                    + " but got " + kernel_id);
            }
        }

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

        auto _get_to_if_contains_fallbacks = [&](const std::string &key,
                                                 auto &value,
                                                 std::initializer_list<const char *> fallbacks) {
            shamrock::get_to_if_contains_fallbacks(
                j, key, value, fallbacks, has_used_defaults, has_updated_config);
        };

        _get_to_if_contains("scheduler_config", p.scheduler_conf);

        // actual data stored in the json
        _get_to_if_contains("gpart_mass", p.gpart_mass);
        _get_to_if_contains("cfl_config", p.cfl_config);
        _get_to_if_contains("unit_sys", p.unit_sys);
        _get_to_if_contains("show_cfl_detail", p.show_cfl_detail);
        _get_to_if_contains("substepping_config", p.substepping_config);
        _get_to_if_contains("mhd_config", p.mhd_config);
        _get_to_if_contains("compute_div_b", p.compute_div_b);
        _get_to_if_contains("dust_config", p.dust_config);
        _get_to_if_contains("self_grav_config", p.self_grav_config);
        _get_to_if_contains("tree_reduction_level", p.tree_reduction_level);
        // Reads the new enum key, falling back on the legacy `use_two_stage_search` boolean
        shammodels::get_to_neigh_cache_strategy(
            j, p.neigh_cache_strategy, "SPH::SolverConfig", has_used_defaults, has_updated_config);
        _get_to_if_contains("show_neigh_stats", p.show_neigh_stats);
        _get_to_if_contains("combined_dtdiv_divcurlv_compute", p.combined_dtdiv_divcurlv_compute);

        // Try new names first, fall back to old names for backward compatibility
        _get_to_if_contains_fallbacks(
            "htol_up_coarse_cycle", p.htol_up_coarse_cycle, {"htol_up_tol"});
        _get_to_if_contains_fallbacks("htol_up_fine_cycle", p.htol_up_fine_cycle, {"htol_up_iter"});

        _get_to_if_contains("epsilon_h", p.epsilon_h);
        _get_to_if_contains("smoothing_length_config", p.smoothing_length_config);
        _get_to_if_contains("h_iter_per_subcycles", p.h_iter_per_subcycles);
        _get_to_if_contains("h_max_subcycles_count", p.h_max_subcycles_count);
        _get_to_if_contains("enable_particle_reordering", p.enable_particle_reordering);
        _get_to_if_contains("particle_reordering_step_freq", p.particle_reordering_step_freq);
        _get_to_if_contains("save_dt_to_fields", p.save_dt_to_fields);
        _get_to_if_contains("show_ghost_zone_graph", p.show_ghost_zone_graph);
        _get_to_if_contains("show_ghost_stats", p.show_ghost_stats);
        _get_to_if_contains("eos_config", p.eos_config);
        _get_to_if_contains("artif_viscosity", p.artif_viscosity);
        _get_to_if_contains("boundary_config", p.boundary_config);
        _get_to_if_contains("ext_force_config", p.ext_force_config);
        _get_to_if_contains("particle_killing", p.particle_killing);
        _get_to_if_contains("use_boundary_particles", p.use_boundary_particles);

        if (has_used_defaults || has_updated_config) {
            if (shamcomm::world_rank() == 0) {
                logger::info_ln(
                    "SPH::SolverConfig",
                    shamrock::log_json_changes(p, j, has_used_defaults, has_updated_config));
            }
        }
    }

} // namespace shammodels::sph
