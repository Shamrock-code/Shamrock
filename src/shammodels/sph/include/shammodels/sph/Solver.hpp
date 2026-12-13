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
 * @file Solver.hpp
 * @author Léodasce Sewanou (leodasce.sewanou@ens-lyon.fr)
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief
 */

#include "shambase/exception.hpp"
#include "SolverConfig.hpp"
#include "shambackends/vec.hpp"
#include "shammodels/common/SolverLog.hpp"
#include "shammodels/sph/BasicSPHGhosts.hpp"
#include "shammodels/sph/modules/SolverStorage.hpp"
#include "shamrock/patch/PatchDataLayerLayout.hpp"
#include "shamrock/scheduler/ComputeField.hpp"
#include "shamrock/scheduler/InterfacesUtility.hpp"
#include "shamrock/scheduler/SerialPatchTree.hpp"
#include "shamrock/scheduler/ShamrockCtx.hpp"
#include "shamsolvergraph/edge/IDataEdgeSerializable.hpp"
#include "shamsys/legacy/log.hpp"
#include "shamtree/TreeTraversalCache.hpp"
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>
namespace shammodels::sph {

    struct TimestepLog {
        i32 rank;
        f64 rate;
        u64 npart;
        f64 tcompute;

        inline f64 rate_sum() { return shamalgs::collective::allreduce_sum(rate); }

        inline u64 npart_sum() { return shamalgs::collective::allreduce_sum(npart); }

        inline f64 tcompute_max() { return shamalgs::collective::allreduce_max(tcompute); }
    };

    struct EvolveUntilResults {
        bool reach_target_time;
        bool reach_niter_max;
        bool reach_max_walltime;

        i32 iter_count;
    };

    /**
     * @brief Tracks the wall-clock budget for Solver::evolve_until(): decides when the next
     * walltime check is due, and whether the limit has been exceeded.
     */
    struct WalltimeLimiter {
        bool active;
        f64 max_walltime;
        f64 start_wall_time;
        i32 next_check_iter;

        inline WalltimeLimiter(bool active, f64 max_walltime)
            : active(active), max_walltime(max_walltime) {
            start_wall_time = active ? synced_wtime() : 0;
            next_check_iter = active ? 1 : std::numeric_limits<i32>::max();
        }

        inline f64 synced_wtime() {
            if (active) {
                return shamalgs::collective::allreduce_max(shambase::details::get_wtime());
            }
            return 0;
        }

        /// True if the next walltime check is due at this iteration count
        inline bool due(i32 iter_count) const { return active && iter_count >= next_check_iter; }

        /// Must only be called when due(iter_count) is true. Returns true if the walltime
        /// limit has been reached, otherwise updates the next check iteration estimate.
        inline bool exceeded(i32 iter_count) {
            f64 global_walltime = synced_wtime();

            // if the global walltime is greater than the max walltime
            if (global_walltime >= max_walltime) {
                if (shamcomm::world_rank() == 0) {
                    logger::info_ln(
                        "SPH",
                        sham::format(
                            "stopping evolve until because of "
                            "max_walltime = {:.2f}s > {:.2f}s",
                            global_walltime,
                            max_walltime));
                }
                return true;
            }

            f64 sec_per_iter = (global_walltime - start_wall_time) / static_cast<f64>(iter_count);

            auto get_remaining_iters = [&](f64 delta_walltime, f64 factor) -> i32 {
                if (sec_per_iter > 0) {
                    f64 tmp = factor * delta_walltime / sec_per_iter;
                    if (tmp > std::numeric_limits<i32>::max()) {
                        return std::numeric_limits<i32>::max();
                    }
                    return static_cast<i32>(tmp);
                }
                return 1000; // default to 1000 iterations if sec_per_iter is 0
            };

            i32 iters_to_limit      = get_remaining_iters(max_walltime - global_walltime, 0.25);
            i32 iters_to_next_check = iters_to_limit;

            next_check_iter = iter_count + std::max(1, iters_to_next_check);

            if (shamcomm::world_rank() == 0) {
                logger::info_ln(
                    "SPH",
                    sham::format(
                        "next walltime check in {:.2f}s (niter = {}) global walltime = "
                        "{:.2f}s (max_walltime = {:.2f}s)",
                        iters_to_next_check * sec_per_iter,
                        iters_to_next_check,
                        global_walltime,
                        max_walltime));
            }

            return false;
        }
    };

    /**
     * @brief The shamrock SPH model
     *
     * @tparam Tvec
     * @tparam SPHKernel
     */
    template<class Tvec, template<class> class SPHKernel>
    class Solver {
        public:
        using Tscal              = shambase::VecComponent<Tvec>;
        static constexpr u32 dim = shambase::VectorProperties<Tvec>::dimension;
        using Kernel             = SPHKernel<Tscal>;

        using Config  = SolverConfig<Tvec, SPHKernel>;
        using Cfg_MHD = typename Config::MHDConfig;

        using NoneMHD     = typename Cfg_MHD::None;
        using IdealMHD    = typename Cfg_MHD::IdealMhdConstrainedHyperPara;
        using NonIdealMHD = typename Cfg_MHD::NonIdealMHD;

        using u_morton = typename Config::u_morton;

        static constexpr Tscal Rkern = Kernel::Rkern;

        ShamrockCtx &context;
        inline PatchScheduler &scheduler() { return shambase::get_check_ref(context.sched); }

        SolverStorage<Tvec, u_morton> storage{};

        Config solver_config;
        SolverLog solve_logs;

        /// Access synchronized simulation time (scheduler edge "time")
        inline Tscal &time_edge_value() {
            return scheduler()
                .synchronized_data
                .template get_edge_ref<shamrock::solvergraph::IDataEdgeSerializable<Tscal>>("time")
                .data;
        }

        /// Access synchronized next dt (scheduler edge "dt", not solver_graph "dt")
        inline Tscal &dt_edge_value() {
            return scheduler()
                .synchronized_data
                .template get_edge_ref<shamrock::solvergraph::IDataEdgeSerializable<Tscal>>("dt")
                .data;
        }

        /// Access synchronized CFL multiplier (scheduler edge "cfl_multiplier")
        inline Tscal &cfl_multiplier_edge_value() {
            return scheduler()
                .synchronized_data
                .template get_edge_ref<shamrock::solvergraph::IDataEdgeSerializable<Tscal>>(
                    "cfl_multiplier")
                .data;
        }

        inline Tscal get_time() { return time_edge_value(); }
        inline void set_time(Tscal t) { time_edge_value() = t; }
        inline Tscal get_dt_sph() { return dt_edge_value(); }
        inline void set_next_dt(Tscal dt) { dt_edge_value() = dt; }
        inline Tscal get_cfl_multipler() { return cfl_multiplier_edge_value(); }
        inline void set_cfl_multipler(Tscal lambda) { cfl_multiplier_edge_value() = lambda; }

        /// Name of the synchronized edge holding the last global CFL dt
        static constexpr const char *cfl_dt_edge_name = "cfl_dt";
        /// Prefix of the synchronized edges holding the last CFL dt per CFL type
        static constexpr const char *cfl_dt_detail_edge_prefix = "cfl_dt_";

        /// Check whether a synchronized edge name is one of the last CFL dt edges
        static inline bool is_cfl_dt_edge_name(const std::string &name) {
            return name == cfl_dt_edge_name || name.starts_with(cfl_dt_detail_edge_prefix);
        }

        /**
         * @brief Store a CFL dt value in its synchronized edge
         *
         * The edge must already exist (registered by init_solver_graph). The value must be
         * identical on every rank (i.e. already reduced).
         */
        inline void set_cfl_dt_edge_value(const std::string &name, Tscal value) {
            scheduler()
                .synchronized_data
                .template get_edge_ref<shamrock::solvergraph::IDataEdgeSerializable<Tscal>>(name)
                .data = value;
        }

        /**
         * @brief Get the last CFL dt values stored in the synchronized edges
         *
         * Returns the global CFL dt (edge "cfl_dt") and, if `show_cfl_detail` is enabled, the
         * CFL dt per CFL type (edges "cfl_dt_<type>"), keyed by edge name. All values are 0
         * before the first step. An edge whose CFL type was not evaluated in the last step
         * (e.g. "cfl_dt_sink_sink" with no sinks) keeps its previous value.
         */
        inline std::map<std::string, Tscal> get_last_cfl_dts() {
            using Edge = shamrock::solvergraph::IDataEdgeSerializable<Tscal>;
            auto &sync = scheduler().synchronized_data;

            std::map<std::string, Tscal> ret;
            for (const std::string &name : sync.get_edge_names()) {
                if (is_cfl_dt_edge_name(name)) {
                    ret[name] = sync.template get_edge_ref<Edge>(name).data;
                }
            }
            return ret;
        }

        /// Number of substeps of the external forces in the last step (1 without substepping)
        inline u32 get_last_substep_count() {
            if (!solver_config.do_substepping()) {
                return 1;
            }
            return storage.solver_graph
                .template get_edge_ref<shamrock::solvergraph::IDataEdge<u32>>("substep_count")
                .data;
        }

        /**
         * @brief Whether axyz_ext keeps the fast accelerations of the last substep after a step
         *
         * As without substepping, axyz_ext then holds the velocity independent external forces
         * at the end of the step. Only without self gravity, which needs axyz_ext in the
         * corrector: axyz_ext then holds only self gravity after a step.
         */
        inline bool keep_substep_fast_forces() {
            return solver_config.do_substepping() && !solver_config.self_grav_config.is_sg_on();
        }

        /**
         * @brief Whether the next step reuses the kept fast accelerations instead of recomputing
         *
         * Only with free boundaries: the periodic wrapping moves the particles after the
         * substeps.
         */
        inline bool reuse_substep_fast_forces() {
            return keep_substep_fast_forces()
                   && std::holds_alternative<typename Config::BCConfig::Free>(
                       solver_config.boundary_config.config);
        }

        /// Force (or not) the recomputation of the fast accelerations at the next step
        inline void set_substep_recompute_fast_forces(bool recompute) {
            if (reuse_substep_fast_forces()) {
                storage.solver_graph
                    .template get_edge_ref<shamrock::solvergraph::IDataEdge<bool>>(
                        "substep_recompute_fast_forces")
                    .data = recompute;
            }
        }

        /// True while evolve_until runs: Python may modify the particles between two calls
        bool in_evolve_until = false;

        struct SolverStepCallback {
            std::optional<std::function<void(void)>> step_begin_callback;
            std::optional<std::function<void(void)>> step_end_callback;
        };
        std::vector<SolverStepCallback> timestep_callbacks{};

        inline void init_required_fields() { solver_config.set_layout(context.get_pdl_write()); }

        // serial patch tree control
        void gen_serial_patch_tree();
        inline void reset_serial_patch_tree() { storage.serial_patch_tree.reset(); }

        // interface_control
        using GhostHandle      = sph::BasicSPHGhostHandler<Tvec>;
        using GhostHandleCache = typename GhostHandle::CacheMap;

        inline void reset_ghost_handler() { storage.ghost_handler.reset(); }

        /// @brief Generates the ghost handler and builds the ghost particle interface cache for
        /// inter-patch communication
        /// @param time_val the time at which the boundary conditions are evaluated
        void build_ghost_cache(Tscal time_val);
        /// @brief Clears ghost particle cache to free memory
        void clear_ghost_cache();

        /// @brief Merges ghost particle positions from neighboring patches
        void merge_position_ghost();

        // trees
        using RTree = typename Config::RTree;
        /// @brief Builds spatial BVH trees for merged positions including ghosts
        void build_merged_pos_trees();
        /// @brief Clears merged position trees to free memory
        void clear_merged_pos_trees();

        /// @brief Computes maximum smoothing length in tree nodes for neighbor search
        void compute_presteps_rint();
        /// @brief Resets tree radius interval field
        void reset_presteps_rint();

        /// @brief Builds neighbor particle cache for SPH calculations
        void start_neighbors_cache();
        /// @brief Resets neighbor cache
        void reset_neighbors_cache();

        /// @brief Performs pre-step operations for SPH timestep
        void sph_prestep(Tscal time_val, Tscal dt);

        /// @brief Applies position-based boundary conditions
        void apply_position_boundary(Tscal time_val);

        /// @brief Updates artificial viscosity coefficients for shock capturing
        void update_artificial_viscosity(Tscal dt);

        /// @brief Updates the magnetic current field (for NIMHD)
        void update_j();

        /// @brief Recomputes the per-particle NIMHD resistivities from the local state
        /// (semi-constant prescription, see MHDConfig::NonIdealMHD::eta_semi_constant)
        void update_eta_semi_constant();

        /// @brief Initializes data layout for ghost particle fields
        void init_ghost_layout();

        /// @brief Communicates and merges ghost particle fields across processes
        void communicate_merge_ghosts_fields();
        /// @brief Resets merged ghost field data
        void reset_merge_ghosts_fields();

        /// @brief Computes equation of state fields (pressure, sound speed)
        void compute_eos_fields();

        /// @brief Frees memory allocated for EOS fields
        void reset_eos_fields();

        /// @brief Saves old derivative fields for predictor-corrector integration
        void prepare_corrector();
        /// @brief Updates time derivatives and applies external forces
        void update_derivs(Tscal dt_hydro);

        /**
         * @brief
         *
         * @return true corrector is converged
         * @return false corrector is not converged
         */
        bool apply_corrector(Tscal dt, u64 Npart_all);

        /// @brief Updates load balancing values and synchronizes patch ownership
        void update_sync_load_values();

        Solver(ShamrockCtx &context) : context(context) {}

        /// @brief Initializes the solver graph for computation pipeline
        void init_solver_graph();

        /**
         * @brief Registers the "sink sph forces" sequence in the solver graph
         *
         * The sequence sets G and the particle mass, re-attaches the part counts and the
         * xyz / axyz_ext field refs from the scheduler patchdata, then adds the sink <-> SPH
         * particles gravitational interaction (onto axyz_ext and the sink_acc_sph sync edge).
         * The whole body is wrapped in an OperationIf on the "has_sinks" edge (refreshed by the
         * sequence itself), so it is a no-op when there are no sinks.
         * Called from init_solver_graph.
         */
        void init_sink_sph_forces_graph();

        /**
         * @brief Registers the "compute_ext_forces_indep_v" sequence in the solver graph
         *
         * Resets axyz_ext, adds the sink <-> SPH particles interaction ("sink sph forces") and
         * the external forces independent of the velocity. Called from init_solver_graph after
         * init_sink_sph_forces_graph.
         */
        void init_ext_forces_indep_v_graph();

        /**
         * @brief Registers the "external_forces" sequence in the solver graph
         *
         * Adds axyz_ext to axyz, then the velocity dependent external forces. Called from
         * init_solver_graph.
         */
        void init_add_ext_forces_graph();

        /// @brief Writes VTK dump file for visualization
        void vtk_do_dump(std::string filename, bool add_patch_world_id);

        void set_debug_dump(bool _do_debug_dump, std::string _debug_dump_filename) {
            solver_config.set_debug_dump(_do_debug_dump, _debug_dump_filename);
        }

        inline void print_timestep_logs() {
            if (shamcomm::world_rank() == 0) {
                logger::info_ln("SPH", "iteration since start :", solve_logs.get_iteration_count());
                logger::info_ln("SPH", "time since start :", shambase::details::get_wtime(), "(s)");
            }
        }

        /// @brief Performs one complete SPH timestep evolution
        TimestepLog evolve_once();

        /// @brief Evolves system by one explicit timestep with specified time and dt
        Tscal evolve_once_time_expl(Tscal t_current, Tscal dt_input) {
            set_time(t_current);
            set_next_dt(dt_input);
            evolve_once();
            return get_dt_sph();
        }

        inline EvolveUntilResults evolve_until(
            Tscal target_time, i32 niter_max, f64 max_walltime = -1) {

            const bool niter_limit_active    = (niter_max >= 0);
            const bool walltime_limit_active = (max_walltime >= 0);

            if (shamcomm::world_rank() == 0) {
                logger::info_ln(
                    "SPH",
                    sham::format(
                        "evolve_until (target_time = {:.2f}s, niter_max = {}, max_walltime = "
                        "{:.2f}s)",
                        target_time,
                        niter_max,
                        max_walltime));
            }

            auto step = [&]() {
                Tscal dt = get_dt_sph();
                Tscal t  = get_time();

                if (t > target_time) {
                    throw shambase::make_except_with_loc<std::invalid_argument>(
                        "the target time is higher than the current time");
                }

                if (t + dt > target_time) {
                    set_next_dt(target_time - t);
                }
                evolve_once();
            };

            WalltimeLimiter walltime_limiter(walltime_limit_active, max_walltime);

            // the fast accelerations of the last substep are only reused within this call
            struct EvolveUntilScope {
                Solver &solver;
                EvolveUntilScope(Solver &solver) : solver(solver) {
                    solver.in_evolve_until = true;
                    solver.set_substep_recompute_fast_forces(true);
                }
                ~EvolveUntilScope() {
                    solver.in_evolve_until = false;
                    solver.set_substep_recompute_fast_forces(true);
                }
            } evolve_until_scope{*this};

            i32 iter_count = 0;

            while (get_time() < target_time) {
                step();
                iter_count++;

                // if the iteration count is greater than the maximum iteration count
                if (niter_limit_active && iter_count >= niter_max) {
                    if (shamcomm::world_rank() == 0) {
                        logger::info_ln(
                            "SPH", "stopping evolve until because of niter =", iter_count);
                    }
                    return {
                        .reach_target_time  = false,
                        .reach_niter_max    = true,
                        .reach_max_walltime = false,
                        .iter_count         = iter_count,
                    };
                }

                // if walltime limit is active and the next walltime check is due
                if (walltime_limiter.due(iter_count)) {
                    // must be inside the .due if since there is a MPI reduction in exceeded
                    if (walltime_limiter.exceeded(iter_count)) {
                        return {
                            .reach_target_time  = false,
                            .reach_niter_max    = false,
                            .reach_max_walltime = true,
                            .iter_count         = iter_count,
                        };
                    }
                }
            }

            print_timestep_logs();

            return {
                .reach_target_time  = true,
                .reach_niter_max    = false,
                .reach_max_walltime = false,
                .iter_count         = iter_count,
            };
        }
    };

} // namespace shammodels::sph
