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
 * @file ExternalForces.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief
 *
 */

#include "shambackends/typeAliasVec.hpp"
#include "shambackends/vec.hpp"
#include "shammodels/sph/SolverConfig.hpp"
#include "shammodels/sph/modules/SolverStorage.hpp"
#include "shamrock/scheduler/ShamrockCtx.hpp"
#include "shamrock/solvergraph/IFieldSpan.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/node/INode.hpp"
#include <memory>

namespace shammodels::sph::modules {

    template<class Tvec, template<class> class SPHKernel>
    class ExternalForces {
        public:
        using Tscal              = shambase::VecComponent<Tvec>;
        static constexpr u32 dim = shambase::VectorProperties<Tvec>::dimension;
        using Kernel             = SPHKernel<Tscal>;

        using Config  = SolverConfig<Tvec, SPHKernel>;
        using Storage = SolverStorage<Tvec, u32>;

        ShamrockCtx &context;
        Config &solver_config;
        Storage &storage;

        ExternalForces(ShamrockCtx &context, Config &solver_config, Storage &storage)
            : context(context), solver_config(solver_config), storage(storage) {}

        /**
         * @brief is ran once per timestep, it computes the forces that are independant of velocity
         *
         */
        void compute_ext_forces_indep_v();

        /**
         * @brief add external forces to the particle acceleration, note that forces dependant on
         * velocity shlould be added here
         *
         */
        void add_ext_forces();

        /**
         * @brief Builds node to add the velocity independent external forces (analytic potentials)
         * onto `accel`. Returns `nullptr` if the configuration has no velocity independent external
         * force.
         */
        std::shared_ptr<shamrock::solvergraph::INode> add_forces_indep_v(
            std::shared_ptr<shamrock::solvergraph::IFieldSpan<Tvec>> positions,
            std::shared_ptr<shamrock::solvergraph::Indexes<u32>> sizes,
            std::shared_ptr<shamrock::solvergraph::IFieldSpan<Tvec>> accel);

        /**
         * @brief Builds node to add the velocity dependent external forces onto `accel`, evaluated
         * at `positions` and `velocities`. Returns `nullptr` if the configuration has no velocity
         * dependent external force.
         */
        std::shared_ptr<shamrock::solvergraph::INode> add_forces_dep_v(
            std::shared_ptr<shamrock::solvergraph::IFieldSpan<Tvec>> positions,
            std::shared_ptr<shamrock::solvergraph::IFieldSpan<Tvec>> velocities,
            std::shared_ptr<shamrock::solvergraph::Indexes<u32>> sizes,
            std::shared_ptr<shamrock::solvergraph::IFieldSpan<Tvec>> accel);

        private:
        using SolverConfigExtForce     = typename Config::ExtForceConfig;
        using EF_PointMass             = typename SolverConfigExtForce::PointMass;
        using EF_PN_PW                 = typename SolverConfigExtForce::PN_PW;
        using EF_LenseThirring         = typename SolverConfigExtForce::LenseThirring;
        using EF_ShearingBoxForce      = typename SolverConfigExtForce::ShearingBoxForce;
        using EF_VerticalDiscPotential = typename SolverConfigExtForce::VerticalDiscPotential;
        using EF_VelocityDissipation   = typename SolverConfigExtForce::VelocityDissipation;

        inline PatchScheduler &scheduler() { return shambase::get_check_ref(context.sched); }
    };

} // namespace shammodels::sph::modules
