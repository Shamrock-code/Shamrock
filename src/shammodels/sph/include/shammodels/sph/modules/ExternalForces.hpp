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
#include "shamsolvergraph/SolverGraph.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamsolvergraph/node/INode.hpp"
#include "shamsolvergraph/node/NodeSetEdge.hpp"
#include <functional>
#include <memory>
#include <string>

namespace shammodels::sph {

    /**
     * @brief Register in `solver_graph` an `IDataEdge<T>` named `name` and a node `"set_" + name`
     * setting it to the value returned by `getter`
     *
     * @return the registered `"set_" + name` node
     */
    template<class T>
    std::shared_ptr<shamrock::solvergraph::INode> register_constant_set(
        shamrock::solvergraph::SolverGraph &solver_graph,
        std::string name,
        std::function<T()> getter) {
        solver_graph.register_edge(name, shamrock::solvergraph::IDataEdge<T>("", ""));

        solver_graph.register_node(
            "set_" + name,
            shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::IDataEdge<T>>(
                [getter](shamrock::solvergraph::IDataEdge<T> &edge) {
                    edge.data = getter();
                }));

        solver_graph
            .get_node_ref<shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::IDataEdge<T>>>(
                "set_" + name)
            .set_edges(solver_graph.get_edge_ptr_base(name));

        return solver_graph.get_node_ptr_base("set_" + name);
    }

} // namespace shammodels::sph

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
