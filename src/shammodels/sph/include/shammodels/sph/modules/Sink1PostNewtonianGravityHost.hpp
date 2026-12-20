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
 * @file Sink1PostNewtonianGravityHost.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Augustin Dartencet (augustin.dartencet@gmail.com)
 * @brief Adds 1PN correction to the gravitational acceleration of sink particles due to other sink
 * particles.
 */

#include "shambase/stacktrace.hpp"
#include "shambackends/sycl.hpp"
#include "shambackends/vec.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamsolvergraph/node/INode.hpp"
#include <vector>

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, G)                                               \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, c)                                               \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, epsilon)                                         \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, dt)                                              \
    X_RO(shamrock::solvergraph::IDataEdge<std::vector<Tvec>>, positions)                           \
    X_RO(shamrock::solvergraph::IDataEdge<std::vector<Tvec>>, velocities)                          \
    X_RO(shamrock::solvergraph::IDataEdge<std::vector<Tscal>>, masses)                             \
    X_RO(shamrock::solvergraph::IDataEdge<std::vector<Tvec>>, acc_sph)                             \
    X_RW(shamrock::solvergraph::IDataEdge<std::vector<Tvec>>, acc_ext)

namespace shammodels::sph::modules {

    /**
     * @brief Adds 1PN correction to the gravitational acceleration of sink particles due to other
     * sink particles.
     *
     * Performs acc_ext[i] += -sum_j aij_1PN
     *
     * @tparam Tvec The sink position/velocity vector type
     */
    template<class Tvec>
    class Sink1PostNewtonianGravityHost : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        public:
        Sink1PostNewtonianGravityHost() = default;

        EXPAND_NODE_EDGES(NODE_EDGES)

        inline void _impl_evaluate_internal() {
            __shamrock_stack_entry();

            auto edges = get_edges();

            Tscal G                          = edges.G.data;
            Tscal c                          = edges.c.data;
            Tscal epsilon                    = edges.epsilon.data;
            Tscal dt                         = edges.dt.data;
            const std::vector<Tvec> &pos     = edges.positions.data;
            const std::vector<Tvec> &vel     = edges.velocities.data;
            const std::vector<Tscal> &mass   = edges.masses.data;
            const std::vector<Tvec> &acc_sph = edges.acc_sph.data;
            std::vector<Tvec> &acc_ext       = edges.acc_ext.data;

            auto compute_acceleration = [&](const std::vector<Tvec> &velocities) {
                std::vector<Tvec> acceleration(pos.size());
                for (size_t i = 0; i < pos.size(); i++) {
                    Tvec sum{};
                    for (size_t j = 0; j < pos.size(); j++) {
                        if (i == j) {
                            continue;
                        }

                        Tscal m2 = mass[j];
                        if (m2 == Tscal{0}) {
                            continue;
                        }

                        Tvec rij = pos[i] - pos[j];
                        Tvec vij = velocities[i] - velocities[j];

                        Tscal rij_scal = sycl::length(rij);
                        Tscal m1       = mass[i];
                        Tscal M        = m1 + m2;
                        Tscal eta      = (m1 * m2) / (M * M);
                        Tscal vij_nij  = sycl::dot(vij, rij) / (rij_scal + epsilon);
                        Tvec nij       = rij / (rij_scal + epsilon);
                        Tscal v2       = sycl::dot(vij, vij);

                        sum -= G * m2 / (c * c * (rij_scal * rij_scal + epsilon))
                               * (((1 + 3 * eta) * v2 * nij)
                                  - 2.0 * (2 + eta) * G * M / (rij_scal + epsilon) * nij
                                  - 1.5 * eta * vij_nij * vij_nij * nij
                                  - 2.0 * (2 - eta) * vij_nij * vij);
                    }
                    acceleration[i] = sum;
                }
                return acceleration;
            };

            const std::vector<Tvec> acceleration_start = compute_acceleration(vel);
            std::vector<Tvec> velocity_midpoint(pos.size());
            for (size_t i = 0; i < pos.size(); i++) {
                velocity_midpoint[i]
                    = vel[i] + (dt / 4) * (acc_sph[i] + acc_ext[i] + acceleration_start[i]);
            }

            const std::vector<Tvec> acceleration_midpoint = compute_acceleration(velocity_midpoint);
            for (size_t i = 0; i < pos.size(); i++) {
                acc_ext[i] += acceleration_midpoint[i];
            }
        }

        inline virtual std::string _impl_get_label() const {
            return "Sink1PostNewtonianGravityHost";
        }

        inline virtual std::string _impl_get_tex() const { return "TODO"; }
    };

} // namespace shammodels::sph::modules

#undef NODE_EDGES
