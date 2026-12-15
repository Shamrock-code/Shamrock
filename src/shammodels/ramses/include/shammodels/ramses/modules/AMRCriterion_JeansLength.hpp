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
 * @file AMRCriterion_JeansLength.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief AMR refinement criterion based on the number of cells per Jeans length
 *
 */

#include "shambackends/vec.hpp"
#include "shammath/riemann_common.hpp"
#include "shammodels/common/amr/GridCoordTransform.hpp"
#include "shammodels/ramses/SolverConfig.hpp"
#include "shamrock/solvergraph/DistributedBuffers.hpp"
#include "shamrock/solvergraph/IFieldSpan.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    /* ------------------- inputs ------------------- */                                           \
    X_RO(shamrock::solvergraph::Indexes<u32>, block_counts)                                        \
    X_RO(shamrock::solvergraph::IFieldSpan<TgridVec>, spans_block_min)                             \
    X_RO(shamrock::solvergraph::IFieldSpan<TgridVec>, spans_block_max)                             \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, spans_rho)                                      \
    X_RO(shamrock::solvergraph::IFieldSpan<Tvec>, spans_rhovel)                                    \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, spans_rhoetot)                                  \
                                                                                                   \
    /* ------------------- outputs ------------------- */                                          \
    X_RW(shamrock::solvergraph::DistributedBuffers<u32>, refine_flags)                             \
    X_RW(shamrock::solvergraph::DistributedBuffers<u32>, derefine_flags)

namespace shammodels::basegodunov::modules {

    /**
     * @brief Flag the blocks to refine or derefine based on the number of cells per Jeans length
     *
     * Refine a block if one of its cells has \f$ q = (N_J \Delta x / \lambda_J)^2 > 1 \f$, with
     * \f$ \lambda_J^2 = \pi c_s^2 / (G \rho) \f$, derefine it if the cells twice larger would
     * have \f$ 4 q < 1/2 \f$ for all its cells (hysteresis margin of \f$ \sqrt{2} \f$ on the
     * number of cells per Jeans length).
     * The flags are 1 if set, 0 otherwise, with one entry per block.
     */
    template<class Tvec, class TgridVec>
    class AMRCriterion_JeansLength : public shamrock::solvergraph::INode {
        using Tscal    = shambase::VecComponent<Tvec>;
        using AMRBlock = typename SolverConfig<Tvec, TgridVec>::AMRBlock;

        GridCoordTransform<Tvec, TgridVec> transform;
        Tscal N_J;
        Tscal G;

        // sound speed: of the barotrope if use_barotrope, adiabatic otherwise
        bool use_barotrope;
        shammath::FluidStateBarotropic<Tvec> barotrope;
        shammath::FluidStateAdiabatic<Tvec> adiabatic;

        public:
        AMRCriterion_JeansLength(
            GridCoordTransform<Tvec, TgridVec> transform,
            Tscal N_J,
            Tscal G,
            bool use_barotrope,
            shammath::FluidStateBarotropic<Tvec> barotrope,
            shammath::FluidStateAdiabatic<Tvec> adiabatic)
            : transform(transform), N_J(N_J), G(G), use_barotrope(use_barotrope),
              barotrope(barotrope), adiabatic(adiabatic) {}

        EXPAND_NODE_EDGES(NODE_EDGES)

        void _impl_evaluate_internal();

        inline virtual std::string _impl_get_label() const { return "AMRCriterion_JeansLength"; }

        virtual std::string _impl_get_tex() const;
    };

} // namespace shammodels::basegodunov::modules

#undef NODE_EDGES
