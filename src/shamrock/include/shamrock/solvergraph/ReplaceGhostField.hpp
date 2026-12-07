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
 * @file ReplaceGhostField.hpp
 * @author Léodasce Sewanou (leodasce.sewanou@ens-lyon.fr)
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief This module allows replacing ghost values for a generic field with updated values.
 *
 */

#include "shamrock/solvergraph/IFieldRefs.hpp"
#include "shamrock/solvergraph/PatchDataFieldDDShared.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"
#include <memory>

#define NODE_EDGES(X_RO, X_RW)                                                                     \
    /* ------------------- inputs ------------------- */                                           \
    X_RO(shamrock::solvergraph::PatchDataFieldDDShared<T>, ghost_fields)                           \
                                                                                                   \
    /* ------------------- outputs ------------------- */                                          \
    X_RW(shamrock::solvergraph::IFieldRefs<T>, fields)

namespace shamrock::solvergraph {

    template<class T>
    class ReplaceGhostField : public INode {

        public:
        ReplaceGhostField() {}

        EXPAND_NODE_EDGES(NODE_EDGES)

        void _impl_evaluate_internal();

        inline virtual std::string _impl_get_label() const { return "ReplaceGhostField"; };

        virtual std::string _impl_get_tex() const { return "ReplaceGhostField"; };
    };
} // namespace shamrock::solvergraph

#undef NODE_EDGES
