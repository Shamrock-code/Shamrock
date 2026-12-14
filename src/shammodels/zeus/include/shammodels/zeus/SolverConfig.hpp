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
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambase/exception.hpp"
#include "shambase/string.hpp"
#include "shambackends/vec.hpp"
#include "shammodels/common/amr/AMRBlock.hpp"
#include "shammodels/common/amr/GridCoordTransform.hpp"
#include "shammodels/zeus/modules/SolverStorage.hpp"
#include "shamrock/scheduler/PatchScheduler.hpp"
#include "shamrock/scheduler/SerialPatchTree.hpp"
#include "shamrock/scheduler/ShamrockCtx.hpp"

namespace shammodels::zeus {

    template<class Tvec, class TgridVec>
    struct SolverConfig {

        using Tscal = shambase::VecComponent<Tvec>;

        Tscal eos_gamma = 5. / 3.;

        /// Physical size of one unit of the integer grid coordinates
        Tscal grid_coord_to_pos_fact = 1;

        /// Physical position of the integer grid origin, i.e. a grid coordinate ``c`` maps to
        /// the position ``c * grid_coord_to_pos_fact + grid_coord_offset``
        Tvec grid_coord_offset = {0, 0, 0};

        /// Transform from the integer grid coordinates to physical positions
        inline GridCoordTransform<Tvec, TgridVec> get_transform() const {
            return {grid_coord_to_pos_fact, grid_coord_offset};
        }

        Tscal Csafe = 0.9;

        static constexpr u32 NsideBlockPow = 1;
        using AMRBlock                     = amr::AMRBlock<Tvec, TgridVec, NsideBlockPow>;

        inline void set_eos_gamma(Tscal gamma) { eos_gamma = gamma; }

        bool use_consistent_transport = false;
        bool use_van_leer             = true;

        PatchSchedulerConfig scheduler_conf = {};

        inline void check_config() {
            if (grid_coord_to_pos_fact <= 0) {
                shambase::throw_with_loc<std::runtime_error>(sham::format(
                    "grid_coord_to_pos_fact must be > 0, got {}", grid_coord_to_pos_fact));
            }
            if (Csafe <= 0) {
                shambase::throw_with_loc<std::runtime_error>(
                    sham::format("Csafe must be > 0, got {}", Csafe));
            }
        }
    };

} // namespace shammodels::zeus
