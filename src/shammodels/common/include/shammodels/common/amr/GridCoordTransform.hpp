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
 * @file GridCoordTransform.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Transform from the integer grid coordinates to physical positions
 *
 */

#include "shambackends/vec.hpp"

namespace shammodels {

    /**
     * @brief Transform from the integer grid coordinates to physical positions
     *
     * A grid coordinate \f$ c \f$ is at the position \f$ c \cdot {\rm scale} + {\rm offset} \f$.
     * This is a plain value type, so it can be captured by value in a kernel.
     */
    template<class Tvec, class TgridVec>
    struct GridCoordTransform {
        using Tscal = shambase::VecComponent<Tvec>;

        /// Physical size of one unit of the integer grid coordinates
        Tscal scale;

        /// Physical position of the integer grid origin
        Tvec offset;

        /// Physical position of the grid coordinate \p coord
        inline Tvec operator()(TgridVec coord) const {
            return coord.template convert<Tscal>() * scale + offset;
        }

        /**
         * @brief Physical extent of the grid coordinate range [\p coord_min, \p coord_max] along
         * each axis
         *
         * Computed from the exact integer difference. Do not use
         * `transform(coord_max) - transform(coord_min)` instead: the positions are rounded, so that
         * difference depends on where the range is in the box (and on the offset).
         */
        inline Tvec delta(TgridVec coord_min, TgridVec coord_max) const {
            return (coord_max - coord_min).template convert<Tscal>() * scale;
        }

        /**
         * @brief Physical size of the cells of a block spanning the grid coordinates
         * [\p block_min, \p block_max] with \p nside cells per axis
         *
         * Like delta(), this uses the exact integer difference, so the cell size of a block only
         * depends on its size in grid coordinates, never on its position.
         */
        inline Tvec block_cell_size(TgridVec block_min, TgridVec block_max, u32 nside) const {
            return (block_max - block_min).template convert<Tscal>() * (scale / Tscal(nside));
        }
    };

} // namespace shammodels
