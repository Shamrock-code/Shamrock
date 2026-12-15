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
    };

} // namespace shammodels
