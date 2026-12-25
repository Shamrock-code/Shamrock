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
 * @file PatchField.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 */

#include "shambase/DistributedData.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/DeviceScheduler.hpp"
#include "shambackends/sycl.hpp"
#include <memory>
#include <utility>
namespace shamrock::patch {

    template<class T>
    class PatchField {
        public:
        shambase::DistributedData<T> field_all;

        PatchField(shambase::DistributedData<T> &&field_all) : field_all(std::move(field_all)) {}

        T &get(u64 id) { return field_all.get(id); }
        const T &get(u64 id) const { return field_all.get(id); }
    };

    /// sycl::buffer version of PatchtreeField, to be removed once its users are migrated
    template<class T>
    class PatchtreeFieldLegacy {
        public:
        std::unique_ptr<sycl::buffer<T>> internal_buf;

        inline void reset() { internal_buf.reset(); }

        inline void allocate(u32 size) { internal_buf = std::make_unique<sycl::buffer<T>>(size); }
    };

    /**
     * @brief Field holding one value per node of a SerialPatchTree
     *
     * @tparam T type of the value stored on each tree node
     */
    template<class T>
    class PatchtreeField {
        public:
        /// Value of each tree node, indexed like the serial tree (empty if not allocated)
        sham::DeviceBuffer<T> internal_buf;

        /// Make an empty field, whose buffer lives on the device of `dev_sched`
        explicit PatchtreeField(sham::DeviceScheduler_ptr dev_sched)
            : internal_buf(0, std::move(dev_sched)) {}

        /// Free the field
        inline void reset() { internal_buf.free_alloc(); }

        /// Allocate the field for `size` tree nodes, the values are not initialized
        inline void allocate(u32 size) { internal_buf.resize_discard_data(size); }
    };
} // namespace shamrock::patch
