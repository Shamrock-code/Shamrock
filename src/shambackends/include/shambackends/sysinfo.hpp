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
 * @file sysinfo.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include <cstddef>
#include <optional>

namespace sham {

    class Device;

    /**
     * @brief Get the amount of physical memory (RAM) available on the system, in bytes.
     *
     * @return The amount of physical memory available, or std::nullopt if the information
     *         cannot be retrieved.
     *
     * @details This function is implemented for Mac OS X and Linux. Other platforms will
     *          return std::nullopt.
     */
    std::optional<std::size_t> getHostPhysicalMemory();

    /**
     * @brief Get the amount of physical memory (RAM) currently available on the system, in
     * bytes.
     *
     * @return The amount of physical memory currently available (i.e. that can be allocated
     *         without swapping), or std::nullopt if the information cannot be retrieved.
     *
     * @details This function is implemented for Mac OS X and Linux. Other platforms will
     *          return std::nullopt.
     */
    std::optional<std::size_t> getHostAvailableMemory();

    /**
     * @brief Get the amount of memory currently available on a device, in bytes.
     *
     * @param dev The device to query.
     * @return The amount of memory currently available on the device, or std::nullopt if the
     *         information cannot be retrieved.
     *
     * @details The value is queried on every call. For CPU devices this is
     *          `getHostAvailableMemory()`. For other devices it relies on SYCL extensions and
     *          returns std::nullopt if the SYCL implementation or the backend does not provide
     *          them (for AdaptiveCpp they require version 26.10 or later, with CUDA or HIP).
     *
     * @note This is an estimate for the whole device: it includes the usage of other processes
     *       (e.g. other MPI ranks sharing the same GPU), may already be outdated when returned,
     *       and does not guarantee that an allocation of that size will succeed.
     */
    std::optional<std::size_t> getDeviceAvailableMemory(const Device &dev);
} // namespace sham
