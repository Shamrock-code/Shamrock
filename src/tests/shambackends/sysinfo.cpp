// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shambackends/sysinfo.hpp"
#include "shambase/string.hpp"
#include "fmt/std.h"
#include "shamcomm/logs.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamtest/shamtest.hpp"

NEW_TEST(Unittest, "shambackends/sysinfo:getHostPhysicalMemory", 1) {
    auto phys_mem = sham::getHostPhysicalMemory();

    logger::raw_ln("Physical memory: bool(result)", bool(phys_mem));
    if (phys_mem) {
        logger::raw_ln("Physical memory: size =", shambase::readable_sizeof(*phys_mem));
    }

    REQUIRE(bool(phys_mem));
}

NEW_TEST(Unittest, "shambackends/sysinfo:getHostAvailableMemory", 1) {
    auto avail_mem = sham::getHostAvailableMemory();

    logger::raw_ln("Available memory: bool(result)", bool(avail_mem));
    if (avail_mem) {
        logger::raw_ln("Available memory: size =", shambase::readable_sizeof(*avail_mem));
    }

    REQUIRE(bool(avail_mem));
}

NEW_TEST(Unittest, "shambackends/sysinfo:getDeviceAvailableMemory", 1) {
    const sham::Device &dev = shambase::get_check_ref(
        shambase::get_check_ref(shamsys::instance::get_compute_scheduler_ptr()).ctx->device);

    auto avail_mem = sham::getDeviceAvailableMemory(dev);

    logger::raw_ln("Device available memory: bool(result)", bool(avail_mem));
    if (avail_mem) {
        logger::raw_ln("Device available memory: size =", shambase::readable_sizeof(*avail_mem));
    }

    // Other devices may not support the query
    if (dev.prop.type == sham::DeviceType::CPU) {
        REQUIRE(bool(avail_mem));
    }

    if (avail_mem) {
        REQUIRE(*avail_mem > 0);
        REQUIRE(*avail_mem <= dev.prop.global_mem_size);
    }
}
