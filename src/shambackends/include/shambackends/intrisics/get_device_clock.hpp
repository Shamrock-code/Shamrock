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
 * @file get_device_clock.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief This file implement the GPU core timeline tool from  A. Richermoz, F. Neyret 2024
 */

#include "shambackends/intrinsics.hpp"
#include "shambackends/intrisics/base_select.hpp"

////////////////////////////////////////////////////////////////////////////////////////////////////
// 1. Selection: which clock implementations are enabled in this compilation mode
////////////////////////////////////////////////////////////////////////////////////////////////////

// at most one impl macro per clock, with SSCP the clock is then picked at JIT time

// host clock: host backend, or the SSCP CPU JIT
#if defined(SHAMROCK_MODE_HOST) || defined(SHAMROCK_MODE_JIT_SSCP)
    #define SHAMROCK_DEVICE_CLOCK_IMPL_HOST_CHRONO
#endif

// NVIDIA %globaltimer: native CUDA, or SSCP
#if defined(SHAMROCK_MODE_DEVICE_NVIDIA) || defined(SHAMROCK_MODE_JIT_SSCP)
    #if __has_builtin(__nvvm_read_ptx_sreg_globaltimer)
        #define SHAMROCK_DEVICE_CLOCK_IMPL_NVIDIA_BUILTIN
    #elif defined(__NVPTX__) || defined(__x86_64__)
        // with SSCP the asm constraints are checked against the host target, "l" (64-bit PTX
        // register) happens to also be a valid x86 constraint
        #define SHAMROCK_DEVICE_CLOCK_IMPL_NVIDIA_ASM_U64
    #elif defined(__aarch64__)
        // "l" is not an aarch64 constraint, use two 32-bit "r" outputs instead
        #define SHAMROCK_DEVICE_CLOCK_IMPL_NVIDIA_ASM_SPLIT_U32
    #endif
#endif

// summary flags
#if defined(SHAMROCK_DEVICE_CLOCK_IMPL_HOST_CHRONO)
    #define SHAMROCK_DEVICE_CLOCK_HAS_HOST
#endif
#if defined(SHAMROCK_DEVICE_CLOCK_IMPL_NVIDIA_BUILTIN)                                             \
    || defined(SHAMROCK_DEVICE_CLOCK_IMPL_NVIDIA_ASM_U64)                                          \
    || defined(SHAMROCK_DEVICE_CLOCK_IMPL_NVIDIA_ASM_SPLIT_U32)
    #define SHAMROCK_DEVICE_CLOCK_HAS_NVIDIA
#endif
#if defined(SHAMROCK_DEVICE_CLOCK_HAS_HOST) || defined(SHAMROCK_DEVICE_CLOCK_HAS_NVIDIA)
    #define SHAMROCK_INTRISICS_GET_DEVICE_CLOCK_AVAILABLE
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////
// 2. Implementations: one body per impl macro
////////////////////////////////////////////////////////////////////////////////////////////////////

namespace sham::details {

#if defined(SHAMROCK_DEVICE_CLOCK_IMPL_HOST_CHRONO)
    /// Host clock, for the CPU backends
    inline u64 host_clock() {
        return std::chrono::high_resolution_clock::now().time_since_epoch().count();
    }
#endif

    // yeah ok what the heck is this
    // I don't know how to call cuda functions from intel/oneapi device code
    // so I'm just going to use the ptx intrinsics ...
    // But assembly is a piece of crap, so i dug some weird intrinsics out clang's
    // not really documented stuff, like try to google this function you will have fun
#if defined(SHAMROCK_DEVICE_CLOCK_IMPL_NVIDIA_BUILTIN)
    /// NVIDIA %globaltimer, only call it from code compiled for NVPTX
    SHAMROCK_DEVICE_FN_ATTR inline u64 nvidia_globaltimer() {
        return __nvvm_read_ptx_sreg_globaltimer();
    }
#elif defined(SHAMROCK_DEVICE_CLOCK_IMPL_NVIDIA_ASM_U64)
    /// NVIDIA %globaltimer, only call it from code compiled for NVPTX
    SHAMROCK_DEVICE_FN_ATTR inline u64 nvidia_globaltimer() {
        u64 clock;
        asm("mov.u64 %0, %%globaltimer;" : "=l"(clock));
        return clock;
    }
#elif defined(SHAMROCK_DEVICE_CLOCK_IMPL_NVIDIA_ASM_SPLIT_U32)
    /// NVIDIA %globaltimer, only call it from code compiled for NVPTX
    SHAMROCK_DEVICE_FN_ATTR inline u64 nvidia_globaltimer() {
        // read the 64-bit timer once and unpack it into two 32-bit halves
        u32 lo, hi;
        SHAMROCK_ASM_OPERAND_WIDTHS_WARNING_OFF
        asm("{ .reg .u64 t; mov.u64 t, %%globaltimer; mov.b64 {%0, %1}, t; }" : "=r"(lo), "=r"(hi));
        SHAMROCK_ASM_OPERAND_WIDTHS_WARNING_ON
        return (u64(hi) << 32) | lo;
    }
#endif

    // JIT hooks: a #if can not go inside the __acpp_if_target_sscp(...) arguments, so each clock
    // gets a hook that compiles to nothing when that clock is disabled
#if defined(SHAMROCK_MODE_JIT_SSCP)
    inline void jit_try_host_clock(u64 &ret) {
    #if defined(SHAMROCK_DEVICE_CLOCK_HAS_HOST)
        namespace jit = sycl::AdaptiveCpp_jit;
        __acpp_if_target_sscp(
            jit::compile_if(
                jit::reflect<jit::reflection_query::compiler_backend>()
                    == jit::compiler_backend::host,
                [&]() {
                    ret = host_clock();
                }););
    #endif
    }

    inline void jit_try_nvidia_clock(u64 &ret) {
    #if defined(SHAMROCK_DEVICE_CLOCK_HAS_NVIDIA)
        namespace jit = sycl::AdaptiveCpp_jit;
        __acpp_if_target_sscp(
            jit::compile_if(
                jit::reflect<jit::reflection_query::target_vendor_id>() == jit::vendor_id::nvidia,
                [&]() {
                    ret = nvidia_globaltimer();
                }););
    #endif
    }
#endif

} // namespace sham::details

////////////////////////////////////////////////////////////////////////////////////////////////////
// 3. Dispatch
////////////////////////////////////////////////////////////////////////////////////////////////////

namespace sham {

    /**
     * @brief Return the number of clock cycles elapsed since an arbitrary starting point
     *        on the device.
     */
#if defined(SHAMROCK_MODE_JIT_SSCP)
    inline u64 get_device_clock() {
        u64 ret_val = -1;
        details::jit_try_host_clock(ret_val);
        details::jit_try_nvidia_clock(ret_val);
        return ret_val;
    }
#elif defined(SHAMROCK_DEVICE_CLOCK_HAS_NVIDIA)
    SHAMROCK_DEVICE_FN_ATTR inline u64 get_device_clock() { return details::nvidia_globaltimer(); }
#elif defined(SHAMROCK_DEVICE_CLOCK_HAS_HOST)
    inline u64 get_device_clock() { return details::host_clock(); }
#else
    inline u64 get_device_clock(); // not available in this compilation mode
#endif

} // namespace sham
