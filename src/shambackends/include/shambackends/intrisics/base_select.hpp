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
 * @file base_select.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief This file implement the GPU core timeline tool from  A. Richermoz, F. Neyret 2024
 */

#include <shambackends/sycl.hpp>

////////////////////////////////////////////////////////////////////////////////////////////////////
// Compilation mode, per SYCL implementation
////////////////////////////////////////////////////////////////////////////////////////////////////

#if defined(__ACPP__)

    // Some AdaptiveCpp configurations leave these undefined, so default them to 0.
    // TODO: check whether recent AdaptiveCpp versions always define them, and if so test
    // `defined(X) && X` instead of defining AdaptiveCpp's own macros here
    #ifndef ACPP_LIBKERNEL_IS_DEVICE_PASS_SSCP
        #define ACPP_LIBKERNEL_IS_DEVICE_PASS_SSCP 0
    #endif

    #ifndef ACPP_LIBKERNEL_IS_DEVICE_PASS_HOST
        #define ACPP_LIBKERNEL_IS_DEVICE_PASS_HOST 0
    #endif

    #if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
        #define SHAMROCK_MODE_ACPP_SMCP_CUDA
    #elif defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
        #define SHAMROCK_MODE_ACPP_SMCP_HIP
        #if __AMDGCN_WAVEFRONT_SIZE == 64
            #define SHAMROCK_MODE_ACPP_SMCP_HIP_WAVEFRONT64
        #elif __AMDGCN_WAVEFRONT_SIZE == 32
            #define SHAMROCK_MODE_ACPP_SMCP_HIP_WAVEFRONT32
        #endif
    #elif defined(__SYCL_DEVICE_ONLY__) && (defined(__SPIR__) || defined(__SPIRV__))
        #define SHAMROCK_MODE_ACPP_SMCP_INTEL_SPIRV
    #elif ACPP_LIBKERNEL_IS_DEVICE_PASS_SSCP
        #define SHAMROCK_MODE_ACPP_SSCP
    #elif ACPP_LIBKERNEL_IS_DEVICE_PASS_HOST && !defined(DOXYGEN)
        #define SHAMROCK_MODE_ACPP_SMCP_HOST
    #endif

#endif

#if defined(SYCL_IMPLEMENTATION_ONEAPI) && defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
    #define SHAMROCK_MODE_ONEAPI_SMCP_CUDA
#elif defined(SYCL_IMPLEMENTATION_ONEAPI) && defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
    #define SHAMROCK_MODE_ONEAPI_SMCP_HIP
#elif defined(SYCL_IMPLEMENTATION_ONEAPI) && defined(__SYCL_DEVICE_ONLY__)                         \
    && (defined(__SPIR__) || defined(__SPIRV__))
    #define SHAMROCK_MODE_ONEAPI_SMCP_INTEL_SPIRV
#endif

// the summary below is an #elif chain that would silently pick the first match, so make sure the
// modes above never overlap (add any new SHAMROCK_MODE_* to this list)
#if (                                                                                              \
    defined(SHAMROCK_MODE_ACPP_SMCP_CUDA) + defined(SHAMROCK_MODE_ACPP_SMCP_HIP)                   \
    + defined(SHAMROCK_MODE_ACPP_SMCP_INTEL_SPIRV) + defined(SHAMROCK_MODE_ACPP_SSCP)              \
    + defined(SHAMROCK_MODE_ACPP_SMCP_HOST) + defined(SHAMROCK_MODE_ONEAPI_SMCP_CUDA)              \
    + defined(SHAMROCK_MODE_ONEAPI_SMCP_HIP) + defined(SHAMROCK_MODE_ONEAPI_SMCP_INTEL_SPIRV))     \
    > 1
    #error "base_select.hpp: more than one SHAMROCK_MODE_* compilation mode is defined"
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////
// Compilation mode, independent of the SYCL implementation (at most one is defined)
////////////////////////////////////////////////////////////////////////////////////////////////////

#if defined(SHAMROCK_MODE_ACPP_SMCP_CUDA) || defined(SHAMROCK_MODE_ONEAPI_SMCP_CUDA)
    #define SHAMROCK_MODE_DEVICE_NVIDIA
#elif defined(SHAMROCK_MODE_ACPP_SMCP_HIP) || defined(SHAMROCK_MODE_ONEAPI_SMCP_HIP)
    #define SHAMROCK_MODE_DEVICE_AMD
#elif defined(SHAMROCK_MODE_ACPP_SMCP_INTEL_SPIRV) || defined(SHAMROCK_MODE_ONEAPI_SMCP_INTEL_SPIRV)
    #define SHAMROCK_MODE_DEVICE_INTEL
#elif defined(SHAMROCK_MODE_ACPP_SSCP)
    #define SHAMROCK_MODE_JIT_SSCP // the target is only known at JIT time
#elif defined(SHAMROCK_MODE_ACPP_SMCP_HOST)
    #define SHAMROCK_MODE_HOST
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////
// Helpers
////////////////////////////////////////////////////////////////////////////////////////////////////

// attribute a function needs to be callable from kernels in this compilation mode: __device__ only
// exists (and is required) in the AdaptiveCpp SMCP device passes, SSCP and oneAPI need nothing
#if defined(SHAMROCK_MODE_ACPP_SMCP_CUDA) || defined(SHAMROCK_MODE_ACPP_SMCP_HIP)
    #define SHAMROCK_DEVICE_FN_ATTR __device__
#else
    #define SHAMROCK_DEVICE_FN_ATTR
#endif

// Silence the operand width warning around inline asm whose constraints are checked against the
// host target (SSCP) while the asm itself targets a device (e.g. "r" is 64-bit on aarch64 but
// 32-bit in PTX)
#if defined(__clang__)
    #define SHAMROCK_ASM_OPERAND_WIDTHS_WARNING_OFF                                                \
        _Pragma("clang diagnostic push")                                                           \
            _Pragma("clang diagnostic ignored \"-Wasm-operand-widths\"")
    #define SHAMROCK_ASM_OPERAND_WIDTHS_WARNING_ON _Pragma("clang diagnostic pop")
#else
    #define SHAMROCK_ASM_OPERAND_WIDTHS_WARNING_OFF
    #define SHAMROCK_ASM_OPERAND_WIDTHS_WARNING_ON
#endif
