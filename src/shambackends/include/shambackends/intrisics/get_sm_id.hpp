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
 * @file get_sm_id.hpp
 * @author Antoine Richermoz (antoine.richermoz@inria.fr)
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief This file implement the GPU core timeline tool from  A. Richermoz, F. Neyret 2024
 */

#include "shambackends/intrinsics.hpp"
#include "shambackends/intrisics/base_select.hpp"

////////////////////////////////////////////////////////////////////////////////////////////////////
// 1. Selection: which SM id implementations are enabled in this compilation mode
////////////////////////////////////////////////////////////////////////////////////////////////////

// at most one impl macro per vendor, with SSCP the implementation is then picked at JIT time
// (nothing on the host backends, there is no SM there)

// NVIDIA %smid: native CUDA, or SSCP
#if defined(SHAMROCK_MODE_DEVICE_NVIDIA) || defined(SHAMROCK_MODE_JIT_SSCP)
    #if __has_builtin(__nvvm_read_ptx_sreg_smid)
        #define SHAMROCK_SM_ID_IMPL_NVIDIA_BUILTIN
    #elif defined(__NVPTX__) || defined(__x86_64__) || defined(__aarch64__)
        // with SSCP the asm constraints are checked against the host target, "r" is valid for
        // PTX, x86 and aarch64
        #define SHAMROCK_SM_ID_IMPL_NVIDIA_ASM
    #endif
#endif

// AMD compute unit id: native HIP
#if defined(SHAMROCK_MODE_DEVICE_AMD)
    // from https://github.com/ROCm/ROCm/issues/2059
    // HW_REG_HW_ID is replaced by HW_REG_HW_ID1 & HW_REG_HW_ID2 on >gfx9
    #if defined(__GFX9__)
        #define SHAMROCK_SM_ID_IMPL_AMD_HW_ID
    #elif defined(__GFX10__) || defined(__GFX11__)
        #define SHAMROCK_SM_ID_IMPL_AMD_HW_ID1
    #endif
#endif

// summary flags
#if defined(SHAMROCK_SM_ID_IMPL_NVIDIA_BUILTIN) || defined(SHAMROCK_SM_ID_IMPL_NVIDIA_ASM)
    #define SHAMROCK_SM_ID_HAS_NVIDIA
#endif
#if defined(SHAMROCK_SM_ID_IMPL_AMD_HW_ID) || defined(SHAMROCK_SM_ID_IMPL_AMD_HW_ID1)
    #define SHAMROCK_SM_ID_HAS_AMD
#endif
#if defined(SHAMROCK_SM_ID_HAS_NVIDIA) || defined(SHAMROCK_SM_ID_HAS_AMD)
    #define SHAMROCK_INTRISICS_GET_SMID_AVAILABLE
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////
// 2. Implementations: one body per impl macro
////////////////////////////////////////////////////////////////////////////////////////////////////

namespace sham::details {

#if defined(SHAMROCK_SM_ID_IMPL_NVIDIA_BUILTIN)
    /// NVIDIA %smid, only call it from code compiled for NVPTX
    SHAMROCK_DEVICE_FN_ATTR inline u32 nvidia_sm_id() { return __nvvm_read_ptx_sreg_smid(); }
#elif defined(SHAMROCK_SM_ID_IMPL_NVIDIA_ASM)
    /// NVIDIA %smid, only call it from code compiled for NVPTX
    SHAMROCK_DEVICE_FN_ATTR inline u32 nvidia_sm_id() {
        u32 ret;
        // on aarch64 "r" is a 64-bit register, harmless here as PTX reads it as 32-bit
        SHAMROCK_ASM_OPERAND_WIDTHS_WARNING_OFF
        asm("mov.u32 %0, %%smid;" : "=r"(ret));
        SHAMROCK_ASM_OPERAND_WIDTHS_WARNING_ON
        return ret;
    }
#endif

#if defined(SHAMROCK_SM_ID_IMPL_AMD_HW_ID)
    /// AMD compute unit id (gfx9)
    SHAMROCK_DEVICE_FN_ATTR inline u32 amd_cu_id() {
        u32 cu_id;
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID, 8, 4)" : "=s"(cu_id));
        return cu_id;
    }
#elif defined(SHAMROCK_SM_ID_IMPL_AMD_HW_ID1)
    /// AMD compute unit id (gfx10 & gfx11)
    SHAMROCK_DEVICE_FN_ATTR inline u32 amd_cu_id() {
        u32 cu_id;
        asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1, 10, 4)" : "=s"(cu_id));
        return cu_id;
    }
#endif

    // JIT hooks: a #if can not go inside the __acpp_if_target_sscp(...) arguments, so each vendor
    // gets a hook that compiles to nothing when that implementation is disabled
#if defined(SHAMROCK_MODE_JIT_SSCP)
    inline void jit_try_nvidia_sm_id(u32 &ret) {
    #if defined(SHAMROCK_SM_ID_HAS_NVIDIA)
        namespace jit = sycl::AdaptiveCpp_jit;
        __acpp_if_target_sscp(
            jit::compile_if(
                jit::reflect<jit::reflection_query::target_vendor_id>() == jit::vendor_id::nvidia,
                [&]() {
                    ret = nvidia_sm_id();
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
     * @brief Return the SM (Streaming Multiprocessor) ID of the calling thread, or equivalent if
     * implemented.
     */
#if defined(SHAMROCK_MODE_JIT_SSCP)
    inline u32 get_sm_id() {
        u32 ret = -1;
        details::jit_try_nvidia_sm_id(ret);
        return ret;
    }
#elif defined(SHAMROCK_SM_ID_HAS_NVIDIA)
    SHAMROCK_DEVICE_FN_ATTR inline u32 get_sm_id() { return details::nvidia_sm_id(); }
#elif defined(SHAMROCK_SM_ID_HAS_AMD)
    SHAMROCK_DEVICE_FN_ATTR inline u32 get_sm_id() { return details::amd_cu_id(); }
#else
    inline u32 get_sm_id(); // not available in this compilation mode
#endif

} // namespace sham
