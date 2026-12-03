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
 * @file UpdateDerivs.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief
 *
 */

#include "shambackends/typeAliasVec.hpp"
#include "shambackends/vec.hpp"
#include "shammodels/sph/SolverConfig.hpp"
#include "shammodels/sph/math/mhd.hpp"
#include "shammodels/sph/modules/SolverStorage.hpp"
#include "shamrock/scheduler/ShamrockCtx.hpp"

namespace shammodels::sph::modules {

    template<class Tvec, template<class> class SPHKernel>
    class UpdateDerivs {
        public:
        using Tscal              = shambase::VecComponent<Tvec>;
        static constexpr u32 dim = shambase::VectorProperties<Tvec>::dimension;
        using Kernel             = SPHKernel<Tscal>;

        using Config  = SolverConfig<Tvec, SPHKernel>;
        using Storage = SolverStorage<Tvec, u32>;

        ShamrockCtx &context;
        Config &solver_config;
        Storage &storage;

        UpdateDerivs(ShamrockCtx &context, Config &solver_config, Storage &storage)
            : context(context), solver_config(solver_config), storage(storage) {}

        void update_derivs(Tscal dt_hydro);

        private:
        inline PatchScheduler &scheduler() { return shambase::get_check_ref(context.sched); }

        using Cfg_AV = typename Config::AVConfig;

        using None         = typename Cfg_AV::None;
        using Constant     = typename Cfg_AV::Constant;
        using VaryingMM97  = typename Cfg_AV::VaryingMM97;
        using VaryingCD10  = typename Cfg_AV::VaryingCD10;
        using ConstantDisc = typename Cfg_AV::ConstantDisc;

        void update_derivs_noAV(None cfg);
        void update_derivs_constantAV(Constant cfg);
        void update_derivs_mm97(VaryingMM97 cfg);
        void update_derivs_cd10(VaryingCD10 cfg);
        void update_derivs_disc_visco(ConstantDisc cfg);

        using DustConfig = typename Config::DustConfig;

        void update_derivs_dust_monofluid_tva_Sj(DustConfig cfg, Tscal dt_hydro);

        using Cfg_MHD = typename Config::MHDConfig;

        using NoneMHD     = typename Cfg_MHD::None;
        using IdealMHD    = typename Cfg_MHD::IdealMhdConstrainedHyperPara;
        using NonIdealMHD = typename Cfg_MHD::NonIdealMHD;

        template<shamrock::sph::mhd::MHDType mhd_mode>
        void compute_j(Tscal mu_0);

        // Adds the pure MHD terms to the derivatives (the hydro ones, i.e. pressure, artificial
        // viscosity & conductivity, must have been computed beforehand).
        template<
            shamrock::sph::mhd::MHDType mhd_mode,
            TensileCorrection tensile_corr_mode,
            MHDDensityWeighting density_weighting>
        void update_derivs_mhd_impl(
            Tscal sigma_mhd, Tscal alpha_B, Tscal etaO, Tscal etaH, Tscal etaAD);

        // Forward to update_derivs_mhd_impl with the tensile correction and the density
        // weighting as template arguments
        template<shamrock::sph::mhd::MHDType mhd_mode>
        void dispatch_update_derivs_mhd_impl(
            Tscal sigma_mhd,
            Tscal alpha_B,
            Tscal etaO,
            Tscal etaH,
            Tscal etaAD,
            TensileCorrection tensile_corr,
            MHDDensityWeighting density_weighting);

        // Thin wrappers that unpack the variant and forward to the template above.
        void update_derivs_mhd(IdealMHD cfg);
        void update_derivs_nimhd(NonIdealMHD cfg);
    };

} // namespace shammodels::sph::modules
