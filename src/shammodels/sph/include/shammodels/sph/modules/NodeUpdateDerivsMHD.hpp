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
 * @file NodeUpdateDerivsMHD.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief Add the pure (ideal or non-ideal) MHD terms to the SPH derivatives.
 *
 * The hydro terms (pressure, artificial viscosity & conductivity) are computed by the
 * UpdateDerivs AV nodes beforehand, this node adds the MHD terms on top of axyz & duint and sets
 * dB/rho, dpsi/ch and drho/dt.
 */

#include "shambase/string.hpp"
#include "shambackends/vec.hpp"
#include "shammodels/common/config/enum_MHDDensityWeighting.hpp"
#include "shammodels/common/config/enum_TensileCorrection.hpp"
#include "shammodels/sph/math/mhd.hpp"
#include "shammodels/sph/solvergraph/NeighCache.hpp"
#include "shamrock/solvergraph/IFieldSpan.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamsolvergraph/node/INodeMacros.hpp"

#define NODE_EDGES(X_RO, X_RW, X_RO_OPTIONAL, X_RW_OPTIONAL)                                       \
    /* scalars */                                                                                  \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, gpart_mass)                                      \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, mu_0)                                            \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, sigma_mhd)                                       \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, alpha_B)                                         \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, eta_o_const)                                     \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, eta_h_const)                                     \
    X_RO(shamrock::solvergraph::IDataEdge<Tscal>, eta_ad_const)                                    \
                                                                                                   \
    /* counts */                                                                                   \
    X_RO(shamrock::solvergraph::Indexes<u32>, part_counts)                                         \
    X_RO(shamrock::solvergraph::Indexes<u32>, part_counts_with_ghost)                              \
                                                                                                   \
    /* fields (with ghosts) */                                                                     \
    X_RO(shamrock::solvergraph::IFieldSpan<Tvec>, xyz)                                             \
    X_RO(shamrock::solvergraph::IFieldSpan<Tvec>, vxyz)                                            \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, hpart)                                          \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, omega)                                          \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, cs)                                             \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, pressure)                                       \
    X_RO(shamrock::solvergraph::IFieldSpan<Tvec>, B_on_rho)                                        \
    X_RO(shamrock::solvergraph::IFieldSpan<Tscal>, psi_on_ch)                                      \
                                                                                                   \
    /* neigh */                                                                                    \
    X_RO(shammodels::sph::solvergraph::NeighCache, neigh_cache)                                    \
                                                                                                   \
    /* optional fields (with ghosts): J only with nimhd, eta only with per-particle etas */        \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tvec>, J)                                      \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, eta_o)                                 \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, eta_h)                                 \
    X_RO_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, eta_ad)                                \
                                                                                                   \
    /* outputs (axyz & duint already contain the hydro terms) */                                   \
    X_RW(shamrock::solvergraph::IFieldSpan<Tvec>, axyz)                                            \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, duint)                                          \
    X_RW(shamrock::solvergraph::IFieldSpan<Tvec>, dB_on_rho)                                       \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, dpsi_on_ch)                                     \
    X_RW(shamrock::solvergraph::IFieldSpan<Tscal>, drho_dt)                                        \
                                                                                                   \
    /* optional outputs, only with MHD debug */                                                    \
    X_RW_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tvec>, mag_pressure)                           \
    X_RW_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tvec>, mag_tension)                            \
    X_RW_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tvec>, gas_pressure)                           \
    X_RW_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tvec>, tensile_corr)                           \
    X_RW_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, psi_propag)                            \
    X_RW_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, psi_diff)                              \
    X_RW_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, psi_cons)                              \
    X_RW_OPTIONAL(shamrock::solvergraph::IFieldSpan<Tscal>, u_mhd)

namespace shammodels::sph::modules {

    /**
     * @brief Add the pure MHD terms (Lorentz force, induction, divergence cleaning, non-ideal
     * terms) to the SPH derivatives
     *
     * The MHD flavour, the tensile instability correction and the density weighting are
     * runtime values, dispatched at evaluation to the kernel instantiated for each combination
     * (compile time selection inside the kernel). Non-ideal MHD with the geometric weighting is
     * not instantiated and throws.
     *
     * do_nimhd, eta_fields and do_MHD_debug stay runtime switches of the kernel, and the
     * matching optional edges (J, eta_o/h/ad, the debug outputs) must be set exactly when the
     * switch is on.
     */
    template<class Tvec, template<class> class SPHKernel>
    class NodeUpdateDerivsMHD : public shamrock::solvergraph::INode {

        using Tscal = shambase::VecComponent<Tvec>;

        shamrock::sph::mhd::MHDType mhd_mode;
        TensileCorrection tensile_corr_mode;
        MHDDensityWeighting density_weighting;
        bool do_nimhd;
        bool eta_fields;
        bool do_MHD_debug;

        public:
        NodeUpdateDerivsMHD(
            shamrock::sph::mhd::MHDType mhd_mode,
            TensileCorrection tensile_corr_mode,
            MHDDensityWeighting density_weighting,
            bool do_nimhd,
            bool eta_fields,
            bool do_MHD_debug)
            : mhd_mode(mhd_mode), tensile_corr_mode(tensile_corr_mode),
              density_weighting(density_weighting), do_nimhd(do_nimhd), eta_fields(eta_fields),
              do_MHD_debug(do_MHD_debug) {}

        EXPAND_NODE_EDGES_OPTIONAL(NODE_EDGES)

        void _impl_evaluate_internal();

        private:
        /// Adds the pure MHD terms to the derivatives for one compile time combination of MHD
        /// flavour, tensile correction & density weighting
        template<
            shamrock::sph::mhd::MHDType mhd_mode,
            TensileCorrection tensile_corr_mode,
            MHDDensityWeighting density_weighting>
        void update_derivs_mhd_impl(
            Tscal sigma_mhd, Tscal alpha_B, Tscal etaO, Tscal etaH, Tscal etaAD, bool eta_fields);

        /// Forward to update_derivs_mhd_impl with the tensile correction and the density
        /// weighting as template arguments
        template<shamrock::sph::mhd::MHDType mhd_mode>
        void dispatch_update_derivs_mhd_impl(
            Tscal sigma_mhd,
            Tscal alpha_B,
            Tscal etaO,
            Tscal etaH,
            Tscal etaAD,
            bool eta_fields,
            TensileCorrection tensile_corr,
            MHDDensityWeighting density_weighting);

        public:
        inline virtual std::string _impl_get_label() const { return "UpdateDerivsMHD"; };

        inline virtual std::string _impl_get_tex() const {
            std::string tex = R"tex(
            Pure MHD terms of the SPH derivatives (Price et al. 2018, Tricco \& Price 2012,
            Wurster et al. 2014), added on top of the hydro terms.

            \begin{align}
            \rho_a &= {gpart_mass} \left( \frac{h_{\rm fact}}{ {hpart}_a } \right)^3,
                \quad \mathbf{B}_a = \rho_a {B_on_rho}_a \\
            v_{f,a} &= \sqrt{ {cs}_a^2 + \frac{\vert \mathbf{B}_a \vert^2}{ {mu_0} \rho_a } },
                \quad \psi_a = {psi_on_ch}_a v_{f,a} \\
            {axyz}_a &\mathrel{+}= \sum_b \mathbf{f}^{\rm MHD}_{ab}, \quad
            {duint}_a \mathrel{+}= \sum_b \dot{u}^{\rm MHD}_{ab} + \dot{u}^{\rm NI}_a \\
            {dB_on_rho}_a &= \sum_b \left(\frac{d \mathbf{B}/\rho}{dt}\right)_{ab}, \quad
            {drho_dt}_a = \sum_b \left(\frac{d\rho}{dt}\right)_{ab} \\
            {dpsi_on_ch}_a &= \sum_b \left(\frac{d \psi/c_h}{dt}\right)_{ab}
                - {sigma_mhd} \frac{\psi_a}{ {hpart}_a } \\
            a &\in [0, {part_counts}), \quad h_{\rm fact} = {hfact}
            \end{align}

            with artificial resistivity ${alpha_B}$, the current ${J}$ and the resistivities
            ${eta_o}$, ${eta_h}$, ${eta_ad}$ (or the constants ${eta_o_const}$, ${eta_h_const}$,
            ${eta_ad_const}$) in non-ideal MHD.
            )tex";

            replace_edges_tex_symbols(tex);

            shambase::replace_all(tex, "{hfact}", sham::format("{}", SPHKernel<Tscal>::hfactd));

            return tex;
        };
    };
} // namespace shammodels::sph::modules

#undef NODE_EDGES
