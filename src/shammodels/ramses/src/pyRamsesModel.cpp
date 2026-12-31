// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file pyRamsesModel.cpp
 * @author Benoit Commercon (benoit.commercon@ens-lyon.fr)
 * @author Léodasce Sewanou (leodasce.sewanou@ens-lyon.fr)
 * @author Noé Brucy (noe.brucy@ens-lyon.fr)
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief
 *
 */

#include "shambase/exception.hpp"
#include "shambase/string.hpp"
#include "shambindings/pybindaliases.hpp"
#include "shambindings/pytypealias.hpp"
#include "shamcomm/logs.hpp"
#include "shamcomm/worldInfo.hpp"
#include "shammodels/common/shamrock_json_to_py_json.hpp"
#include "shammodels/common/solver_citations.hpp"
#include "shammodels/ramses/Model.hpp"
#include "shammodels/ramses/Solver.hpp"
#include "shammodels/ramses/modules/AnalysisSodTube.hpp"
#include "shammodels/ramses/modules/render/GridRender.hpp"
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <memory>

namespace shammodels::basegodunov {

    namespace {
        /// Warn that a legacy ``cfg.set_riemann_solver_xxx()`` setter is deprecated
        void warn_deprecated_riemann_setter(const char *old_name, const char *mode) {
            ON_RANK_0(
                shamcomm::logs::warn_ln(
                    "Ramses",
                    sham::format(
                        ".{}() is deprecated and will be removed at some point, replace it by:\n"
                        "    from shamrock.model_ramses import {}\n"
                        "    cfg.set_riemann_solver({})",
                        old_name,
                        mode,
                        mode)));
        }
    } // namespace

    template<class Tvec, class TgridVec>
    void add_instance(py::module &m, std::string name_config, std::string name_model) {

        using Tscal     = shambase::VecComponent<Tvec>;
        using Tgridscal = shambase::VecComponent<TgridVec>;

        using T                = Model<Tvec, TgridVec>;
        using TConfig          = typename T::Solver::Config;
        using TAnalysisSodTube = shammodels::basegodunov::modules::AnalysisSodTube<Tvec, TgridVec>;
        using TCooling         = CoolingConfig<Tvec>;

        shamlog_debug_ln("[Py]", "registering class :", name_config, typeid(T).name());
        shamlog_debug_ln("[Py]", "registering class :", name_model, typeid(T).name());

        py::class_<TConfig> config_cls(m, name_config.c_str());

        shammodels::common::add_json_defs<TConfig>(config_cls);

        config_cls
            .def(
                "set_scale_factor",
                [](TConfig &self, Tscal scale_factor) {
                    self.grid_coord_to_pos_fact = scale_factor;
                })
            .def(
                "set_grid_coord_offset",
                [](TConfig &self, Tvec offset) {
                    self.grid_coord_offset = offset;
                },
                py::arg("offset"),
                R"==(
    Set the physical position of the integer grid origin.

    A grid coordinate ``c`` maps to the position ``c * scale_factor + offset``. The base grid
    always starts at the integer origin, so use this to place the box anywhere, e.g. an offset of
    ``(0, 0, -L/2)`` centers a box of height ``L`` on ``z = 0``.
)==")
            .def(
                "set_Csafe",
                [](TConfig &self, Tscal Csafe) {
                    self.Csafe = Csafe;
                })
            .def(
                "set_eos_gamma",
                [](TConfig &self, Tscal eos_gamma) {
                    self.set_eos_gamma(eos_gamma);
                })
            .def(
                "set_eos_adiabatic",
                [](TConfig &self, Tscal gamma) {
                    self.eos_config.set_adiabatic(gamma);
                })
            .def(
                "set_eos_barotropic",
                [](TConfig &self, Tscal rho_crit, Tscal cs0, Tscal gamma) {
                    self.eos_config.set_barotropic(rho_crit, cs0, gamma);
                },
                py::kw_only(),
                py::arg("rho_crit"),
                py::arg("cs0"),
                py::arg("gamma"))
            .def(
                "set_eos_reset_barotropic",
                [](TConfig & /*self*/, py::args /*args*/, py::kwargs /*kwargs*/) {
                    const std::string msg
                        = ".set_eos_reset_barotropic(rho_crit, cs0, gamma_baro, gamma) has been "
                          "removed, as the reset onto the barotrope is an instantaneous cooling "
                          "and not an equation of state. Replace it by:\n"
                          "    from shamrock.model_ramses import InstantBarotropic\n"
                          "    cfg.set_eos_adiabatic(gamma)\n"
                          "    cfg.set_cooling_mode(InstantBarotropic(rho0=rho_crit, "
                          "gamma0=gamma_baro, cs0=cs0))";
                    ON_RANK_0(shamcomm::logs::err_ln("Ramses", msg));
                    shambase::throw_with_loc<std::runtime_error>(msg);
                },
                R"==(
    Removed, raises an error.

    The reset of the internal energy onto a barotrope is now a cooling mode, replace
    ``cfg.set_eos_reset_barotropic(rho_crit=..., cs0=..., gamma_baro=..., gamma=...)`` by
    ``cfg.set_eos_adiabatic(gamma)`` and
    ``cfg.set_cooling_mode(InstantBarotropic(rho0=rho_crit, gamma0=gamma_baro, cs0=cs0))``.
)==")
            .def(
                "set_cooling_mode",
                [](TConfig &self, const typename TCooling::None &) {
                    self.cooling_config.set_none();
                },
                py::arg("mode"),
                R"==(
    Disable the cooling (the default).

    Usage
    -----
    >>> from shamrock.model_ramses import NoCooling
    >>> cfg.set_cooling_mode(NoCooling())
)==")
            .def(
                "set_cooling_mode",
                [](TConfig &self, const typename TCooling::InstantBarotropic &mode) {
                    self.cooling_config.config = mode;
                },
                py::arg("mode"),
                R"==(
    Set the instantaneous barotropic cooling (RAMSES-like).

    At the end of each timestep, before the CFL condition, the internal energy of every cell is
    overwritten by :math:`P_{\rm baro}(\rho) / (\gamma - 1)`, with :math:`\gamma` the
    adiabatic index of the equation of state (``cfg.set_eos_adiabatic``) and
    :math:`P_{\rm baro}(\rho) = c_{s,0}^2 \rho (1 + (\rho / \rho_0)^{\gamma_0 - 1})`
    (isothermal below ``rho0``, adiabatic with index ``gamma0`` above).

    Usage
    -----
    >>> from shamrock.model_ramses import InstantBarotropic
    >>> cfg.set_cooling_mode(InstantBarotropic(rho0=1e-13, gamma0=1.4, cs0=0.2))
)==")
            .def(
                "set_riemann_solver",
                [](TConfig &self, RiemannSolverMode mode) {
                    self.set_riemann_solver(mode);
                },
                py::arg("mode"),
                R"==(
    Set the gas Riemann solver.

    Parameters
    ----------
    mode : RiemannSolverMode
        One of ``Rusanov``, ``HLL`` (the default), ``HLLC_PVRS``, ``HLLC_Davis`` or
        ``HLLC_RAMSES``, see
        :py:class:`RiemannSolverMode`.

    Usage
    -----
    >>> from shamrock.model_ramses import HLLC_PVRS
    >>> cfg.set_riemann_solver(HLLC_PVRS)

    or equivalently

    >>> from shamrock.model_ramses import RiemannSolverMode
    >>> cfg.set_riemann_solver(RiemannSolverMode.HLLC_PVRS)
)==")
            .def(
                "set_riemann_solver_hll",
                [](TConfig &self) {
                    warn_deprecated_riemann_setter("set_riemann_solver_hll", "HLL");
                    self.set_riemann_solver(HLL);
                },
                R"==(
    Set the HLL Riemann solver.

    .. deprecated::
        Use ``cfg.set_riemann_solver(HLL)`` instead (see :py:meth:`set_riemann_solver`).
)==")
            .def(
                "set_riemann_solver_hllc_pvrs",
                [](TConfig &self) {
                    warn_deprecated_riemann_setter("set_riemann_solver_hllc_pvrs", "HLLC_PVRS");
                    self.set_riemann_solver(HLLC_PVRS);
                },
                R"==(
    Set the HLLC_PVRS Riemann solver.

    .. deprecated::
        Use ``cfg.set_riemann_solver(HLLC_PVRS)`` instead (see :py:meth:`set_riemann_solver`).
)==")
            .def(
                "set_riemann_solver_hllc",
                [](TConfig & /*self*/) {
                    const std::string msg
                        = ".set_riemann_solver_hllc() has been removed, as several HLLC variants "
                          "are now available. Select one explicitly:\n"
                          "    -> .set_riemann_solver(HLLC_PVRS) : the previous behaviour of "
                          ".set_riemann_solver_hllc()\n"
                          "    -> .set_riemann_solver(HLLC_Davis)\n"
                          "with `from shamrock.model_ramses import HLLC_PVRS, HLLC_Davis`";
                    ON_RANK_0(shamcomm::logs::err_ln("Ramses", msg));
                    shambase::throw_with_loc<std::runtime_error>(msg);
                },
                R"==(
    Removed, raises an error.

    It was replaced by ``cfg.set_riemann_solver(HLLC_PVRS)`` (same solver as before) to lift the
    ambiguity on the HLLC variant; see also ``cfg.set_riemann_solver(HLLC_Davis)`` and
    :py:meth:`set_riemann_solver`.
)==")
            .def(
                "set_riemann_solver_hllc_davis",
                [](TConfig &self) {
                    warn_deprecated_riemann_setter("set_riemann_solver_hllc_davis", "HLLC_Davis");
                    self.set_riemann_solver(HLLC_Davis);
                },
                R"==(
    Set the HLLC_Davis Riemann solver.

    .. deprecated::
        Use ``cfg.set_riemann_solver(HLLC_Davis)`` instead (see :py:meth:`set_riemann_solver`).
)==")
            .def(
                "set_riemann_solver_rusanov",
                [](TConfig &self) {
                    warn_deprecated_riemann_setter("set_riemann_solver_rusanov", "Rusanov");
                    self.set_riemann_solver(Rusanov);
                },
                R"==(
    Set the Rusanov Riemann solver.

    .. deprecated::
        Use ``cfg.set_riemann_solver(Rusanov)`` instead (see :py:meth:`set_riemann_solver`).
)==")
            .def(
                "set_slope_lim_none",
                [](TConfig &self) {
                    self.slope_config = None;
                })
            .def(
                "set_slope_lim_vanleer_f",
                [](TConfig &self) {
                    self.slope_config = VanLeer_f;
                })
            .def(
                "set_slope_lim_vanleer_std",
                [](TConfig &self) {
                    self.slope_config = VanLeer_std;
                })
            .def(
                "set_slope_lim_vanleer_sym",
                [](TConfig &self) {
                    self.slope_config = VanLeer_sym;
                })
            .def(
                "set_slope_lim_minmod",
                [](TConfig &self) {
                    self.slope_config = Minmod;
                })
            .def(
                "set_scheduler_config",
                [](TConfig &self, u64 split_crit, u64 merge_crit) {
                    self.scheduler_conf.split_load_value = split_crit;
                    self.scheduler_conf.merge_load_value = merge_crit;
                },
                py::kw_only(),
                py::arg("split_load_value"),
                py::arg("merge_load_value"))
            .def(
                "set_face_time_interpolation",
                [](TConfig &self, bool face_time_interpolate) {
                    self.face_half_time_interpolation = face_time_interpolate;
                })
            .def(
                "set_boundary_condition",
                [](TConfig &self, const std::string &axis, const std::string &bc_type) {
                    BCConfig::GhostType ghost_type;
                    if (bc_type == "periodic") {
                        ghost_type = BCConfig::GhostType::Periodic;
                    } else if (bc_type == "reflective") {
                        ghost_type = BCConfig::GhostType::Reflective;
                    } else if (bc_type == "outflow") {
                        ghost_type = BCConfig::GhostType::Outflow;
                    } else {
                        throw std::invalid_argument(
                            "Unsupported boundary condition type: " + bc_type);
                    }

                    if (axis == "x") {
                        self.bc_config.set_x(ghost_type);
                    } else if (axis == "y") {
                        self.bc_config.set_y(ghost_type);
                    } else if (axis == "z") {
                        self.bc_config.set_z(ghost_type);
                    } else {
                        throw std::invalid_argument("Unsupported axis: " + axis);
                    }
                },
                py::arg("axis"),
                py::arg("bc_type"))
            .def(
                "set_dust_mode_dhll",
                [](TConfig &self, u32 ndust) {
                    self.dust_config = {DHLL, ndust};
                })
            .def(
                "set_dust_mode_hb",
                [](TConfig &self, u32 ndust) {
                    self.dust_config = {HB, ndust};
                })
            .def(
                "set_dust_mode_none",
                [](TConfig &self) {
                    self.dust_config = {NoDust, 0};
                })
            .def(
                "set_alpha_values",
                [](TConfig &self, f32 alpha_values) {
                    return self.set_alphas_static(alpha_values);
                })
            .def(
                "set_drag_mode_no_drag",
                [](TConfig &self) {
                    self.drag_config.drag_solver_config        = NoDrag;
                    self.drag_config.enable_frictional_heating = false;
                })
            .def(
                "set_drag_mode_irk1",
                [](TConfig &self, bool frictional_status) {
                    self.drag_config.drag_solver_config        = IRK1;
                    self.drag_config.enable_frictional_heating = frictional_status;
                })
            .def(
                "set_drag_mode_irk2",
                [](TConfig &self, bool frictional_status) {
                    self.drag_config.drag_solver_config        = IRK2;
                    self.drag_config.enable_frictional_heating = frictional_status;
                })
            .def(
                "set_drag_mode_expo",
                [](TConfig &self, bool frictional_status) {
                    self.drag_config.drag_solver_config        = EXPO;
                    self.drag_config.enable_frictional_heating = frictional_status;
                })
            .def(
                "set_amr_mode_none",
                [](TConfig &self) {
                    self.amr_mode.clear_refine_crits();
                })
            .def(
                "set_amr_mode_density_based",
                [](TConfig &self, Tscal crit_mass) {
                    self.amr_mode.clear_refine_crits();
                    self.amr_mode.add_refine_crit(AMRCrit_Density{crit_mass});
                },
                py::kw_only(),
                py::arg("crit_mass"))
            .def(
                "set_amr_mode_pseudo_gradient_based",
                [](TConfig &self, Tscal error_min, Tscal error_max) {
                    self.amr_mode.clear_refine_crits();
                    self.amr_mode.add_refine_crit(AMRCrit_PseudoGradient{error_min, error_max});
                },
                py::kw_only(),
                py::arg("error_min"),
                py::arg("error_max"))
            .def(
                "set_amr_mode_jeans_length_based",
                [](TConfig &self, u32 N_jeans) {
                    self.amr_mode.clear_refine_crits();
                    self.amr_mode.add_refine_crit(AMRCrit_JeansLength{N_jeans});
                },
                py::kw_only(),
                py::arg("N_jeans"),
                R"==(
    Refine the blocks where the Jeans length is resolved by less than ``N_jeans`` cells.

    A block is refined if one of its cells has :math:`N_J \Delta x > \lambda_J =
    \sqrt{\pi c_s^2 / (G \rho)}`, with the sound speed of the equation of state (of the
    barotrope with the ``InstantBarotropic`` cooling mode) and the gravitational constant of the unit
    system (``cfg.set_units``). It is derefined if the cells twice larger would still resolve the
    Jeans length by more than :math:`\sqrt{2} N_J` cells.

    Only implemented in the new AMR (``cfg.set_amr_mode_old(False)``).
)==")
            .def(
                "set_amr_mode_shear_based",
                [](TConfig &self, Tscal threshold) {
                    self.amr_mode.clear_refine_crits();
                    self.amr_mode.add_refine_crit(AMRCrit_Shear{threshold});
                },
                py::kw_only(),
                py::arg("Threshold"))
            .def(
                "set_amr_mode_old",
                [](TConfig &self, bool use_old_amr) {
                    self.amr_mode.old_amr = use_old_amr;
                })
            .def(
                "set_first_order_interpolation_mode",
                [](TConfig &self) {
                    self.amr_interp_mode = FIRST_ORDER;
                })
            .def(
                "set_second_order_interpolation_mode",
                [](TConfig &self) {
                    self.amr_interp_mode = SECOND_ORDER;
                })
            .def(
                "set_gravity_mode_no_gravity",
                [](TConfig &self) {
                    self.gravity_config.gravity_mode = NoGravity;
                })
            .def(
                "set_gravity_mode_cg",
                [](TConfig &self) {
                    self.gravity_config.gravity_mode = CG;
                },
                R"==(
    Enable self-gravity, with the Jacobi preconditioned conjugate gradient Poisson solver.

    Self-gravity is applied as an external force and requires the trapezoidal coupling
    (``cfg.set_ext_force_coupling(ExtForceCoupling.Trapezoidal)``). The gravitational constant
    is the one of the unit system (``cfg.set_units``).
)==")
            .def(
                "set_gravity_mode_pcg",
                [](TConfig &self) {
                    self.gravity_config.gravity_mode = PCG;
                })
            .def(
                "set_gravity_mode_bicgstab",
                [](TConfig &self) {
                    self.gravity_config.gravity_mode = BICGSTAB;
                },
                R"==(
    Enable self-gravity, with the BiCGSTAB Poisson solver.

    Self-gravity is applied as an external force and requires the trapezoidal coupling
    (``cfg.set_ext_force_coupling(ExtForceCoupling.Trapezoidal)``). The gravitational constant
    is the one of the unit system (``cfg.set_units``).
)==")
            .def(
                "set_units",
                &TConfig::set_units,
                py::arg("units"),
                R"==(
    Set the unit system of the simulation (SI if not set).

    It sets the gravitational constant used by self-gravity.
)==")
            .def(
                "set_self_gravity_Niter_max",
                [](TConfig &self, u32 Niter) {
                    self.gravity_config.Niter_max = Niter;
                },
                py::arg("Niter"),
                R"==(
    Set the maximum number of iterations of the self-gravity Poisson solver.
)==")
            .def(
                "set_self_gravity_tol",
                [](TConfig &self, Tscal tol) {
                    self.gravity_config.tol = tol;
                },
                py::arg("tol"),
                R"==(
    Set the convergence tolerance of the self-gravity Poisson solver.

    The solver stops when the L2 norm of the residual is below tol relative to the
    one of the right-hand side.
)==")
            .def(
                "set_self_gravity_in_predictor",
                [](TConfig &self, bool enable) {
                    self.gravity_config.predictor = enable;
                },
                py::arg("enable"),
                R"==(
    Add the self-gravity acceleration to the half time step prediction of the face states.

    With MUSCL-Hancock (``set_face_time_interpolation(True)``), the face velocities are predicted
    at the half time step with :math:`\partial_t \mathbf{v} = -(\mathbf{v}\cdot\nabla)\mathbf{v}
    - \nabla P / \rho`. With ``enable=True``, :math:`\mathbf{g}^n = -\nabla\phi^n` is added, as
    RAMSES does (``ctoprim``: :math:`\mathbf{v} + \mathbf{g}\,\Delta t/2`), so that the mass fluxes
    include the acceleration of the first half step. :math:`\phi^n` is the potential solved at
    the end of the previous step (no additional Poisson solve). Default: False.
)==")
            .def(
                "set_self_gravity_happy_breakdown_tol",
                [](TConfig &self, Tscal tol) {
                    self.gravity_config.tol_hp_bk = tol;
                },
                py::arg("tol"),
                R"==(
    Set the tolerance of the BiCGSTAB lucky breakdown test.

    BiCGSTAB restarts (shadow residual and search direction reset to the residual)
    when |<r_k, r'_0>| < tol |r_k| |r'_0|.
)==")
            .def(
                "add_ext_force_constant_gravity",
                [](TConfig &self, Tvec g) {
                    self.ext_force_config.add_constant_gravity(g);
                },
                py::arg("g"))
            .def(
                "add_ext_force_point_mass_gravity",
                [](TConfig &self, Tscal mass, Tvec pos, Tscal epsilon_soft) {
                    self.ext_force_config.add_point_mass_gravity(mass, pos, epsilon_soft);
                },
                py::arg("mass"),
                py::arg("pos"),
                py::arg("epsilon_soft"),
                R"==(
                Add the gravity of a fixed point mass to the external forces:
                a = -G M (r - pos) / (|r - pos|^2 + epsilon_soft^2)^{3/2}, with G from the unit system.
                epsilon_soft must be > 0.
                )==")
            .def(
                "add_ext_force_vertical_disc_potential",
                [](TConfig &self, Tscal central_mass, Tscal R0) {
                    self.ext_force_config.add_vertical_disc_potential(central_mass, R0);
                },
                py::arg("central_mass"),
                py::arg("R0"),
                R"==(
                Add the thin disc vertical gravity of a central mass at cylindrical radius R0
                (same force as the SPH solver's add_ext_force_vertical_disc_potential):
                a_z = -G M z / (R0^2 sqrt(R0^2 + z^2)) ~ -Omega_K^2 z for z << R0,
                with G from the unit system. R0 must be > 0.
                )==")
            .def(
                "set_ext_force_coupling",
                [](TConfig &self, ExtForceCoupling mode) {
                    self.ext_force_config.set_coupling(mode);
                },
                py::arg("mode"),
                R"==(
    Set the time quadrature coupling the external forces to the solver.

    Parameters
    ----------
    mode : ExtForceCoupling
        Either ``ExtForceCoupling.Midpoint`` (the default) or ``ExtForceCoupling.Trapezoidal``,
        as obtained from ``from shamrock.model_ramses import ExtForceCoupling``.
)==")
            .def("set_npscal_gas", [](TConfig &self, u32 npscal_gas) {
                self.npscal_gas_config.npscal_gas = npscal_gas;
            });

        std::string sod_tube_analysis_name = name_model + "_AnalysisSodTube";
        py::class_<TAnalysisSodTube>(m, sod_tube_analysis_name.c_str())
            .def("compute_L2_dist", [](TAnalysisSodTube &self) -> std::tuple<Tscal, Tvec, Tscal> {
                auto ret = self.compute_L2_dist();
                return {ret.rho, ret.v, ret.P};
            });

        py::class_<T>(m, name_model.c_str())
            .def("init", &T::init)
            .def("init_scheduler", &T::init_scheduler)
            .def("make_base_grid", &T::make_base_grid)
            .def("dump_vtk", &T::dump_vtk)
            .def("dump", &T::dump)
            .def("load_from_dump", &T::load_from_dump)
            .def("evolve_once_override_time", &T::evolve_once_time_expl)
            .def("evolve_once", &T::evolve_once)
            .def(
                "evolve_until",
                [](T &self, f64 target_time, i32 niter_max) {
                    return self.evolve_until(target_time, niter_max);
                },
                py::arg("target_time"),
                py::kw_only(),
                py::arg("niter_max") = -1)
            .def("timestep", &T::timestep)
            .def("solver_logs_last_rate", &T::solver_logs_last_rate)
            .def("solver_logs_last_obj_count", &T::solver_logs_last_obj_count)
            .def(
                "solver_logs_last_system_metrics",
                [](T &self) {
                    auto system_metrics = self.solver.solve_logs.get_last_system_metrics();
                    py::dict ret;
                    ret["duration"] = system_metrics.wall_time;
                    if (system_metrics.rank_energy_consummed.has_value()) {
                        ret["rank_energy_consummed"] = system_metrics.rank_energy_consummed.value();
                    }
                    if (system_metrics.gpu_energy_consummed.has_value()) {
                        ret["gpu_energy_consummed"] = system_metrics.gpu_energy_consummed.value();
                    }
                    if (system_metrics.cpu_energy_consummed.has_value()) {
                        ret["cpu_energy_consummed"] = system_metrics.cpu_energy_consummed.value();
                    }
                    if (system_metrics.dram_energy_consummed.has_value()) {
                        ret["dram_energy_consummed"] = system_metrics.dram_energy_consummed.value();
                    }
                    return ret;
                })
            .def(
                "set_field_value_lambda_f64",
                [](T &self,
                   std::string field_name,
                   const std::function<f64(Tvec, Tvec)> pos_to_val,
                   const i32 offset) {
                    return self.template set_field_value_lambda<f64>(
                        field_name, pos_to_val, offset);
                },
                py::arg("field_name"),
                py::arg("pos_to_val"),
                py::arg("offset") = 0)
            .def(
                "set_field_value_lambda_f64_3",
                [](T &self,
                   std::string field_name,
                   const std::function<f64_3(Tvec, Tvec)> pos_to_val,
                   const i32 offset) {
                    return self.template set_field_value_lambda<f64_3>(
                        field_name, pos_to_val, offset);
                },
                py::arg("field_name"),
                py::arg("pos_to_val"),
                py::arg("offset") = 0)
            .def(
                "gen_default_config",
                [](T &self) -> TConfig {
                    return TConfig();
                })
            .def(
                "set_solver_config",
                [](T &self, TConfig cfg) {
                    if (self.ctx.is_scheduler_initialized()) {
                        shambase::throw_with_loc<std::runtime_error>(
                            "Cannot change solver config after scheduler is initialized");
                    }
                    cfg.check_config();
                    self.solver.solver_config = cfg;
                })
            .def(
                "get_cell_coords",
                [](T &self, std::pair<TgridVec, TgridVec> block_coord, u32 cell_local_id) {
                    return self.get_cell_coords(block_coord, cell_local_id);
                })
            .def(
                "make_analysis_sodtube",
                [](T &self,
                   shamphys::SodTube sod,
                   Tvec direction,
                   Tscal time_val,
                   Tscal x_ref,
                   Tscal x_min,
                   Tscal x_max) {
                    return std::make_unique<TAnalysisSodTube>(
                        self.ctx,
                        self.solver.solver_config,
                        self.solver.storage,
                        sod,
                        direction,
                        time_val,
                        x_ref,
                        x_min,
                        x_max);
                })
            .def(
                "add_timestep_callback",
                [](T &self,
                   std::optional<std::function<void(void)>> step_begin_callback,
                   std::optional<std::function<void(void)>> step_end_callback) {
                    self.solver.timestep_callbacks.push_back(
                        {std::move(step_begin_callback), std::move(step_end_callback)});
                },
                py::kw_only(),
                py::arg("step_begin") = std::nullopt,
                py::arg("step_end")   = std::nullopt)
            .def(
                "get_solver_tex",
                [](T &self) {
                    return shambase::get_check_ref(self.solver.storage.solver_sequence).get_tex();
                })
            .def(
                "get_solver_dot_graph",
                [](T &self) {
                    return shambase::get_check_ref(self.solver.storage.solver_sequence)
                        .get_dot_graph();
                })
            .def(
                "get_bibliography",
                [](T &self) {
                    return shammodels::common::get_solver_citations(
                        self.solver.storage.solver_graph);
                },
                R"==(
    Papers implemented by the nodes of the solver graph, starting with the Shamrock paper,
    as a ``CitationUses``. ``print`` shows one line per citation key with the citing nodes.
)==")
            .def(
                "render_slice",
                [](T &self, std::string name, std::string field_type, std::vector<Tvec> positions)
                    -> std::variant<std::vector<f64>, std::vector<f64_3>> {
                    if (field_type == "f64") {
                        ramses::modules::GridRender<Tvec, TgridVec, f64> render(
                            self.ctx, self.solver.solver_config, self.solver.storage);
                        return render.compute_slice(name, positions).copy_to_stdvec();
                    }

                    if (field_type == "f64_3") {
                        ramses::modules::GridRender<Tvec, TgridVec, f64_3> render(
                            self.ctx, self.solver.solver_config, self.solver.storage);
                        return render.compute_slice(name, positions).copy_to_stdvec();
                    }

                    throw shambase::make_except_with_loc<std::runtime_error>("unknown field type");
                })
            .def(
                "get_time",
                [](T &self) {
                    return self.solver.get_time();
                })
            .def(
                "get_dt",
                [](T &self) {
                    return self.solver.get_dt();
                })
            .def(
                "set_time",
                [](T &self, Tscal t) {
                    return self.solver.set_time(t);
                })
            .def("set_next_dt", [](T &self, Tscal dt) {
                return self.solver.set_next_dt(dt);
            });
    }
} // namespace shammodels::basegodunov

ON_PYTHON_INIT {
    auto &m = root_module;

    py::module mramses = m.def_submodule("model_ramses", "Shamrock Ramses solver");

    std::string base_name = "RamsesModel";
    using namespace shammodels::basegodunov;

    py::enum_<ExtForceCoupling>(
        mramses,
        "ExtForceCoupling",
        R"==(
    Time quadrature used to couple the external forces source term to the solver.
    Both modes are second order in time, and give the same momentum update for a constant
    acceleration.

    Usage
    -----
    >>> from shamrock.model_ramses import ExtForceCoupling
    >>> cfg.set_ext_force_coupling(ExtForceCoupling.Trapezoidal)
)==")
        .value(
            "Midpoint",
            ExtForceCoupling::Midpoint,
            R"==(
    Explicit midpoint rule. This is the default.

    The forces are evaluated once, at :math:`t^{n+1/2}`, from the time centered state (e.g.
    :math:`\rho^{n+1/2} = \rho^n + \frac{\Delta t}{2} \partial_t \rho`, and the momentum for a
    velocity dependent force), and applied over the whole time step.
)==")
        .value(
            "Trapezoidal",
            ExtForceCoupling::Trapezoidal,
            R"==(
    Trapezoidal rule (time centred source term, as in RAMSES).

    The forces are evaluated at :math:`t^n` and :math:`t^{n+1}`, each with the state at the same
    time, and the average of the two source terms is applied over the whole time step:
    :math:`\Delta (\rho \mathbf{v}) = \Delta t \, \frac{1}{2}
    (\rho^n \mathbf{a}^n + \rho^{n+1} \mathbf{a}^{n+1})`.
    A force evaluated at :math:`t^{n+1}` may only depend on the density there (e.g.
    self-gravity), since it is known before the kick.
)==");

    py::enum_<RiemannSolverMode>(
        mramses,
        "RiemannSolverMode",
        R"==(
    Gas Riemann solver of the Ramses solver, to be given to ``cfg.set_riemann_solver``.

    The values are also exported in ``shamrock.model_ramses`` directly.

    Usage
    -----
    >>> from shamrock.model_ramses import HLLC_PVRS
    >>> cfg.set_riemann_solver(HLLC_PVRS)
)==")
        .value(
            "Rusanov",
            RiemannSolverMode::Rusanov,
            R"==(
    Rusanov (local Lax-Friedrichs) flux.
)==")
        .value(
            "HLL",
            RiemannSolverMode::HLL,
            R"==(
    Harten-Lax-van Leer flux. This is the default.
)==")
        .value(
            "HLLC_PVRS",
            RiemannSolverMode::HLLC_PVRS,
            R"==(
    HLLC flux, with wave speeds estimated from the primitive variable Riemann solver (PVRS) star
    pressure, following Toro (Riemann Solvers and Numerical Methods for Fluid Dynamics,
    chapter 10).
)==")
        .value(
            "HLLC_Davis",
            RiemannSolverMode::HLLC_Davis,
            R"==(
    HLLC flux, using the Davis (1988) wave speed estimate
    :math:`s_l = \min(v_l - c_l, v_r - c_r)`, :math:`s_r = \max(v_l + c_l, v_r + c_r)`.
)==")
        .value(
            "HLLC_RAMSES",
            RiemannSolverMode::HLLC_RAMSES,
            R"==(
    HLLC flux, using the wave speed estimate of the RAMSES code (``riemann_hllc`` in
    ``hydro/godunov_utils.f90``)
    :math:`s_l = \min(v_l, v_r) - \max(c_l, c_r)`, :math:`s_r = \max(v_l, v_r) + \max(c_l, c_r)`,
    so that the flux matches the ``hllc`` solver of RAMSES.
)==")
        .export_values();

    using Cooling = CoolingConfig<f64_3>;
    using Tscal   = f64;

    py::class_<typename Cooling::None>(
        mramses,
        "NoCooling",
        R"==(
    No cooling, to be given to ``cfg.set_cooling_mode``.

    Usage
    -----
    >>> from shamrock.model_ramses import NoCooling
    >>> cfg.set_cooling_mode(NoCooling())
)==")
        .def(py::init<>())
        .def("__repr__", [](const typename Cooling::None &) {
            return std::string("NoCooling()");
        });

    py::class_<typename Cooling::InstantBarotropic>(
        mramses,
        "InstantBarotropic",
        R"==(
    Instantaneous barotropic cooling (RAMSES-like), to be given to ``cfg.set_cooling_mode``.

    At the end of each timestep, before the CFL condition, the internal energy of every cell is
    overwritten by :math:`P_{\rm baro}(\rho) / (\gamma - 1)`, with :math:`\gamma` the
    adiabatic index of the equation of state and
    :math:`P_{\rm baro}(\rho) = c_{s,0}^2 \rho (1 + (\rho / \rho_0)^{\gamma_0 - 1})`.

    Parameters
    ----------
    rho0 : float
        Density of the isothermal to adiabatic transition of the barotrope (> 0)
    gamma0 : float
        Adiabatic index of the barotrope above ``rho0``
    cs0 : float
        Isothermal sound speed of the barotrope below ``rho0`` (> 0)

    Usage
    -----
    >>> from shamrock.model_ramses import InstantBarotropic
    >>> cfg.set_cooling_mode(InstantBarotropic(rho0=1e-13, gamma0=1.4, cs0=0.2))
)==")
        .def(
            py::init([](Tscal rho0, Tscal gamma0, Tscal cs0) {
                return typename Cooling::InstantBarotropic{rho0, cs0, gamma0};
            }),
            py::kw_only(),
            py::arg("rho0"),
            py::arg("gamma0"),
            py::arg("cs0"))
        .def_readwrite("rho0", &Cooling::InstantBarotropic::rho0)
        .def_readwrite("gamma0", &Cooling::InstantBarotropic::gamma0)
        .def_readwrite("cs0", &Cooling::InstantBarotropic::cs0)
        .def("__repr__", [](const typename Cooling::InstantBarotropic &self) {
            return sham::format(
                "InstantBarotropic(rho0={}, gamma0={}, cs0={})", self.rho0, self.gamma0, self.cs0);
        });

    add_instance<f64_3, i64_3>(
        mramses, base_name + "_f64_3_i64_3_SolverConfig", base_name + "_f64_3_i64_3_Model");

    using VariantAMRGodunovBind = std::variant<std::unique_ptr<Model<f64_3, i64_3>>>;

    m.def(
        "get_Model_Ramses",
        [](ShamrockCtx &ctx,
           std::string vector_type,
           std::string grid_repr) -> VariantAMRGodunovBind {
            VariantAMRGodunovBind ret;

            if (vector_type == "f64_3" && grid_repr == "i64_3") {
                ret = std::make_unique<Model<f64_3, i64_3>>(ctx);
            } else {
                throw shambase::make_except_with_loc<std::invalid_argument>(
                    "unknown combination of representation and grid_repr");
            }

            return ret;
        },
        py::kw_only(),
        py::arg("context"),
        py::arg("vector_type"),
        py::arg("grid_repr"));
}
