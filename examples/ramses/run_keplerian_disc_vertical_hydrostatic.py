"""
Vertical hydrostatic equilibrium of a Keplerian disc with the RAMSES solver
===========================================================================

Example and check of the vertical disc potential external force of the RAMSES solver
(``cfg.add_ext_force_vertical_disc_potential``): a local vertically stratified box of a Keplerian disc,
initially at rest in hydrostatic equilibrium, must stay at rest.

The vertical acceleration of a central mass :math:`M` at cylindrical radius :math:`R_0` is

.. math::
    a_z = -\\frac{G M z}{R_0^2 \\sqrt{R_0^2 + z^2}} = -\\frac{d \\Phi}{d z},
    \\quad \\Phi = \\frac{G M}{R_0^2} \\sqrt{R_0^2 + z^2}

so that the isothermal hydrostatic equilibrium :math:`P = c_s^2 \\rho` is

.. math::
    \\rho(z) = \\rho_0 \\exp\\left(-\\frac{\\Phi(z) - \\Phi(0)}{c_s^2}\\right)
    \\simeq \\rho_0 \\exp\\left(-\\frac{z^2}{2 H^2}\\right), \\quad H = \\frac{c_s}{\\Omega_K}

which is the Gaussian profile of a thin disc (:math:`z \\ll R_0`). The gas uses an adiabatic
equation of state, with the internal energy set to give :math:`P = c_s^2 \\rho` initially. The
profile is then also convectively stable.

The box spans :math:`-4 H \\leq z \\leq 4 H` around the midplane: the Ramses base grid starts at
the origin of the integer coordinates, so the physical coordinates are shifted with
``cfg.set_grid_coord_offset``.

After one orbit, the density must stay close to the initial Gaussian profile and the velocity
must stay small compared to the sound speed.
"""

# sphinx_gallery_multi_image = "single"

# %%
# Imports
# ^^^^^^^

import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

import shamrock

# If we use the shamrock executable to run this script instead of the python interpreter,
# we should not initialize the system as the shamrock executable needs to handle specific MPI logic
if not shamrock.sys.is_initialized():
    shamrock.change_loglevel(1)
    shamrock.sys.init("0:0")

# %%
# Parameters
# ^^^^^^^^^^
# Same disc parameters as the SPH dusty settling test (code units: au, year, solar mass)

si = shamrock.UnitSystem()
sicte = shamrock.Constants(si)
codeu = shamrock.UnitSystem(
    unit_time=3600 * 24 * 365,
    unit_length=sicte.au(),
    unit_mass=sicte.sol_mass(),
)
ucte = shamrock.Constants(codeu)
G = ucte.G()

rho0 = 1e-6  # midplane density
central_mass = 1.0  # central mass
R0 = 1.0  # cylindrical radius of the box
H_r_0 = 0.05  # disc aspect ratio
gamma = 1.4  # adiabatic index
box_H_count = 8  # vertical box size in number of H (from -4 H to 4 H)

# resolution, in blocks of AMRBlock::Nside = 2 cells per side
# A cubic box keeps the patch decomposition efficient (a thin column of blocks gives one patch
# per block).
sz = 2
nblock_x = 32
nblock_y = 32
nblock_z = 32  # 64 cells in 8 H: 8 cells per H

t_orb_count = 1.0  # duration of the run, in orbits at R0 (~6 dynamical times 1 / Omega_K)

# tolerances of the test
# The Godunov scheme is not well balanced: the discrete equilibrium differs from the continuous
# one at the truncation error level, and the gas slowly settles towards it (about 0.7 % of density
# deviation and |v_z| ~ 0.05 cs after one orbit at this resolution). A wrong force (sign, factor of
# 2, wrong G) gives |v_z| ~ cs after one dynamical time.
tol_rho = 2e-2  # max relative density deviation in |z| < 2 H
tol_mach = 1e-1  # max |v_z| / cs in |z| < 2 H

sim_folder = "_to_trash/ramses_keplerian_disc_vertical_hydrostatic/"

# %%
# Derived quantities

omega_k = np.sqrt(G * central_mass / R0**3)
t_orb = 2 * np.pi / omega_k
H = H_r_0 * R0
cs = H * omega_k

nx, ny, nz = sz * nblock_x, sz * nblock_y, sz * nblock_z
Lz = box_H_count * H
dz = Lz / nz
Lx, Ly = nx * dz, ny * dz


if shamrock.sys.world_rank() == 0:
    os.makedirs(sim_folder, exist_ok=True)
    print(f"H = {H}, cs = {cs}, t_orb = {t_orb}, box = {Lx} x {Ly} x {Lz}, dz = {dz}")


def phi(z):
    return G * central_mass / R0**2 * np.sqrt(R0**2 + z**2)


def rho_eq(z):
    return rho0 * np.exp(-(phi(z) - phi(0.0)) / cs**2)


# %%
# Setup the solver
# ^^^^^^^^^^^^^^^^

ctx = shamrock.Context()
ctx.pdata_layout_new()

model = shamrock.get_Model_Ramses(context=ctx, vector_type="f64_3", grid_repr="i64_3")

cfg = model.gen_default_config()
cfg.set_units(codeu)
cfg.set_scale_factor(dz)
cfg.set_grid_coord_offset((0.0, 0.0, -Lz / 2))  # z in [-Lz/2, Lz/2]
cfg.set_eos_gamma(gamma)
cfg.set_slope_lim_vanleer_sym()
cfg.set_face_time_interpolation(True)
cfg.add_ext_force_vertical_disc_potential(central_mass=central_mass, R0=R0)
cfg.set_boundary_condition("x", "periodic")
cfg.set_boundary_condition("y", "periodic")
cfg.set_boundary_condition("z", "reflective")
model.set_solver_config(cfg)

model.init_scheduler(int(1e7), 1)
model.make_base_grid((0, 0, 0), (sz, sz, sz), (nblock_x, nblock_y, nblock_z))

# %%
# Initial conditions
# ^^^^^^^^^^^^^^^^^^
# Isothermal hydrostatic equilibrium evaluated at the cell centers, at rest


def cell_z(rmin, rmax):
    return 0.5 * (rmin[2] + rmax[2])


def rho_map(rmin, rmax):
    return rho_eq(cell_z(rmin, rmax))


def rhoetot_map(rmin, rmax):
    return cs**2 * rho_eq(cell_z(rmin, rmax)) / (gamma - 1.0)


model.set_field_value_lambda_f64("rho", rho_map)
model.set_field_value_lambda_f64_3("rhovel", lambda rmin, rmax: (0.0, 0.0, 0.0))
model.set_field_value_lambda_f64("rhoetot", rhoetot_map)

# %%
# Slice rendering utilities
# ^^^^^^^^^^^^^^^^^^^^^^^^^
# x-z slice through the middle of the box in y

n_render_x, n_render_z = 256, 256
x_vals = np.linspace(0, Lx, n_render_x, endpoint=False) + 0.5 * Lx / n_render_x
z_vals = np.linspace(-Lz / 2, Lz / 2, n_render_z, endpoint=False) + 0.5 * Lz / n_render_z
x_grid, z_grid = np.meshgrid(x_vals, z_vals, indexing="ij")
positions = [(x, Ly / 2, z) for x, z in zip(x_grid.ravel(), z_grid.ravel())]


def get_cell_data():
    """z of the cell centers, density and vertical velocity of all the cells (on rank 0)"""
    data = ctx.collect_data()
    if shamrock.sys.world_rank() != 0:
        return None, None, None
    block_size = len(data["rho"]) // len(data["cell_min"])
    z = np.array(
        [
            0.5 * (rmin[2] + rmax[2])
            for cmin, cmax in zip(data["cell_min"], data["cell_max"])
            for rmin, rmax in (
                model.get_cell_coords((tuple(map(int, cmin)), tuple(map(int, cmax))), lid)
                for lid in range(block_size)
            )
        ]
    )
    rho = np.array(data["rho"])
    vz = np.array(data["rhovel"])[:, 2] / rho
    return z, rho, vz


def render_slices():
    rho = np.array(model.render_slice("rho", "f64", positions)).reshape(n_render_x, n_render_z)
    rhov = np.array(model.render_slice("rhovel", "f64_3", positions)).reshape(
        n_render_x, n_render_z, 3
    )
    return rho, rhov[..., 2] / rho


# %%
# Run
# ^^^

rho_init, vz_init = render_slices()

t_end = t_orb_count * t_orb
model.evolve_until(t_end)

rho_end, vz_end = render_slices()
z_cell, rho_cell_end, vz_cell_end = get_cell_data()

# %%
# Plots
# ^^^^^
# Density and vertical velocity slices at the end of the run, and the horizontally averaged
# vertical profiles compared to the equilibrium


def plot_slice(ax, arr, title, label, cmap, norm=None):
    res = ax.imshow(
        arr.T,
        cmap=matplotlib.colormaps[cmap],
        origin="lower",
        extent=[0, Lx / H, -Lz / (2 * H), Lz / (2 * H)],
        aspect="equal",
        norm=norm,
    )
    ax.set_xlabel("x / H")
    ax.set_ylabel("z / H")
    ax.set_title(title)
    cbar = plt.colorbar(res, ax=ax)
    cbar.set_label(label)


if shamrock.sys.world_rank() == 0:
    vz_lim = max(float(np.max(np.abs(vz_end / cs))), 1e-12)

    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    plot_slice(
        axs[0],
        rho_end,
        rf"density, $t = {t_orb_count:g}\,t_{{\rm orb}}$",
        r"$\rho$ [code unit]",
        "viridis",
        norm=matplotlib.colors.LogNorm(),
    )
    plot_slice(
        axs[1],
        vz_end / cs,
        rf"vertical velocity, $t = {t_orb_count:g}\,t_{{\rm orb}}$",
        r"$v_z / c_s$",
        "RdBu_r",
        norm=matplotlib.colors.Normalize(vmin=-vz_lim, vmax=vz_lim),
    )
    fig.tight_layout()
    fig.savefig(os.path.join(sim_folder, "slices.png"), dpi=150)

    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].semilogy(z_vals / H, rho_eq(z_vals), "k--", label="equilibrium")
    axs[0].semilogy(z_vals / H, np.mean(rho_init, axis=0), label="t = 0")
    axs[0].semilogy(z_vals / H, np.mean(rho_end, axis=0), label=rf"t = {t_orb_count:g} t_orb")
    axs[0].set_xlabel("z / H")
    axs[0].set_ylabel(r"$\rho$ [code unit]")
    axs[0].legend()
    axs[1].plot(z_vals / H, np.mean(vz_end, axis=0) / cs)
    axs[1].set_xlabel("z / H")
    axs[1].set_ylabel(r"$v_z / c_s$")
    fig.tight_layout()
    fig.savefig(os.path.join(sim_folder, "profiles.png"), dpi=150)

    plt.show()

# %%
# Checks
# ^^^^^^
# The equilibrium must hold in the bulk of the disc (the reflective boundaries at
# :math:`z = \pm 4 H` are not exactly in equilibrium): the density of each cell must stay close to its
# initial value (the equilibrium at the cell center), and the gas must stay at rest.

if shamrock.sys.world_rank() == 0:
    rho_cell_init = rho_eq(z_cell)
    in_bulk = np.abs(z_cell) < 2 * H

    err_rho = float(np.max(np.abs(rho_cell_end - rho_cell_init)[in_bulk] / rho_cell_init[in_bulk]))
    mach = float(np.max(np.abs(vz_cell_end[in_bulk]))) / cs

    print(f"max relative density deviation in |z| < 2H : {err_rho:.3e} (tol {tol_rho:.1e})")
    print(f"max |v_z| / cs in |z| < 2H : {mach:.3e} (tol {tol_mach:.1e})")

    assert err_rho < tol_rho, f"the density profile is not stable ({err_rho:.3e})"
    assert mach < tol_mach, f"the gas does not stay at rest ({mach:.3e})"

    print("run_keplerian_disc_vertical_hydrostatic: OK")
