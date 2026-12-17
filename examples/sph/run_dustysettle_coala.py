"""
Dusty settling SPH test with COALA coagulation
===============================================

Perform a dust settling test in a local stratified box, with the dust size
distribution evolved by the COALA coagulation source term.

If you want to change the resolution, you can set the LZ environment variable.

Example (from build directory):
```bash
LZ=96 ./shamrock --sycl-cfg 0:0 --smi --loglevel 1 --rscript ../examples/sph/run_dustysettle_coala.py
```
"""

# sphinx_gallery_multi_image = "single"

# %%
# Imports
# ------------------------------------------

import builtins
import json
import os
import types

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib import cm
from matplotlib.animation import PillowWriter
from matplotlib.lines import Line2D
from scipy.special import erfinv
from shamrock.external import coala
from shamrock.utils.DustMRNDistribution import DustMRNDistribution
from shamrock.utils.plot import show_image_sequence

import shamrock
from shamrock import NeighCacheStrategy

# %%
# Shamrock initialization
# ------------------------------------------

shamrock.enable_experimental_features()

# If we use the shamrock executable to run this script instead of the python interpreter,
# we should not initialize the system as the shamrock executable needs to handle specific MPI logic
if not shamrock.sys.is_initialized():
    shamrock.change_loglevel(1)
    shamrock.sys.init("0:0")

# %%
# Use shamrock documentation style for matplotlib
# ------------------------------------------

shamrock.matplotlib.set_shamrock_mpl_style()

# Same sizes as the other figures of the paper (A&A single column), from fontsize = 8:
# labels fontsize + 1, ticks fontsize - 0.5, legends and small text fontsize - 1
mpl.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "figure.titlesize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "legend.title_fontsize": 7,
        "axes.labelpad": 2,
        "axes.titlepad": 4,
        "axes.linewidth": 0.6,
        "legend.framealpha": 1.0,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.0,
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.size": 2,
        "ytick.minor.size": 2,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "axes.grid": True,
        "axes.grid.which": "both",
        "grid.linestyle": "--",
        "grid.color": "0.6",
        "grid.alpha": 0.5,
        "grid.linewidth": 0.5,
        "legend.frameon": True,
        "hatch.linewidth": 0.5,
    }
)
if "legend.linewidth" in mpl.rcParams:  # only in matplotlib >= 3.11
    mpl.rcParams["legend.linewidth"] = 0.6

# %%
# Define simulation parameters and unit system
# ------------------------------------------

si = shamrock.UnitSystem()
sicte = shamrock.Constants(si)
codeu = shamrock.UnitSystem(
    unit_time=3600 * 24 * 365,
    unit_length=sicte.au(),
    unit_mass=sicte.sol_mass(),
)
ucte = shamrock.Constants(codeu)

# Disc / box
rho_i_si = 4e-11  # Initial density [kg/m^3]
rho_i = rho_i_si * codeu.get("kg") * codeu.get("m") ** -3
rho_i *= 0.2  # the input density does not match exactly the stable one
central_mass = 1  # Central mass
R0 = 20  # Where are we in radius
H_r_0 = 0.1  # Disc aspect ratio
gamma = 1.4  # Adiabatic index
box_H_count = 8  # box size in number of H
random_vel_pert = True  # add a small vecolity pertubation to fasten the setup

# Dust
ndust = int(os.environ.get("NDUST", "5"))  # not below 20 in prod otherwise the rate is too low
mrn_pow = 3.5
mrn_cutoff_si = 250e-9  # like standard MRN
epsilon_base = 0.01
rho_grains_si_edges = np.array([2.3 * 1000 for i in range(ndust + 1)])
grain_size_si_edges = np.logspace(-9, -2, ndust + 1)

# COALA coagulation
use_coala = True
dv_max = 1000000 * codeu.get("m") / codeu.get("s")
Q = 5  # number of points for the Gauss-Legendre quadrature
rhodust_eps_si = 1e-23  # dust density floor [kg/m^3], same as run_dustydisc.py
rhodust_eps = rhodust_eps_si * codeu.get("kg") * codeu.get("m") ** -3
tau_frac = 10.0  # the source term step moves at least tau_frac * rhodust_eps

# Dust (monofluid TVA), same as run_dustydisc.py
cfl_density_threshold = 1e-22 * codeu.get("kg") * codeu.get("m") ** -3  # 1e-22 kg/m^3
clamp_dust_frac = 0.95
K0_multiplier = 1

# Resolution (lattice size)
lx = 12
ly = 12
lz = int(os.environ.get("LZ", "64"))

# Time, in units of the orbital period at R0
t_orb = 2 * np.pi * np.sqrt(R0**3 / (ucte.G() * central_mass))
tinject = 2.0 * t_orb  # time at which the dust is injected
t_end = tinject + 3.0 * t_orb  # use np.inf instead for long runs
dt_analysis = 0.1 * t_orb  # time between two analysis plots

# Scheduler
scheduler_split_val = int(2e7)
scheduler_merge_val = 1

# Artificial viscosity
av_alpha_min = 0.0
av_alpha_max = 1
av_sigma_decay = 0.1
av_alpha_u = 1
av_beta_AV = 2
vel_dissipation_eta = 5 / t_orb

# CFL (before dust injection)
cfl_cour_setup = 0.25
cfl_force_setup = 0.25
# CFL (after dust injection)
cfl_cour_inject = 0.1
cfl_force_inject = 0.1

# Injection check
max_v_inject_threshold = 3.0  # in units of cs

# Paths
sim_folder = f"_to_trash/dusty_settle_{lz}_coala_{use_coala}/"
dump_folder = sim_folder + "dump/"

# Plotting
cmap = "plasma"
St_levels = [1e-3, 1e-2, 1e-1, 1.0]  # Stokes number contours on the rho_d(z, s) map
# the density plot ranges were set for rho_i = 1e-6 (code units), scale them with rho_i
rho_plot_scale = rho_i / 1e-6
dpi = 250

# Validity masks: hatch the regions where the model is not valid
St_tva_max = 0.3  # terminal velocity approximation (TVA) requires St < St_tva_max
last_bin_frac_max = 0.01  # mass fraction of the last dust bin (pile-up at the grid edge)
dv_frag_si = 1.0  # [m/s] collision velocity above which fragmentation (not modelled) matters
mask_styles = {
    "tva": dict(
        color="0.25",
        hatch="////",
    ),
    "last_bin": dict(
        color="tab:red",
        hatch=r"\\\\",
    ),
    "frag": dict(
        color="tab:blue",
        hatch="....",
    ),
}

SINGLE_COLUMN_WIDTH = 88 / 25.4  # in, A&A single column

# %%
# Derived physical scales and lattice geometry
# ------------------------------------------

print("codeu.get('m') / codeu.get('s') =", codeu.get("m") / codeu.get("s"))
print("codeu.to('m') / codeu.to('s') =", codeu.to("m") / codeu.to("s"))

G = ucte.G()


def kep_profile(r):
    return (G * central_mass / r) ** 0.5


def omega_k(r):
    return kep_profile(r) / r


H = H_r_0 * R0
cs = H * omega_k(R0)
box = box_H_count * H

print(f"cs = {cs}")
print(f"H = {H}")

mrn_distribution = DustMRNDistribution(
    codeu, mrn_pow, mrn_cutoff_si, grain_size_si_edges, rho_grains_si_edges
)

massgrid_edges = mrn_distribution.massgrid_edges

if use_coala:
    print(f"massgrid = {mrn_distribution.massgrid} [code units]")
    print(f"massgrid = {mrn_distribution.massgrid * codeu.to('kg')} [kg]")

    K0 = np.pi * ((4.0 / 3.0) * np.pi * mrn_distribution.rho_grains[0]) ** (-2.0 / 3.0)
    K0 *= K0_multiplier
    print(f"K0 = {K0}")

    tabflux_coag = coala.coala_precalc_tabflux_coag(K0, ndust, Q, massgrid_edges)

lmin = (-(lx // 2), -(ly // 2), -(lz // 2))
lmax = (lx // 2, ly // 2, lz // 2)

# Call with dr = 1 as we will rescale on next call
(xm, ym, zm), (xM, yM, zM) = shamrock.math.get_periodic_hcp_box(1.0, lmin, lmax)
print(f"base lattice : xM = {xM}, yM = {yM}, zM = {zM}")
dr = 2 * box / (zM - zm)
print(f"dr = {dr}")
bmin, bmax = shamrock.math.get_periodic_hcp_box(dr, lmin, lmax)
print(f"new lattice : bmin = {bmin}, bmax = {bmax}")
xm, ym, zm = bmin
xM, yM, zM = bmax

vol_b = (xM - xm) * (yM - ym) * (zM - zm)
totmass = rho_i * vol_b
print("Total mass :", totmass)

pmass = -1

# %%
# Initial conditions and dust injection functions
# ------------------------------------------

cs_g = cs


def scaling_rho(r):
    x, y, z = r

    loc_h = H / (2**0.5)
    gaussian = np.exp(-(y**2) / (2 * loc_h * loc_h)) / (loc_h * np.sqrt(2 * np.pi))
    return gaussian


def func_rho_t(r):
    return rho_i * scaling_rho(r)


def func_rho_d_j(r, idust):
    return (0.1 / ndust) * rho_i * scaling_rho(r)


def func_rho_g(r):
    return rho_i * scaling_rho(r) - sum([func_rho_d_j(r, i) for i in range(ndust)])


def uint_g(r):
    rho_g = func_rho_g(r)
    P = rho_g * cs_g * cs_g / gamma
    return P / ((gamma - 1) * rho_g)


def remap_positions_z(r):
    x, y, z = r

    rn = max(abs(zM), abs(zm))
    z = H * erfinv(z / rn)

    z = min(z, zM)
    z = max(z, zm)
    return (x, y, z)


def compute_sj_new_j(patchdata, j):
    pmass = model.get_particle_mass()

    hpart = patchdata["hpart"]
    rho = pmass * (model.get_hfact() / np.array(hpart)) ** 3

    z = patchdata["xyz"][:, 2]
    # mask to only modify particles with |z| < H
    mask = 1 / (1 + np.exp((np.abs(z) - 1.75 * H) / (H / 16)))

    epsilon_target = epsilon_base * mrn_distribution.mrn_weight[j] * mask
    print(f"epsilon_target = {epsilon_target} {j}")
    s = np.sqrt(rho * epsilon_target)

    print(
        f"s = {s} {np.isnan(s).any()} epsilon_target = {epsilon_target} mrn_weight = {mrn_distribution.mrn_weight[j]} mask = {mask}, rho = {rho}"
    )

    return s


# %%
# Analysis helpers
# ------------------------------------------


def save_analysis_data(filename, key, value, ianalysis):
    """Helper to save analysis data to a JSON file."""
    if shamrock.sys.world_rank() == 0:
        filepath = os.path.join(dump_folder, filename)
        try:
            with open(filepath, "r") as fp:
                data = json.load(fp)
        except (FileNotFoundError, json.JSONDecodeError):
            data = {key: []}
        data[key] = data[key][:ianalysis]
        data[key].append({"t": model.get_time(), key: value})
        with open(filepath, "w") as fp:
            json.dump(data, fp, indent=4)


def load_data_from_json(filename, key):
    """Helper to load analysis data from a JSON file."""
    filepath = os.path.join(dump_folder, filename)
    with open(filepath, "r") as fp:
        data = json.load(fp)[key]
    t = [d["t"] for d in data]
    values = [d[key] for d in data]
    return t, values


def get_max_v():
    dic = ctx.collect_data()
    v = dic["vxyz"]
    vnorms = np.linalg.norm(v, axis=1)
    return vnorms.max()


# %%
# Analysis: everything the plots need is gathered in a single dict, saved to a .npz per
# snapshot, and the plots are made from that dict only (see ``analyse_and_plot``)
# ------------------------------------------


def analyse_sim(j):
    """Collect everything needed by ``analyse_and_plot`` in a dict of numpy arrays and scalars

    Fields are in code units, plus the conversion factors to SI needed by the plots.
    """
    data = ctx.collect_data()

    dust_mass = analysis_dust_mass.get_dust_mass()
    # if all dust mass is zero replace by nans
    if np.max(dust_mass) == 0:
        print("all dust mass is zero, replacing by nans")
        dust_mass = [np.nan for _ in range(ndust)]
    save_analysis_data("dust_mass.json", "dust_mass", dust_mass, j)

    return {
        # snapshot
        "j": j,
        "t": model.get_time(),
        "tinject": tinject,
        "dust_mass": np.array(dust_mass, dtype=float),
        # particles
        "pmass": model.get_particle_mass(),
        "hfact": model.get_hfact(),
        "z": np.array(data["xyz"])[:, 2],  # x and y are not used by the plots
        "hpart": np.array(data["hpart"]),
        "soundspeed": np.array(data["soundspeed"]),
        "s_j": np.array(data["s_j"]).reshape(-1, ndust),
        "ds_j_dt": np.array(data["ds_j_dt"]).reshape(-1, ndust),
        "delta_v": np.array(data["delta_v"]).reshape(-1, ndust, 3),
        # setup
        "H": H,
        "lz": lz,
        "gamma": gamma,
        "omega_k": omega_k(R0),
        "rhodust_eps": rhodust_eps,
        "grain_size_si_edges": grain_size_si_edges,
        "grain_size_si": mrn_distribution.grain_size_si,
        "grain_size": mrn_distribution.grain_size,
        "rho_grains": mrn_distribution.rho_grains,
        # units
        "m_to_code": codeu.get("m"),
        "to_dens": codeu.to("kg") * codeu.to("m") ** -3,
        "to_speed": codeu.to("m") / codeu.to("s"),
        # plot settings that depend on the setup
        "rho_plot_scale": rho_plot_scale,
        "St_levels": np.array(St_levels),
        # validity masks
        "St_tva_max": St_tva_max,
        "last_bin_frac_max": last_bin_frac_max,
        "dv_frag_si": dv_frag_si,
    }


def save_analysis_dic(dic, filename):
    if shamrock.sys.world_rank() == 0:
        np.savez_compressed(filename, **dic)


def load_analysis_dic(filename):
    """Inverse of ``save_analysis_dic``: 0-d arrays back to scalars"""
    with np.load(filename) as f:
        return {k: (f[k].item() if f[k].ndim == 0 else f[k]) for k in f.files}


# %%
# Plotting, from the analysis dict only
# ------------------------------------------


def compute_delta_v_eff(s_j, delta_v):
    """Effective collision speed between the dust bins (same as in run_dustydisc.py)

    delta_v_eff = sum_i sum_j rho_i rho_j |dv_i - dv_j| / (sum_i rho_i)^2
    """
    rho_d = s_j**2

    # sum_i sum_j rho_i * rho_j == (sum_i rho_i)**2
    denom = np.sum(rho_d, axis=1) ** 2

    # dv_ii == 0 and dv_ij == dv_ji, so only the i<j pairs are needed, each counted twice
    numer = np.zeros(rho_d.shape[0])
    for i in range(rho_d.shape[1]):
        for j in range(i + 1, rho_d.shape[1]):
            dv_ij = np.linalg.norm(delta_v[:, i, :] - delta_v[:, j, :], axis=-1)
            numer += 2 * rho_d[:, i] * rho_d[:, j] * dv_ij

    # nan before the dust injection (no dust at all)
    with np.errstate(invalid="ignore", divide="ignore"):
        return numer / denom


def nearest_filled(count_z):
    """Index of the closest non empty slice of each slice (itself if not empty)"""
    filled = np.flatnonzero(count_z > 0)
    if len(filled) == 0:
        return np.arange(len(count_z))
    return filled[np.argmin(np.abs(np.arange(len(count_z))[:, None] - filled), axis=1)]


def stokes_number(dic, rho_grain, s_grain, rho_g, cs):
    """Epstein St = t_s Omega_K, all in code units"""
    ts = shamrock.phys.epstein_stopping_time(
        rho_grain=rho_grain, s_grain=s_grain, rho=rho_g, cs=cs, gamma=dic["gamma"]
    )
    return ts * dic["omega_k"]


def compute_validity_masks_z(dic, z_edges, z, rho, rho_d_j, cs, delta_v_eff):
    """Where the model is not valid, in each z slice (False in the empty slices)

    * ``tva``: St above ``St_tva_max`` in any bin whose dust density is above the floor
      ``rhodust_eps``, the terminal velocity approximation no longer holds there
    * ``last_bin``: more than ``last_bin_frac_max`` of the dust mass in the last bin,
      the size grid is too short and the mass piles up at its edge
    * ``frag``: mass weighted effective collision velocity above ``dv_frag_si``,
      fragmentation (not modelled) can no longer be neglected
    """
    ndust = rho_d_j.shape[1]
    rho_d = np.sum(rho_d_j, axis=1)

    def slice_sum(w):
        return np.histogram(z, bins=z_edges, weights=w)[0]

    count_z = np.histogram(z, bins=z_edges)[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        rho_d_z = slice_sum(rho_d)
        rho_d_j_z = np.stack([slice_sum(rho_d_j[:, i]) for i in range(ndust)], axis=1)
        rho_d_j_z /= count_z[:, None]
        last_bin_frac_z = slice_sum(rho_d_j[:, -1]) / rho_d_z
        dv_eff_z = slice_sum(rho_d * np.nan_to_num(delta_v_eff)) / rho_d_z * dic["to_speed"]
        rho_g_z = slice_sum(rho - rho_d) / count_z
        cs_z = slice_sum(cs) / count_z

    # St of each bin in each slice, nan where the bin is at the dust density floor
    St_j_z = np.full((len(count_z), ndust), np.nan)
    for iz in np.flatnonzero(count_z > 0):
        for i in np.flatnonzero(rho_d_j_z[iz] > dic["rhodust_eps"]):
            St_j_z[iz, i] = stokes_number(
                dic, dic["rho_grains"][i], dic["grain_size"][i], rho_g_z[iz], cs_z[iz]
            )

    # nan (no dust) compares to False, i.e. not masked
    with np.errstate(invalid="ignore"):
        masks = {
            "tva": np.any(St_j_z > dic["St_tva_max"], axis=1),
            "last_bin": last_bin_frac_z > dic["last_bin_frac_max"],
            "frag": dv_eff_z > dic["dv_frag_si"],
        }

    # the slices without particles (low density regions) take the mask of the closest
    # non empty slice, to avoid holes in the masked regions
    nearest = nearest_filled(count_z)
    return {k: m[nearest] for k, m in masks.items()}


def shade_invalid_z(ax, z_edges, masks):
    """Hatch the z ranges where the model is not valid"""
    for key, mask in masks.items():
        style = mask_styles[key]
        # contiguous runs of masked slices
        padded = np.concatenate([[False], mask, [False]]).astype(int)
        starts = np.flatnonzero(np.diff(padded) == 1)
        stops = np.flatnonzero(np.diff(padded) == -1)
        for i0, i1 in zip(starts, stops):
            ax.axvspan(
                z_edges[i0],
                z_edges[i1],
                facecolor=mcolors.to_rgba(style["color"], 0.12),
                edgecolor=style["color"],
                hatch=style["hatch"],
                linewidth=0,
                zorder=2.5,
            )


def mask_labels(dic):
    return {
        "tva": rf"St$\,>{dic['St_tva_max']:g}$ in a bin above $\rho_\epsilon$ (TVA invalid)",
        "last_bin": rf"last bin $> {100 * dic['last_bin_frac_max']:g}\%$ of dust mass",
        "frag": rf"$\Delta v_{{\rm eff}} > {dic['dv_frag_si']:g}$ m/s (no fragmentation)",
    }


def add_mask_legend(dic, fig, ax, keys=("tva", "last_bin", "frag")):
    """Boxed legend of the validity masks, below the bottom axes ``ax`` and its x label"""
    labels = mask_labels(dic)
    # offset below the tick labels and x label, in inches, as the layout leaves no padding
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    dy = (ax.get_window_extent(renderer).y0 - ax.get_tightbbox(renderer).y0) / fig.dpi + 0.03
    handles = [
        mpatches.Patch(
            facecolor=mcolors.to_rgba(mask_styles[k]["color"], 0.12),
            edgecolor=mask_styles[k]["color"],
            hatch=mask_styles[k]["hatch"],
            linewidth=0.5,
            label=labels[k],
        )
        for k in keys
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0),
        bbox_transform=ax.transAxes + mtransforms.ScaledTranslation(0, -dy, fig.dpi_scale_trans),
        borderaxespad=0,
        frameon=True,
    )


def save_figure(fig, filename_no_ext):
    for ext in ("png", "pdf"):
        fig.savefig(f"{filename_no_ext}.{ext}", dpi=dpi)
    plt.close(fig)


def analyse_and_plot(dic, plot_folder):
    """Plots of one snapshot, from the analysis dict ``dic`` only (written to ``plot_folder``)

    To redo the plots of a snapshot without the simulation:
    ``analyse_and_plot(load_analysis_dic(".../analysis/analysis_0042.npz"), "replot/")``
    """

    j = dic["j"]
    ndust = dic["s_j"].shape[1]
    lz = dic["lz"]
    H = dic["H"]
    to_dens = dic["to_dens"]
    to_speed = dic["to_speed"]
    grain_size_si_edges = dic["grain_size_si_edges"]
    grain_size_si = dic["grain_size_si"]
    rho_plot_scale = dic["rho_plot_scale"]
    St_levels = list(dic["St_levels"])

    z = dic["z"]
    s_j = dic["s_j"]
    ds_j_dt = dic["ds_j_dt"]
    cs = dic["soundspeed"]
    delta_v = dic["delta_v"]
    rho = dic["pmass"] * (dic["hfact"] / dic["hpart"]) ** 3

    sz = 1

    dust_cmap = plt.colormaps[cmap]
    # same range as the grain size axis of the rho_d(z, s) map
    dust_norm = mcolors.LogNorm(vmin=grain_size_si_edges[0], vmax=grain_size_si_edges[-1])
    dust_colors = dust_cmap(dust_norm(grain_size_si))

    range_plot = 2.5 * H
    # rounded outwards to powers of 10
    rho_plot_min = 10 ** np.floor(np.log10(1e-20 * rho_plot_scale))
    rho_plot_max = 10 ** np.ceil(np.log10(1e-8 * rho_plot_scale))

    time = dic["t"] - dic["tinject"]
    os.makedirs(plot_folder, exist_ok=True)

    rho_d_j = s_j**2
    rho_d = np.sum(rho_d_j, axis=1)

    dust_sm = cm.ScalarMappable(cmap=dust_cmap, norm=dust_norm)
    dust_sm.set_array([])

    # <rho_d>(z, s): dust density of each bin averaged in z slices (as the vert_slices
    # plots of run_dustydisc.py), nan in the empty slices
    z_edges = np.linspace(-range_plot, range_plot, lz + 1)
    count_z, _ = np.histogram(z, bins=z_edges)
    rho_d_j_z = np.zeros((ndust, lz))
    for i in range(ndust):
        sum_z, _ = np.histogram(z, bins=z_edges, weights=rho_d_j[:, i] * to_dens)
        with np.errstate(invalid="ignore"):
            rho_d_j_z[i] = sum_z / count_z

    # St(z, s) = t_s * Omega_K from the gas density and sound speed averaged in the same z slices
    with np.errstate(invalid="ignore"):
        rho_g_z = np.histogram(z, bins=z_edges, weights=rho - rho_d)[0] / count_z
        cs_z = np.histogram(z, bins=z_edges, weights=cs)[0] / count_z
    z_centers = 0.5 * (z_edges[1:] + z_edges[:-1])
    s_St_si = np.logspace(np.log10(grain_size_si_edges[0]), np.log10(grain_size_si_edges[-1]), 200)
    St_z_s = np.full((len(s_St_si), lz), np.nan)
    for iz in np.flatnonzero(count_z > 0):
        for i_s, s_si in enumerate(s_St_si):
            St_z_s[i_s, iz] = stokes_number(
                dic,
                dic["rho_grains"][0],  # same grain density in all bins
                s_si * dic["m_to_code"],
                rho_g_z[iz],
                cs_z[iz],
            )
    # the slices without particles (low density regions, beyond the last particles) take St of
    # the closest non empty slice, so the St contours and the TVA region span the whole z range
    St_z_s = St_z_s[:, nearest_filled(count_z)]

    # where the model is not valid, in the same z slices
    delta_v_eff = compute_delta_v_eff(s_j, delta_v)
    masks_z = compute_validity_masks_z(dic, z_edges, z, rho, rho_d_j, cs, delta_v_eff)

    # rho(z) of each particle over <rho_d>(z, s), stacked
    fig = plt.figure(figsize=(SINGLE_COLUMN_WIDTH, 5), layout="constrained", dpi=dpi)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0, hspace=0)
    ax_rho, ax_rho_s = fig.subplots(2, 1, sharex=True)
    fig.suptitle(f"t = {time:.2f} [yr]")

    for i in range(ndust):
        ax_rho.scatter(
            z,
            rho_d_j[:, i] * to_dens,
            s=sz,
            color=dust_colors[i],
            edgecolors="none",
            rasterized=True,
        )
    ax_rho.scatter(
        z, (rho - rho_d) * to_dens, s=sz, color="0.0", edgecolors="none", rasterized=True
    )
    ax_rho.scatter(z, rho_d * to_dens, s=sz, color="0.5", edgecolors="none", rasterized=True)

    shade_invalid_z(ax_rho, z_edges, masks_z)

    ax_rho.set_ylabel(r"$\rho$ [kg/m$^3$]")
    ax_rho.set_yscale("log")
    ax_rho.set_ylim(1.1 * rho_plot_min, rho_plot_max)  # 1.1 to avoid the tick at the junction

    handles = [
        Line2D([0], [0], linestyle="none", marker="o", color=c, markeredgecolor="none")
        for c in ["0.0", "0.5"]
    ]
    shamrock.matplotlib.add_cmap_legend_entry(
        ax_rho,
        dust_cmap,
        label="dust species",
        extra_handles=handles,
        extra_labels=["gas", "dust sum"],
        loc="upper right",
        fontsize=mpl.rcParams["legend.fontsize"],
    )

    cbar = fig.colorbar(dust_sm, ax=ax_rho)
    cbar.set_label(r"grain size $s$ [m]")

    rho_norm = mcolors.LogNorm(vmin=rho_plot_min, vmax=rho_plot_max)
    im = ax_rho_s.pcolormesh(
        z_edges,
        grain_size_si_edges,
        np.where(rho_d_j_z <= 0, 1e-30, rho_d_j_z),
        cmap=dust_cmap,
        norm=rho_norm,
        shading="auto",
    )
    St_contours = ax_rho_s.contour(
        z_centers, s_St_si, St_z_s, levels=St_levels, colors="white", linewidths=0.6
    )
    # labels all at the same z, slightly left of the midplane, on the closest slice
    # (St is linear in s there)
    z_label = -0.25 * range_plot
    iz_label = np.flatnonzero(count_z > 0)[np.argmin(np.abs(z_centers[count_z > 0] - z_label))]
    log_St_label = np.log10(St_z_s[:, iz_label])
    St_label_pos = [
        (z_centers[iz_label], 10 ** np.interp(np.log10(St), log_St_label, np.log10(s_St_si)))
        for St in St_levels
        if log_St_label[0] <= np.log10(St) <= log_St_label[-1]
    ]
    St_labels = ax_rho_s.clabel(
        St_contours,
        fmt=lambda St: "St$=1$" if St == 1 else f"St$=10^{{{np.log10(St):.0f}}}$",
        fontsize=mpl.rcParams["legend.fontsize"] - 1,
        manual=St_label_pos,
    )
    for label in St_labels:
        label.set_rotation(0)
    # TVA validity per grain size on the map (St(z, s) > St_tva_max greyed out), the other
    # masks per z slice. St is known at the slice centres: repeat the outer slices up to the
    # plot edges, otherwise the region stops half a slice short of them
    z_St_pad = np.concatenate([[z_edges[0]], z_centers, [z_edges[-1]]])
    St_z_s_pad = np.pad(St_z_s, ((0, 0), (1, 1)), mode="edge")
    ax_rho_s.contourf(
        z_St_pad,
        s_St_si,
        np.nan_to_num(St_z_s_pad, nan=0.0),
        levels=[dic["St_tva_max"], np.inf],
        colors=[mcolors.to_rgba("white", 0.15)],
        hatches=[mask_styles["tva"]["hatch"]],
        zorder=2.6,  # above the z masks
    ).set_edgecolor("white")
    ax_rho_s.contour(
        z_St_pad,
        s_St_si,
        St_z_s_pad,
        levels=[dic["St_tva_max"]],
        colors="white",
        linewidths=0.6,
        linestyles="--",
    )
    shade_invalid_z(ax_rho_s, z_edges, {k: masks_z[k] for k in ("last_bin", "frag")})
    ax_rho_s.grid(False, which="both")
    ax_rho_s.set_ylabel(r"grain size $s$ [m]")
    ax_rho_s.set_xlabel(r"$z$")
    ax_rho_s.set_xlim(-range_plot, range_plot)
    ax_rho_s.set_yscale("log")
    ax_rho_s.set_ylim(grain_size_si_edges[0], grain_size_si_edges[-1])

    cbar = fig.colorbar(im, ax=ax_rho_s)
    cbar.set_label(r"$\langle \rho_{\rm d}(z, s) \rangle$ [kg/m$^3$]")

    fig.align_ylabels()
    add_mask_legend(dic, fig, ax_rho_s)

    save_figure(fig, f"{plot_folder}/vert_slice_dens_{j:04d}")

    # <s>(z) and its growth rate (as compute_s_mean_field and
    # compute_dlog_s_mean_dt_field in run_dustydisc.py), nan without dust
    drho_d_j_dt = 2 * s_j * ds_j_dt
    with np.errstate(invalid="ignore", divide="ignore"):
        s_mean = np.sum(rho_d_j * grain_size_si, axis=1) / rho_d
        ds_mean_dt = (
            np.sum(drho_d_j_dt * grain_size_si, axis=1) - s_mean * np.sum(drho_d_j_dt, axis=1)
        ) / rho_d
        dlog_s_mean_dt = ds_mean_dt / s_mean

    # delta v(z), <s>(z) and its growth rate, stacked
    fig = plt.figure(figsize=(SINGLE_COLUMN_WIDTH, 6.5), layout="constrained", dpi=dpi)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0, hspace=0)
    ax_dv, ax_s_mean, ax_s_evol = fig.subplots(3, 1, sharex=True)
    fig.suptitle(f"t = {time:.2f} [yr]")

    for i in range(ndust):
        c = dust_colors[i]
        # null where the bin is below the dust density floor
        resolved = rho_d_j[:, i] > dic["rhodust_eps"]
        ax_dv.scatter(
            z,
            delta_v[:, i, 2] * resolved * to_speed,
            s=sz,
            color=c,
            edgecolors="none",
            rasterized=True,
        )

    isort = np.argsort(z)
    ax_dv.plot(
        z[isort],
        delta_v_eff[isort] * to_speed,
        color="0.0",
        linewidth=1,
        label=r"$\Delta v_{\rm eff}$",
    )
    ax_dv.axhline(
        dic["dv_frag_si"], color=mask_styles["frag"]["color"], linestyle="--", linewidth=0.6
    )
    ax_dv.legend(loc="upper right")

    ax_dv.set_ylabel(r"$\Delta v_{z,j} \, \mathbb{1}_{\rho_{{\rm d},j} > \rho_\epsilon}$ [m/s]")
    ax_dv.set_yscale("symlog", linthresh=1e-1)
    ax_dv.set_ylim(-1e2, 1e2)

    cbar = fig.colorbar(dust_sm, ax=ax_dv)
    cbar.set_label(r"grain size $s$ [m]")

    ax_s_mean.scatter(z, s_mean, s=sz, color="0.0", edgecolors="none", rasterized=True)
    ax_s_mean.set_ylabel(r"$\langle s \rangle$ [m]")
    ax_s_mean.set_yscale("log")
    # 1.1 to avoid the ticks at the junctions
    ax_s_mean.set_ylim(1.1 * grain_size_si_edges[0], grain_size_si_edges[-1] / 1.1)

    ax_s_evol.scatter(z, dlog_s_mean_dt, s=sz, color="0.0", edgecolors="none", rasterized=True)
    ax_s_evol.set_ylabel(r"$\partial_t \langle s \rangle / \langle s \rangle$ [yr$^{-1}$]")
    ax_s_evol.set_xlabel(r"$z$")
    ax_s_evol.set_xlim(-range_plot, range_plot)
    ax_s_evol.set_yscale("symlog", linthresh=1e-5)
    ax_s_evol.set_ylim(-1e-2, 1e-2)

    for ax in (ax_dv, ax_s_mean, ax_s_evol):
        shade_invalid_z(ax, z_edges, masks_z)

    fig.align_ylabels()
    add_mask_legend(dic, fig, ax_s_evol)

    save_figure(fig, f"{plot_folder}/vert_slice_dv_{j:04d}")

    fig = plt.figure(figsize=(SINGLE_COLUMN_WIDTH, 5), layout="constrained", dpi=dpi)
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0, hspace=0)
    axs = fig.subplots(2, 1, sharex=True)
    fig.suptitle(f"t = {time:.2f} [yr]")

    for i in range(ndust):
        c = dust_colors[i]
        axs[0].scatter(z, s_j[:, i], s=sz, color=c, edgecolors="none", rasterized=True)
        axs[1].scatter(z, ds_j_dt[:, i], s=sz, color=c, edgecolors="none", rasterized=True)

    axs[0].set_ylabel(r"$s_j$")
    axs[0].set_xlim(-4 * H, 4 * H)
    axs[0].set_yscale("log")
    axs[0].set_ylim(1e-20 * rho_plot_scale**0.5, 1e-1 * rho_plot_scale**0.5)  # s_j = sqrt(rho_d)

    axs[1].set_ylabel(r"$\dot{s}_j$")
    axs[1].set_xlabel(r"$z$")
    axs[1].set_yscale("symlog", linthresh=1e-10 * rho_plot_scale**0.5)

    for ax in axs:
        shade_invalid_z(ax, z_edges, masks_z)

    fig.align_ylabels()

    cbar = fig.colorbar(dust_sm, ax=axs)
    add_mask_legend(dic, fig, axs[1])
    cbar.set_label(r"grain size $s$ [m]")

    save_figure(fig, f"{plot_folder}/vert_slice_s_{j:04d}")


def _restrict_globals(funcs, allowed):
    """Rebind ``funcs`` so that the only globals they can see are ``allowed`` and each other

    Any other module level name (the model, the context, the setup parameters...) raises a
    NameError: the plots can only use the analysis dict, which is then guaranteed to be
    enough to reproduce them from the saved .npz.
    """
    namespace = {"__builtins__": builtins, **allowed}
    for f in funcs:
        g = types.FunctionType(f.__code__, namespace, f.__name__, f.__defaults__, f.__closure__)
        g.__kwdefaults__ = f.__kwdefaults__
        g.__doc__ = f.__doc__
        namespace[f.__name__] = g
    return [namespace[f.__name__] for f in funcs]


# plotting libraries and plot style only
analyse_and_plot = _restrict_globals(
    [
        compute_delta_v_eff,
        nearest_filled,
        stokes_number,
        compute_validity_masks_z,
        shade_invalid_z,
        mask_labels,
        add_mask_legend,
        save_figure,
        analyse_and_plot,
    ],
    {
        "os": os,
        "np": np,
        "mpl": mpl,
        "plt": plt,
        "cm": cm,
        "mcolors": mcolors,
        "mpatches": mpatches,
        "mtransforms": mtransforms,
        "Line2D": Line2D,
        "shamrock": shamrock,  # shamrock.phys and shamrock.matplotlib, not the simulation
        "cmap": cmap,
        "dpi": dpi,
        "SINGLE_COLUMN_WIDTH": SINGLE_COLUMN_WIDTH,
        "mask_styles": mask_styles,
    },
)[-1]


def analyse_save_and_plot(j):
    analysis_folder = f"{dump_folder}/analysis"
    if shamrock.sys.world_rank() == 0:
        os.makedirs(analysis_folder, exist_ok=True)
    filename = f"{analysis_folder}/analysis_{j:04d}.npz"

    dic = analyse_sim(j)
    save_analysis_dic(dic, filename)
    if shamrock.sys.world_rank() == 0:
        analyse_and_plot(dic, f"{dump_folder}/plots")


# %%
# Simulation setup and restore
# ------------------------------------------

if shamrock.sys.world_rank() == 0:
    os.makedirs(sim_folder, exist_ok=True)
    os.makedirs(dump_folder, exist_ok=True)

ctx = shamrock.Context()
ctx.pdata_layout_new()

model = shamrock.get_Model_SPH(context=ctx, vector_type="f64_3", sph_kernel="M6")

dump_helper = shamrock.utils.dump.ShamrockDumpHandleHelper(model, dump_folder)


def setup_model():
    global bmin, bmax

    cfg = model.gen_default_config()
    cfg.set_artif_viscosity_VaryingCD10(
        alpha_min=av_alpha_min,
        alpha_max=av_alpha_max,
        sigma_decay=av_sigma_decay,
        alpha_u=av_alpha_u,
        beta_AV=av_beta_AV,
    )

    cfg.set_dust_mode_monofluid_tva(
        nvar=ndust,
        C_1_fluid=0.1,
        C_drift=1.0,
        cfl_density_threshold=cfl_density_threshold,
        clamp_dust_frac=clamp_dust_frac,
    )
    cfg.set_dust_drag_epstein(gamma, mrn_distribution.grain_size, mrn_distribution.rho_grains)
    if use_coala:
        cfg.set_dust_evol_coala_coag(
            rhodust_eps, dv_max, massgrid_edges, tabflux_coag, tau_frac=tau_frac
        )
    cfg.add_ext_force_vertical_disc_potential(central_mass=central_mass, R0=R0)
    cfg.add_ext_force_velocity_dissipation(eta=vel_dissipation_eta)
    cfg.set_neigh_cache_strategy(NeighCacheStrategy.SingleStage)
    cfg.set_show_cfl_detail(True)
    cfg.set_boundary_periodic()
    cfg.set_units(codeu)
    cfg.set_eos_isothermal(cs)
    cfg.print_status()
    model.set_solver_config(cfg)

    model.init_scheduler(scheduler_split_val, scheduler_merge_val)

    model.resize_simulation_box(bmin, bmax)

    setup = model.get_setup()
    gen = setup.make_generator_lattice_hcp(dr, bmin, bmax)
    setup.apply_setup(gen, insert_step=scheduler_split_val)

    pmass = model.total_mass_to_part_mass(totmass)
    model.set_particle_mass(pmass)
    print("Current part mass :", pmass)

    # Correct the barycenter
    analysis_barycenter = shamrock.model_sph.analysisBarycenter(model=model)
    barycenter, disc_mass = analysis_barycenter.get_barycenter()

    if shamrock.sys.world_rank() == 0:
        print(f"disc barycenter = {barycenter}")

    model.apply_position_offset((-barycenter[0], -barycenter[1], -barycenter[2]))

    model.remap_positions(remap_positions_z)
    model.set_field_value_lambda_f64("uint", uint_g)

    if random_vel_pert:
        rng = np.random.default_rng(42)

        ampl = dr / t_orb
        print(f"random velocity perturbation amplitude = {ampl}")

        def pert_func(r):
            return tuple(rng.uniform(-ampl, ampl, size=3))

        model.set_field_value_lambda_f64_3("vxyz", pert_func)

    model.set_cfl_cour(cfl_cour_setup)
    model.set_cfl_force(cfl_force_setup)

    model.timestep()


analysis_dust_mass = shamrock.model_sph.analysisDustMass(model=model)
pmass = model.get_particle_mass()


# %%
# Run simulation
# ------------------------------------------

from shamrock.utils.SimulationRunner import SimulationRunner, callback, simulation_setup


class Simulation(SimulationRunner):
    # Use the global vars defined at the top of the file
    t_end = t_end
    dump_prefix = dump_folder + "dump_"

    @callback(at_tsim=[tinject])
    def inject_dust(self, _):
        max_v = get_max_v()
        print(f"max_v = {max_v}")

        if max_v > max_v_inject_threshold * cs:
            raise ValueError("max_v is too high, please increase the injection time")

        for k in range(ndust):

            def compute_sj_new(patchdata):
                return compute_sj_new_j(patchdata, k)

            self.model.overwrite_field_value_f64("s_j", compute_sj_new, k)

            self.model.set_cfl_cour(cfl_cour_inject)
            self.model.set_cfl_force(cfl_force_inject)

        self.model.set_dt(0.0)  # to help the corrector on next step after adding dust

    @callback(tsim_interval=dt_analysis)
    def analysis_plots(self, j):
        analyse_save_and_plot(j)

    @callback(walltime_interval=30.0)  # Checkpoint the simulation every 30 seconds
    def checkpoint(self, icheckpoint):
        self.do_checkpoint(icheckpoint, purge_old_dumps=True, keep_first=1, keep_last=3)

    @simulation_setup
    def setup(self):
        setup_model()


Simulation(model).run()

# %%
# Build animations from plot sequences
# ------------------------------------------

for plot_name in ["dens", "dv", "s"]:
    glob_str = f"{dump_folder}/plots/vert_slice_{plot_name}_*.png"
    ani = show_image_sequence(glob_str)

    writer = PillowWriter(fps=15, metadata=dict(artist="Me"), bitrate=1800)
    ani.save(f"_to_trash/dustysettle_vert_slice_{plot_name}_coala.gif", writer=writer)

    if shamrock.sys.world_rank() == 0:
        plt.show()

# %%
# Plot dust mass conservation history
# ------------------------------------------

t, dust_mass = load_data_from_json("dust_mass.json", "dust_mass")
dust_mass = np.array(dust_mass)

# first analysis with dust (the dust mass is nan before the injection)
iinject = np.argmax(~np.isnan(dust_mass)[:, 0])

t = np.array(t) - tinject

St = np.zeros(ndust)

for k in range(ndust):
    t_dyn = 1
    ts = shamrock.phys.epstein_stopping_time(
        rho_grain=mrn_distribution.rho_grains[k],
        s_grain=mrn_distribution.grain_size[k],
        rho=rho_i,
        cs=cs,
        gamma=gamma,
    )
    St[k] = ts / t_dyn

for k in range(ndust):
    print(f"dust {k}, s = {mrn_distribution.grain_size_si[k]:.1e} [m], St = {St[k]:.1e}")

dust_cmap = plt.colormaps[cmap]
# same range as the grain size axis of the rho_d(z, s) map
dust_norm = mcolors.LogNorm(vmin=grain_size_si_edges[0], vmax=grain_size_si_edges[-1])

fig = plt.figure(figsize=(SINGLE_COLUMN_WIDTH, 3), layout="constrained", dpi=dpi)
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
ax = fig.subplots()
for k in range(ndust):
    mh = dust_mass[:, k]
    deviation = (mh / mh[iinject]) - 1

    ax.plot(t, deviation, color=dust_cmap(dust_norm(mrn_distribution.grain_size_si[k])))

total_dust_mass = np.sum(dust_mass, axis=1)
ax.plot(
    t,
    (total_dust_mass / total_dust_mass[iinject]) - 1,
    color="grey",
    label="total dust mass",
    linestyle="--",
)

ax.set_xlabel("t")
ax.set_ylabel("$\\delta M_{dust} / M_{dust,0}$")
ax.set_yscale("symlog", linthresh=1e-8)
# coagulation moves mass between bins, so only the total dust mass is conserved
ax.set_title("Dust mass evolution")
ax.legend()

dust_sm = cm.ScalarMappable(cmap=dust_cmap, norm=dust_norm)
dust_sm.set_array([])
cbar = fig.colorbar(dust_sm, ax=ax)
cbar.set_label(r"grain size $s$ [m]")

plt.savefig(f"{dump_folder}/plots/dust_mass_history.png")
plt.show()

# %%

print("##### Test result #####")
result = {
    "t": float(t[-1]),
    "dust_mass": (dust_mass[-1] / dust_mass[iinject] - 1).tolist(),
    "St": St.tolist(),
    "lz": lz,
}
print(result)

json.dump(result, open(f"{dump_folder}/test_result.json", "w"), indent=4)
