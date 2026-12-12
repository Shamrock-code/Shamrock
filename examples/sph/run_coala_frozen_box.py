"""
Frozen dust COALA coagulation: Shamrock vs standalone Coala
===========================================================

Check that the COALA coagulation source term coupled to Shamrock matches a
standalone Coala integration when nothing but coagulation evolves.

The particles are placed at random in a periodic box, at rest, and frozen:

* ``pure_diffusion_mode=True`` sets dv/dt and du/dt to zero, so that the
  particles never move and h, rho and P keep their initial values;
* ``disable_dust_fluid_derivatives=True`` sets every dust fluid derivative of
  :math:`s_j` (TVA drift/diffusion and compression terms, positivity limiter)
  to zero, so that :math:`\\rho_{{\\rm d},j} = s_j^2` of each particle only
  evolves through the COALA coagulation source term.

The SPH density noise of the random positions gives a non-zero pressure
gradient, hence a non-zero :math:`\\Delta v_j = t_j \\nabla P / \\rho_g`, which
stays at its initial value as long as the dust mass of the particle is
conserved.

A few particles are tracked, and their :math:`s_j`, :math:`\\rho` and
:math:`\\Delta v_j` are recorded every step. The initial
:math:`\\rho_{{\\rm d},j}` of each tracked particle is then evolved by the
standalone Coala solver (``compute_coag_k0_kdv``, as in ``run_coala.py``) with
the :math:`\\Delta v_j(t)` of that particle interpolated in time from the
records. Both should match. The total dust mass conservation is also checked.

Environment variables: NSIDE (particles = NSIDE^3, default 16), NDUST (number
of dust bins, default 20), T_END_ORB (duration in orbits at R0, default 3).

Example (from build directory):
```bash
NSIDE=16 NDUST=20 ./shamrock --sycl-cfg 0:0 --smi --loglevel 1 --rscript ../examples/sph/run_coala_frozen_box.py
```
"""

# sphinx_gallery_multi_image = "single"

# %%
# Imports
# ------------------------------------------

import json
import os

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.lines import Line2D
from shamrock.external import coala
from shamrock.utils.DustMRNDistribution import DustMRNDistribution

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

shamrock.matplotlib.set_shamrock_mpl_style()

# Same sizes as the other figures of the paper (A&A single column)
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
        "axes.grid": True,
        "axes.grid.which": "both",
        "grid.linestyle": ":",
        "grid.alpha": 0.5,
        "grid.linewidth": 0.5,
    }
)

# %%
# Parameters and unit system (the gas and dust of the midplane of run_dustysettle_coala.py)
# ------------------------------------------

si = shamrock.UnitSystem()
sicte = shamrock.Constants(si)
codeu = shamrock.UnitSystem(
    unit_time=3600 * 24 * 365,
    unit_length=sicte.au(),
    unit_mass=sicte.sol_mass(),
)
ucte = shamrock.Constants(codeu)

central_mass = 1  # Central mass
R0 = 20  # Where are we in radius
H_r_0 = 0.05  # Disc aspect ratio
gamma = 1.4  # Adiabatic index (Epstein drag)

G = ucte.G()
t_orb = 2 * np.pi * np.sqrt(R0**3 / (G * central_mass))
omega_k = 2 * np.pi / t_orb
H = H_r_0 * R0
cs = H * omega_k

# midplane density of run_dustysettle_coala.py
rho_i_si = 4e-11  # [kg/m^3]
rho_i = 0.2 * rho_i_si * codeu.get("kg") * codeu.get("m") ** -3
rho_0 = rho_i / ((H / 2**0.5) * np.sqrt(2 * np.pi))

# Box and particles
box_size = H  # side of the periodic box
nside = int(os.environ.get("NSIDE", "16"))  # npart = nside^3
seed = 42

# Dust
ndust = int(os.environ.get("NDUST", "20"))
mrn_pow = 3.5
mrn_cutoff_si = 250e-9  # like standard MRN
epsilon_base = 0.01
rho_grains_si_edges = np.array([2.3 * 1000 for i in range(ndust + 1)])
grain_size_si_edges = np.logspace(-9, -2, ndust + 1)

# COALA coagulation
dv_max = 1000000 * codeu.get("m") / codeu.get("s")  # vfrag_threshold
Q = 5  # number of points for the Gauss-Legendre quadrature
rhodust_eps = 1e-17  # dust density floor
tau_frac = 10.0  # the source term step moves at least tau_frac * rhodust_eps
K0_multiplier = 1

# Time
t_end = float(os.environ.get("T_END_ORB", "3.0")) * t_orb
cfl_cour = 0.1
cfl_force = 0.1

# Tracked particles: quantiles of max_j |delta_v_j| over the particles
track_quantiles = [0.5, 0.9, 0.99, 1.0]
i_main_track = 2  # particle shown in the main figure
record_every_iter = 1  # record the tracked particles every n iterations

# Standalone Coala integration
coeff_CFL = 0.3  # CFL coefficient of the Coala SSPRK3 sub-cycling
n_sub_coala = 1  # sub-intervals per record interval (dv taken at the middle of each)
coala_eps_factor = float(os.environ.get("COALA_EPS_FACTOR", "1e-20"))  # Coala g floor / Shamrock

# Plot
n_plot_times = 6
cmap = "plasma"
dpi = 250
SINGLE_COLUMN_WIDTH = 88 / 25.4  # in, A&A single column

# Paths
sim_folder = f"_to_trash/coala_frozen_box_{nside}_{ndust}/"
history_file = sim_folder + "tracked_history.npz"

# %%
# Dust size distribution and COALA tables
# ------------------------------------------

mrn_distribution = DustMRNDistribution(
    codeu, mrn_pow, mrn_cutoff_si, grain_size_si_edges, rho_grains_si_edges
)

massgrid_edges = mrn_distribution.massgrid_edges

K0 = np.pi * ((4.0 / 3.0) * np.pi * mrn_distribution.rho_grains[0]) ** (-2.0 / 3.0)
K0 *= K0_multiplier

tabflux_coag = coala.coala_precalc_tabflux_coag(K0, ndust, Q, massgrid_edges)

# %%
# Setup: random particles at rest in a periodic box, frozen
# ------------------------------------------

if shamrock.sys.world_rank() == 0:
    os.makedirs(sim_folder, exist_ok=True)

ctx = shamrock.Context()
ctx.pdata_layout_new()

model = shamrock.get_Model_SPH(context=ctx, vector_type="f64_3", sph_kernel="M6")

cfg = model.gen_default_config()
cfg.set_artif_viscosity_VaryingCD10(
    alpha_min=0.0, alpha_max=1, sigma_decay=0.1, alpha_u=1, beta_AV=2
)
cfg.set_dust_mode_monofluid_tva(
    nvar=ndust,
    pure_diffusion_mode=True,  # dv/dt = 0 and du/dt = 0
    C_1_fluid=0.1,
    C_drift=1.0,
    cfl_density_threshold=1e-50,
    disable_dust_fluid_derivatives=True,  # ds_j/dt = 0 except the coagulation source term
)
cfg.set_dust_drag_epstein(gamma, mrn_distribution.grain_size, mrn_distribution.rho_grains)
cfg.set_dust_evol_coala_coag(rhodust_eps, dv_max, massgrid_edges, tabflux_coag, tau_frac=tau_frac)
cfg.set_neigh_cache_strategy(NeighCacheStrategy.SingleStage)
cfg.set_particle_tracking(True)
cfg.set_boundary_periodic()
cfg.set_units(codeu)
cfg.set_eos_isothermal(cs)
cfg.print_status()
model.set_solver_config(cfg)

model.init_scheduler(int(1e8), 1)

# cubic lattice with nside^3 particles, remapped to random positions in the box
bmin = (-box_size / 2, -box_size / 2, -box_size / 2)
bmax = (box_size / 2, box_size / 2, box_size / 2)
model.resize_simulation_box(bmin, bmax)

setup = model.get_setup()
gen = setup.make_generator_lattice_cubic(box_size / nside, bmin, bmax)
setup.apply_setup(gen)

rng = np.random.default_rng(seed)


def random_position(r):
    return tuple(rng.uniform(-box_size / 2, box_size / 2, size=3))


model.remap_positions(random_position)

npart = model.get_total_part_count()
totmass = rho_0 * box_size**3
model.set_particle_mass(totmass / npart)
print(f"npart = {npart}, pmass = {model.get_particle_mass()}")

model.set_cfl_cour(cfl_cour)
model.set_cfl_force(cfl_force)

# first step with dt = 0 to get h and rho for the random positions
model.set_dt(0.0)
model.timestep()


# dust injection: uniform epsilon_j = epsilon_base * mrn_weight_j
def compute_sj_new_j(patchdata, j):
    pmass = model.get_particle_mass()
    rho = pmass * (model.get_hfact() / np.array(patchdata["hpart"])) ** 3
    return np.sqrt(rho * epsilon_base * mrn_distribution.mrn_weight[j])


for k in range(ndust):
    model.overwrite_field_value_f64("s_j", lambda pdat, k=k: compute_sj_new_j(pdat, k), k)

# step with dt = 0 to compute delta_v with the injected dust
model.set_dt(0.0)
model.timestep()
t_start = model.get_time()

# %%
# Tracked particles
# ------------------------------------------


def collect_tracked(dic, idx):
    pmass = model.get_particle_mass()
    hfact = model.get_hfact()
    s_j = dic["s_j"].reshape(-1, ndust)
    delta_v = dic["delta_v"].reshape(-1, ndust, 3)
    rho = pmass * (hfact / np.array(dic["hpart"])) ** 3
    return {
        "t": model.get_time(),
        "xyz": dic["xyz"][idx],
        "rho": rho[idx],
        "s_j": s_j[idx],
        "delta_v": delta_v[idx],
        # total dust mass per bin over all the particles: sum_a m_a eps_j,a
        "dust_mass_j": np.sum(pmass * s_j**2 / rho[:, None], axis=0),
    }


dic = ctx.collect_data()
dv_part = np.max(np.linalg.norm(dic["delta_v"].reshape(-1, ndust, 3), axis=-1), axis=1)
order = np.argsort(dv_part)
idx_sorted = [int(order[min(int(q * len(order)), len(order) - 1)]) for q in track_quantiles]
tracked_ids = [int(dic["part_id"][i]) for i in idx_sorted]
for q, i in zip(track_quantiles, idx_sorted):
    print(f"tracked particle id = {dic['part_id'][i]}, quantile {q}, max|dv| = {dv_part[i]}")

history = {k: [] for k in ["t", "xyz", "rho", "s_j", "delta_v", "dust_mass_j"]}


def record():
    dic = ctx.collect_data()
    part_id = np.array(dic["part_id"])
    idx = [int(np.flatnonzero(part_id == pid)[0]) for pid in tracked_ids]
    for k, v in collect_tracked(dic, idx).items():
        history[k].append(v)


# %%
# Run
# ------------------------------------------

record()
while model.get_time() < t_end:
    model.evolve_until(t_end, niter_max=record_every_iter)
    record()

if shamrock.sys.world_rank() == 0:
    np.savez(history_file, **{k: np.array(v) for k, v in history.items()})

# %%
# Standalone Coala integration of the tracked particles
# ------------------------------------------
#
# For each tracked particle, g_j = rho_d_j / (m_{j+1} - m_j) at the first record
# (right after the dust injection) is evolved by ``coala.compute_coag_k0_kdv``
# over each record interval, with dv_ij = |delta_v_j - delta_v_i| from the
# delta_v of that particle linearly interpolated in time (same pair speed as in
# the Shamrock kernel, with the same vfrag_threshold cut).

data = np.load(history_file)
t_rec = data["t"]
rho_rec = data["rho"]  # (nrec, ntrack)
s_j_rec = data["s_j"]  # (nrec, ntrack, ndust)
delta_v_rec = data["delta_v"]  # (nrec, ntrack, ndust, 3)
xyz_rec = data["xyz"]  # (nrec, ntrack, 3)
dust_mass_j_rec = data["dust_mass_j"]  # (nrec, ndust), whole box
ntrack = len(track_quantiles)

# keep the last record of identical times
keep = np.append(np.diff(t_rec) > 0, True)
t_rec, rho_rec, s_j_rec, delta_v_rec, xyz_rec, dust_mass_j_rec = (
    t_rec[keep],
    rho_rec[keep],
    s_j_rec[keep],
    delta_v_rec[keep],
    xyz_rec[keep],
    dust_mass_j_rec[keep],
)

dm = massgrid_edges[1:] - massgrid_edges[:-1]

# Coala floor on g. Coala keeps every bin at least at the floor, which adds mass and
# coagulation partners, so the floor is put far below the Shamrock rhodust_eps cut-off
coala_eps = coala_eps_factor * rhodust_eps / np.max(dm)


def delta_v_at(itrack, t):
    """delta_v_j of a tracked particle linearly interpolated in time, shape (ndust, 3)"""
    k = np.clip(np.searchsorted(t_rec, t) - 1, 0, len(t_rec) - 2)
    w = (t - t_rec[k]) / (t_rec[k + 1] - t_rec[k])
    w = np.clip(w, 0.0, 1.0)
    return (1 - w) * delta_v_rec[k, itrack] + w * delta_v_rec[k + 1, itrack]


def dv_matrix(dv_j):
    dv = np.linalg.norm(dv_j[None, :, :] - dv_j[:, None, :], axis=-1)
    return np.where(dv > dv_max, 0.0, dv)


def evolve_coala(itrack):
    rho_d0 = s_j_rec[0, itrack] ** 2
    gij = np.where(rho_d0 > rhodust_eps, rho_d0 / dm, coala_eps)

    rho_d_hist = np.zeros((len(t_rec), ndust))
    rho_d_hist[0] = gij * dm

    for k in range(len(t_rec) - 1):
        t0, t1 = t_rec[k], t_rec[k + 1]
        dt_sub = (t1 - t0) / n_sub_coala
        for isub in range(n_sub_coala):
            t_mid = t0 + (isub + 0.5) * dt_sub
            dv = dv_matrix(delta_v_at(itrack, t_mid))
            gij, _, _ = coala.compute_coag_k0_kdv(
                coala_eps,
                coeff_CFL,
                ndust,
                massgrid_edges,
                gij,
                tabflux_coag,
                dv,
                dt_sub,
            )
        rho_d_hist[k + 1] = gij * dm

    # bins at the floor are empty
    rho_d_hist[rho_d_hist <= coala_eps * dm[None, :]] = 0.0
    return rho_d_hist


eps_shamrock = s_j_rec**2 / rho_rec[:, :, None]  # (nrec, ntrack, ndust)
eps_coala = np.zeros_like(eps_shamrock)
for itrack in range(ntrack):
    print(f"Coala integration of tracked particle {itrack} ({len(t_rec)} records)")
    eps_coala[:, itrack, :] = evolve_coala(itrack) / rho_rec[:, itrack, None]

if shamrock.sys.world_rank() == 0:
    np.savez(
        sim_folder + "eps_comparison.npz",
        t=t_rec,
        xyz=xyz_rec,
        eps_shamrock=eps_shamrock,
        eps_coala=eps_coala,
        grain_size_si=mrn_distribution.grain_size_si,
        dust_mass_j=dust_mass_j_rec,
    )

# %%
# epsilon(s) at several times: Shamrock (solid) vs Coala (dashed)
# ------------------------------------------

grain_size_si = mrn_distribution.grain_size_si
t_plot = np.linspace(t_rec[0], t_rec[-1], n_plot_times)
i_plot = [int(np.argmin(np.abs(t_rec - t))) for t in t_plot]

time_cmap = plt.colormaps[cmap]
time_norm = mcolors.Normalize(vmin=0, vmax=(t_rec[-1] - t_rec[0]) / t_orb)


def plot_particle(itrack, filename):
    fig = plt.figure(figsize=(SINGLE_COLUMN_WIDTH, 4.2), layout="constrained", dpi=dpi)
    ax, ax_err = fig.subplots(2, 1, sharex=True, height_ratios=[3, 1])

    fig.suptitle(f"tracked particle, max$_j |\\Delta v_j|$ quantile {track_quantiles[itrack]}")

    for i in i_plot:
        c = time_cmap(time_norm((t_rec[i] - t_rec[0]) / t_orb))
        ax.plot(grain_size_si, eps_shamrock[i, itrack], color=c, linestyle="-", marker=".")
        ax.plot(grain_size_si, eps_coala[i, itrack], color=c, linestyle="--")

        with np.errstate(invalid="ignore", divide="ignore"):
            rel = eps_shamrock[i, itrack] / eps_coala[i, itrack] - 1
        ax_err.plot(grain_size_si, np.abs(rel), color=c)

    ax.set_xscale("log")
    ax.set_yscale("log")
    eps_max = np.nanmax(eps_shamrock[:, itrack])
    ax.set_ylim(eps_max * 1e-8, eps_max * 3)
    ax.set_ylabel(r"$\epsilon_j$")
    ax.legend(
        handles=[
            Line2D([0], [0], color="0.0", linestyle="-"),
            Line2D([0], [0], color="0.0", linestyle="--"),
        ],
        labels=["Shamrock", "Coala"],
        loc="lower left",
    )

    ax_err.set_xscale("log")
    ax_err.set_yscale("log")
    ax_err.set_ylim(1e-8, 1e1)
    ax_err.set_xlabel(r"grain size $s$ [m]")
    ax_err.set_ylabel(r"$|\epsilon_{\rm Sham} / \epsilon_{\rm Coala} - 1|$")

    sm = cm.ScalarMappable(cmap=time_cmap, norm=time_norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=[ax, ax_err])
    cbar.set_label(r"$t / t_{\rm orb}$")

    fig.align_ylabels()
    plt.savefig(filename)
    return fig


if shamrock.sys.world_rank() == 0:
    for itrack in range(ntrack):
        plot_particle(itrack, sim_folder + f"eps_vs_s_particle_{itrack}.png")
        if itrack != i_main_track:
            plt.close()

    plt.show()

# %%
# Dust mass conservation
# ------------------------------------------
#
# Coagulation only moves mass between bins, so the total dust mass must be
# conserved. Shamrock evolves s_j with the leapfrog, the implicit Delta t_eff
# step clipped at 0 and the rhodust_eps cut-off, which can all break it.
#
# Top: relative error on the total dust mass of the whole box, and on the dust
# mass of each tracked particle (sum_j rho_d,j, Shamrock solid, Coala dashed).
# Bottom: fraction of the dust mass in the last bin, where the mass piles up.

t_axis = (t_rec - t_rec[0]) / t_orb

dust_mass_tot = np.sum(dust_mass_j_rec, axis=1)
rel_err_box = dust_mass_tot / dust_mass_tot[0] - 1

rho_d_sham = s_j_rec**2  # (nrec, ntrack, ndust)
rho_d_coala = eps_coala * rho_rec[:, :, None]
rel_err_part_sham = rho_d_sham.sum(-1) / rho_d_sham[0].sum(-1) - 1
rel_err_part_coala = rho_d_coala.sum(-1) / rho_d_coala[0].sum(-1) - 1

last_bin_frac_box = dust_mass_j_rec[:, -1] / dust_mass_tot
last_bin_frac_sham = rho_d_sham[:, :, -1] / rho_d_sham.sum(-1)
last_bin_frac_coala = rho_d_coala[:, :, -1] / rho_d_coala.sum(-1)

if shamrock.sys.world_rank() == 0:
    np.savez(
        sim_folder + "mass_conservation.npz",
        t=t_rec,
        rel_err_box=rel_err_box,
        rel_err_part_sham=rel_err_part_sham,
        rel_err_part_coala=rel_err_part_coala,
        last_bin_frac_box=last_bin_frac_box,
        last_bin_frac_sham=last_bin_frac_sham,
        last_bin_frac_coala=last_bin_frac_coala,
    )

    fig = plt.figure(figsize=(SINGLE_COLUMN_WIDTH, 4.2), layout="constrained", dpi=dpi)
    ax_m, ax_last = fig.subplots(2, 1, sharex=True)
    track_colors = [plt.colormaps["viridis"](x) for x in np.linspace(0, 0.85, ntrack)]

    ax_m.plot(t_axis, np.abs(rel_err_box), color="0.0", label="whole box")
    for itrack in range(ntrack):
        c = track_colors[itrack]
        lab = f"q = {track_quantiles[itrack]}"
        ax_m.plot(t_axis, np.abs(rel_err_part_sham[:, itrack]), color=c, label=lab)
        ax_m.plot(t_axis, np.abs(rel_err_part_coala[:, itrack]), color=c, linestyle="--")
        ax_last.plot(t_axis, last_bin_frac_sham[:, itrack], color=c)
        ax_last.plot(t_axis, last_bin_frac_coala[:, itrack], color=c, linestyle="--")
    ax_last.plot(t_axis, last_bin_frac_box, color="0.0")

    ax_m.set_yscale("log")
    ax_m.set_ylabel(r"$|M_{\rm d}(t) / M_{\rm d}(0) - 1|$")
    ax_m.legend(loc="lower right", ncol=2)
    ax_last.set_yscale("log")
    ax_last.set_ylabel(r"$M_{{\rm d}, N} / M_{\rm d}$ (last bin)")
    ax_last.set_xlabel(r"$t / t_{\rm orb}$")
    ax_last.legend(
        handles=[
            Line2D([0], [0], color="0.5", linestyle="-"),
            Line2D([0], [0], color="0.5", linestyle="--"),
        ],
        labels=["Shamrock", "Coala"],
        loc="lower right",
    )
    fig.align_ylabels()
    plt.savefig(sim_folder + "dust_mass_conservation.png")
    plt.show()

# %%
# Summary

itrack_plot = i_main_track
mask = (eps_coala[-1, itrack_plot] > 0) & (eps_shamrock[-1, itrack_plot] > 0)
mask &= eps_coala[-1, itrack_plot] > 1e-6 * np.max(eps_coala[-1, itrack_plot])
max_rel = np.max(np.abs(eps_shamrock[-1, itrack_plot][mask] / eps_coala[-1, itrack_plot][mask] - 1))

result = {
    "nside": nside,
    "ndust": ndust,
    "n_records": len(t_rec),
    "t_span_orb": float((t_rec[-1] - t_rec[0]) / t_orb),
    "max_rel_diff_end_main_particle (bins above 1e-6 max)": float(max_rel),
    "eps_tot_shamrock_end": eps_shamrock[-1].sum(axis=-1).tolist(),
    "eps_tot_coala_end": eps_coala[-1].sum(axis=-1).tolist(),
    "eps_tot_start": eps_shamrock[0].sum(axis=-1).tolist(),
    "rel_err_dust_mass_box_end": float(rel_err_box[-1]),
    "max_abs_rel_err_dust_mass_box": float(np.max(np.abs(rel_err_box))),
    "rel_err_dust_mass_particles_shamrock_end": rel_err_part_sham[-1].tolist(),
    "rel_err_dust_mass_particles_coala_end": rel_err_part_coala[-1].tolist(),
}
print("##### Test result #####")
print(result)
if shamrock.sys.world_rank() == 0:
    with open(sim_folder + "test_result.json", "w") as fp:
        json.dump(result, fp, indent=4)
