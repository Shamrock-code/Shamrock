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

The particle with the largest :math:`\\max_j |\\Delta v_j|` is tracked, and
its :math:`s_j`, :math:`\\rho` and :math:`\\Delta v_j` are recorded every step.
Its initial :math:`\\rho_{{\\rm d},j}` is then evolved by the
standalone Coala solver (``compute_coag_k0_kdv``, as in ``run_coala.py``) with
the :math:`\\Delta v_j(t)` of that particle interpolated in time from the
records. Both should match. The total dust mass conservation is also checked.

Environment variables: NSIDE (particles = NSIDE^3, default 16), NDUST (number
of dust bins, default 20), CFL_FACTOR (multiplies every CFL coefficient,
default 1), T_END_TCOAG (duration in units of the initial coagulation time
t_coag of the tracked particle, default 4).

The box has no orbit, so times are given in units of t_coag, the initial
growth time of the mass-weighted mean grain size of the tracked particle:

.. math::
    t_{\\rm coag} = \\left.\\frac{\\langle s \\rangle}{{\\rm d}\\langle s \\rangle / {\\rm d}t}\\right|_{t=0},
    \\qquad \\langle s \\rangle = \\frac{\\sum_j \\rho_{{\\rm d},j}\\, s_j}{\\sum_j \\rho_{{\\rm d},j}},
    \\qquad \\frac{{\\rm d}\\langle s \\rangle}{{\\rm d}t}
    = \\frac{\\sum_j S_j\\, (s_j - \\langle s \\rangle)}{\\sum_j \\rho_{{\\rm d},j}},

with :math:`S_j` the COALA coagulation source term of the particle at t = 0.
(The collision time 1/(n sigma Delta v) is not used: it is dominated by the
very numerous smallest grains and is orders of magnitude shorter than the
time over which the size distribution evolves.)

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

# Same style as the other figures of the paper (e.g. fig_coupling_a): matplotlib
# defaults with serif fonts, single column width
mpl.rcdefaults()
mpl.rcParams.update(
    {
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 9,
        "legend.fontsize": 7,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "lines.linewidth": 1.2,
        # grayed dashed grid and boxed legends
        "axes.grid": True,
        "axes.grid.which": "both",
        "grid.color": "0.6",
        "grid.linestyle": "--",
        "grid.linewidth": 0.4,
        "grid.alpha": 0.5,
        "legend.frameon": True,
        "legend.framealpha": 1.0,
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
t_end_tcoag = float(os.environ.get("T_END_TCOAG", "4.0"))  # duration in units of t_coag
cfl_factor = float(os.environ.get("CFL_FACTOR", "1.0"))  # multiplies every CFL coefficient
cfl_cour = 0.1 * cfl_factor
cfl_force = 0.1 * cfl_factor

# Tracked particles: quantiles of max_j |delta_v_j| over the particles
# Tracked particle: the one with the largest max_j |delta_v_j|
record_every_iter = 1  # record the tracked particles every n iterations

# Standalone Coala integration
coeff_CFL = 0.3  # CFL coefficient of the Coala SSPRK3 sub-cycling
n_sub_coala = 1  # sub-intervals per record interval (dv taken at the middle of each)
coala_eps_factor = float(os.environ.get("COALA_EPS_FACTOR", "1e-20"))  # Coala g floor / Shamrock

# Plot
n_plot_times = 6
cmap = "plasma"
dpi = 250
SINGLE_COLUMN_WIDTH = 3.4  # in, single column (as fig_coupling_a)

# Paths
sim_folder = f"_to_trash/coala_frozen_box_{nside}_{ndust}_cfl{cfl_factor:g}/"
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
# Cache of the simulation results
# ------------------------------------------
#
# The records of the tracked particle and the Coala integration are saved in
# ``sim_folder``. If they exist with the same parameters, the simulation (and
# the Coala integration) are skipped, so that the figures can be edited and the
# script rerun quickly. Set FORCE_RUN=1 to rerun anyway.

if shamrock.sys.world_rank() == 0:
    os.makedirs(sim_folder, exist_ok=True)

run_meta_file = sim_folder + "run_meta.json"
coala_meta_file = sim_folder + "coala_meta.json"
coala_file = sim_folder + "eps_comparison.npz"
force_run = os.environ.get("FORCE_RUN", "0") == "1"

run_params = {
    "nside": nside,
    "ndust": ndust,
    "seed": seed,
    "cfl_factor": cfl_factor,
    "t_end_tcoag": t_end_tcoag,
    "epsilon_base": epsilon_base,
    "rhodust_eps": rhodust_eps,
    "tau_frac": tau_frac,
    "dv_max": dv_max,
    "Q": Q,
    "K0_multiplier": K0_multiplier,
    "record_every_iter": record_every_iter,
}
coala_params = {
    "run": run_params,
    "coeff_CFL": coeff_CFL,
    "n_sub_coala": n_sub_coala,
    "coala_eps_factor": coala_eps_factor,
}


def load_cache_meta(meta_file, params):
    """Return the cached metadata if it exists and matches params, else None"""
    if force_run or not os.path.exists(meta_file):
        return None
    with open(meta_file, "r") as fp:
        meta = json.load(fp)
    if meta.get("params") != json.loads(json.dumps(params)):
        print(f"cache {meta_file} has other parameters, ignoring it")
        return None
    return meta


def dv_matrix(dv_j):
    """Pair speed |delta_v_j - delta_v_i| with the vfrag_threshold cut of the Shamrock kernel"""
    dv = np.linalg.norm(dv_j[None, :, :] - dv_j[:, None, :], axis=-1)
    return np.where(dv > dv_max, 0.0, dv)


def compute_t_coag(rho_d_j, delta_v_j):
    """Growth time of the mass-weighted mean grain size from the COALA source term"""
    s_bin = mrn_distribution.grain_size_si
    S_coag = coala.coala_coag_source_term_k0(
        ndust, massgrid_edges, rho_d_j, rhodust_eps, tabflux_coag, delta_v_j
    )
    s_mean = np.sum(rho_d_j * s_bin) / np.sum(rho_d_j)
    ds_mean_dt = np.sum(S_coag * (s_bin - s_mean)) / np.sum(rho_d_j)
    return s_mean / ds_mean_dt


run_meta = load_cache_meta(run_meta_file, run_params)
if run_meta is not None and os.path.exists(history_file):
    print(f"Using the cached simulation results in {sim_folder}")
    t_coag = run_meta["t_coag"]
else:
    run_meta = None

if run_meta is None:
    # %%
    # Setup: random particles at rest in a periodic box, frozen
    # ------------------------------------------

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
        C_1_fluid=0.1 * cfl_factor,
        C_drift=1.0 * cfl_factor,
        cfl_density_threshold=1e-50,
        disable_dust_fluid_derivatives=True,  # ds_j/dt = 0 except the coagulation source term
    )
    cfg.set_dust_drag_epstein(gamma, mrn_distribution.grain_size, mrn_distribution.rho_grains)
    cfg.set_dust_evol_coala_coag(
        rhodust_eps, dv_max, massgrid_edges, tabflux_coag, tau_frac=tau_frac
    )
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
    i_max = int(np.argmax(dv_part))
    tracked_ids = [int(dic["part_id"][i_max])]
    print(f"tracked particle id = {tracked_ids[0]}, max_j |dv_j| = {dv_part[i_max]}")

    s_j_track = dic["s_j"].reshape(-1, ndust)[i_max]
    dv_track = dic["delta_v"].reshape(-1, ndust, 3)[i_max]
    t_coag = compute_t_coag(s_j_track**2, dv_track)
    t_end = t_start + t_end_tcoag * t_coag
    print("##### t_coag #####")
    print(f"t_coag = {t_coag} [code units] = {t_coag * codeu.to('s')} [s]")
    print(f"t_coag = {t_coag / t_orb} orbits at R0 = {R0} au (for reference only)")
    print(f"t_end = {t_end_tcoag} t_coag")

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
        with open(run_meta_file, "w") as fp:
            json.dump(
                {"params": run_params, "t_coag": t_coag, "t_start": t_start},
                fp,
                indent=4,
            )

print("##### t_coag #####")
print(f"t_coag = {t_coag} [code units] = {t_coag * codeu.to('s')} [s]")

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
ntrack = rho_rec.shape[1]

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

# the Coala cache is only valid for the current simulation results
coala_meta = load_cache_meta(coala_meta_file, coala_params)
if (
    coala_meta is not None
    and run_meta is not None
    and os.path.exists(coala_file)
    and coala_meta.get("history_mtime") == os.path.getmtime(history_file)
):
    print(f"Using the cached Coala integration in {coala_file}")
    eps_coala = np.load(coala_file)["eps_coala"]
else:
    eps_coala = np.zeros_like(eps_shamrock)
    for itrack in range(ntrack):
        print(f"Coala integration of tracked particle {itrack} ({len(t_rec)} records)")
        eps_coala[:, itrack, :] = evolve_coala(itrack) / rho_rec[:, itrack, None]

    if shamrock.sys.world_rank() == 0:
        np.savez(
            coala_file,
            t=t_rec,
            xyz=xyz_rec,
            eps_shamrock=eps_shamrock,
            eps_coala=eps_coala,
            grain_size_si=mrn_distribution.grain_size_si,
            dust_mass_j=dust_mass_j_rec,
        )
        with open(coala_meta_file, "w") as fp:
            json.dump(
                {
                    "params": coala_params,
                    "history_mtime": os.path.getmtime(history_file),
                },
                fp,
                indent=4,
            )

# %%
# epsilon(s) at several times: Shamrock (solid) vs Coala (dashed)
# ------------------------------------------

grain_size_si = mrn_distribution.grain_size_si
t_plot = np.linspace(t_rec[0], t_rec[-1], n_plot_times)
i_plot = [int(np.argmin(np.abs(t_rec - t))) for t in t_plot]

# truncated so that the last times end at orange rather than yellow (readability)
time_cmap = mcolors.ListedColormap(plt.colormaps[cmap](np.linspace(0.0, 0.92, 256)))
time_norm = mcolors.Normalize(vmin=0, vmax=(t_rec[-1] - t_rec[0]) / t_coag)


def plot_particle(itrack, filename):
    fig = plt.figure(figsize=(SINGLE_COLUMN_WIDTH, 3.15), layout="constrained", dpi=dpi)
    ax, ax_err = fig.subplots(2, 1, sharex=True, height_ratios=[3, 1])

    for i in i_plot:
        c = time_cmap(time_norm((t_rec[i] - t_rec[0]) / t_coag))
        ax.plot(
            grain_size_si,
            eps_shamrock[i, itrack],
            color=c,
            linestyle="-",
            marker=".",
            markersize=4,
        )
        ax.plot(grain_size_si, eps_coala[i, itrack], color=c, linestyle="--")

        err = (eps_shamrock[i, itrack] - eps_coala[i, itrack]) / np.sum(eps_coala[i, itrack])
        ax_err.plot(grain_size_si, np.abs(err), color=c)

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
        handlelength=1.5,
        handletextpad=0.4,
        borderaxespad=0.2,
    )

    ax_err.set_xscale("log")
    ax_err.set_yscale("log")
    ax_err.set_ylim(1e-12, 1e-2)
    ax_err.set_yticks([1e-12, 1e-9, 1e-6, 1e-3])
    ax_err.set_xlabel(r"grain size $s$ [m]")
    # small sum: mathtext has no \textstyle
    ax_err.set_ylabel(r"$|\Delta\epsilon_j|/\Sigma_j\epsilon_j$")

    sm = cm.ScalarMappable(cmap=time_cmap, norm=time_norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=[ax, ax_err])
    cbar.set_label(r"$t / t_{\rm coag}$")

    fig.align_ylabels()
    for ext in ["png", "pdf"]:
        plt.savefig(f"{filename}.{ext}")
    return fig


if shamrock.sys.world_rank() == 0:
    for itrack in range(ntrack):
        plot_particle(itrack, sim_folder + "eps_vs_s_max_dv_particle")

    plt.show()

# %%
# Dust mass conservation
# ------------------------------------------
#
# Coagulation only moves mass between bins, so the total dust mass must be
# conserved. Shamrock evolves s_j with the leapfrog, the implicit Delta t_eff
# step clipped at 0 and the rhodust_eps cut-off, which can all break it.
#
# The error converges with the CFL factor (CFL_FACTOR), and it is amplified
# here by the very low resolution of the box. The dust mass could be conserved
# to machine precision by applying the coagulation source term with an
# operator split (in rho_d space, outside of the leapfrog), as the standalone
# Coala does. This is not done since the coupling is meant to be used later
# with hierarchical timestepping, which is leapfrog based, and where an
# operator split would be much more complex.
#
# Signed relative error on the total dust mass of the whole box (Shamrock) and
# on the dust mass sum_j rho_d,j of the tracked particle (Shamrock solid, Coala
# dashed). Linear axis, since the error changes sign.

t_axis = (t_rec - t_rec[0]) / t_coag

dust_mass_tot = np.sum(dust_mass_j_rec, axis=1)
rel_err_box = dust_mass_tot / dust_mass_tot[0] - 1

rho_d_sham = s_j_rec**2  # (nrec, ntrack, ndust)
rho_d_coala = eps_coala * rho_rec[:, :, None]
rel_err_part_sham = rho_d_sham.sum(-1) / rho_d_sham[0].sum(-1) - 1
rel_err_part_coala = rho_d_coala.sum(-1) / rho_d_coala[0].sum(-1) - 1

if shamrock.sys.world_rank() == 0:
    np.savez(
        sim_folder + "mass_conservation.npz",
        t=t_rec,
        t_coag=t_coag,
        rel_err_box=rel_err_box,
        rel_err_part_sham=rel_err_part_sham,
        rel_err_part_coala=rel_err_part_coala,
    )

    fig = plt.figure(figsize=(SINGLE_COLUMN_WIDTH, 2.5), layout="constrained", dpi=dpi)
    ax_m = fig.subplots()

    # same blue and orange as the source-term coupling figure (fig_coupling_a)
    color_box = "#2a78d6"
    color_track = "#eb6834"
    ax_m.plot(t_axis, rel_err_box, color=color_box, label="whole box (Shamrock)")
    track_colors = [color_track] * ntrack
    for itrack in range(ntrack):
        c = track_colors[itrack]
        ax_m.plot(
            t_axis,
            rel_err_part_sham[:, itrack],
            color=c,
            label=r"max $|\Delta v|$ particle (Shamrock)",
        )
        ax_m.plot(
            t_axis,
            rel_err_part_coala[:, itrack],
            color=c,
            linestyle="--",
            label=r"max $|\Delta v|$ particle (Coala)",
        )
    ax_m.axhline(0, color="0.5", linewidth=0.5)

    ax_m.set_ylabel(r"$M_d(t)/M_d(t=0) - 1$")
    ax_m.set_xlabel(r"$t / t_{\rm coag}$")
    ax_m.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    # extra room below the curves for the legend
    ymin, ymax = ax_m.get_ylim()
    ax_m.set_ylim(ymin - 0.25 * (ymax - ymin), ymax)
    ax_m.legend(loc="lower left", handlelength=1.5, handletextpad=0.4)
    for ext in ["png", "pdf"]:
        plt.savefig(sim_folder + f"dust_mass_conservation.{ext}")
    plt.show()

# %%
# Summary

# max over the bins and the records of |eps_sham - eps_coala| / sum(eps)
max_err = np.max(np.abs(eps_shamrock - eps_coala) / np.sum(eps_coala, axis=-1, keepdims=True))

result = {
    "nside": nside,
    "ndust": ndust,
    "n_records": len(t_rec),
    "t_coag_code": float(t_coag),
    "t_coag_s": float(t_coag * codeu.to("s")),
    "t_span_tcoag": float((t_rec[-1] - t_rec[0]) / t_coag),
    "max_abs_diff_over_eps_tot": float(max_err),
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
