"""
Frozen dust COALA coagulation: convergence with the time step
=============================================================

Convergence of the Shamrock vs standalone Coala comparison of
``run_coala_frozen_box.py`` with the CFL time step, from runs made with
``CFL_FACTOR`` = 1, 0.5 and 0.25 (the other parameters being the same):

* :math:`\\max_{t,j} |\\Delta\\epsilon_j| / \\Sigma_j \\epsilon_j`, the error of the
  tracked particle (max |delta_v|) with respect to Coala;
* :math:`\\max_t |M_d(t)/M_d(t=0) - 1|`, the dust mass conservation error, for
  the whole box and the tracked particle.

:math:`\\Delta t_{\\rm cfl}` is the typical (median) time step of each run, in
units of t_coag.

This script only reads the results saved by ``run_coala_frozen_box.py``. Run
it with the same environment variables (NSIDE, NDUST) from the folder where
that script was run, e.g. from the build directory:
```bash
for f in 1 0.5 0.25; do
    CFL_FACTOR=$f ./shamrock --sycl-cfg 0:0 --rscript ../examples/sph/run_coala_frozen_box.py
done
python3 ../examples/sph/plot_coala_frozen_box_cfl_convergence.py
```
"""

# %%
# Imports and style (same as the other figures of the paper)
# ------------------------------------------

import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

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

# same blue and orange as the other figures (fig_coupling_a)
color_box = "#2a78d6"
color_track = "#eb6834"

nside = int(os.environ.get("NSIDE", "16"))
ndust = int(os.environ.get("NDUST", "20"))
cfl_factors = [1.0, 0.5, 0.25]
out_folder = f"_to_trash/coala_frozen_box_{nside}_{ndust}_cfl_convergence/"

# %%
# Load the results of each run
# ------------------------------------------

dt_cfl = []
err_eps = []
err_mass_box = []
err_mass_track = []

for f in cfl_factors:
    folder = f"_to_trash/coala_frozen_box_{nside}_{ndust}_cfl{f:g}/"

    with open(folder + "test_result.json", "r") as fp:
        t_coag = json.load(fp)["t_coag_code"]

    eps = np.load(folder + "eps_comparison.npz")
    eps_sham = eps["eps_shamrock"][:, 0, :]  # (nrec, ndust), tracked particle
    eps_coala = eps["eps_coala"][:, 0, :]
    t = eps["t"]

    mass = np.load(folder + "mass_conservation.npz")

    dt_cfl.append(np.median(np.diff(t)) / t_coag)
    err_eps.append(
        np.max(np.abs(eps_sham - eps_coala) / np.sum(eps_coala, axis=1, keepdims=True))
    )
    err_mass_box.append(np.max(np.abs(mass["rel_err_box"])))
    err_mass_track.append(np.max(np.abs(mass["rel_err_part_sham"][:, 0])))

dt_cfl = np.array(dt_cfl)
cfl = np.array(cfl_factors)
results = {
    "cfl_factor": cfl_factors,
    "dt_cfl_over_t_coag": dt_cfl.tolist(),
    "max_eps_err": err_eps,
    "max_mass_err_box": err_mass_box,
    "max_mass_err_max_dv_particle": err_mass_track,
}
print(json.dumps(results, indent=4))


def order(err):
    """Mean convergence order between the runs"""
    return np.polyfit(np.log(dt_cfl), np.log(err), 1)[0]


for name in ["max_eps_err", "max_mass_err_box", "max_mass_err_max_dv_particle"]:
    print(f"{name}: order {order(results[name]):.2f}")

# %%
# Plot
# ------------------------------------------
#
# Top: error with respect to Coala. Bottom: dust mass conservation error.

os.makedirs(out_folder, exist_ok=True)

# Top panel: equal relative scaling on both axes (one decade in x has the same
# length as one decade in y), so a convergence order p appears as a slope p.
# The bottom panel spans too many decades for that, it uses a fixed aspect.
xlim = (0.16, 1.5)
ylim_eps = (2.4e-4, 7.5e-4)
ylim_mass = (2e-5, 6e-3)


def decades(lim):
    return np.log10(lim[1] / lim[0])


box_eps = decades(ylim_eps) / decades(xlim)
box_mass = 0.6

# axes width ~2.4 in, plus room for labels
fig_height = 2.4 * (box_eps + box_mass) + 1.0
fig = plt.figure(figsize=(3.4, fig_height), layout="constrained", dpi=250)
ax_eps, ax_mass = fig.subplots(
    2, 1, sharex=True, gridspec_kw={"height_ratios": [box_eps, box_mass]}
)

ax_eps.plot(
    cfl,
    err_eps,
    color=color_track,
    marker="o",
    markersize=4,
    label=rf"max $|\Delta v|$ particle (order {order(err_eps):.1f})",
)
ax_eps.set_ylabel(r"$\max_{t,j} |\Delta\epsilon_j|/\Sigma_j\epsilon_j$")

ax_mass.plot(
    cfl,
    err_mass_box,
    color=color_box,
    marker="s",
    markersize=4,
    label=f"whole box (order {order(err_mass_box):.1f})",
)
ax_mass.plot(
    cfl,
    err_mass_track,
    color=color_track,
    marker="o",
    markersize=4,
    label=rf"max $|\Delta v|$ particle (order {order(err_mass_track):.1f})",
)
ax_mass.set_ylabel(r"$\max_t |M_d(t)/M_d(t=0) - 1|$")

for ax in [ax_eps, ax_mass]:
    ax.set_xscale("log")
    ax.set_yscale("log")
ax_mass.set_xlim(*xlim)
ax_eps.set_ylim(*ylim_eps)
ax_mass.set_ylim(*ylim_mass)
ax_eps.set_box_aspect(box_eps)
ax_mass.set_box_aspect(box_mass)
ax_eps.legend(loc="lower right")
ax_mass.legend(loc="upper left")

# bottom axis: CFL multiplier (C_cour = C_force = 0.1 for a multiplier of 1),
# top axis: the corresponding time step in units of t_coag
ax_mass.set_xlabel("CFL multiplier")
ax_mass.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax_mass.set_xticks(cfl, [f"{f:g}" for f in cfl_factors])

# Delta t_cfl / t_coag is proportional to the multiplier
dt_per_cfl = dt_cfl[0] / cfl[0]
ax_top = ax_eps.secondary_xaxis(
    "top", functions=(lambda f: f * dt_per_cfl, lambda d: d / dt_per_cfl)
)
ax_top.set_xlabel(r"$\Delta t_{\rm cfl} / t_{\rm coag}$")
ax_top.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax_top.set_xticks(dt_cfl, [f"{d:.1e}" for d in dt_cfl])
fig.align_ylabels()

for ext in ["png", "pdf"]:
    plt.savefig(out_folder + f"cfl_convergence.{ext}")

with open(out_folder + "cfl_convergence.json", "w") as fp:
    json.dump(results, fp, indent=4)

plt.show()
