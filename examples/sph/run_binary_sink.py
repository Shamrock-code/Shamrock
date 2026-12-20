"""
Binary black hole dynamics with post-Newtonian corrections
=========================================================

This example demonstrates the orbital dynamics of a binary system
consisting of two stars or black holes represented by sink particles.

The simulation allows the user to investigate the effects of
post-Newtonian (PN) corrections on the binary dynamics.

The following effects can be enabled in the solver configuration:

- 1PN: first-order post-Newtonian correction
- SO: spin-orbit coupling
- SS: spin-spin coupling
- 2PN: second-order post-Newtonian correction
- RR: radiation reaction

Input parameters:
a, e, i, m1, m2, t_simul

Output:
Orbital trajectories of the sink particles over the simulation time.

The simulation can be run on a cluster or a laptop using:

.. code-block:: bash

    mpirun <your parameters> ./shamrock --smi --sycl-cfg 0:0 --rscript ~/run_binary_sink.py

Once the simulation is complete (or while it is running), the
trajectories can be plotted using:

.. code-block:: bash

    python make_plots.py

"""

import matplotlib.pyplot as plt
import numpy as np

import shamrock

# %%
# Use shamrock documentation style for matplotlib
shamrock.matplotlib.set_shamrock_mpl_style()


# %%
# Define the unit system
si = shamrock.UnitSystem()
sicte = shamrock.Constants(si)
codeu = shamrock.UnitSystem(
    unit_time=sicte.year(),
    unit_length=sicte.au(),
    unit_mass=sicte.sol_mass(),
)
ucte = shamrock.Constants(codeu)
G = ucte.G()
eta_sink = 0.5  # Sink accretion radius factor

# %%
# Define the parameters of the binary
m1 = 100.0
m2 = 100.0
a = 1.0
e = 0.9
N_period = 100  # Number of the Newtonian periods for the simulation


T = 2 * np.pi * np.sqrt(a**3 / (G * (m1 + m2)))  # periodof the binary
t_simul = N_period * T


# %%
# Build the SPH model with the sink particles
def build_sink_sph_model(
    positions,
    velocities,
    masses,
    accretion_radii,
    box_extent,
    eta_sink=eta_sink,
    cfl_force=0.01,
    cfl_cour=0.01,
):
    """

    Build an SPH model with sink particles.

    Parameters
    ----------
    positions, velocities : array-like
        Initial positions and velocities of the sink particles.
    masses : array-like
        Masses of the sink particles.
    accretion_radii : array-like
        Accretion radii of the sink particles.
    box_extent : float
        Half-size of the cubic simulation box.
    eta_sink : float
        Sink interaction parameter.
    cfl_force, cfl_cour : float
        Timestep control parameters.

    Returns
    -------
    ctx : shamrock.Context
        SHAMROCK simulation context.
    model : shamrock.Model
        Configured SPH model.

    """

    ctx = shamrock.Context()
    ctx.pdata_layout_new()

    model = shamrock.get_Model_SPH(
        context=ctx,
        vector_type="f64_3",
        sph_kernel="M4",
    )

    # Allow experimental features (required for self-gravity)
    shamrock.enable_experimental_features()
    cfg = model.gen_default_config()
    cfg.set_sink_1pn(True)

    # Disable direct self-gravity in this simple example
    cfg.set_self_gravity_none()
    cfg.set_artif_viscosity_Constant(alpha_u=1.0, alpha_AV=1.0, beta_AV=2.0)
    cfg.set_particle_mass(1e-6)
    cfg.set_eos_isothermal(1.0)
    cfg.set_show_cfl_detail(True)
    cfg.set_eta_sink(eta_sink)
    cfg.set_cfl_force(cfl_force)
    cfg.set_cfl_cour(cfl_cour)

    # Set code units
    cfg.set_units(codeu)

    model.set_solver_config(cfg)

    # Initialize the scheduler BEFORE adding sink particles.
    model.init_scheduler(int(1e7), 1)

    # Add sink particles
    for position, velocity, mass, accretion_radius in zip(
        positions,
        velocities,
        masses,
        accretion_radii,
    ):
        model.add_sink(
            mass,
            tuple(position),
            tuple(velocity),
            accretion_radius,
        )

    # Set simulation box
    ext = box_extent
    bmin = (-ext, -ext, -ext)
    bmax = (ext, ext, ext)

    model.resize_simulation_box(bmin, bmax)

    return ctx, model


# %%
# Extract sink positions from the model
def get_sink_positions(model):
    """

    Retrieve the positions and velocities of sink particles.

    Parameters
    ----------
    model : shamrock.Model
        SHAMROCK model containing the sink particles.

    Returns
    -------
    positions : list of tuple
        Positions of the sink particles.
    velocities : list of tuple
        Velocities of the sink particles.

    """

    sinks = model.get_sinks()

    positions = [tuple(sink["pos"]) for sink in sinks]
    velocities = [tuple(sink["velocity"]) for sink in sinks]

    return positions, velocities


# %%
def to_com_frame(velocities, masses):
    """

    Correct sink velocities to ensure zero total momentum.

    Parameters
    ----------
    velocities : array-like
        Velocities of the sink particles.
    masses : array-like
        Masses of the sink particles.

    Returns
    -------
    list of tuple
        Corrected velocities with zero total momentum.

    """
    masses = np.asarray(masses)
    vels = np.asarray(velocities)

    v_com = np.sum(
        masses[:, np.newaxis] * vels,
        axis=0,
    ) / np.sum(masses)

    return [tuple(v - v_com) for v in vels]


# %%
# Run a simple orbit evolution and collect sink snapshots
def run_sim(model, max_time, use_dt=None):
    """
    Run the simulation and record sink particle snapshots.

    Parameters
    ----------
    model : shamrock.Model
        SHAMROCK simulation model.
    max_time : float
        Maximum simulation time.
    use_dt : float, optional
        Fixed timestep. If None, the model uses its default timestep.

    Returns
    -------
    list of dict
        Snapshots containing the simulation time, sink positions
        and sink velocities.
    """
    snapshots = []

    while model.get_time() < max_time:
        current_time = model.get_time()

        if use_dt is None:
            model.timestep()
        else:
            model.evolve_once_override_time(
                current_time,
                use_dt,
            )

        positions, velocities = get_sink_positions(model)

        snapshots.append(
            {
                "time": model.get_time(),
                "positions": positions,
                "velocities": velocities,
            }
        )

    return snapshots


# %%
# Plot complete orbital trajectories
def plot_orbit_trajectory(snapshots, suptitle):
    """
    Plot the orbital trajectories of sink particles.

    Parameters
    ----------
    snapshots : list of dict
        Simulation snapshots containing the time, sink positions and velocities.
    suptitle : str
        Title for the entire figure.

    Returns
    -------
    None
    """

    sinks_positions = np.array([snap["positions"] for snap in snapshots])

    nstep, nsink, ndim = sinks_positions.shape

    print(sinks_positions.shape)

    fig = plt.figure(figsize=(12, 5))
    fig.suptitle(suptitle)

    # 3D plot
    ax3d = fig.add_subplot(121, projection="3d")

    for isink in range(nsink):
        ax3d.plot(
            sinks_positions[:, isink, 0],
            sinks_positions[:, isink, 1],
            sinks_positions[:, isink, 2],
            "o-",
            label=f"Sink {isink + 1}",
            markersize=3,
            linewidth=1,
        )

    ax3d.set_xlabel("x (AU)")
    ax3d.set_ylabel("y (AU)")
    ax3d.set_zlabel("z (AU)")
    ax3d.set_title("3D Orbit")
    ax3d.legend()
    ax3d.set_aspect("equal")

    # 2D plot (xy plane)
    ax2d = fig.add_subplot(122)

    for isink in range(nsink):
        ax2d.plot(
            sinks_positions[:, isink, 0],
            sinks_positions[:, isink, 1],
            "o-",
            label=f"Sink {isink + 1}",
            markersize=1,
            linewidth=1,
        )

    ax2d.set_xlabel("x (AU)")
    ax2d.set_ylabel("y (AU)")
    ax2d.set_title("Orbit (xy plane)")
    ax2d.legend()
    ax2d.set_aspect("equal")
    ax2d.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.show()


_x1, _x2, _v1, _v2 = shamrock.phys.get_binary_rotated(
    m1=m1,
    m2=m2,
    a=a,
    e=e,
    nu=0.0,
    G=G,
    roll=0.0,
    pitch=0.0,
    yaw=0.0,
)

ctx, model = build_sink_sph_model(
    positions=[_x1, _x2],
    velocities=[_v1, _v2],
    masses=[m1, m2],
    accretion_radii=[1, 1],
    box_extent=3,
    eta_sink=eta_sink,
)

snapshots = run_sim(
    model,
    t_simul,
    use_dt=None,
)

plot_orbit_trajectory(
    snapshots,
    "Elliptical orbit",
)
