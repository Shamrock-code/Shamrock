"""
CI test: substepping of the external forces (RESPA)
====================================================

Checks the substepping of the external forces (hybrid leapfrog of Liptai & Price 2019,
MNRAS 485, 819, Sec. 6.3, in the Newtonian limit):

1. Without any fast acceleration (no external force, no sink), a step with substepping is a
   single zero-acceleration substep, so the run must be bitwise identical to the same run
   without substepping.
2. A small gas blob on a Keplerian orbit around a point mass: the SPH step is no longer limited
   by the external force, several substeps are used per step, and the blob follows the
   analytic circular orbit, with and without substepping.
3. The same blob around a sink particle: the gas <-> sink gravity is integrated with the same
   (sub)steps on both sides, so the total momentum is conserved to round-off, and two identical
   runs are bitwise identical (determinism).
4. A Lense-Thirring external force with velocity dissipation (velocity dependent, so integrated
   by the implicit / explicit substep kicks), and a dump / reload in the middle of the run gives
   the same result as the continuous run.
5. The same blob around an equal mass binary of sinks: the sink <-> sink timestep limits the
   substeps instead of the SPH step, and the binary orbit matches the run without substepping.
6. A blob with a bulk velocity and velocity dissipation: the SPH forces conserve the momentum, so
   the mean velocity decays as exp(-eta t), and the frozen particles keep their velocity.
7. A blob orbiting a spinning black hole (G = c = M = 1) whose spin is tilted out of the orbital
   plane: the Lense-Thirring force builds a vertical velocity, and the run matches the one without
   substepping.
8. An eccentric binary of sinks (e = 0.8): a SPH step covers a large part of the orbit, so the
   substeps must get shorter at the pericenter for the orbit to be conserved.
9. A blob with a strong velocity dissipation: the substeps resolve the damping time, so the mean
   velocity decays as exp(-eta t) without changing sign.
10. A converging flow slowed down by velocity dissipation, with and without self gravity: the
   Cullen & Dehnen viscosity switch sees the external forces, so it stays off.
11. A blob close to a sink: the substeps resolve the dynamical time of the innermost particle.
12. The accelerations of the gas and of the sink in the conservation log cancel out, and the
   gravitational wave output is the same with and without substepping.
"""

import ctypes
import os
import re
import sys
import tempfile

import numpy as np

import shamrock

shamrock.enable_experimental_features()

si = shamrock.UnitSystem()
sicte = shamrock.Constants(si)
codeu = shamrock.UnitSystem(
    unit_time=sicte.year(),
    unit_length=sicte.au(),
    unit_mass=sicte.sol_mass(),
)
ucte = shamrock.Constants(codeu)
G = ucte.G()

CENTRAL_MASS = 1.0
R_ORBIT = 1.0
ECC = 0.8  # eccentricity of the eccentric binary
A_BINARY = 0.1  # binary period 2 pi sqrt(A^3 / (G M)) ~ 0.0316 yr
BLOB_HALF_SIZE = 0.05
DR = 0.012

DUMP_NAME = "substepping_test.sham"


def is_root():
    return shamrock.sys.world_rank() == 0


def make_model(substepping, central="none", gw=False):
    """
    central: "none" (gas cube at rest-ish, no fast acceleration), "point_mass", "sink", "binary",
    "eccentric_binary" (binary of eccentricity ECC starting at the apocenter),
    "lense_thirring" (Lense-Thirring + velocity dissipation, i.e. velocity dependent forces)
    """
    ctx = shamrock.Context()
    ctx.pdata_layout_new()

    model = shamrock.get_Model_SPH(context=ctx, vector_type="f64_3", sph_kernel="M4")

    cfg = model.gen_default_config()
    cfg.set_artif_viscosity_Constant(alpha_u=1.0, alpha_AV=1.0, beta_AV=2.0)
    cfg.set_eos_isothermal(0.05)
    cfg.set_boundary_free()
    cfg.set_units(codeu)
    # particle ids, to compare the particles between runs
    cfg.set_particle_tracking(True)

    if central == "point_mass":
        cfg.add_ext_force_point_mass(CENTRAL_MASS, 0.1)
    elif central == "lense_thirring":
        cfg.add_ext_force_lense_thirring(
            central_mass=CENTRAL_MASS, Racc=0.1, a_spin=0.9, dir_spin=(0.0, 0.0, 1.0)
        )
        # a stronger velocity dependent force
        cfg.add_ext_force_velocity_dissipation(eta=2.0)

    if substepping:
        cfg.set_substepping(True)
    if gw:
        cfg.compute_GW(True)

    # total blob mass ~1e-6 Msun, negligible next to the central mass (the hcp lattice has
    # sqrt(2) particles per dr^3)
    n_part_est = np.sqrt(2) * (2 * BLOB_HALF_SIZE / DR) ** 3
    cfg.set_particle_mass(1e-6 / n_part_est)

    model.set_solver_config(cfg)

    # The Keplerian shear within the blob limits the Courant timestep to a few external force
    # timesteps only, a lower force CFL gives more substeps per step.
    if central != "none":
        model.set_cfl_force(0.05)

    model.init_scheduler(int(1e8), 1)

    model.resize_simulation_box((-2.0, -2.0, -2.0), (2.0, 2.0, 2.0))

    center = (R_ORBIT, 0.0, 0.0) if central != "none" else (0.0, 0.0, 0.0)
    bmin = tuple(c - BLOB_HALF_SIZE for c in center)
    bmax = tuple(c + BLOB_HALF_SIZE for c in center)

    setup = model.get_setup()
    gen = setup.make_generator_lattice_hcp(DR, bmin, bmax)
    setup.apply_setup(gen)

    if central == "none":

        def vel_func(r):
            x, y, z = r
            return (0.1 * np.sin(20 * y), 0.1 * np.sin(20 * z), 0.1 * np.sin(20 * x))

    else:

        def vel_func(r):
            x, y, z = r
            rc = np.sqrt(x * x + y * y)
            vk = np.sqrt(G * CENTRAL_MASS / rc)
            return (-vk * y / rc, vk * x / rc, 0.0)

    model.set_field_value_lambda_f64_3("vxyz", vel_func)

    if central == "sink":
        model.add_sink(CENTRAL_MASS, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.1)
    elif central == "binary":
        # equal mass circular binary of separation A_BINARY, total mass CENTRAL_MASS
        v_bin = 0.5 * np.sqrt(G * CENTRAL_MASS / A_BINARY)
        m_bin = 0.5 * CENTRAL_MASS
        model.add_sink(m_bin, (0.5 * A_BINARY, 0.0, 0.0), (0.0, v_bin, 0.0), 0.005)
        model.add_sink(m_bin, (-0.5 * A_BINARY, 0.0, 0.0), (0.0, -v_bin, 0.0), 0.005)

    elif central == "eccentric_binary":
        r_apo = A_BINARY * (1 + ECC)
        v_apo = np.sqrt(G * CENTRAL_MASS * (1 - ECC) / r_apo)
        for sign in [1.0, -1.0]:
            model.add_sink(
                0.5 * CENTRAL_MASS,
                (sign * 0.5 * r_apo, 0.0, 0.0),
                (0.0, sign * 0.5 * v_apo, 0.0),
                0.001,
            )

    return ctx, model


def collect(ctx):
    dic = ctx.collect_data()
    if not is_root():
        return None
    # sort by particle id so that the comparison does not depend on the patch order
    order = np.argsort(dic["part_id"])
    return {k: v[order] for k, v in dic.items()}


def total_momentum(model, dic):
    pmass = model.get_particle_mass()
    p = pmass * np.sum(dic["vxyz"], axis=0)
    for s in model.get_sinks():
        p = p + s["mass"] * np.array(s["velocity"])
    return p


################################################################################
# 1. no fast acceleration: bitwise identical to the run without substepping
################################################################################
def test_no_fast_forces():
    results = []
    for substepping in [False, True]:
        ctx, model = make_model(substepping, central="none")
        for _ in range(4):
            model.timestep()
        if substepping:
            assert model.get_last_substep_count() == 1
        results.append(collect(ctx))

    if is_root():
        for key in ["xyz", "vxyz", "hpart", "uint"]:
            if not np.array_equal(results[0][key], results[1][key]):
                diff = np.max(np.abs(results[0][key] - results[1][key]))
                raise RuntimeError(
                    f"field {key} differs with substepping and no fast force (max diff {diff})"
                )
        print("test_no_fast_forces: OK")


def evolve_to(model, t_end):
    """evolve until t_end, returns the number of steps and the max number of substeps"""
    n_steps = 0
    max_substeps = 1
    while model.get_time() < t_end:
        model.evolve_until(t_end, niter_max=1)
        n_steps += 1
        max_substeps = max(max_substeps, model.get_last_substep_count())
    return n_steps, max_substeps


################################################################################
# 2. Keplerian blob around a point mass
################################################################################
def run_blob(substepping, central, t_end):
    ctx, model = make_model(substepping, central=central)

    model.timestep()  # zero length first step
    n_steps, max_substeps = evolve_to(model, t_end)

    return ctx, model, n_steps, max_substeps


def test_point_mass():
    t_end = 0.1  # yr, i.e. 1/10 of an orbit
    omega = np.sqrt(G * CENTRAL_MASS / R_ORBIT**3)
    expected_com = np.array([R_ORBIT * np.cos(omega * t_end), R_ORBIT * np.sin(omega * t_end), 0])

    res = {}
    for substepping in [False, True]:
        ctx, model, n_steps, max_substeps = run_blob(substepping, "point_mass", t_end)
        dic = collect(ctx)
        if is_root():
            com = np.mean(dic["xyz"], axis=0)
            lz = np.sum(np.cross(dic["xyz"], dic["vxyz"])[:, 2])
            res[substepping] = (com, lz, n_steps, max_substeps)
            print(
                f"point mass, substepping={substepping}: n_steps={n_steps}, "
                f"max_substeps={max_substeps}, com={com}, expected={expected_com}"
            )

    if is_root():
        com_ref, lz_ref, n_ref, _ = res[False]
        com_sub, lz_sub, n_sub, m_sub = res[True]

        assert m_sub > 1, "expected several substeps per step"
        assert n_sub < n_ref, "expected fewer SPH steps with substepping"
        # the center of mass of the extended blob deviates from the circular orbit at second
        # order in its size, while the two integrations must agree much more closely
        assert np.linalg.norm(com_ref - expected_com) < 5e-3, com_ref - expected_com
        assert np.linalg.norm(com_sub - expected_com) < 5e-3, com_sub - expected_com
        assert np.linalg.norm(com_sub - com_ref) < 1e-4, com_sub - com_ref
        assert abs(lz_sub - lz_ref) < 1e-4 * abs(lz_ref), (lz_sub, lz_ref)
        print("test_point_mass: OK")


################################################################################
# 3. blob around a sink: momentum conservation & determinism
################################################################################
def test_sink():
    t_end = 0.05

    finals = []
    for _ in range(2):
        ctx, model = make_model(True, central="sink")
        model.timestep()
        dic0 = collect(ctx)
        p0 = total_momentum(model, dic0) if is_root() else None

        _, m_sub = evolve_to(model, t_end)
        dic = collect(ctx)

        if is_root():
            p1 = total_momentum(model, dic)
            p_scale = model.get_particle_mass() * len(dic["vxyz"]) * np.sqrt(G * CENTRAL_MASS)
            dp = np.linalg.norm(p1 - p0) / p_scale
            print(f"sink: substeps={m_sub}, momentum change / scale = {dp}")
            assert m_sub > 1, "expected several substeps per step"
            assert dp < 1e-10, f"momentum not conserved: {dp}"
            finals.append((dic, str(model.get_sinks())))

    if is_root():
        for key in ["xyz", "vxyz", "hpart"]:
            assert np.array_equal(finals[0][0][key], finals[1][0][key]), f"{key} not deterministic"
        assert finals[0][1] == finals[1][1], "sinks not deterministic"
        print("test_sink: OK")


################################################################################
# 4. Lense-Thirring (velocity dependent force) & dump / reload
################################################################################
def test_lense_thirring_restart():
    t_mid = 0.02
    t_end = 0.04

    # continuous run
    ctx, model = make_model(True, central="lense_thirring")
    model.timestep()
    evolve_to(model, t_mid)
    evolve_to(model, t_end)
    dic_ref = collect(ctx)

    # run with a dump / reload in the middle
    ctx, model = make_model(True, central="lense_thirring")
    model.timestep()
    evolve_to(model, t_mid)
    model.dump(DUMP_NAME)
    del model
    del ctx

    ctx2 = shamrock.Context()
    ctx2.pdata_layout_new()
    model2 = shamrock.get_Model_SPH(context=ctx2, vector_type="f64_3", sph_kernel="M4")
    model2.load_from_dump(DUMP_NAME)
    _, m_sub = evolve_to(model2, t_end)
    assert m_sub > 1, "expected several substeps per step"
    dic_restart = collect(ctx2)

    if is_root():
        os.remove(DUMP_NAME)
        for key in ["xyz", "vxyz", "hpart"]:
            if not np.array_equal(dic_ref[key], dic_restart[key]):
                diff = np.max(np.abs(dic_ref[key] - dic_restart[key]))
                raise RuntimeError(f"{key} differs after a dump / reload (max diff {diff})")
        print("test_lense_thirring_restart: OK")


################################################################################
# 5. blob around a binary of sinks: the sink <-> sink timestep limits the substeps
################################################################################
def test_binary():
    t_end = 0.016  # about half an orbit of the binary

    def separation(model):
        s = model.get_sinks()
        return np.array(s[0]["pos"]) - np.array(s[1]["pos"])

    res = {}
    for substepping in [False, True]:
        ctx, model = make_model(substepping, central="binary")
        model.timestep()  # zero length first step
        n_steps, max_substeps = evolve_to(model, t_end)
        sep = separation(model)
        res[substepping] = (sep, n_steps, max_substeps)
        if is_root():
            print(
                f"binary, substepping={substepping}: n_steps={n_steps}, "
                f"max_substeps={max_substeps}, separation={sep}"
            )

    if is_root():
        sep_ref, n_ref, _ = res[False]
        sep_sub, n_sub, m_sub = res[True]

        # without substepping the sink <-> sink timestep limits the SPH step
        assert m_sub > 1, "expected several substeps per step"
        assert n_sub < n_ref, "expected fewer SPH steps with substepping"
        # circular orbit: the separation keeps its length, and both runs agree
        for sep in [sep_ref, sep_sub]:
            assert abs(np.linalg.norm(sep) - A_BINARY) < 1e-4 * A_BINARY, np.linalg.norm(sep)
        assert np.linalg.norm(sep_sub - sep_ref) < 1e-4 * A_BINARY, sep_sub - sep_ref
        print("test_binary: OK")


################################################################################
# 6. & 7. velocity dependent forces in the substeps
################################################################################
ETA = 2.0  # velocity dissipation, yr^-1
V0 = (0.1, 0.05, 0.0)  # bulk velocity, au/yr
R_LT = 20.0  # orbital radius around the black hole, in G M / c^2


def make_vdep_model(
    substepping, kind, freeze=False, eta=ETA, vel=lambda r: V0, cd10=False, self_gravity=False
):
    """
    kind: "dissipation" (blob at the origin with the velocity field vel, V0 by default) or
    "lense_thirring" (blob on a circular orbit at R_LT around a black hole of spin 0.9 along x,
    G = c = M = 1)
    """
    ctx = shamrock.Context()
    ctx.pdata_layout_new()

    model = shamrock.get_Model_SPH(context=ctx, vector_type="f64_3", sph_kernel="M4")

    cfg = model.gen_default_config()
    cfg.set_artif_viscosity_Constant(alpha_u=1.0, alpha_AV=1.0, beta_AV=2.0)
    cfg.set_boundary_free()
    cfg.set_particle_tracking(True)
    if cd10:
        cfg.set_artif_viscosity_VaryingCD10(
            alpha_min=0.0, alpha_max=1.0, sigma_decay=0.1, alpha_u=1.0, beta_AV=2.0
        )
    if self_gravity:
        cfg.set_self_gravity_direct()
        cfg.set_softening_plummer(epsilon=1e-3)
    if freeze:
        cfg.set_boundary_particles(True)

    if kind == "dissipation":
        cfg.set_units(codeu)
        cfg.set_eos_isothermal(0.05)
        cfg.add_ext_force_velocity_dissipation(eta=eta)
        center, half_size, dr = (0.0, 0.0, 0.0), BLOB_HALF_SIZE, DR
    else:
        geou = shamrock.UnitSystem(
            unit_time=sicte.G() * sicte.sol_mass() / sicte.c() ** 3,
            unit_length=sicte.G() * sicte.sol_mass() / sicte.c() ** 2,
            unit_mass=sicte.sol_mass(),
        )
        cfg.set_units(geou)
        cfg.set_eos_isothermal(1e-3)
        cfg.add_ext_force_lense_thirring(
            central_mass=1.0, Racc=2.0, a_spin=0.9, dir_spin=(1.0, 0.0, 0.0)
        )
        center, half_size, dr = (R_LT, 0.0, 0.0), 0.5, 0.12

    if substepping:
        cfg.set_substepping(True)

    n_part_est = np.sqrt(2) * (2 * half_size / dr) ** 3
    cfg.set_particle_mass(1e-6 / n_part_est)

    model.set_solver_config(cfg)
    if kind != "dissipation":
        model.set_cfl_force(0.05)

    model.init_scheduler(int(1e8), 1)
    model.resize_simulation_box((-50.0, -50.0, -50.0), (50.0, 50.0, 50.0))

    setup = model.get_setup()
    bmin = tuple(c - half_size for c in center)
    bmax = tuple(c + half_size for c in center)
    setup.apply_setup(setup.make_generator_lattice_hcp(dr, bmin, bmax))

    if kind == "dissipation":
        model.set_field_value_lambda_f64_3("vxyz", vel)
        if freeze:
            model.set_field_value_lambda_u32("freeze_flag", lambda r: 1 if r[0] > 0.02 else 0)
    else:

        def vel_func(r):
            x, y, z = r
            rc = np.sqrt(x * x + y * y)
            vk = np.sqrt(1.0 / rc)
            return (-vk * y / rc, vk * x / rc, 0.0)

        model.set_field_value_lambda_f64_3("vxyz", vel_func)

    return ctx, model


def test_velocity_dissipation():
    t_end = 0.3

    for substepping in [False, True]:
        ctx, model = make_vdep_model(substepping, "dissipation")
        model.timestep()
        evolve_to(model, t_end)
        dic = collect(ctx)
        if is_root():
            v_mean = np.mean(dic["vxyz"], axis=0)
            expected = np.array(V0) * np.exp(-ETA * model.get_time())
            err = np.linalg.norm(v_mean - expected) / np.linalg.norm(expected)
            print(f"velocity dissipation, substepping={substepping}: relative error {err:.2e}")
            assert err < 2e-3, err

    # the frozen particles are not kicked by the velocity dependent forces
    ctx, model = make_vdep_model(True, "dissipation", freeze=True)
    model.timestep()
    evolve_to(model, t_end)
    dic = collect(ctx)
    if is_root():
        frozen = dic["freeze_flag"] != 0
        assert frozen.any() and (~frozen).any()
        assert np.all(dic["vxyz"][frozen] == np.array(V0)), "frozen particles were kicked"
        assert np.all(np.linalg.norm(dic["vxyz"][~frozen], axis=1) < np.linalg.norm(V0))
        print("test_velocity_dissipation: OK")


def test_lense_thirring():
    t_end = 2 * np.pi * R_LT**1.5 / 8  # 1/8 of an orbit

    res = {}
    for substepping in [False, True]:
        ctx, model = make_vdep_model(substepping, "lense_thirring")
        model.timestep()
        n_steps, max_substeps = evolve_to(model, t_end)
        dic = collect(ctx)
        if is_root():
            com = np.mean(dic["xyz"], axis=0)
            v_mean = np.mean(dic["vxyz"], axis=0)
            res[substepping] = (com, v_mean, n_steps, max_substeps)
            print(
                f"Lense-Thirring, substepping={substepping}: n_steps={n_steps}, "
                f"max_substeps={max_substeps}, com={com}, v_mean={v_mean}"
            )

    if is_root():
        com_ref, v_ref, n_ref, _ = res[False]
        com_sub, v_sub, n_sub, m_sub = res[True]

        assert m_sub > 1, "expected several substeps per step"
        assert n_sub < n_ref, "expected fewer SPH steps with substepping"
        # the tilted spin drives a vertical velocity, which must not be lost by the substeps
        assert abs(v_ref[2]) > 1e-3, v_ref
        assert abs(v_sub[2] - v_ref[2]) < 1e-3 * abs(v_ref[2]), (v_sub, v_ref)
        assert np.linalg.norm(com_sub - com_ref) < 1e-3, com_sub - com_ref
        print("test_lense_thirring: OK")


################################################################################
# 8. eccentric binary: the substeps must follow the sink <-> sink timestep within a SPH step
################################################################################
def test_eccentric_binary():
    GM = G * CENTRAL_MASS
    period = 2 * np.pi * np.sqrt(A_BINARY**3 / GM)

    ctx, model = make_model(True, central="eccentric_binary")
    model.set_cfl_force(0.25)
    model.timestep()  # zero length first step
    n_steps, max_substeps = evolve_to(model, 3 * period)

    s = model.get_sinks()
    r = np.array(s[0]["pos"]) - np.array(s[1]["pos"])
    v = np.array(s[0]["velocity"]) - np.array(s[1]["velocity"])
    a = -GM / (np.dot(v, v) - 2 * GM / np.linalg.norm(r))
    err = abs(a / A_BINARY - 1)
    if is_root():
        print(
            f"eccentric binary: n_steps={n_steps}, max_substeps={max_substeps}, "
            f"semi-major axis error={err:.2e}"
        )
        assert max_substeps > 1, "expected several substeps per step"
        # ~5e-3 with a number of substeps fixed at the beginning of the SPH steps
        assert err < 2e-4, err
        print("test_eccentric_binary: OK")


################################################################################
# 9. strong velocity dissipation: the substeps are limited by the damping time
################################################################################
def test_strong_velocity_dissipation():
    eta = 100.0

    ctx, model = make_vdep_model(True, "dissipation", eta=eta)
    model.timestep()
    max_substeps = 1
    # one damping time or more per SPH step: the velocity changed sign before this limit
    while eta * model.get_time() < 4:
        model.timestep()
        max_substeps = max(max_substeps, model.get_last_substep_count())
        dic = collect(ctx)
        if is_root():
            v_mean = np.mean(dic["vxyz"], axis=0)
            expected = np.array(V0) * np.exp(-eta * model.get_time())
            err = np.linalg.norm(v_mean - expected) / np.linalg.norm(expected)
            print(f"strong dissipation: eta t={eta * model.get_time():.2f}, error={err:.2e}")
            # second order: eta t C_force^2 / 12 ~ 0.5 % per damping time at most
            assert err < 1e-2 * max(1.0, eta * model.get_time()), err
    if is_root():
        assert max_substeps > 1, "expected several substeps per step"
        print("test_strong_velocity_dissipation: OK")


################################################################################
# 10. the Cullen & Dehnen switch sees the fast accelerations
################################################################################
def test_cd10_switch():
    k, eta = 5.0, 20.0  # v = -k r, d(div v)/dt = 3 k (eta - k) > 0 while it slows down

    # self gravity only supports a single patch, hence a single rank
    for self_gravity in [False, True] if shamrock.sys.world_size() == 1 else [False]:
        res = {}
        for substepping in [False, True]:
            ctx, model = make_vdep_model(
                substepping,
                "dissipation",
                eta=eta,
                vel=lambda r: tuple(-k * x for x in r),
                cd10=True,
                self_gravity=self_gravity,
            )
            model.timestep()
            evolve_to(model, 0.02)
            dic = collect(ctx)
            if is_root():
                inside = np.linalg.norm(dic["xyz"], axis=1) < 0.03
                res[substepping] = np.mean(dic["dtdivv"][inside])
                alpha = np.mean(dic["alpha_AV"][inside])
                print(
                    f"CD10 switch, self_gravity={self_gravity}, substepping={substepping}: "
                    f"dtdivv={res[substepping]:.3e}, alpha_AV={alpha:.4f}"
                )
                # 1 when the external forces are missing
                assert alpha < 1e-2, alpha
        if is_root():
            assert abs(res[True] - res[False]) < 0.1 * abs(res[False]), res
    if is_root():
        print("test_cd10_switch: OK")


################################################################################
# 11. & 12. blob close to a sink
################################################################################
def capture_log(func):
    """returns what func prints (the C++ logs included)"""
    sys.stdout.flush()
    with tempfile.TemporaryFile(mode="w+") as tmp:
        saved = os.dup(1)
        os.dup2(tmp.fileno(), 1)
        try:
            func()
            sys.stdout.flush()
            ctypes.CDLL(None).fflush(None)
        finally:
            os.dup2(saved, 1)
            os.close(saved)
        tmp.seek(0)
        return tmp.read()


def parse_log_values(log, name):
    """the numbers logged as `name = (...)`"""
    line = re.search(rf"\b{re.escape(name)} = (.*)", log).group(1)
    return np.array([float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?", line)])


def test_sink_gas_timestep():
    c_force, eta_sink = 0.05, 0.05  # see make_model, eta_sink is the default value

    ctx, model = make_model(True, central="sink")
    model.timestep()
    evolve_to(model, 0.05)
    t0 = model.get_time()
    model.timestep()
    dt = model.get_time() - t0
    dic = collect(ctx)
    if is_root():
        r_min = np.min(np.linalg.norm(dic["xyz"] - np.array(model.get_sinks()[0]["pos"]), axis=1))
        dt_ext = c_force * eta_sink * np.sqrt(r_min**3 / (G * CENTRAL_MASS))
        ratio = dt / model.get_last_substep_count() / dt_ext
        print(f"sink - gas: substep / (C_force eta_sink sqrt(r^3 / G M)) = {ratio}")
        # 1 % for the variation of r_min during the step
        assert ratio < 1.01, ratio
        print("test_sink_gas_timestep: OK")


def test_diagnostics():
    # without net force on the gas and the sink, their accelerations cancel out
    ctx, model = make_model(True, central="sink")
    model.timestep()
    evolve_to(model, 0.02)
    log = capture_log(model.timestep)
    dic = collect(ctx)
    if is_root():
        sum_a = np.linalg.norm(parse_log_values(log, "sum a"))
        scale = model.get_particle_mass() * len(dic["xyz"]) * G * CENTRAL_MASS / R_ORBIT**2
        print(f"conservation log: sum a / gas weight = {sum_a / scale:.2e}")
        assert sum_a < 1e-10 * scale, (sum_a, scale)

    # the zero length first step has the same particles with and without substepping
    ddq = {}
    for substepping in [False, True]:
        ctx, model = make_model(substepping, central="point_mass", gw=True)
        log = capture_log(model.timestep)
        if is_root():
            ddq[substepping] = parse_log_values(log, "ddq")
            print(f"gravitational waves, substepping={substepping}: ddq={ddq[substepping]}")
    if is_root():
        assert np.allclose(ddq[True], ddq[False], rtol=1e-10, atol=1e-10 * np.max(ddq[False])), ddq
        print("test_diagnostics: OK")


test_no_fast_forces()
test_point_mass()
test_sink()
test_lense_thirring_restart()
test_binary()
test_velocity_dissipation()
test_lense_thirring()
test_eccentric_binary()
test_strong_velocity_dissipation()
test_cd10_switch()
test_sink_gas_timestep()
test_diagnostics()

if is_root():
    print("run_test_substepping: OK")
