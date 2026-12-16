"""
Testing the grid coordinate offset of the RAMSES solver
=======================================================

CI test for ``cfg.set_grid_coord_offset``. The integer grid of the RAMSES solver always starts
at the origin, and the offset moves it in physical space: a grid coordinate ``c`` is at the
position ``c * scale_factor + offset``.

The same setup (a Gaussian density bump falling onto a point mass) is run twice: once on the box
:math:`[0, 1]^3`, and once on the box :math:`[-1/2, 1/2]^3` obtained with an offset of
:math:`-1/2`, with the bump and the point mass moved by the same amount. The positions are exact
in binary in both cases, so the two runs must be bitwise identical. The positions seen by
``set_field_value_lambda``, ``get_cell_coords`` and ``render_slice`` are also checked, as well
as ``make_base_grid`` rejecting a block size that is not a power of 2, and the Zeus solver
applying the same offset to its initial conditions and cell coordinates.
"""

import numpy as np

import shamrock

# If we use the shamrock executable to run this script instead of the python interpreter,
# we should not initialize the system as the shamrock executable needs to handle specific MPI logic
if not shamrock.sys.is_initialized():
    shamrock.change_loglevel(1)
    shamrock.sys.init("0:0")

gamma = 5.0 / 3.0
sz = 1 << 1
base = 4
scale_factor = 1 / (sz * base)
nsteps = 5


def run(offset):
    offset = np.array(offset)
    center = np.array([0.5, 0.5, 0.5]) + offset

    ctx = shamrock.Context()
    ctx.pdata_layout_new()

    model = shamrock.get_Model_Ramses(context=ctx, vector_type="f64_3", grid_repr="i64_3")

    cfg = model.gen_default_config()
    cfg.set_scale_factor(scale_factor)
    cfg.set_grid_coord_offset(tuple(offset))
    cfg.set_eos_gamma(gamma)
    cfg.add_ext_force_point_mass_gravity(mass=0.1, pos=tuple(center), epsilon_soft=0.1)
    model.set_solver_config(cfg)

    model.init_scheduler(int(1e7), 1)
    model.make_base_grid((0, 0, 0), (sz, sz, sz), (base, base, base))

    seen = {"min": np.full(3, np.inf), "max": np.full(3, -np.inf)}

    def rho_map(rmin, rmax):
        seen["min"] = np.minimum(seen["min"], rmin)
        seen["max"] = np.maximum(seen["max"], rmax)
        r = (np.array(rmin) + np.array(rmax)) / 2 - center
        return 1.0 + 0.5 * np.exp(-np.dot(r, r) / 0.02)

    model.set_field_value_lambda_f64("rho", rho_map)
    model.set_field_value_lambda_f64_3("rhovel", lambda rmin, rmax: (0.0, 0.0, 0.0))
    model.set_field_value_lambda_f64("rhoetot", lambda rmin, rmax: 1.0 / (gamma - 1.0))

    # the box seen by the initial condition lambda (a rank owning no patch never calls it)
    if np.all(np.isfinite(seen["min"])):
        assert np.array_equal(seen["min"], offset), (seen["min"], offset)
        assert np.array_equal(seen["max"], offset + 1.0), (seen["max"], offset + 1.0)

    # cell (0,0,0) of the block (0,0,0)-(sz,sz,sz)
    cmin, cmax = model.get_cell_coords(((0, 0, 0), (sz, sz, sz)), 0)
    assert np.array_equal(np.array(cmin), offset), (cmin, offset)
    assert np.array_equal(np.array(cmax), offset + scale_factor / 2 * sz), (cmax, offset)

    dt = 1e-2
    for i in range(nsteps):
        model.evolve_once_override_time(dt * float(i), dt)

    # slice through the bump center
    xs = (np.arange(16) + 0.5) / 16 + offset[0]
    positions = [(x, center[1], center[2]) for x in xs]
    rho_slice = np.array(model.render_slice("rho", "f64", positions))

    return ctx.collect_data(), rho_slice


def check_non_pow2_block_rejected():
    # cell bounds are integer grid coordinates only for power of 2 block sizes
    ctx = shamrock.Context()
    ctx.pdata_layout_new()
    model = shamrock.get_Model_Ramses(context=ctx, vector_type="f64_3", grid_repr="i64_3")
    model.set_solver_config(model.gen_default_config())
    model.init_scheduler(int(1e7), 1)
    try:
        model.make_base_grid((0, 0, 0), (3, 3, 3), (base, base, base))
    except ValueError:
        return
    raise AssertionError("make_base_grid accepted a block size that is not a power of 2")


check_non_pow2_block_rejected()


def check_zeus_offset():
    # the Zeus solver uses the same transform for its initial conditions and cell coordinates
    offset = np.array([-0.5, -0.25, 0.125])

    ctx = shamrock.Context()
    ctx.pdata_layout_new()
    model = shamrock.get_Model_Zeus(context=ctx, vector_type="f64_3", grid_repr="i64_3")
    cfg = model.gen_default_config()
    cfg.set_scale_factor(scale_factor)
    cfg.set_grid_coord_offset(tuple(offset))
    model.set_solver_config(cfg)
    model.init_scheduler(int(1e7), 1)
    model.make_base_grid((0, 0, 0), (sz, sz, sz), (base, base, base))

    seen = {"min": np.full(3, np.inf), "max": np.full(3, -np.inf)}

    def rho_map(rmin, rmax):
        seen["min"] = np.minimum(seen["min"], rmin)
        seen["max"] = np.maximum(seen["max"], rmax)
        return 1.0

    model.set_field_value_lambda_f64("rho", rho_map)

    if np.all(np.isfinite(seen["min"])):
        assert np.array_equal(seen["min"], offset), (seen["min"], offset)
        assert np.array_equal(seen["max"], offset + 1.0), (seen["max"], offset + 1.0)

    cmin, cmax = model.get_cell_coords(((0, 0, 0), (sz, sz, sz)), 0)
    assert np.array_equal(np.array(cmin), offset), (cmin, offset)
    assert np.array_equal(np.array(cmax), offset + scale_factor / 2 * sz), (cmax, offset)


check_zeus_offset()

data_ref, slice_ref = run((0.0, 0.0, 0.0))
data_off, slice_off = run((-0.5, -0.5, -0.5))

# the slice is computed on every rank
assert np.array_equal(slice_ref, slice_off), np.max(np.abs(slice_ref - slice_off))
# the bump must have been rendered (not a slice outside of the box)
assert np.max(slice_ref) > 1.1, slice_ref

# the collected data is only complete on rank 0
if shamrock.sys.world_rank() == 0:
    # the point mass must have moved the gas
    assert np.max(np.abs(np.array(data_ref["rhovel"]))) > 0

    for field in ["rho", "rhovel", "rhoetot"]:
        a = np.array(data_ref[field])
        b = np.array(data_off[field])
        assert np.array_equal(a, b), f"{field}: max diff {np.max(np.abs(a - b))}"

    print("ramses_grid_coord_offset: OK")
