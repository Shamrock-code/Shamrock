"""
1D vertical dust settling references, adapted from ``dustysettle_limiters.py``
=============================================================================

The multifluid reference solutions of ``dustysettle_limiters.py`` (which cannot
be imported, as it runs the simulations when loaded), parameterised so that
they can be used at any radius: ``MultifluidSettle`` solves the gas + dust
multifluid equations, either in full (``tva=False``, the "multifluid
(non-TVA)" reference) or with the dust at its terminal velocity (``tva=True``,
the "multifluid (TVA)" reference: the TVA monofluid equations of the SPH run,
with back-reaction). The numerics are the same as in ``dustysettle_limiters.py``.

Dimensionless units: z / R0, v / vK, t * OmegaK, rho / rho_mid.
"""

import numpy as np
from scipy.linalg import solve_banded


def smooth_mask(z, H, enabled):
    """Dust injection mask of ``dustysettle_limiters.py`` (1 if disabled)."""
    if not enabled:
        return np.ones_like(z)
    return 1 / (1 + np.exp((np.abs(z) - 1.75 * H) / (H / 16)))


def vertical_gravity(zbar):
    """Vertical gravity in units of vK * OmegaK."""
    return -zbar / (1 + zbar**2) ** 1.5


def van_leer_slope(q):
    """van Leer limited slope (per cell) along the last axis, zero on the first and last cell."""
    slope = np.zeros_like(q)
    prod = (q[..., 1:-1] - q[..., :-2]) * (q[..., 2:] - q[..., 1:-1])
    sum_ = q[..., 2:] - q[..., :-2]
    slope[..., 1:-1] = np.where(prod > 0, 2 * prod / np.where(prod > 0, sum_, 1.0), 0.0)
    return slope


def upwind_flux(rho, v, second_order):
    """rho v at the faces (zero at the walls) for cell-centred rho, v at faces, upwind face rho."""
    slope = van_leer_slope(rho) if second_order else 0 * rho
    v_in = v[..., 1:-1]
    rho_l = rho[..., :-1] + 0.5 * slope[..., :-1]
    rho_r = rho[..., 1:] - 0.5 * slope[..., 1:]
    flux = np.zeros_like(v)
    flux[..., 1:-1] = v_in * np.where(v_in > 0, rho_l, rho_r)
    return flux


def continuity_rate(rho, v, hz, second_order):
    """-d(rho v)/dz for cell-centred rho, v at faces (zero at the walls), upwind face rho."""
    flux = upwind_flux(rho, v, second_order)
    return -(flux[..., 1:] - flux[..., :-1]) / hz


def imex_upwind_step(rho, u, dt, hz, second_order, courant_max=0.5):
    """
    Adaptive implicit-explicit step of d rho/dt + d(rho u)/dz = 0 (rho cell centred, u at the
    faces, closed walls), for a single species. The faces with a Courant number
    |u| dt / hz <= courant_max use the explicit upwind flux of rho^n (van Leer MUSCL if
    ``second_order``), the others the backward-Euler, first order upwind flux of rho^{n+1}.
    Stable whatever the time step, and conserves the mass exactly.
    """
    courant = (dt / hz) * u
    implicit = np.abs(courant) > courant_max
    implicit[[0, -1]] = False

    flux_explicit = np.where(implicit, 0.0, upwind_flux(rho, u, second_order))
    rhs = rho - (dt / hz) * (flux_explicit[1:] - flux_explicit[:-1])
    if not implicit.any():
        return rhs

    up = np.where(implicit, np.maximum(courant, 0), 0.0)
    um = np.where(implicit, np.minimum(courant, 0), 0.0)

    # cell i is between the faces i and i + 1
    ab = np.zeros((3, len(rho)))
    ab[0, 1:] = um[1:-1]  # A[i, i+1]
    ab[1, :] = 1 + up[1:] - um[:-1]  # A[i, i]
    ab[2, :-1] = -up[1:-1]  # A[i, i-1]
    return solve_banded((1, 1), ab, rhs)


def advection_rate(v, hz, second_order):
    """v dv/dz = d(v^2/2)/dz on the faces (zero on the walls), Godunov Burgers flux."""
    slope = van_leer_slope(v) if second_order else 0 * v
    u_l = v[..., :-1] + 0.5 * slope[..., :-1]
    u_r = v[..., 1:] - 0.5 * slope[..., 1:]
    f_shock = 0.5 * np.maximum(u_l**2, u_r**2)
    f_rarefaction = np.where((u_l < 0) & (u_r > 0), 0.0, 0.5 * np.minimum(u_l**2, u_r**2))
    f = np.where(u_l > u_r, f_shock, f_rarefaction)
    adv = np.zeros_like(v)
    adv[..., 1:-1] = (f[..., 1:] - f[..., :-1]) / hz
    return adv


def to_faces(rho):
    """Cell-centred to face densities (walls take the adjacent cell)."""
    rho_f = np.empty(rho.shape[:-1] + (rho.shape[-1] + 1,))
    rho_f[..., 1:-1] = 0.5 * (rho[..., :-1] + rho[..., 1:])
    rho_f[..., 0] = rho[..., 0]
    rho_f[..., -1] = rho[..., -1]
    return rho_f


def drag_solve(r_g, r_d, rho_g_f, rho_d_f, a):
    """
    Solve v_d = r_d - a (v_d - v_g) for each species, with the total momentum
    rho_g v_g + sum rho_d v_d = rho_g r_g + sum rho_d r_d.
    """
    w = 1 / (1 + a)
    mom = rho_g_f * r_g + np.sum(rho_d_f * r_d, axis=0)
    v_g = (mom - np.sum(rho_d_f * r_d * w, axis=0)) / (rho_g_f + np.sum(rho_d_f * a * w, axis=0))
    v_d = (r_d + a * v_g[None, :]) * w
    return v_g, v_d


class MultifluidSettle:
    """
    Gas + all dust species (continuity + momentum each), isothermal gas, vertical
    gravity, Epstein drag with back-reaction, optional velocity dissipation on the
    barycentric velocity.

    cs_bar      : isothermal sound speed / vK (= H / R0)
    eta_bar     : velocity dissipation rate / OmegaK (0 for none)
    inv_ts_coef : 1/t_j = inv_ts_coef[j] * rho_g (Epstein drag, gas density)
    dust_to_gas : initial dust-to-gas ratio of each species (times the mask if enabled)
    h_bar       : H / R0
    order       : 1 or 2, order of the scheme in space and time (with ``tva``, the dust
                  step is first order in time)
    tva         : dust at its terminal velocity (terminal velocity approximation)

    With ``tva``, at each step the dust velocity is replaced by its terminal velocity
    v_j = v_g + t_j (1/rho) dP/dz (rho = rho_g + sum_k rho_k). The drag on the gas then
    reduces to (rho_d / rho) dP/dz, so the gas feels -(1/rho) dP/dz: the back-reaction of the
    TVA. There is no drag step: the gas is advanced with the dust frozen, then the dust is
    advected by its terminal velocity with ``imex_upwind_step`` (the terminal velocity of the
    large grains at a few H is far above the sound speed). The time step is limited by the
    sound speed and by the diffusion-like character of the TVA
    (dt < hz^2 / (2 cs^2 sum_j eps_j t_j)).
    """

    def __init__(
        self,
        Nz,
        cs_bar,
        eta_bar,
        inv_ts_coef,
        dust_to_gas,
        h_bar,
        zrange,
        mask,
        order=2,
        cfl=0.4,
        tva=False,
    ):
        if Nz % 2 != 0:
            raise ValueError("Nz must be even (the midplane is a face)")
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2")

        self.cs2 = cs_bar**2
        self.eta = eta_bar
        self.inv_ts_coef = np.asarray(inv_ts_coef)
        self.order = order
        self.cfl = cfl
        self.tva = tva

        zout = zrange * h_bar
        self.hz = 2 * zout / Nz
        self.zf = np.linspace(-zout, zout, Nz + 1)
        self.zc = 0.5 * (self.zf[:-1] + self.zf[1:])
        self.g_f = vertical_gravity(self.zf)
        self.g_f[[0, -1]] = 0

        # discrete hydrostatic equilibrium: cs^2 (ln rho_{i+1} - ln rho_i) / hz = g_{i+1/2}
        ln_rho = np.zeros(Nz)
        ln_rho[1:] = np.cumsum(self.hz * self.g_f[1:-1] / self.cs2)
        ln_rho += -(self.zc[Nz // 2] ** 2) / (2 * self.cs2) - ln_rho[Nz // 2]
        self.rho_g = np.exp(ln_rho)
        self.v_g = np.zeros(Nz + 1)

        mask_c = smooth_mask(self.zc, h_bar, mask)
        self.rho_d = np.array([dtg * mask_c * self.rho_g for dtg in dust_to_gas])
        if tva:
            self.v_d = self.v_g[None, :] + self.terminal_drift(self.rho_g, self.rho_d)
        else:
            self.v_d = np.zeros((len(dust_to_gas), Nz + 1))

        self.tbar = 0.0

    def get_dt(self):
        if not self.tva:
            vmax = max(self.cs2**0.5 + np.abs(self.v_g).max(), np.abs(self.v_d).max())
            return self.cfl * self.hz / vmax

        # the dust step is stable whatever the drift velocity, but the TVA is diffusion-like,
        # with a diffusion coefficient cs^2 sum_j eps_j t_j
        dt_sound = self.hz / (self.cs2**0.5 + np.abs(self.v_g).max())
        rho = self.rho_g + np.sum(self.rho_d, axis=0)
        eps_t = np.sum(self.rho_d / self.inv_ts_coef[:, None], axis=0) / (rho * self.rho_g)
        diff_max = self.cs2 * eps_t.max()
        dt_diff = self.hz**2 / (2 * diff_max) if diff_max > 0 else np.inf
        return self.cfl * min(dt_sound, dt_diff)

    def terminal_drift(self, rho_g, rho_d):
        """TVA drift v_j - v_g = t_j (1/rho) dP/dz of each species at the faces."""
        rho_f = to_faces(rho_g) + np.sum(to_faces(rho_d), axis=0)
        # (1/rho_g) dP/dz, written with ln rho_g as in ``accelerations``
        grad_P_over_rho_g = np.zeros_like(rho_f)
        grad_P_over_rho_g[1:-1] = self.cs2 * np.diff(np.log(rho_g)) / self.hz
        # t_j (1/rho) dP/dz = (1/rho_g) dP/dz / (inv_ts_coef_j rho)
        return grad_P_over_rho_g[None, :] / (self.inv_ts_coef[:, None] * rho_f[None, :])

    def stokes(self):
        """
        Stokes number of each species, cell centred, with the stopping time of the SPH solver
        (``SetDustStoppingTimeEpstein``: total density rho = rho_g + sum_k rho_k).
        """
        rho = self.rho_g + np.sum(self.rho_d, axis=0)
        return 1 / (self.inv_ts_coef[:, None] * rho[None, :])

    def density_rates(self, rho_g, v_g, rho_d, v_d):
        second_order = self.order == 2
        drho_g = continuity_rate(rho_g, v_g, self.hz, second_order)
        drho_d = continuity_rate(rho_d, v_d, self.hz, second_order)
        return drho_g, drho_d

    def accelerations(self, rho_g, v_g, rho_d, v_d):
        """Accelerations other than the drag (with ``tva``, the gas one includes the drag)."""
        hz = self.hz
        second_order = self.order == 2

        rho_g_f = to_faces(rho_g)
        rho_d_f = to_faces(rho_d)
        mom = rho_g_f * v_g + np.sum(rho_d_f * v_d, axis=0)
        v_bary = mom / (rho_g_f + np.sum(rho_d_f, axis=0))

        grad_P_over_rho = np.zeros_like(v_g)
        grad_P_over_rho[1:-1] = self.cs2 * np.diff(np.log(rho_g)) / hz
        if self.tva:
            # the drag of the dust at its terminal velocity, (rho_d / rho) dP/dz, turns the
            # (1/rho_g) dP/dz of the gas into (1/rho) dP/dz
            grad_P_over_rho *= rho_g_f / (rho_g_f + np.sum(rho_d_f, axis=0))

        acc_g = -advection_rate(v_g, hz, second_order) - grad_P_over_rho + self.g_f
        acc_d = -advection_rate(v_d, hz, second_order) + self.g_f
        return acc_g - self.eta * v_bary, acc_d - self.eta * v_bary

    def euler_step(self, dt):
        """Semi-implicit Euler step with backward-Euler drag, returns the new state."""
        drho_g, drho_d = self.density_rates(self.rho_g, self.v_g, self.rho_d, self.v_d)
        rho_g = self.rho_g + dt * drho_g
        rho_d = self.rho_d + dt * drho_d
        acc_g, acc_d = self.accelerations(rho_g, self.v_g, rho_d, self.v_d)
        rho_g_f = to_faces(rho_g)
        a = dt * self.inv_ts_coef[:, None] * rho_g_f[None, :]
        v_g, v_d = drag_solve(
            self.v_g + dt * acc_g, self.v_d + dt * acc_d, rho_g_f, to_faces(rho_d), a
        )
        return rho_g, v_g, rho_d, v_d

    def midpoint_step(self, dt):
        """Predictor (half Euler step) - corrector (mid-step rates, Crank-Nicolson drag)."""
        half = self.euler_step(0.5 * dt)
        drho_g, drho_d = self.density_rates(*half)
        acc_g, acc_d = self.accelerations(*half)
        rho_g_h, rho_d_h = half[0], half[2]

        rho_g_f = to_faces(rho_g_h)
        rho_d_f = to_faces(rho_d_h)
        a = 0.5 * dt * self.inv_ts_coef[:, None] * rho_g_f[None, :]

        # explicit half of the drag at t^n
        drag_d = -a * (self.v_d - self.v_g[None, :])
        drag_g = -np.sum(rho_d_f * drag_d, axis=0) / rho_g_f

        v_g, v_d = drag_solve(
            self.v_g + dt * acc_g + drag_g,
            self.v_d + dt * acc_d + drag_d,
            rho_g_f,
            rho_d_f,
            a,
        )
        return self.rho_g + dt * drho_g, v_g, self.rho_d + dt * drho_d, v_d

    def gas_euler_step(self, dt):
        """Semi-implicit Euler step of the gas alone (``tva``, dust frozen)."""
        second_order = self.order == 2
        rho_g = self.rho_g + dt * continuity_rate(self.rho_g, self.v_g, self.hz, second_order)
        acc_g, _ = self.accelerations(rho_g, self.v_g, self.rho_d, self.v_d)
        return rho_g, self.v_g + dt * acc_g

    def tva_step(self, dt):
        """
        TVA step: the gas with the dust frozen (semi-implicit Euler, or midpoint
        predictor-corrector with ``order=2``), then the dust advected by its terminal velocity
        at t^n, and the new terminal velocity.
        """
        second_order = self.order == 2
        if self.order == 1:
            rho_g, v_g = self.gas_euler_step(dt)
        else:
            rho_g_h, v_g_h = self.gas_euler_step(0.5 * dt)
            acc_g, _ = self.accelerations(rho_g_h, v_g_h, self.rho_d, self.v_d)
            rho_g = self.rho_g + dt * continuity_rate(rho_g_h, v_g_h, self.hz, second_order)
            v_g = self.v_g + dt * acc_g

        rho_d = np.array(
            [
                imex_upwind_step(self.rho_d[j], self.v_d[j], dt, self.hz, second_order)
                for j in range(len(self.rho_d))
            ]
        )
        v_d = v_g[None, :] + self.terminal_drift(rho_g, rho_d)
        return rho_g, v_g, rho_d, v_d

    def advance(self, dt):
        if self.tva:
            rho_g, v_g, rho_d, v_d = self.tva_step(dt)
        elif self.order == 1:
            rho_g, v_g, rho_d, v_d = self.euler_step(dt)
        else:
            rho_g, v_g, rho_d, v_d = self.midpoint_step(dt)

        v_g[[0, -1]] = 0
        v_d[:, [0, -1]] = 0

        self.rho_g, self.v_g, self.rho_d, self.v_d = rho_g, v_g, rho_d, v_d
        self.tbar += dt

    def advance_until(self, tfinal):
        while tfinal - self.tbar > 1e-12:
            self.advance(min(self.get_dt(), tfinal - self.tbar))
