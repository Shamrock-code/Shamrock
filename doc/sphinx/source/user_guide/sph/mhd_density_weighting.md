# MHD density weighting (geometric density)

## Overview

The SPMHD gradient operators used by the magnetic terms can be written with a free scalar
weight $\xi$ (Narvaez Coral, Tricco & Lapeyre 2026, sec. II.3). Shamrock implements two
choices. For a symmetric pair term they read

$$
\text{Standard:}\quad \sum_b m_b \left[ \frac{X_a}{\rho_a^2}\frac{\nabla_a W_{ab}(h_a)}{\Omega_a}
+ \frac{X_b}{\rho_b^2}\frac{\nabla_a W_{ab}(h_b)}{\Omega_b} \right],
\qquad
\text{Geometric:}\quad \sum_b \frac{m_b}{\rho_a\rho_b} \left[ X_a\frac{\nabla_a W_{ab}(h_a)}{\Omega_a}
+ X_b\frac{\nabla_a W_{ab}(h_b)}{\Omega_b} \right].
$$

In detail:

- **`Standard`** ($\xi = \rho$, default): the pair terms are weighted by $1/\rho_a^2$ and
  $1/\rho_b^2$. This is the usual SPMHD formulation (Price et al. 2018).
- **`Geometric`** ($\xi = 1$): the pair terms are weighted by $1/(\rho_a \rho_b)$, i.e. the
  densities enter through their geometric mean.

With the standard weighting, the artificial resistivity felt by a low density particle $a$ next to
a dense particle $b$ is larger by a factor $\rho_b/\rho_a \gg 1$ than with the geometric weighting.
Across steep density gradients (disc atmospheres, collapse) this dissipates the magnetic field
excessively. In global disc simulations of the magnetorotational instability the field is only
retained with the geometric weighting, which is the recommended choice for magnetised discs.

## Which terms are affected

| Term | Standard | Geometric |
| --- | --- | --- |
| Gas pressure, magnetic pressure (isotropic stress) | $1/\rho_a^2$, $1/\rho_b^2$ | unchanged |
| Magnetic tension (anisotropic stress) | $1/\rho_a^2$, $1/\rho_b^2$ | $1/(\rho_a\rho_b)$ |
| Tensile instability correction | $1/\rho_a^2$, $1/\rho_b^2$ | $1/(\rho_a\rho_b)$ |
| Induction equation, $\nabla\psi$ cleaning term | $1/\rho_a^2$, $1/\rho_b^2$ | $1/(\rho_a\rho_b)$ |
| Artificial resistivity and its heating | $1/\rho_a^2$, $1/\rho_b^2$ | $1/(\rho_a\rho_b)$ |
| $\nabla\cdot B$ in the cleaning equation and `divB` field | $m_b/\rho_a$ | $m_b/\rho_b$ |

All terms keep the grad-h factors $\Omega_a$, $\Omega_b$. Both choices conserve momentum, total
energy and the energy exchanged by the divergence cleaning.

## Usage

```python
import shamrock

cfg = model.gen_default_config()
cfg.set_IdealMHD(
    sigma_mhd=1,
    density_weighting=shamrock.MHDDensityWeighting.Geometric,
)
```

The default is `shamrock.MHDDensityWeighting.Standard`, which gives the same results as before
this option was introduced. In the JSON config the field is `"density_weighting"`, with values
`"standard"` or `"geometric"`. Configs without this field load as `"standard"`.

```{note}
The geometric weighting is only implemented for ideal MHD. Selecting it with
`set_NonIdealMHD` raises an "unimplemented" error when the solver config is checked.
```
