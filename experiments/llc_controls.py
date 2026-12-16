"""Deterministic finite-temperature controls for regret local-volume exponents.

No neural policies or MCMC are used here. The integration domain is the valid
matching-pennies policy square x,y in [-1/2,1/2], with p=1/2+x, q=1/2+y.
The reference is (0,0), and localization is exp(-gamma*(x*x+y*y)/2).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad


def separable_energy(power, inverse_temperature, gamma, radius=0.5):
    """Return b E[x**power+y**power] using scaled positive-quadrant quadrature.

    Absolute values are implicit for odd powers. Truncating scaled integration
    at u**power=70 has an exponentially negligible tail (below 1e-28).
    """
    b = float(inverse_temperature)
    end = min(radius * b ** (1 / power), 70 ** (1 / power))
    loc = gamma / (2 * b ** (2 / power))
    density = lambda u: np.exp(-u ** power - loc * u * u)
    z, ez = quad(density, 0, end, epsabs=1e-12, epsrel=1e-11)
    moment, em = quad(lambda u: u ** power * density(u), 0, end,
                      epsabs=1e-12, epsrel=1e-11)
    return 2 * moment / z, max(ez / z, em / max(moment, 1e-300))


def squared_cusp_energy(inverse_temperature, gamma, radius=0.5):
    """Return b E[(|x|+|y|)**2] by L1-radial integration on the policy square.

    s=x+y, t=x/(x+y), Jacobian=s. The radial integrals are analytic;
    only t in [0,1] is numerically integrated. This squared cusp is homogeneous
    of degree two but is NOT globally a smooth quadratic function.
    """
    b = float(inverse_temperature)

    def radial(t, moment=False):
        a = 1 + gamma * (t * t + (1 - t) ** 2) / (2 * b)
        upper_sq = b * (radius / max(t, 1 - t)) ** 2
        v = a * upper_sq
        if moment:
            # Stable small-v expression for 1-(1+v)*exp(-v).
            numerator = -np.expm1(-v) - v * np.exp(-v)
            return numerator / (2 * a * a)
        return -np.expm1(-v) / (2 * a)

    z, ez = quad(radial, 0, 1, points=[0.5], epsabs=1e-12, epsrel=1e-11)
    m, em = quad(lambda t: radial(t, True), 0, 1, points=[0.5],
                 epsabs=1e-12, epsrel=1e-11)
    return m / z, max(ez / z, em / max(m, 1e-300))


def run_controls(out_dir=None):
    """Run analytical controls, validate limits, and save CSV/note/figure."""
    out = (Path(out_dir) if out_dir is not None else
           Path(__file__).parent / 'results' / '12_pd_regret_geometry')
    (out / 'data').mkdir(parents=True, exist_ok=True)
    (out / 'figures').mkdir(parents=True, exist_ok=True)
    specs = [
        ('matching_pennies_nashconv', 2.0, lambda b, g: separable_energy(1, b, g)),
        ('squared_nashconv', 1.0, squared_cusp_energy),
        ('smooth_quadratic', 1.0, lambda b, g: separable_energy(2, b, g)),
        ('quartic_flat_minimum', 0.5, lambda b, g: separable_energy(4, b, g)),
    ]
    rows = []
    for name, exponent, fn in specs:
        for gamma in [0.0, 10.0, 100.0]:
            for b in [1.0, 10.0, 100.0, 1000.0, 10000.0, 1e6]:
                energy, relerr = fn(b, gamma)
                rows.append(dict(objective=name, n_beta=b, gamma=gamma,
                                 finite_temperature_energy=energy,
                                 local_volume_exponent=exponent,
                                 quadrature_relative_error=relerr,
                                 domain='[-0.5,0.5]^2', reference_loss=0.0))
    df = pd.DataFrame(rows)
    limits = df[(df.gamma == 0) & (df.n_beta == 1e6)]
    assert np.allclose(limits.finite_temperature_energy,
                       limits.local_volume_exponent, atol=1e-9)
    assert (df.quadrature_relative_error < 1e-8).all()
    # At gamma=0, finite-box truncation can only lower these homogeneous energies.
    assert (df.finite_temperature_energy <= df.local_volume_exponent + 1e-10).all()
    # Direct exact regret check: raw NashConv divided by payoff range two.
    rng = np.random.default_rng(27)
    A = np.array([[1., -1.], [-1., 1.]])
    for x, y in rng.uniform(-0.5, 0.5, (100, 2)):
        p, q = np.array([0.5+x, 0.5-x]), np.array([0.5+y, 0.5-y])
        j = p @ A @ q
        r1, r2 = (A @ q).max() - j, (-p @ A).max() + j
        assert np.isclose((r1+r2)/2, abs(x)+abs(y), atol=1e-14)
    df.to_csv(out / 'data' / 'llc_controls.csv', index=False)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    names = {'matching_pennies_nashconv': 'NashConv cusp: exponent 2',
             'squared_nashconv': 'Squared NashConv: exponent 1',
             'smooth_quadratic': 'Smooth quadratic: exponent 1',
             'quartic_flat_minimum': 'Quartic: exponent 0.5'}
    for ax, gamma in zip(axes, [0., 100.]):
        for name in names:
            d = df[(df.objective == name) & (df.gamma == gamma)]
            ax.plot(d.n_beta, d.finite_temperature_energy, marker='o',
                    label=names[name], linestyle='--' if name=='squared_nashconv' else '-')
        ax.set(xscale='log', xlabel='Inverse temperature',
               ylabel=r'$b\,\mathbb{E}[f-f_*]$', title=f'Localization gamma = {gamma:g}')
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.savefig(out / 'figures' / 'llc_controls.png', dpi=180)
    plt.close(fig)
    note = '''# Analytical controls: corners are not flat minima

For matching pennies with payoffs [[1,-1],[-1,1]], put p=1/2+x and q=1/2+y.
The total unilateral regret, divided by payoff range 2, is exactly |x|+|y|.
Its Hessian is zero away from the axes and undefined on the axes, but the area
of its epsilon sublevel set is 2 epsilon^2 for epsilon <= 1/2: its local-volume
exponent is **2**, not zero. This is a nonsmooth regret exponent, not an assertion
that the analytic-loss hypotheses of singular learning theory hold.

Squaring the same NashConv gives exponent **1**. The squared cusp is not a
globally smooth quadratic: within each orthant its Hessian even has rank one.
A genuinely smooth quadratic x^2+y^2 also has exponent 1. The smooth degenerate
minimum x^4+y^4 has zero Hessian at the origin and exponent **1/2**.

All finite-temperature values below integrate over the valid policy square
[-1/2,1/2]^2, with density proportional to exp(-b f-gamma*(x^2+y^2)/2).
Scaled quadrature avoids under-resolving sharply concentrated densities. For
gamma=0 and b=1e6 all four energies agree with their predicted exponents to
absolute error below 1e-9. Strong localization depresses finite-temperature
energy, particularly for the quartic minimum. These are deterministic controls,
not MCMC estimates and not measured neural-network LLCs.

A constant objective f=0 and a constant objective f=1 both have the centered
energy b(E[f]-f*)=0. A near-zero localized energy therefore cannot by itself
distinguish a good policy from a high-regret saturated policy.

Selected actual quadrature results (gamma=100):

'''
    selected = df[(df.gamma == 100) & df.n_beta.isin([100., 1e6])]
    note += selected[['objective', 'n_beta', 'finite_temperature_energy',
                      'local_volume_exponent']].to_string(index=False)
    (out / 'data' / 'llc_controls_notes.md').write_text(note + '\n')
    return df


if __name__ == '__main__':
    table = run_controls()
    print(table[(table.gamma == 100) & table.n_beta.isin([100., 1e6])].to_string(index=False))
    print('PASS: exact game identity (100 samples), asymptotic limits, and quadrature precision.')
