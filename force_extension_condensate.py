"""Quasistatic DNA/elastic-condensate force-extension model (pN, micrometres).

Run: python force_extension_condensate.py --output results_force_extension
Dependencies: numpy, scipy, matplotlib. Outputs PNG, PDF and CSV.
The contour exchange law is phenomenological (tension difference, not a
contour-length chemical potential). No RNAP, friction, density-dependent
binding, DNA overstretching or rupture is included. Parameters are illustrative.
"""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class Parameters:
    L: float = 16.0          # DNA contour length (um)
    P: float = 0.05          # persistence length (um)
    kBT: float = 0.004114    # pN um
    epsilon: float = 50.0    # constant extraction affinity (pN)
    K: float = 20.0          # condensate axial spring stiffness (pN/um)
    alpha: float = 0.8       # excess contour capacity / d0**3 (um^-2)


def wlc(u, p):
    """Marko-Siggia tension as a function of fractional extension."""
    return p.kBT / p.P * (0.25 / (1 - u)**2 - 0.25 + u)


def strain(force, p):
    """Numerically invert the inextensible WLC law."""
    if force <= 0:
        return 0.0
    return brentq(lambda u: wlc(u, p) - force, 0, 1 - 1e-12,
                  xtol=1e-13)


def state(force, d0, p, *, rigid=False, capacity=True, affinity=None):
    """Return (total extension, axial condensate length, internal DNA length).

    At prescribed exterior tension F, impose
        F = F_in + K*(d-d0),  l_in <= lmax,
        F-F_in <= epsilon at capacity, equality during extraction.
    For a rigid condensate set d=d0. The capacity uses relaxed diameter.
    The unlimited-capacity case still obeys conservation of DNA contour.
    """
    eps = p.epsilon if affinity is None else affinity
    lmax = min(p.L, d0 + p.alpha*d0**3) if capacity else p.L
    if rigid:
        f_cap = wlc(d0/lmax, p)
    else:
        f_cap = brentq(lambda f: lmax*strain(f, p) - d0
                       - (force-f)/p.K, 0, force+p.K*d0)
    f_in = max(f_cap, force-eps)
    d = d0 if rigid else d0 + (force-f_in)/p.K
    l_in = d / strain(f_in, p)
    if not (0 < d <= l_in + 1e-8 and l_in <= lmax + 1e-7):
        raise ValueError('Nonphysical solution')
    l_in = min(l_in, lmax)
    z = d + (p.L-l_in)*strain(force, p)
    return z, d, l_in


def curve(z, d0, p, **switches):
    """Solve for force at prescribed extension; NaN if above force ceiling."""
    ceiling = 100.0  # numerical bracket, NOT a valid WLC comparison range
    low = state(0, d0, p, **switches)[0]
    high = state(ceiling, d0, p, **switches)[0]
    rows = []
    for x in z:
        if not low <= x <= high:
            rows.append((np.nan, np.nan, np.nan))
            continue
        f = brentq(lambda f: state(f, d0, p, **switches)[0]-x,
                   0, ceiling, xtol=1e-9)
        zz, d, ell = state(f, d0, p, **switches)
        assert abs(zz-x) < 1e-5
        rows.append((f, d, ell))
    return np.asarray(rows)


def save_plot(fig, out, stem):
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'{stem}.{ext}', dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results_force_extension'))
    parser.add_argument('--epsilon', type=float, default=50.)
    parser.add_argument('--stiffness', type=float, default=20.)
    parser.add_argument('--alpha', type=float, default=.8)
    parser.add_argument('--diameter', type=float, default=2.)
    parser.add_argument('--sizes', type=float, nargs='+', default=[.25,.5,1,1.5,2])
    parser.add_argument('--points', type=int, default=300)
    args = parser.parse_args()
    p = Parameters(epsilon=args.epsilon, K=args.stiffness, alpha=args.alpha)
    if not (0 <= p.epsilon and p.K > 0 and p.alpha > 0 and args.points >= 2):
        parser.error('Require epsilon >= 0, stiffness and alpha > 0, points >= 2')
    if any(not 0 < d < 6 for d in [args.diameter, *args.sizes]):
        parser.error('Diameters must be between 0 and 6 um')
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    z = np.linspace(6, 15.9, args.points)
    bare = wlc(z/p.L, p)
    d0 = args.diameter
    full = curve(z, d0, p)
    ablation = {'Full model': full,
                'Rigid condensate': curve(z, d0, p, rigid=True),
                'Unlimited capacity': curve(z, d0, p, capacity=False),
                'Zero affinity (condensate retained)': curve(z, d0, p, affinity=0)}
    sizes = {f'd0={d:g} um': curve(z, d, p) for d in args.sizes}
    # Athermal limiting case: slack DNA has zero force, taut DNA transmits force.
    # Valid before full contour extension; the gel stretches until extraction.
    z_taut = p.L - min(p.alpha*d0**3, p.L-d0)
    taut = np.minimum(p.epsilon, p.K*np.maximum(z-z_taut, 0))

    for stem, series in [('ablation', ablation), ('size_sweep', sizes)]:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(z, bare, '--', label='Naked DNA', lw=2)
        for label, values in series.items():
            ax.plot(z, values[:,0], label=label, lw=2)
        if stem == 'ablation':
            ax.plot(z, taut, ':', label='No entropic elasticity (taut limit)', lw=2)
        ax.axhspan(40, 55, alpha=.08, label='WLC extrapolation')
        ax.set(xlabel='DNA end-to-end distance (um)', ylabel='Force (pN)',
               xlim=(6,16), ylim=(0,55))
        ax.legend(frameon=False, fontsize=9)
        ax.grid(alpha=.2)
        save_plot(fig, out, stem)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(z, full[:,1], label='Condensate axial length')
    ax.plot(z, full[:,2], label='Internal DNA contour length')
    ax.axhline(d0, ls='--', label='Relaxed diameter')
    ax.set(xlabel='DNA end-to-end distance (um)', ylabel='Length (um)', xlim=(6,16))
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    save_plot(fig, out, 'deformation')

    for stem, series in [('ablation', ablation), ('size_sweep', sizes)]:
        with (out / f'{stem}.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['extension_um', 'case', 'force_pN', 'axial_length_um', 'internal_DNA_um'])
            for i, x in enumerate(z):
                writer.writerow([x, 'Naked DNA', bare[i], '', ''])
                if stem == 'ablation':
                    writer.writerow([x, 'No entropic elasticity (taut limit)', taut[i], '', ''])
                for label, values in series.items():
                    writer.writerow([x, label, *values[i]])
    (out / 'parameters.txt').write_text(f'{p}\n{args}\n', encoding='utf-8')
    print(f'Saved results to {out.resolve()}')


if __name__ == '__main__':
    main()
