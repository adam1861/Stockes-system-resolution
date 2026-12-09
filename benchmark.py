"""Reproduce the planar Stokes verification and static compliance experiment."""
import argparse
import csv
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # Must precede imports of the interactive solver modules.
import matplotlib.pyplot as plt
import numpy as np
import scipy

from resolution_rigide import solve_stokes_sections
from resolution_souple import solve_stokes_souple_sections


def save_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def diagnostics(u, v, hx, hy, js, je):
    """Check every active cell, including pressure-pinned end columns."""
    q = hy * u.sum(axis=1)
    div = np.diff(u, axis=0) / hx + np.diff(v, axis=1) / hy
    active = np.zeros_like(div, dtype=bool)
    for i in range(len(js)):
        active[i, js[i]:je[i]] = True
    scale = np.max(np.abs(u)) / ((je - js).max() * hy)
    interior = active.copy()
    interior[[0, -1], :] = False
    location = np.unravel_index(np.argmax(np.where(active, np.abs(div), -1)), div.shape)
    return dict(q_mean_m2_s=float(q.mean()),
                flux_spread_relative=float(np.ptp(q) / abs(q.mean())),
                inlet_outlet_relative=float(abs(q[0] - q[-1]) / abs(q.mean())),
                max_divergence_s_inv=float(np.max(np.abs(div[active]))),
                max_interior_divergence_s_inv=float(np.max(np.abs(div[interior]))),
                max_divergence_column=int(location[0]),
                max_divergence_scaled=float(np.max(np.abs(div[active])) / scale)), q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    L, H, mu, pin, pout = .12, .02, 1., .5, 0.
    q_exact = (pin - pout) * H**3 / (12 * mu * L)
    rows, profiles = [], []
    for n in (16, 32, 64):
        nx = 2 * n
        p, u, v, _, hx, _, js, je, _, _ = solve_stokes_sections(
            L, H, mu, pin, pout, nx, H / 2, n)
        hy = H / n
        y = -H / 2 + (np.arange(n) + .5) * hy
        exact = (pin - pout) / (2 * mu * L) * ((H / 2)**2 - y**2)
        error = np.linalg.norm(u[nx // 2] - exact) / np.linalg.norm(exact)
        stats, q = diagnostics(u, v, hx, hy, js, je)
        # Exact discrete rigid profile: shifted wall rows and pressure-center span.
        discrete = (pin - pout) / (2 * mu * (L - hx)) * (((H-hy)/2)**2-y**2)
        np.testing.assert_allclose(u, np.broadcast_to(discrete, u.shape), rtol=1e-8, atol=1e-12)
        rows.append(dict(nx=nx, ny=n, hx_m=hx, hy_m=hy,
                         velocity_relative_l2=float(error),
                         flow_relative_error=float(abs(q.mean()-q_exact)/q_exact),
                         q_exact_m2_s=q_exact, **stats))
        profiles.append((y, u[nx // 2]))
    for key in ('velocity_relative_l2', 'flow_relative_error'):
        if not all(b[key] < a[key] for a, b in zip(rows, rows[1:])):
            raise RuntimeError(f'{key} did not improve: inspect boundary/geometry errors')
    for row in rows:
        if row['flux_spread_relative'] > 1e-8 or row['max_divergence_scaled'] > 1e-8:
            raise RuntimeError('Rigid mass-conservation check failed')
    save_csv(args.output / 'rigid_convergence.csv', rows)

    params = dict(Lx=L, Nx=48, mu=mu, Pin=pin, Pout=pout, D_init=H,
                  Dmax=.025, N=96, Pext=.6, alpha0=.2, P1=.5, P2=.5,
                  n1=2., n2=2., relax=.3, tol=1e-8, maxiter=100)
    res = solve_stokes_souple_sections(**params)
    if not res['converged']:
        raise RuntimeError('Compliance fixed point did not converge')
    hy, hx = 2 * params['Dmax'] / params['N'], L / params['Nx']
    comparisons, fluxes = [], []
    for label, suffix, u, v in (
        ('rigid', 'init', res['u_init'], res['v_init']),
        ('compliant', 'final', res['u'], res['v'])):
        stats, q = diagnostics(u, v, hx, hy, res[f'j_start_{suffix}'], res[f'j_end_{suffix}'])
        comparisons.append(dict(case=label, pressure_drop_pa=pin-pout,
                                resistance_pa_s_m_minus2=(pin-pout)/stats['q_mean_m2_s'], **stats))
        fluxes.append(q)
    save_csv(args.output / 'comparison.csv', comparisons)
    save_csv(args.output / 'fluxes.csv', [dict(x_m=i*hx, rigid_q_m2_s=fluxes[0][i],
                                             compliant_q_m2_s=fluxes[1][i])
                                         for i in range(params['Nx']+1)])
    x = (np.arange(params['Nx'])+.5)*hx
    wall_rows = []
    for i in range(params['Nx']):
        wall_rows.append(dict(x_m=x[i], rigid_height_m=H, compliant_height_m=res['D_final'][i],
                              active_bottom_m=-params['Dmax']+res['j_start_final'][i]*hy,
                              active_top_m=-params['Dmax']+res['j_end_final'][i]*hy))
    save_csv(args.output / 'walls.csv', wall_rows)
    save_csv(args.output / 'compliance_history.csv',
             [dict(iteration=i+1, max_unrelaxed_height_update_m=e)
              for i, e in enumerate(res['convergence_history'])])
    metadata = dict(rigid=dict(L_m=L, H_m=H, mu_pa_s=mu, pin_pa=pin, pout_pa=pout),
                    compliant=params, compliant_iterations=res['iterations'],
                    python=platform.python_version(), numpy=np.__version__,
                    scipy=scipy.__version__, matplotlib=matplotlib.__version__)
    (args.output / 'parameters.json').write_text(json.dumps(metadata, indent=2)+'\n')

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout='constrained')
    yy = np.linspace(-H/2, H/2, 201)
    axes[0].plot((pin-pout)/(2*mu*L)*((H/2)**2-yy**2)*1e3, yy*1e3, 'k--', label='Planar analytical')
    for row, (y, profile) in zip(rows, profiles):
        axes[0].plot(profile*1e3, y*1e3, label=f"{row['nx']} × {row['ny']}")
    axes[0].set(xlabel='Axial velocity (mm/s)', ylabel='y (mm)', title='Rigid velocity profiles')
    axes[0].legend(fontsize=8)
    nvals = [r['ny'] for r in rows]
    for key, label in [('velocity_relative_l2', 'Velocity L2'), ('flow_relative_error', 'Flow rate')]:
        axes[1].loglog(nvals, [r[key] for r in rows], 'o-', label=label)
    axes[1].loglog(nvals, rows[0]['velocity_relative_l2']*16/np.array(nvals), 'k:', label='First-order slope')
    axes[1].set(xlabel='Vertical cells', ylabel='Relative error', title='Refinement: boundary-limited')
    axes[1].legend(fontsize=8)
    for key, label in [('flux_spread_relative', 'Flux spread / mean'), ('max_divergence_scaled', 'Scaled max divergence')]:
        axes[2].semilogy(nvals, [max(r[key], 1e-16) for r in rows], 'o-', label=label)
    axes[2].set(xlabel='Vertical cells', ylabel='Dimensionless residual', title='Mass conservation (all cells)')
    axes[2].legend(fontsize=8)
    fig.savefig(args.output / 'convergence.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout='constrained')
    for sign in (-1, 1):
        axes[0].plot([0, L*1e3], [sign*H/2*1e3]*2, color='tab:blue', label='Rigid requested' if sign==1 else None)
        axes[0].plot(x*1e3, sign*res['D_final']/2*1e3, color='tab:orange', label='Compliant requested' if sign==1 else None)
        edge = np.r_[res['j_start_final' if sign==-1 else 'j_end_final'], res['j_start_final' if sign==-1 else 'j_end_final'][-1]]
        axes[0].step(np.arange(params['Nx']+1)*hx*1e3, (-params['Dmax']+edge*hy)*1e3,
                     where='post', color='k', linestyle=':', label='Active grid boundary' if sign==1 else None)
    axes[0].set(xlabel='x (mm)', ylabel='Wall position y (mm)', title='Static wall-law response')
    axes[0].legend(fontsize=8)
    for row, q in zip(comparisons, fluxes):
        axes[1].plot(np.arange(params['Nx']+1)*hx*1e3, q*1e6,
                     label=f"{row['case']}: q={row['q_mean_m2_s']:.3e} m²/s\nR′={row['resistance_pa_s_m_minus2']:.3e} Pa s/m²")
    axes[1].set(xlabel='x (mm)', ylabel='Flow per unit depth (mm²/s)', title='Same pressure drop: 0.5 Pa')
    axes[1].legend(fontsize=8)
    fig.suptitle('Compliance demonstration: nonzero local divergence at pressure boundaries', fontsize=11)
    fig.savefig(args.output / 'comparison.png', dpi=180)
    plt.close(fig)
    print(json.dumps(dict(rigid=rows, comparison=comparisons), indent=2))


if __name__ == '__main__':
    main()
