# Stokes flow in rigid and compliant planar channels

![Measured rigid-channel convergence: profiles, errors and mass conservation](results/convergence.png)

A scientific-computing project from an **eight-person group at EMINES**, led by **Adam LACHKAR**. A staggered finite-volume solver resolves steady incompressible Stokes flow; an iterative wall-law model explores static channel deformation. The reproducible benchmark exposes both the accuracy of the rigid solver and the limitations of the compliant model.

Measured on three grids, velocity-profile error decreases **14.23% → 7.14% → 3.57%** and flow-rate error **15.32% → 7.74% → 3.89%**. This is approximately first-order convergence, consistent with the implemented boundary placement. At the finest grid, relative flux spread is **2.54 × 10⁻¹⁵** and scaled maximum divergence is **1.53 × 10⁻¹³**.

At the same 0.5 Pa pressure drop, the compliant demonstration reduces flow per unit depth from **2.970 × 10⁻⁶ to 9.377 × 10⁻⁷ m²/s**, increasing hydraulic resistance from **1.684 × 10⁵ to 5.332 × 10⁵ Pa·s/m²**. Its global flux is conserved, but it has nonzero local divergence at the pressure boundaries; this comparison is a model demonstration with a known boundary defect.

To reproduce the results, use Python 3.12 and the pinned NumPy, SciPy and Matplotlib dependencies. No GUI, external data, GPU or random seed is required.

```bash
git clone https://github.com/adam1861/Stockes-system-resolution.git
cd Stockes-system-resolution
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python benchmark.py
```

The portfolio changes are currently on the local branch `portfolio/stokes-benchmarks`; the clone URL identifies the original repository and will contain these additions after they are merged. In the prepared local checkout, run the last three commands from the repository root. The benchmark takes roughly two minutes on the development machine and overwrites the generated files in `results/`. It selects Matplotlib's `Agg` backend itself. The complete numerical parameters and package versions are saved in [parameters.json](results/parameters.json).

The original interactive entry points and function signatures are preserved:

```bash
.venv/bin/python resolution_rigide.py
.venv/bin/python resolution_souple.py
```

Close each plot window to advance through the interactive figures. For an unattended smoke run of those same defaults, use:

```bash
MPLBACKEND=Agg .venv/bin/python resolution_rigide.py
MPLBACKEND=Agg .venv/bin/python resolution_souple.py
.venv/bin/python -m unittest -v
```

The two legacy scripts retain their original example parameters, which differ from the benchmark. Their headless smoke runs emit expected warnings because `plt.show()` cannot display an Agg canvas. `benchmark.py` is the command that saves the portfolio figures and data.

The geometry is **planar**, despite the legacy filenames, variable names and comments referring to a tube or diameter. The equations use Cartesian derivatives in `(x, y)`, with no cylindrical radial term or axisymmetry condition:

\[
-\nabla p + \mu\nabla^2\mathbf{u}=0,\qquad \nabla\cdot\mathbf{u}=0.
\]

`Ly_sections` and the wall-law output `D` are interpreted as full channel height `H`, centered at `y = 0`. The computational box is `[-Dmax, Dmax]`, so `Dmax` in the flow solver is the box half-height. In the compliant iteration, the wall law receives `2*Dmax` as its maximum full-height parameter. Length is in meters, pressure in pascals, viscosity in Pa·s and velocity in m/s. These are consistent illustrative SI parameters, without a physiological calibration. Density and inertia are absent; the solver does not establish whether an arbitrary physical use case has sufficiently small Reynolds number.

For a uniform channel of height `H` and length `L`, the planar Poiseuille reference is

\[
u_\mathrm{exact}(y)=\frac{\Delta p}{2\mu L}\left[\left(\frac H2\right)^2-y^2\right],\quad
q_\mathrm{exact}=\frac{\Delta p H^3}{12\mu L},\quad
R'=\frac{\Delta p}{q}=\frac{12\mu L}{H^3}.
\]

Here `q = ∫u dy` is flow **per unit out-of-plane depth** in m²/s, and `R′` is in Pa·s/m². For an extruded channel of depth `b`, volumetric flow is `Q = bq` and resistance is `R = R′/b`, neglecting side-wall effects. Cylindrical pipe formulas (`Q = πΔpD⁴/(128μL)`) do not apply to this code. The legacy resistance plot now uses the planar expression and the same viscosity as its flow solve. For varying height, its integral of `12μ/H(x)³` is only a local fully developed approximation; the benchmark reports the actual numerical `Δp/mean(q)` instead.

The MAC discretization stores pressure at cell centers `(Nx, N)`, axial velocity on vertical faces `(Nx+1, N)`, and transverse velocity on horizontal faces `(Nx, N+1)`. Centered pressure differences and five-point viscous stencils accompany a face-flux divergence. Cells outside the channel have fixed zero fields; an internal axial face is active only where its two adjacent columns overlap. Sparse direct solution with row scaling replaces the original dense allocation, preserving the assembled equations. Small-grid results were checked against the original dense implementation in both modules.

Boundary treatment explains the measured order:

- Channel masks round the lower wall down and the upper wall up to grid edges, producing a staircase for varying height. Plots distinguish requested walls from active grid edges.
- Axial no-slip is imposed on the first and last active **velocity rows**, half a cell inside the active walls. Transverse velocity is zero on the active top and bottom faces.
- At the inlet and outlet, axial velocity has a zero axial difference; transverse velocity is copied from the adjacent column. Pressure is fixed in the first and last **cell-center columns**, replacing their continuity equations. The pressure span is therefore `L − hx`, rather than `L`.

The rigid benchmark uses a wall-aligned box, `Dmax = H/2`, to remove mask rounding as a confounding error. It deliberately compares against the physical `H` and `L`, rather than silently moving the analytical walls. For this uniform grid the exact discrete profile is a parabola with height `H − hy` and pressure span `L − hx`. The benchmark verifies that discrete profile separately. Its integrated flux satisfies

\[
\frac{q_h}{q_\mathrm{exact}}=
\frac{L}{L-h_x}\left(1-\frac{1}{N}\right)\left(1-\frac{2}{N}\right).
\]

Thus first-order boundary errors dominate the centered interior stencil. Errors improve on all three grids; the data do not support a second-order accuracy claim for the complete solver.

| Grid Nx × N | Relative profile L2 error | Relative flow error | q (m²/s) | Relative flux spread |
|---|---:|---:|---:|---:|
| 32 × 16 | 14.2256% | 15.3226% | 2.352151e-6 | 1.80e-15 |
| 64 × 32 | 7.1378% | 7.7381% | 2.562831e-6 | 1.49e-15 |
| 128 × 64 | 3.5747% | 3.8878% | 2.669783e-6 | 2.54e-15 |

All rigid runs use `L=0.12 m`, `H=0.02 m`, `μ=1 Pa·s`, `Pin=0.5 Pa`, `Pout=0 Pa`; the analytical flow is `2.777778e-6 m²/s`. Profile error is the discrete relative L2 norm at the middle axial face, evaluated at the actual velocity sample positions. Flow uses midpoint integration `q_i = hy Σ_j u_ij` and its mean over all axial faces. Relative flow error uses the analytical integral. The conservation diagnostics include flux spread `(max(q)−min(q))/|mean(q)|`, inlet/outlet mismatch, and the maximum absolute divergence in **every active cell**, including pressure-pinned end columns. Scaled divergence divides by `max|u|/max(H_active)`. Full values are in [rigid_convergence.csv](results/rigid_convergence.csv).

![Static compliant wall shape and measured flow at the same pressure drop](results/comparison.png)

The rigid-versus-compliant run uses `Nx=48`, `N=96`, box half-height `Dmax=0.025 m`, and the same `L`, `μ`, `Pin` and `Pout` as above. Both cases start with requested height `0.02 m`. The compliant iteration uses `Pext=0.6 Pa`, `α0=0.2`, `P1=P2=0.5 Pa`, `n1=n2=2`, relaxation `0.3`, height tolerance `1e-8 m` and at most 100 iterations. It reaches the tolerance in **44 iterations**, with final unrelaxed height update `9.085e-9 m`.

The applied transmural pressure is the mean active-cell pressure in each column minus `Pext`. This experiment stays on the negative-pressure branch of the existing Lambert-inspired law:

\[
H_\mathrm{target}=2D_\mathrm{max}\sqrt{\alpha_0(1-P_t/P_1)^{-n_1}}.
\]

The final requested height decreases from **18.634 mm to 10.164 mm** along the channel. Actual fluid boundaries are quantized by the 0.521 mm vertical mesh; even the rigid comparison height snaps to 20.833 mm. Consequently its flow differs from the wall-aligned rigid benchmark. Both comparison cases use the same grid and boundary implementation.

| Case | Mean q (m²/s) | Measured R′ (Pa·s/m²) | Relative flux spread | Max local divergence (s⁻¹) |
|---|---:|---:|---:|---:|
| Rigid | 2.969993e-6 | 1.683506e5 | 2.14e-15 | 1.58e-15 |
| Compliant | 9.377119e-7 | 5.332128e5 | 4.63e-15 | 8.21e-3 |

The compliant case gives **68.43% lower flow** and **3.17 times the resistance**. This establishes the response of the implemented static wall-law/flow coupling to external pressure. It assumes steady Newtonian creeping flow, symmetric deformation, a local algebraic wall response and no wall dynamics, bending, axial tension or material calibration. The square-root area-to-height mapping inherited from the tube model is a heuristic in this planar geometry.

The compliant maximum local divergence occurs in the outlet pressure column (zero-based column 47); interior maximum divergence is only `1.05e-15 s⁻¹`, while the all-cell scaled maximum is **1.10** (order unity). The defect occurs where pressure conditions replace continuity, even though cross-section-integrated flux is conserved. Inspect both local and global checks: a flat flow-rate plot alone is insufficient. Staircase walls, first-order boundary placement, and the lack of a compliant mesh-refinement study limit quantitative interpretation. Fixed-point convergence establishes consistency of the iteration, not physical validation. The positive-transmural-pressure branch is preserved but unvalidated and can return non-real heights or encounter a singularity for some parameters; this benchmark makes no claims about that branch. A future boundary-condition redesign should enforce continuity at the ends before claiming a locally conservative compliant solver.

The benchmark saves [comparison.csv](results/comparison.csv), [walls.csv](results/walls.csv), [fluxes.csv](results/fluxes.csv), [compliance_history.csv](results/compliance_history.csv), both PNG figures and the parameter JSON. It exits unsuccessfully if rigid errors do not decrease, rigid conservation exceeds `1e-8`, the discrete profile check fails, or the compliant fixed point fails to converge. Compliant local divergence is reported explicitly rather than treated as a passing conservation result. The unit tests check both flow modules against the discrete planar solution and verify that an iteration-limit return has matching geometry and fields.

Project credit: **eight-person EMINES group project; Adam LACHKAR was group leader**. Git history and the MIT license identify Adam as repository author/copyright holder, which does not establish sole authorship of the numerical work. **To confirm before using detailed CV claims:** the seven other contributors' names, their preferred credit, and the division of implementation, derivation, wall modeling, plotting and validation work. Leadership is confirmed; individual technical ownership has not been established. The reproducibility benchmark, numerical audit, sparse-solve updates and English documentation were added with Codex assistance during this portfolio preparation and should not be represented as original group deliverables.

The original solver modules remain [resolution_rigide.py](resolution_rigide.py) and [resolution_souple.py](resolution_souple.py); the reproducible driver is [benchmark.py](benchmark.py), regression checks are [test_solver.py](test_solver.py), and dependencies are in [requirements.txt](requirements.txt). This repository uses the [MIT license](LICENSE).
