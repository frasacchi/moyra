# MOYRA: two-part work -- status and results (2026-12-22)

Companion to `docs/eom_report/moyra_eom_report.tex` (theory and comparison with FENIAX/MBDyn).
Everything below is covered by tests in `tests/` (`pytest tests`); committed on the local branch `feature/intrinsic-beam-uk`.

## Part 1 -- EoM from mode shapes + hinged rigid bodies (FENIAX intrinsic wing)   **done (M1-M6)**

`moyra/intrinsic/`:

| file | content |
|---|---|
| `body.py` | `IntrinsicModalBody`: `Omega, Gamma1, Gamma2`, node velocity modes, modal damping, nodal loads (wing weight), FENIAX loader |
| `chain.py` | `StrainChain`: numpy port of FENIAX's strain-integrated node frames/positions (exact exponential-map chain), quaternion helpers |
| `attachment.py` | `HingedRigidBody`: frame chain `Tr . Rot(axis, +-th) . R0 . Tr`, full 6x6 body mass option, hinge spring/damper, wrench hook |
| `model.py` | `QuasiVelocityModel`: Jourdain/quasi-velocity EoM, free base (quaternion), numeric engine + symbolic export |
| `symbolic.py` | `IntrinsicFFWTSymbolic`: **parametric symbolic set** (`ModelSymbol`/`ModelMatrix` parameters) + MATLAB class export; `values_from_body` |

Verification (all passing):

| check | result |
|---|---|
| composite mass matrix vs moyra Lagrangian (both fold signs, hinge offset, full inertia) | exact (1e-10) |
| hinged body alone vs moyra Lagrangian pendulum incl. gravity, flared axis, products of inertia | exact (1e-9) |
| energy conservation of coupled wing + hinge; damping dissipates | 1e-8 |
| BUG wing (50 FEM modes) + rigid tip, P16 flare +20 deg: fold pair | **1.9292 / 2.0168 Hz** vs Nastran 1.928 / 2.016 (full-FEM cross-product eigenproblem 1.9278 / 2.0153) |
| FENIAX node frames/positions reproduced by the numpy chain | 3e-16, orthonormal 4e-16 |
| **soft-wing FFWT, 20 modes**, release under gravity, 2 s | vs FENIAX same modes: theta 0.002 deg, wing tip 1e-5 m; vs MBDyn theta error 2.4143 deg (FENIAX 2.4142 deg) |
| **soft-wing FFWT, 60 modes** | vs MBDyn: theta **0.222 deg**, wing tip 1.17 mm, tip end 2.28 mm (FENIAX: 0.210 deg, 1.07 mm, 2.19 mm) |
| free rigid body: analytic torque-free precession, conserved L, P; free fall with rotated base | 1e-8 |
| free wing + hinged tip: linear & angular momentum and energy conserved | 1e-8 (mutation-tested: wrong `ad` sign, dropped `Jdot`, wrong quaternion rate are all detected) |
| modal damping vs analytic damped oscillator; external wrench vs Lagrangian `Q = J_b^T W` | 1e-9 |
| symbolic parametric set == numeric engine (Gamma terms, damping, gravity, wing weight, node rotation, L/R mirror) | 1e-9 |
| generated MATLAB class (`get_M, get_f, get_kin, get_fwt_*`, KE, PE) evaluated in MATLAB R2025b vs Python | **1e-15** (`tests/matlab_roundtrip_check.py`) |

Notebook: `Examples/intrinsic_2wings_FWT_symbolic_set.ipynb` -- same workflow as `RC_ROM2-2wings-PopularReleaseVarCorrected.ipynb`
(parameters -> frames -> equations -> helper functions -> MATLAB class); executed, outputs stored.  The symbolic set is exact in the
wing dynamics and FWT dynamics; hinge-node maps and wing weight are first order in `q2`, so it is accurate for small/moderate
deflection (discrepancy to the numeric engine falls 100x per 10x amplitude; fold-angle diff 0.005 deg at 10 % gravity, 2.6 deg of a
52 deg range at 1 g).  Use `QuasiVelocityModel` (exact frame chain) for large deflection.

Known limits: wing weight / node maps linearised in the symbolic set; no aerodynamics (wrench hook + `get_fwt_Q_*` only); wing
modes of a free-flying wing with elastic modes were verified through rigid modes only.

## Part 2 -- exact Euler-angle Chebyshev beam + the paper's multibody layer   **P2.1-P2.3 and the floating-frame beam done, P2.4 (aerodynamics) not**

`moyra/beam/` (clamped beam; sympy-derived per-section tensors, numpy Gauss-quadrature assembly):
`shapes.py` (Chebyshev x cubic envelope, `B(0)=0`, `B(L)=(-1)^(k-1)`), `section.py` (E, kappa, omega-map, K = N^T E I E^T N and
their angle derivatives), `euler_beam.py` (`M(q)`, `f(q,qd)`, `U`, gravity, tip kinematics, statics, linear modes).
`moyra/multibody/`: `bodies.py` (beam, quaternion rigid body, ground), `joints.py` (spherical / revolute with flare and deformed
tip triad / clamp, hinge offset, spring/damper), `system.py` (Udwadia-Kalaba, `Phi_v_dot = -alpha Phi_v`), `analysis.py`
(equilibrium, Jacobian, eigenvalues for continuation).

| check | result |
|---|---|
| paper eqs 5-6, 13, 17 vs toolbox `get_E_WE`, `get_kappa_group1`, `get_varTheta_group1` | omega-map columns identical; `E` orthonormal; `kappa = vee(E^T E')` |
| cantilever frequencies vs Euler-Bernoulli (6 shapes) | mode 1/2: **2e-8 / 9e-6** relative, mode 3: 0.3 % |
| large-deflection tip position vs exact elastica (scipy BVP), `alpha = FL^2/EI` = 1, 2.5 | < 2e-4 L |
| `f(q,qd)` equals the Christoffel terms of `M(q)`; free vibration of a 3-D beam conserves energy | 1e-6 / 1e-8 |
| U-K layer: rigid double pendulum, ground hinge + 3-D flared hinge vs moyra Lagrangian | theta 1e-6, constraint residual 1e-8; velocity feedback damps inconsistent initial velocity |
| **FFWT soft wing, only 8 beam coordinates** (4 bend, 2 chordwise, 2 twist) + flared sprung hinge, 2 s | vs MBDyn: theta **0.214 deg**, wing tip 1.03 mm, tip end 1.79 mm, velocity residual 1e-10 -- the accuracy FENIAX needs 60 FEM modes for |
| same with 12 coordinates | theta 0.137 deg, wing tip 0.90 mm, tip end 1.61 mm |
| equilibrium + linearisation (corrected 2026-12-22: the hinge now stays assembled; `constrained_jacobian` in the minimal states) | fold 18.87 deg in state and geometry; symbolic == numeric 1e-7 |

### Floating-frame (free-free) beam   **done** (`EulerChebyshevBeam.floating_matrices/mass_force_floating`, `multibody.FloatingBeamBody`)

Rigid root frame (`x = (r0, quaternion, q)`, `u = (v0, w0, q_dot)`) + the same Euler-angle shapes; `M(q)` and `dM/dq_k` assembled from
`J_t = [I, -p^, P]`, `J_r = [0, I, N B]`, `Theta = E I E^T`; Euler-Poincare equations
`M nu_dot + M_dot nu - [ad^T (M nu)_{0:6}; 1/2 nu^T dM/dq_k nu] + [0; dU/dq] = Q`.  Joint anchors `at="root"` / `at="tip"`
(`Joint(..., anchorA={"at": "tip"})`); `BeamBody` accepts `at="root"` too (fixed point).  `tests/test_beam_floating.py`:

| check | result |
|---|---|
| `dM/dq` vs finite differences; `q_dot` block and Coriolis force vs clamped beam | 8e-11; machine precision |
| undeformed beam == straight rod (`m`, `-m c^`, `J_root`) | 1e-12 |
| free-free bending spectrum vs Euler-Bernoulli (8 shapes), 6 rigid zeros | 7e-10, 1.8e-5, 6.6e-4 |
| free-free torsion spectrum (5 shapes) | 5.8e-6, 1.1e-3 |
| free flight (deformed, spinning): energy, linear/angular momentum | 1e-9 (integrator tol.); mutants (no / wrong-sign `ad`, scaled `dM`) detected (0.26 / 0.58 / 0.17) |
| free fall: centre of mass is the parabola | 1e-10 m |
| `clamp` joint on the floating root == clamped beam (gravity release, `|q|` to 0.38) | 2e-10 |
| beam A clamped to ground + beam B clamped to A's tip == one beam of length 2L | f1..f3: 2.4e-6, 8.6e-6, 1.3e-4 |
| flared sprung hinge + rigid tip on a floating wing (clamp joint) == clamped formulation (theta to 13 deg) | 2e-12 |

### Closed-form symbolic export with Udwadia-Kalaba joints   **done** (`moyra/multibody/symbolic.py`)

`SymbolicBeam` (clamped/floating, weight included), `SymbolicRigidBody`, `SymbolicJoint` (clamp, flared revolute with offset and spring/damper,
spherical), `SymbolicMultibodySystem` (`M, f, Q, A, b, G` as explicit functions of `U = [x; v]` and named parameters; `evaluate`,
`numeric_rhs`, `closed_form`, `symbolic_model`, `export_matlab`), `ffwt_system` (one or two wings with folding tips; `Sweep_w`, `Sweep_f`, `Lambda` =
absolute wing sweep, wingtip sweep and flare, changeable at run time; re-assemble with `initial_state()` / `get_U0(p)` afterwards).  States as in the paper
(rotation vector, inertial angular velocity).  Notebook: `Examples/beam_uk_FFWT_symbolic_set.ipynb`; tests: `tests/test_beam_symbolic.py`;
equations and results: report, section "Closed-form symbolic equations with Udwadia-Kalaba joints".

Beam options: `cg=True` (section centre of mass off the beam axis), `distributed=True` (properties at the Gauss points, `set_distribution`),
`masses={name: xi}` (lumped masses).  `minimal=True`: independent states (beam coordinates, fold angle), needed for stability and continuation.

### Aeroelastic model and continuation (P2.4)   **done** (`moyra/multibody/aero.py`, `Examples/coco_ffwt/`)

Unsteady lifting line of the paper (Wagner lag states, circulation states, wake on the deformed geometry, wall image or two half wings), modal structural
damping, `equilibrium`, `stability`, `hopf`, MATLAB export with exact Jacobians (`get_dXdt`, `get_dFdX`, `get_dFdP`, `get_strip_loads`).
Example: tunnel model of the paper, continued with COCO:

    python Examples/coco_ffwt/tunnel_ffwt.py          # export (about 1 min); --frequencies: comparison with the paper's Table 3
    coco_ffwt                                         % MATLAB, in Examples/coco_ffwt; steps 'ep','hopf','sweep','lco','plot','check','motion','div','gif'
    dlm_ffwt(5)                                       % MATLAB: same wing with the doublet lattice of tangle about the nonlinear equilibrium (flutter only);
                                                      % pressure=true: meshes, pressure maps and their difference
    python Examples/coco_ffwt/strip_study.py         # flutter and limit cycles with 16 to 64 strips (after coco_ffwt({'cycles'}); 40 min, --plot: figure only)
    python Examples/coco_ffwt/animate_ffwt.py        # film of the wing with its strips from the disturbed equilibrium (moyra/multibody/visual.py)

Tests: `tests/test_aeroelastic.py`; equations, checks and results: report, section "Aeroelastic model, stability and continuation".

Not done: stall, drag and leading-edge suction, apparent-mass accelerations, fold-dependent planform factors (paper eq. 60), initial curvature and kinks,
mean-axis/free-free mode-shape reduction of the floating beam.

### Quick start guide   **done** (`docs/eom_report/quick_start.tex`, `Examples/flag/`)

Course from Newton's laws to flexible multibody systems, section 14 of the report, with the full derivation of the geometrically exact beam.  Final example: flag of
four flexible legs at the end of a rigid pendulum arm, corners spherical or fixed; `flag_from_scratch.py` (points, numpy only) and `flag_moyra.py` (exact beams,
Udwadia-Kalaba) agree to 0.04 mm.

    python Examples/flag/flag_from_scratch.py --film [--corners fixed] [--N 1]
    python Examples/flag/flag_moyra.py --n 3 [--corners fixed]
    python Examples/flag/flag_figure.py
    python docs/eom_report/textbook_figures.py        # crops the textbook figures from your own PDFs (not in git, private study only)

Tests: `tests/test_flag.py`.

## Hygiene (review defects)   **done**
| item | where | status |
|---|---|---|
| D1 `ModalElement.M` indexing | `moyra/elements/modal_element.py` | fixed, `tests/test_elements.py` |
| `lambdify` monkey patch (undefined names) | `moyra/lambdify_extension.py`, `moyra/__init__.py` | rewritten: wraps sympy's printer, CSE via `cses=`, falls back to plain sympy |
| D2-D9, D11 notebook defects | `Examples/build_fixed_2wings_notebook.py` -> `RC_ROM2-2wings-PopularReleaseVarCorrected_fixed.ipynb` (next to the original; original untouched) | fixed, `tests/test_notebook_fixed.py` (45 s setup) |
| D8 extra: commented RHS hinge spring pointed at the LHS coordinate (`q[Modes+1]`) | same | fixed behind `HINGE_SPRING_DAMPER` |
| D10 inner-wing gravity | `ModalElement(S_g=, grav_vec=)`, notebook parameter `S_g` (3 x Modes, default 0: must be filled from the FE model) | done; modal damping open |
| D13 `SymbolicModel._gen_cxx` uses undefined `unknown_vars`, `param_string` (C++ export always raises; older than this work) | `moyra/symbolic_model.py` | open |
| D12 Euler parameters unit norm; `ReferenceFrame.simplify/subs/msubs/PuesdoSpatialFrame` called non-existing signatures | `moyra/frames/reference_frame.py` | documented, `unit_norm_constraint`, repaired; `tests/test_reference_frame.py` |
| `HomogenousFrame.PuesdoSpatialFrame` wrong constructor call | `moyra/frames/homogenous_frame.py` | fixed |
| old tests `test_Homogenous.py`, `test_elements.py` | `tests/` | rewritten for the current API (real assertions) |

The same D2/D5 patterns exist in the sibling notebooks (`RC_ROM2-2wings-finalRelease*.ipynb`, `...PopularReleaseVar*.ipynb`,
`...Locked-*.ipynb`, `...RollCorrected.ipynb`); only the `...VarCorrected` notebook was reviewed and rebuilt.

## Findings made on the way
1. FENIAX P17 flare-sign change left `K` and the quoted fold frequencies stale: P16 (Nastran) used flare +20 deg, `K = 465.391`
   tuned for a 2 Hz rigid-support fold; commit 38d9b41 set -20 deg but kept `K`; with the BUG tip direction the fold mode is then
   1.67 Hz, not ~1.94 Hz.  moyra reproduces both cases and matches Nastran at +20 deg to 0.07 %.
2. moyra's global `lambdify` monkey-patch was broken (`lambdify_extension.doprint`: undefined `func_body`/`arg_list`); every
   `sympy.lambdify` after `import moyra` failed.  Now fixed (see Hygiene); `intrinsic.model.lambdify_plain` still restores sympy's own
   printer locally for the numeric engines.
3. `ModalElement.M` indexing defect and the notebook defects: fixed (see Hygiene and the report, Appendix B).
4. On recent sympy `Matrix * ModelMatrix` and `np.diag(...) * ModelVector` fail (`__new__` missing `size`/`length`): all new code
   converts to plain `sympy.Matrix` before arithmetic.

## Git
Local branch `feature/intrinsic-beam-uk` (not pushed).  Not committed, because they are the owner's own edits: `moyra/elements/nonlinear_element.py`,
`moyra/export_modal_dlm.py`; the report PDF is a build product.  Outside the repo: `RC_ROM2-2wings-PopularReleaseVarCorrected_fixed.ipynb`
(next to the original, written by `Examples/build_fixed_2wings_notebook.py`).
