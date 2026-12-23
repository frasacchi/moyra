"""Dynamic divergence of a half wing on a fuselage that is free to move up and down: the airfoil of Edwards and Wieseman as a flexible wing.

    python divergence_wing.py              # static and dynamic divergence speeds, comparison with the paper
    python divergence_wing.py --strip      # the same with strip theory, the two-dimensional air loads of the paper
    python divergence_wing.py --export     # compiled/DIVERGENCE_LINE_C for coco_divergence.m, with --strip DIVERGENCE_STRIP_C (needs JAX and MATLAB with a C compiler)

Every section of the wing is the airfoil of the paper (``airfoil_reference.py``): chord 6 ft, elastic axis at 40 %, centre of gravity at 37 % or 45 % of the chord, mass ratio 20, radius of
gyration 0.5 b.  The stiffnesses follow from its frequencies, 10 rad/s in bending and 25 rad/s in torsion, as those of a clamped wing.  Half wing with the wall as mirror plane, no wingtip.

The root is clamped to a rigid fuselage (half of its mass ``m_b``) on a support:
    k_plunge = 0         the fuselage moves freely up and down: unrestrained
    k_plunge -> infinity it does not move: restrained
    k_pitch              stiffness against pitching of the fuselage; large: no pitching
No weight and zero angle of attack, as in the paper: the straight wing is an equilibrium at every airspeed.
"""
import argparse
import pathlib
import sys

import numpy as np
import sympy as sp

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
from airfoil_reference import B, FT, MU, R2, TABLE, WA, WH, ZETA, characteristics, jones  # noqa: E402
import moyra as ma  # noqa: E402
from moyra.multibody import AeroelasticSystem, LiftingLine, SymbolicBeam, SymbolicJoint, SymbolicMultibodySystem, SymbolicRigidBody  # noqa: E402
from moyra.multibody.aero import Segment  # noqa: E402

RHO, SPAN = 1.225, 30 * FT  # air density, length of the half wing (aspect ratio 10)
MASS = MU * np.pi * RHO * B**2  # per length


def half_wing(cg=37, strips=12, induced=True, n_theta=5, n_phi=4, n_psi=4, n_s=12, chordwise=30.0):
    """:class:`~moyra.multibody.aero.AeroelasticSystem` of the half wing; ``induced=False``: strip theory, i.e. the two-dimensional air loads of the paper.
    ``chordwise``: chordwise over normal bending stiffness; it matters for large deflections only.
    ``n_psi``: a wing that is bent and twisted has to turn about its normal as well, psi' = theta' tan(phi)/cos(theta) for zero chordwise curvature (P 13).  With one or two functions it cannot, and the
    deflected wing is far too stiff (divergence then looks supercritical); four are converged."""
    fuselage = SymbolicRigidBody("fuselage", params="b")
    wing = SymbolicBeam("wing", n_theta=n_theta, n_psi=n_psi, n_phi=n_phi, n_s=n_s, clamped=False, cg=True)
    s = SymbolicMultibodySystem([fuselage, wing], [SymbolicJoint("support", "support", None, fuselage, free=("plunge", "pitch"), spring=True), SymbolicJoint("root", "clamp", fuselage, wing)], minimal=True)
    for name in ("c_root", "c_tip"):
        setattr(s.p, name, ma.ModelSymbol(string=name, value=2 * B, comment="chord [m]"))
    ae = AeroelasticSystem(s, LiftingLine(s, [(1, [Segment(wing, sp.eye(3), np.linspace(0, 1, strips + 1), s.p.L_w, s.p.c_root, s.p.c_tip)])], image=True, induced=induced))
    x = 2 * (cg / 100 - 0.40)  # centre of gravity behind the elastic axis, over b
    pitch, I0 = (R2 - x**2) * MASS * B**2, R2 * MASS * B**2  # about the centre of gravity, about the elastic axis
    EI = MASS * SPAN**4 * (WH / 3.51602) ** 2
    ae.set_values(L_w=SPAN, rho_w=MASS, EIx_w=EI, EIz_w=chordwise * EI, GJ_w=I0 * (WA * 2 * SPAN / np.pi) ** 2, Irot_w=(1e-3 * pitch, pitch, pitch), Xcg_w=(x * B, 0, 0),
                  g=0.0, a_inf=1e9, rho_inf=RHO, x_ea=0.40, m_b=MASS * SPAN, I_b=(1.0, 0.1 * I0 * SPAN, 1.0, 0, 0, 0), k_plunge=0.0)
    ae.torsion = ae.p.GJ_w.value / SPAN  # reference of the pitch stiffness [N m/rad]
    ae.set_values(k_pitch=1e4 * ae.torsion)
    ae.set_modal_damping(ZETA, weightless=True)
    return ae


def eigenvalues(ae, U, **over):
    """Of the straight wing; the zero of a free height is left out."""
    lam = np.linalg.eigvals(ae.jacobian(np.zeros(ae.nX), U_inf=U, **over))
    return lam[np.abs(lam) > 1e-5]


def instabilities(ae, speeds, **over):
    """``[(speed, frequency)]`` where an eigenvalue or a pair becomes unstable, by bisection between the ``speeds``."""
    unstable = lambda lam: lam.real > 1e-8 * (1 + np.abs(lam))  # undamped modes are not unstable through round-off
    count = lambda U: int(unstable(eigenvalues(ae, U, **over)).sum())
    out, n0 = [], count(speeds[0])
    for lo, hi in zip(speeds[:-1], speeds[1:]):
        n1 = count(hi)
        if n1 > n0:
            a, b, na = lo, hi, n0
            while b - a > 1e-6 * b:
                m = 0.5 * (a + b)
                a, b = (m, b) if count(m) <= na else (a, m)
            lam = eigenvalues(ae, b, **over)
            lam = lam[unstable(lam)]
            out.append((b, abs(lam[np.argmin(lam.real)].imag)))
        n0 = n1
    return out


def tip(ae, X):
    """Twist of the outermost strip [deg] and displacement of the tip against the root over the span."""
    m = ae.mesh(X)
    d = m["LE"][:, -1] - m["TE"][:, -1]
    return np.degrees(np.arcsin(d[2] / np.linalg.norm(d))), (m["EA"][2, -1] - m["EA"][2, 0]) / SPAN


def deflected(ae, twist, steps=4):
    """Static shape of the held wing with a given twist of the tip [deg] and the airspeed that holds it: ``(X, U)``; Newton's method with the airspeed as unknown."""
    k = dict(k_plunge=1e9)
    U = instabilities(ae, np.arange(140, 330, 10.0) * FT, **k)
    U = next(u for u, w in U if w < 1e-3)
    lam, V = np.linalg.eig(ae.jacobian(np.zeros(ae.nX), U_inf=U, **k))
    v = V[:, np.argmin(np.abs(lam))].real
    v = v / (tip(ae, 1e-4 * v / np.abs(v).max())[0] / 1e-4 * np.abs(v).max())  # one degree
    X = v * twist / steps
    for a in np.linspace(0, twist, steps + 1)[1:]:
        for _ in range(30):
            F, h = ae.rhs(X, U_inf=U, **k).ravel(), 1e-4 * U
            Fu = (ae.rhs(X, U_inf=U + h, **k) - ae.rhs(X, U_inf=U - h, **k)).ravel() / (2 * h)
            row = np.zeros(ae.nX)
            for i in range(ae.nz):
                e = 1e-6 * np.eye(ae.nX)[i]
                row[i] = (tip(ae, X + e)[0] - tip(ae, X - e)[0]) / 2e-6
            d = np.linalg.solve(np.block([[ae.jacobian(X, U_inf=U, **k), Fu[:, None]], [row[None], np.zeros((1, 1))]]), -np.append(F, tip(ae, X)[0] - a))
            X, U = X + d[:-1], U + d[-1]
            if np.abs(d[:-1]).max() < 1e-9 * max(1.0, np.abs(X).max()):
                break
        else:
            raise RuntimeError("no convergence")
    return X, U


def export_class(induced=True):
    """Compiled MATLAB class for ``coco_divergence.m``; ``start.mat`` holds the data of both centres of gravity."""
    from moyra.compiled.matlab import export
    from moyra.compiled.wing import CompiledWing

    name = "DIVERGENCE_LINE_C" if induced else "DIVERGENCE_STRIP_C"
    folder = HERE / "compiled" / name
    folder.mkdir(parents=True, exist_ok=True)
    other, ae = half_wing(45, induced=induced), half_wing(37, induced=induced)
    ae.set_values(U_inf=200 * FT)
    s, X = ae.system, np.zeros(ae.nX)
    of = lambda m: dict(Xcg=np.array(m.p.Xcg_w.value, float), Irot=np.array(m.p.Irot_w.value, float), C_s=m.C_s, T=m.scaling(weightless=True))
    extra = dict(plunge=s.index("plunge") + 1, pitch=s.index("pitch") + 1, cg37=of(ae), cg45=of(other), m_wing=MASS * SPAN, k_wing=MASS * SPAN * WH**2, torsion=ae.torsion, ft=FT, span=SPAN, chord=2 * B)
    states = 1e-2 * np.random.default_rng(0).standard_normal((ae.nX, 3))
    print("written", export(CompiledWing(ae), folder, name, X, free=("U_inf", "m_b", "k_plunge", "k_pitch"), T=ae.scaling(weightless=True), class_folder=ae.export_matlab(str(folder), name), states=states, extra=extra))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--strip", action="store_true")
    a = ap.parse_args()
    if a.export:
        export_class(induced=not a.strip)
        sys.exit()
    speeds = np.arange(140, 330, 10.0) * FT
    text = lambda r: ", ".join(f"{u / FT:.1f} ft/s ({w:.2f} rad/s)" for u, w in r[:3])
    print("strip theory" if a.strip else "lifting line")
    for cg in (37, 45):
        ae = half_wing(cg, induced=not a.strip)
        for state, k in (("held", 1e9), ("free", 0.0)):
            uf, wf, ud, wd = TABLE["restrained" if k else "unrestrained", cg]
            print(f"centre of gravity {cg} %, fuselage {state}: {text(instabilities(ae, speeds, k_plunge=k))}\n{'':40s}airfoil of the paper: {ud:.1f} ft/s ({wd:.2f} rad/s), {uf:.1f} ft/s ({wf:.2f} rad/s)", flush=True)
