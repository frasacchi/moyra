"""Dynamic divergence of the BAH wing on a fuselage that is free to move up and down: moyra model and export for ``coco_bah.m``.

    python bah_wing.py              # speeds of flutter and divergence, fuselage held and free
    python bah_wing.py --export     # compiled/BAH_WING_C (needs JAX and MATLAB with a C compiler)

Half wing with the wall as mirror plane, five lumped masses, spanwise bending and torsional stiffness (``bah_data.py``), lifting line.  The root is clamped to a rigid fuselage (half of its mass
``m_b``) that moves up and down against the spring ``k_plunge`` (0: free, very large: held) and pitches against ``k_pitch``.  No weight, zero angle of attack, no structural damping.
"""
import argparse
import pathlib
import sys

import numpy as np
import sympy as sp

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]
import bah_data as d  # noqa: E402
import moyra as ma  # noqa: E402
from moyra.multibody import AeroelasticSystem, LiftingLine, SymbolicBeam, SymbolicJoint, SymbolicMultibodySystem, SymbolicRigidBody  # noqa: E402
from moyra.multibody.aero import Segment  # noqa: E402

FT = d.FT
TORSION = d.GJ(0.0) / d.SPAN  # reference of the pitch stiffness [N m/rad]
K_WING = d.MASS.sum() * d.modes()[0] ** 2  # reference of the plunge stiffness [N/m]
# Support that holds the fuselage "half": a plunge spring that lets half of the growth of divergence through, a damper of critical size for it, a pitch spring in series
# with the wing that halves the dynamic pressure of static divergence, and a damper for it.  The same numbers are in coco_bah.m, function boundaries.
_RELIEF = 134.0  # [1/s^2] lift per twist times twist per height over the published fuselage mass, see theory() in plots.py
SUPPORT = dict(k_plunge=_RELIEF * d.FUSELAGE, d_plunge=_RELIEF**0.5 * d.FUSELAGE, k_pitch=3.3 * TORSION, d_pitch=(3.3 * TORSION * d.FUSELAGE_PITCH) ** 0.5)


def bah_wing(strips=12, n_theta=5, n_phi=5, n_psi=0, n_s=12):
    """:class:`~moyra.multibody.aero.AeroelasticSystem`.  ``n_psi``: chordwise shape functions, needed for large deflections only.  The stiffness of this
    wing varies by a factor of 200, so it takes six: with four the deflected wing is far too stiff and divergence looks supercritical (+8 instead of -0.7 ft/s per square degree of twist)."""
    fuselage = SymbolicRigidBody("fuselage", params="b")
    wing = SymbolicBeam("wing", n_theta=n_theta, n_psi=n_psi, n_phi=n_phi, n_s=n_s, clamped=False, distributed=True, cg=True, masses={f"m{i + 1}": y / d.SPAN for i, y in enumerate(d.Y)})
    s = SymbolicMultibodySystem([fuselage, wing], [SymbolicJoint("support", "support", None, fuselage, free=("plunge", "pitch"), spring=True), SymbolicJoint("root", "clamp", fuselage, wing)], minimal=True)
    for name in ("c_root", "c_tip"):
        setattr(s.p, name, ma.ModelSymbol(string=name, value=1.0, comment="chord [m]"))
    ae = AeroelasticSystem(s, LiftingLine(s, [(1, [Segment(wing, sp.eye(3), np.linspace(0, 1, strips + 1), s.p.L_w, s.p.c_root, s.p.c_tip)])], image=True))
    s.set_distribution("wing", EIx=d.EI, GJ=d.GJ, EIz=lambda xi: 30 * d.EI(xi))
    lumps = {}
    for i, (m, a, I) in enumerate(zip(d.MASS, d.ARM, d.INERTIA)):
        lumps |= {f"m_m{i + 1}": m, f"X_m{i + 1}": (-a, 0, 0), f"I_m{i + 1}": (0.0, I, I)}
    # the wing itself is massless in the published model; 0.5 kg/m keeps the mass matrix regular
    ae.set_values(L_w=d.SPAN, c_root=d.C_ROOT, c_tip=d.C_TIP, x_ea=d.AXIS, rho_inf=d.RHO, a_inf=1e9, g=0.0, rho_w=0.5, Irot_w=(1e-3, 0.5, 0.5), Xcg_w=(0, 0, 0),
                  m_b=d.FUSELAGE, I_b=(1.0, d.FUSELAGE_PITCH, 1.0, 0, 0, 0), k_plunge=0.0, k_pitch=1e4 * TORSION, **lumps)
    return ae


def roots(ae, U, **over):
    """Eigenvalues of the straight wing at ``U`` [ft/s]; the zero of a free height is left out."""
    lam = np.linalg.eigvals(ae.jacobian(np.zeros(ae.nX), U_inf=U * FT, **over))
    return lam[np.abs(lam) > 1e-5]


def instabilities(ae, speeds, **over):
    """``[(speed [ft/s], frequency [rad/s])]`` where a real eigenvalue or a pair becomes unstable."""
    unstable = lambda U: [a for a in roots(ae, U, **over) if a.real > 1e-7 * (1 + abs(a))]
    out, n0 = [], len(unstable(speeds[0]))
    for a, b in zip(speeds[:-1], speeds[1:]):
        n1 = len(unstable(b))
        if n1 > n0:
            while b - a > 1e-3:
                m = 0.5 * (a + b)
                a, b = (m, b) if len(unstable(m)) <= n0 else (a, m)
            out.append((b, abs(min(unstable(b), key=lambda x: x.real).imag)))
        n0 = n1
    return out


def export_class():
    from moyra.compiled.matlab import export
    from moyra.compiled.wing import CompiledWing

    name = "BAH_WING_C"
    folder = HERE / "compiled" / name
    folder.mkdir(parents=True, exist_ok=True)
    n_theta, n_psi = 5, 6
    ae = bah_wing(n_theta=n_theta, n_psi=n_psi)
    ae.set_values(U_inf=1000 * FT, k_plunge=K_WING, d_plunge=0.1 * K_WING, k_pitch=TORSION, d_pitch=0.1 * TORSION)  # values at which the exported derivatives are checked
    s, X = ae.system, np.zeros(ae.nX)
    extra = dict(psi=np.arange(n_theta, n_theta + n_psi) + 1, plunge=s.index("plunge") + 1, pitch=s.index("pitch") + 1, fuselage=d.FUSELAGE, k_wing=K_WING, torsion=TORSION, ft=FT, span=d.SPAN)
    states = 1e-2 * np.random.default_rng(0).standard_normal((ae.nX, 3))
    print("written", export(CompiledWing(ae), folder, name, X, free=("U_inf", "m_b", "k_plunge", "k_pitch", "d_plunge", "d_pitch"), T=ae.scaling(weightless=True), class_folder=ae.export_matlab(str(folder), name), states=states, extra=extra))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", action="store_true")
    if ap.parse_args().export:
        export_class()
        sys.exit()
    ae, speeds = bah_wing(), np.arange(600, 2300, 50.0)
    for state, k in (("held", 1e6 * K_WING), ("free", 0.0)):
        print(f"fuselage {state}:", ", ".join(f"{u:.1f} ft/s ({w:.2f} rad/s)" for u, w in instabilities(ae, speeds, k_plunge=k)))
