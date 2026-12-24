"""The wind-tunnel wing of the paper swept forward: 8 deg forward instead of 8 deg aft, everything else as built (``../coco_ffwt/tunnel_ffwt.py``).

    python fsw_wing.py                     # first instability: swept aft and forward, wingtip locked and free, root fixed and on a carriage
    python fsw_wing.py --export locked     # compiled/FSW_LOCKED_C for coco_fsw.m (needs JAX and MATLAB with a C compiler); also: free

The wing hangs from the tunnel roof, as in the paper.  Its root is either fixed or clamped to a carriage that slides without friction normal to the wing:
the carriage stands for the half fuselage of an aircraft that is free to move up and down.  Zero angle of attack, structural damping 0.45 %.
"""
import argparse
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "coco_ffwt")]
from tunnel_ffwt import SWEEP, tunnel_model  # noqa: E402

WING = 1.728 + 0.233  # [kg] mass of the wing with its wingtip


def wing(locked, carriage=WING, forward=True, **size):
    """``(system, steady state)``; ``carriage``: its mass [kg], ``None``: root fixed.  Without lift the steady state is the same at all airspeeds: the weight bends the swept wing in its own plane by a hair."""
    ae = tunnel_model(locked=locked, sweep=-SWEEP if forward else SWEEP, carriage=carriage, **size)
    ae.set_values(Aoa=0.0)
    return ae, ae.equilibrium() if carriage is None else ae.trim(pin={"plunge": 0.0}, controls=["Q_plunge"])[0]


def first_instability(ae, X, speeds=np.arange(8.0, 72.0, 1.0), **over):
    """``(airspeed [m/s], frequency [Hz])`` of the first instability."""
    keep = np.delete(np.arange(ae.nX), [ae.system.index("plunge")] if ae._free() else [])  # the position of the carriage does not matter

    def worst(U):
        l = np.linalg.eigvals(ae.jacobian(X, U_inf=U, **over)[np.ix_(keep, keep)])
        return l[np.argmax(l.real)]

    b = next((U for U in speeds if worst(U).real > 1e-6), None)
    if b is None:
        return np.inf, np.nan
    a = b - (speeds[1] - speeds[0])
    while b - a > 1e-3:
        m = 0.5 * (a + b)
        a, b = (a, m) if worst(m).real > 1e-6 else (m, b)
    return b, abs(worst(b).imag) / (2 * np.pi)


def export_class(kind):
    from moyra.compiled.matlab import export
    from moyra.compiled.wing import CompiledWing

    name = f"FSW_{kind.upper()}_C"
    folder = HERE / "compiled" / name
    folder.mkdir(parents=True, exist_ok=True)
    ae, X = wing(kind == "locked")
    ae.set_values(U_inf=30.0)
    states = X[:, None] + 1e-2 * np.random.default_rng(0).standard_normal((ae.nX, 3))
    extra = dict(plunge=ae.system.index("plunge") + 1, wing=WING)
    print("written", export(CompiledWing(ae), folder, name, X, free=("U_inf", "m_b"), T=ae.scaling(weightless=True), class_folder=ae.export_matlab(str(folder), name), states=states, extra=extra))


def _case(job):
    locked, forward, free_root = job
    ae, X = wing(locked, WING if free_root else None, forward)
    return [first_instability(ae, X, **over) for over in (({}, dict(m_b=5 * WING)) if free_root else ({},))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", choices=("locked", "free"))
    a = ap.parse_args()
    if a.export:
        export_class(a.export)
        sys.exit()
    from multiprocessing import Pool

    jobs = [(locked, forward, free_root) for locked in (True, False) for forward in (False, True) for free_root in (False, True)]
    with Pool(len(jobs)) as p:
        r = p.map(_case, jobs, chunksize=1)
    for (locked, forward, _), row in zip(jobs[::2], (a + b for a, b in zip(r[::2], r[1::2]))):
        text = ("none" if np.isinf(u) else f"{u:.1f} m/s, {f:.2f} Hz" for u, f in row)
        print(f"swept {'forward' if forward else 'aft':8s} wingtip {'locked' if locked else 'free':7s}", "; ".join(f"{name}: {v}" for name, v in zip(("root fixed", "carriage as heavy as the wing", "five times as heavy"), text)))
