"""The flag of ``flag_moyra.py`` compiled with JAX: fast in Python, and as a folder that is ready to run in MATLAB.

    python flag_compiled.py                          # motion during 1.5 s with both kinds of corners: energy, joints, time; about 1 min
    python flag_compiled.py --export                 # matlab/FLAG_SPHERICAL, matlab/FLAG_FIXED and matlab/FLAG_SPIN (needs MATLAB with a C compiler)
    python flag_compiled.py --export FLAG_SPIN       # one of them

Needs JAX (``pip install jax``) and gcc.  The equations are those of ``FlexibleFlag``; lengths, masses and stiffnesses stay parameters of the compiled code.

FLAG_SPIN is the case for continuation: the pivot is a horizontal hinge in a fork that turns about the vertical.  See ``coco_flag.m``.
"""
import argparse
import time

import numpy as np

from flag_moyra import D, HERE, PROP, FlexibleFlag  # first: finds moyra
from scipy.integrate import solve_ivp

import jax.numpy as jnp
from moyra.compiled.ccode import c_function, compile_c
from moyra.compiled.matlab import export
from moyra.compiled.multibody import CompiledSystem, skew

COMMENTS = dict(W="length of the legs AB and CD [m]", H="length of the legs BC and DA [m]", m="mass per length of the legs [kg/m]", EI="bending stiffness [N m^2]", GJ="torsional stiffness [N m^2]",
                La="length of the arm [m]", ma="mass of the arm [kg]", d_pivot="damping of the pivot hinge [N m s]", d_flag="friction of the ball joint between arm and flag [N m s]")


def compiled_flag(n=3, corners="spherical", pivot="spherical"):
    """``(FlexibleFlag, CompiledSystem)`` with the properties of the flag as free parameters."""
    flag = FlexibleFlag(n, corners, pivot)

    def bind(p):
        leg = lambda L: dict(L=L, rho=p["m"], Ix=p["m"] * D**2 / 16, Iy=p["m"] * D**2 / 8, Iz=p["m"] * D**2 / 16, EIx=p["EI"], EIz=p["EI"], GJ=p["GJ"] if corners == "fixed" else 0.0)
        ma, La = p["ma"], p["La"]
        c = jnp.array([0.0, La / 2, 0.0])
        J = jnp.diag(jnp.array([ma * La**2 / 3, ma * D**2 / 8, ma * La**2 / 3]))
        data = {f"leg {k}": leg(p[L]) for k, L in enumerate("WHWH")}
        data["arm"] = dict(M6=jnp.block([[ma * jnp.eye(3), -ma * skew(c)], [ma * skew(c), J]]))
        data["joint 1"] = dict(rA=jnp.array([0.0, La, 0.0]))
        if pivot == "hinge":
            data["pivot"] = dict(damping=p["d_pivot"])
            data["joint 1"]["damping"] = p["d_flag"]
        return data

    parameters = dict(PROP, **(dict(d_pivot=0.0, d_flag=0.0) if pivot == "hinge" else {}))
    return flag, CompiledSystem(flag.system, flag.initial_state(), parameters, bind, COMMENTS)


def corners_and_legs(flag, model, stations=8):
    """Function of ``(y, P)``: points of the axis, ``(3, 4 stations + 2)``: A ... B ... C ... D ... A, then the pivot O."""
    s = np.arange(stations) / stations

    def points(y, P):
        d, x = model.data(P), model.split(y)[0]
        legs = [b.position(x[k + 1], d[f"leg {k}"], s) for k, b in enumerate(model.bodies[1:])]
        return jnp.concatenate([*legs, legs[0][:, :1], jnp.zeros((3, 1))], 1)

    return points


def simulate(corners, n=3, T=1.5, rtol=1e-8, method="DOP853"):
    flag, model = compiled_flag(n, corners)
    y0, P, t0 = flag.initial_state(), model.vector(), time.time()
    names = dict(rhs=model.rhs, energy=model.energy, gaps=model.gaps, **(dict(jac=model.jacobian) if method == "Radau" else {}))
    lib = compile_c([c_function(k, f, (y0, P)) for k, f in names.items()])
    f, energy, gaps = (lib.function(k) for k in ("rhs", "energy", "gaps"))
    t1, options = time.time(), dict(jac=lambda t, y, J=lib.function("jac"): J(y, P)) if method == "Radau" else {}
    sol = solve_ivp(lambda t, y: f(y, P), (0, T), y0, method=method, t_eval=np.linspace(0, T, int(round(100 * T)) + 1), rtol=rtol, atol=1e-2 * rtol, **options)
    t2 = time.time()
    E = np.array([energy(y, P) for y in sol.y.T])
    gap = max(np.abs(gaps(y, P)[: model.m]).max() for y in sol.y.T)
    print(f"{corners:9s} corners, {T} s, {method} {rtol:.0e}: {sol.nfev} evaluations, {t2 - t1:.1f} s (compiling {t1 - t0:.0f} s); energy error {np.abs(E.sum(1) - E[0].sum()).max():.1e} J, "
          f"joints {gap:.1e}", flush=True)
    return sol.t, sol.y, E


def steady_state(model, y, T=30.0, tol=1e-6, **parameters):
    """Equilibrium reached from ``y`` after the time ``T``, improved by Newton's method."""
    P = model.vector(**parameters)
    lib = compile_c([c_function("rhs", model.rhs, (y, P)), c_function("jac", model.jacobian, (y, P))])
    f, J = lib.function("rhs"), lib.function("jac")
    y = solve_ivp(lambda t, y: f(y, P), (0, T), y, method="Radau", rtol=1e-4, atol=1e-6, jac=lambda t, y: J(y, P)).y[:, -1]
    for _ in range(30):
        r = f(y, P)
        if np.abs(r).max() < tol:
            return y
        dy = np.linalg.solve(J(y, P), -r)
        y = y + dy * min(1.0, 0.3 / np.abs(dy).max())
    raise RuntimeError(f"steady_state: residual {np.abs(r).max():.1e}")


CASES = dict(FLAG_SPHERICAL=("spherical", "spherical"), FLAG_FIXED=("fixed", "spherical"), FLAG_SPIN=("fixed", "hinge"))


def export_case(name, folder=HERE / "matlab", n=3, build=True):
    corners, pivot = CASES[name]
    flag, model = compiled_flag(n, corners, pivot)
    y0 = flag.initial_state([0.0, 0.0, 0.0]) if pivot == "hinge" else flag.initial_state()
    rng = np.random.default_rng(0)
    states = np.array([flag.system.project_velocities(y0 + s * rng.standard_normal(y0.size)) for s in (0.0, 0.01, 0.05)]).T
    extra = dict(joints=model.m, NX=model.NX, NU=model.NU)
    if pivot == "hinge":  # steady whirl at 7 rad/s; the disturbance lets the flag turn out of the plane of the arm
        model.parameters.update({k: np.array(v) for k, v in dict(spin=7.0, c_mat=5e-3, d_pivot=5e-3, d_flag=5e-3, alpha=20.0, gamma=20.0).items()})
        y0 = steady_state(model, y0 + 1e-3 * rng.standard_normal(y0.size))
        states = y0[:, None] + states - states[:, :1]
    outputs = dict(energy=(model.energy, "Kinetic, elastic and weight energy"), gaps=(model.gaps, "Position errors, then velocity errors of the joints"),
                   points=(corners_and_legs(flag, model), "Points of the axis of the legs from A round to A, 8 per leg, and the pivot; 3 x 34 x K"))
    free = ("spin", "EI", "ma", "gamma") if pivot == "hinge" else ("EI", "ma", "W")
    return export(model, folder / name, name, y0, outputs=outputs, free=free, states=states, build=build, extra=extra)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", nargs="*", choices=list(CASES), default=None)
    a = ap.parse_args()
    if a.export is None:
        for c, method, tol in (("spherical", "DOP853", 1e-8), ("fixed", "DOP853", 1e-8), ("fixed", "Radau", 1e-5)):
            simulate(c, rtol=tol, method=method)
    else:
        for name in a.export or CASES:
            print("written", export_case(name))
