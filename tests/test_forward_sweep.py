"""Tunnel wing swept forward, on a carriage, with feedback (Examples/forward_sweep).  Reference airspeeds from COCO, coco_fsw.m."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

EXAMPLE = pathlib.Path(__file__).resolve().parents[1] / "Examples" / "forward_sweep"


def _load(name):
    """The BAH example has modules of the same names: load by path, then restore the module table."""
    old = {k: sys.modules.pop(k, None) for k in ("control", "fsw_wing", "plots")}
    sys.path.insert(0, str(EXAMPLE))
    try:
        spec = importlib.util.spec_from_file_location(f"fsw_{name}", EXAMPLE / f"{name}.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    finally:
        sys.path.remove(str(EXAMPLE))
        for k, v in old.items():
            sys.modules.pop(k, None)
            if v is not None:
                sys.modules[k] = v


control = _load("control")


@pytest.fixture(scope="module", params=["locked", "free"])
def w(request):
    return control.Wing(request.param)


def crossings(w, mass, U, band):
    """Airspeeds at which a pair with a frequency [Hz] inside ``band`` becomes unstable or stable again."""
    r = w.roots(U, mass, False)
    f = np.abs(r.imag) / (2 * np.pi)
    g = np.where((f > band[0]) & (f < band[1]), r.real, -9.0).max(1)
    return [U[i] - g[i] * (U[i + 1] - U[i]) / (g[i + 1] - g[i]) for i in np.flatnonzero((g[:-1] < 0) != (g[1:] < 0)) if abs(g[i + 1] - g[i]) < 1]


def test_divergence_becomes_dynamic(w):
    """Fixed root: a real root; carriage: a slow pair at a higher airspeed, closer to the fixed root for a heavier carriage."""
    U = np.arange(10.0, 70.0, 0.25)
    static, one, five = dict(locked=(36.12, 46.52, 37.61), free=(46.1, 55.03, 47.81))[w.kind]
    r = w.roots(U, np.inf, False)
    real = np.where(np.abs(r.imag) < 1e-9, r.real, -9.0).max(1)
    i = int(np.argmax(real > 0))
    assert U[i - 1] - 0.05 < static < U[i] + 0.05
    assert crossings(w, 1.0, U, (0.01, 2.0)) == pytest.approx([one], abs=0.05)
    assert crossings(w, 5.0, U, (0.01, 2.0)) == pytest.approx([five], abs=0.05)
    assert crossings(w, 1.0, U, (2.0, 4.0)) == (pytest.approx([17.21, 36.22], abs=0.05) if w.kind == "free" else [])


def test_split_between_static_and_dynamic_divergence(w):
    """Locked wingtip: a light carriage and a carriage with friction diverge statically; without friction the pair splits into two real roots at a higher airspeed."""
    if w.kind == "free":
        pytest.skip("flutter comes first")
    U = np.arange(30.0, 76.0, 0.5)

    def first(mass, friction=0.0):
        r = np.linalg.eigvals(w.matrices(U, mass)[0] + friction * w.friction(mass))
        i = int(np.argmax(r.real.max(1) > 1e-6))
        return U[i], abs(r[i, r[i].real.argmax()].imag), r

    u, om, _ = first(0.35)
    assert u == pytest.approx(73.4, abs=0.5) and om < 1e-6
    u, om, r = first(1.0)
    assert u == pytest.approx(46.5, abs=0.5) and om > 5.0
    real = ((r.real > 1e-6) & (np.abs(r.imag) < 1e-9)).sum(1)
    assert U[int(np.argmax(real == 2))] == pytest.approx(70.1, abs=0.5)
    assert first(1.0, 5.0)[1] > 1.0 and first(1.0, 9.0)[1] < 1e-6  # friction [N s/m] on both sides of the split at 7.1


def test_feedback(w):
    """One law with constant gains: stable from 4 m/s up to these airspeeds, for all carriage masses and with delay, flap loads and lift changed."""
    least = dict(locked=60.0, free=57.5)[w.kind]
    for mass in (0.5, 1.0, 5.0, np.inf):
        assert w.limit(mass) > least
    for _, kw in control.VARIANTS:
        assert min(w.limit(m, **kw) for m in (0.5, 1.0, np.inf)) > 52.5
    # signals that vanish in a steady state do not move static divergence
    surface, gains = control.LAW[w.kind]
    rates = gains * np.array([0, 1, 1, 0, 1])
    F, G, H = w.loop(np.array([40.0, 50.0]), np.inf, surface)
    det = lambda K: np.linalg.slogdet(F + np.einsum("ki,j->kij", G, K @ H))
    a, b = det(0 * gains), det(rates)
    assert np.array_equal(a[0], b[0]) and np.allclose(a[1], b[1], atol=1e-8)


def test_sensors_and_flap(w):
    """Signs: wing bent up, tip folded up and moving up are positive; flap down lifts."""
    ae, n = w.ae, w.ae.nz
    X = w.X.copy()
    X[ae.system.coordinates["wing_R"].start] += 0.01
    assert w.C_full[0] @ (X - w.X) > 0
    assert (ae.mesh(X)["EA"] - ae.mesh(w.X)["EA"])[2, -1] > 0
    X[n + w.plunge] = 0.3
    assert w.C_full[1:3] @ (X - w.X) == pytest.approx([0.3, 0.3])
    for f in w.flap.values():
        up = ae.rhs(w.X, flap=tuple(0.01 * v[None] for v in f), U_inf=30.0) - ae.rhs(w.X, U_inf=30.0)
        assert up[2 * n + 2 * ae.aero.N :].min() > -1e-12 and up[2 * n + 2 * ae.aero.N :].max() > 0  # circulation


def test_reflected_sweep():
    """Only the sweep changes: same flare, chords and masses; the mass of the wingtip lies mirrored about the span axis apart from its own chordwise offset."""
    sys.path.insert(0, str(EXAMPLE.parent / "coco_ffwt"))
    import tunnel_ffwt as t

    a, b = t.tip_masses(1.0), t.tip_masses(1.0, -t.SWEEP)
    assert a[0] == b[0]
    turn = lambda s: np.array([[np.cos(s), np.sin(s)], [-np.sin(s), np.cos(s)]])  # tip axes to (aft, span)
    ya, yb = turn(t.SWEEP) @ a[1][:2], turn(-t.SWEEP) @ b[1][:2]
    assert ya[1] == pytest.approx(0.116) and yb[1] == pytest.approx(0.116)
    assert ya[0] - 0.116 * np.tan(t.SWEEP) == pytest.approx(yb[0] + 0.116 * np.tan(t.SWEEP))
