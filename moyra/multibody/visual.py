"""Pictures and animations of an aeroelastic system: beam axis, aerodynamic strips, hinge line and trailing filaments.

    X = ae.simulate(X0, t)                       # any states in columns, e.g. a limit cycle from a continuation code
    animate(ae, t, X, "flutter.gif")
    plot(ae, X[:, -1], "last.png")

The strips are the aerodynamic mesh of :class:`~moyra.multibody.aero.LiftingLine`: one flat quadrilateral per strip between the strip
boundaries, coloured by a strip quantity.  The picture is upright with respect to gravity.
"""

import numpy as np

INK, MUTED, FAINT, ACCENT = "#191919", "#666666", "#d4d4d4", "#257de0"
DIVERGING = ["#0f4a96", "#338ced", "#9dc8f7", "#efefef", "#f5b0a8", "#eb6263", "#a3201f"]
LABELS = {"alpha_eff": "effective angle of attack [deg]", "alpha": "angle of attack [deg]", "lift": "normal force per span [N/m]"}


def _upright(ae):
    """Rotation from the world axes to the plot axes (along the flow, sideways, up)."""
    value = lambda name: np.array(getattr(ae.p, name).value, dtype=float).ravel()
    flow = value("u_v")
    up = -value("g_v") if hasattr(ae.p, "g_v") else np.array([0.0, 0.0, 1.0])
    up = up - (up @ flow) * flow
    up = up / np.linalg.norm(up) if np.linalg.norm(up) > 1e-6 else np.array([0.0, 0.0, 1.0])
    return np.array([flow, np.cross(up, flow), up])


def _frames(ae, X, color, over):
    """Mesh in plot axes ``(K, 3, Nn)`` and the strip quantity ``(K, N)``."""
    from .aero import lifting_line

    R = _upright(ae)
    mesh = {k: np.einsum("ab,kbn->kan", R, v) for k, v in ae.mesh(X, **over).items()}
    k = ae.terms(X, **over)
    F, _, _, extra = lifting_line(k, X[2 * ae.nz :].T, ae.aero.D, ae.aero.image, ae.aero.induced)
    val = F / k["ds"] if color == "lift" else np.degrees(extra["a_eff" if color == "alpha_eff" else color])
    return mesh, val


class WingView:
    """Three-dimensional picture that can be moved from state to state; see :func:`plot` and :func:`animate`."""

    def __init__(self, ax, ae, mesh, val, limit=None, wake=0.25, view=(18, -55), label="", over={}):
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import LinearSegmentedColormap, Normalize
        from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

        self.ax, self.mesh, self.val = ax, mesh, val
        self.halves = np.split(np.arange(sum(ae.aero.halves)), np.cumsum(ae.aero.halves)[:-1])
        self.hinges = ae.aero.hinges
        rest = {k: _upright(ae) @ v for k, v in ae.mesh(np.zeros(ae.nX), **over).items()}
        points = np.concatenate([p.transpose(1, 0, 2).reshape(3, -1) for m in (mesh, {k: v[None] for k, v in rest.items()}) for p in (m["LE"], m["TE"])], axis=1)
        lo, hi = points.min(1), points.max(1)
        size = (hi - lo).max()
        self.wake = np.array([wake * size, 0.0, 0.0])
        hi[0] += self.wake[0]
        mid, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, 0.12 * size) * 1.04
        limit = limit or max(np.ceil(np.abs(val).max()), 1e-9)
        self.color = ScalarMappable(Normalize(-limit, limit), LinearSegmentedColormap.from_list("polarity", DIVERGING))
        for h in self.halves:
            loop = np.concatenate([rest["LE"][:, h], rest["TE"][:, h[::-1]], rest["LE"][:, h[:1]]], axis=1)
            ax.plot(*loop, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
        self.filaments = ax.add_collection3d(Line3DCollection([np.zeros((2, 3))], colors=FAINT, linewidths=0.8, zorder=2))
        self.strips = ax.add_collection3d(Poly3DCollection([np.zeros((4, 3))], edgecolors="#bdbdbd", linewidths=0.6, zorder=3))
        self.beam = [ax.plot([], [], [], color=INK, lw=2.4, zorder=5)[0] for _ in self.halves]
        self.hinge = [ax.plot([], [], [], color="#f2a600", lw=3.0, zorder=6)[0] for _ in self.hinges]
        ax.set(xlim=(mid[0] - half[0], mid[0] + half[0]), ylim=(mid[1] - half[1], mid[1] + half[1]), zlim=(mid[2] - half[2], mid[2] + half[2]))
        ax.set_box_aspect(half, zoom=1.15)
        ax.view_init(*view)
        ax.set_axis_off()
        bar = ax.figure.colorbar(self.color, ax=ax, orientation="horizontal", fraction=0.035, pad=0.0, aspect=32)
        bar.set_label(label, color=MUTED, fontsize=9)
        bar.outline.set_visible(False)
        bar.ax.tick_params(colors=MUTED, labelsize=8, length=0)
        keys = [(self.beam[0], "beam axis"), *[(h, "hinge line") for h in self.hinge[:1]], (ax.lines[0], "undeformed")]
        ax.legend(*zip(*keys), loc="upper right", frameon=False, fontsize=8, labelcolor=MUTED)
        self.move(0)

    def move(self, k):
        m = {name: v[k].T for name, v in self.mesh.items()}  # (Nn, 3)
        inner = np.concatenate([h[:-1] for h in self.halves])
        self.strips.set_verts([np.array([m["LE"][j], m["LE"][j + 1], m["TE"][j + 1], m["TE"][j]]) for j in inner])
        self.strips.set_facecolor(self.color.to_rgba(self.val[k]))
        self.filaments.set_segments([np.array([m["TE"][j], m["TE"][j] + self.wake]) for h in self.halves for j in h])
        for line, h in zip(self.beam, self.halves):
            line.set_data_3d(*m["EA"][h].T)
        for line, j in zip(self.hinge, self.hinges):
            line.set_data_3d(*np.array([m["LE"][j], m["TE"][j]]).T)


def plot(ae, X, file=None, color="alpha_eff", title=None, view=(18, -55), limit=None, **over):
    """Picture of one state.  ``color``: ``alpha_eff``, ``alpha`` or ``lift``.  Returns the figure."""
    import matplotlib.pyplot as plt

    mesh, val = _frames(ae, np.asarray(X, dtype=float).reshape(-1, 1), color, over)
    fig = plt.figure(figsize=(6.0, 6.0), facecolor="white")
    WingView(fig.add_subplot(projection="3d", computed_zorder=False), ae, mesh, val, limit, view=view, label=LABELS[color], over=over)
    if title:
        fig.suptitle(title, color=INK, fontsize=11)
    if file:
        fig.savefig(file, dpi=150)
    return fig


def joint_traces(system, t, X, still=0.01):
    """``[(label, t, rows)]`` of the joint coordinates in the states ``X``: height of the support, its angles and the fold angles; angles that move less than ``still`` degrees are left out."""
    names = [n for j in system.joints for n in j.free]
    out = [("height [m]", t, X[[system.index("plunge")]])] if "plunge" in names else []
    angles = [(f"{n} [deg]", [system.index(n)]) for n in names if n != "plunge"]
    folds = [system.index(j.name) for j in system.joints if j.kind == "revolute"]
    for label, rows in angles + ([("fold angle [deg]", folds)] if folds else []):
        y = np.degrees(X[rows])
        if label.startswith("fold") or np.ptp(y, axis=1).max() > still:
            out.append((label, t, y))
    return out


def animate(ae, t, X, file, fps=20, speed=1.0, color="alpha_eff", title=None, view=(18, -55), limit=None, dpi=80, **over):
    """Animation of the states ``X`` (columns) at the times ``t``, written to ``file`` (``.gif``).

    speed : seconds of motion per second of film; ``0.1`` shows a fast oscillation ten times slower.
    limit : end of the colour scale (default: the largest value that occurs).
    over : parameter values that differ from those of the system, e.g. ``U_inf=21``.

    Next to the wing: height and angles of the support, fold angles (those that move) and the displacement of the wing tips normal to the undeformed planform.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    t, X = np.asarray(t, dtype=float), np.asarray(X, dtype=float)
    frames = np.arange(t[0], t[-1] + 1e-9, speed / fps)
    XF = np.array([np.interp(frames, t, x) for x in X])
    mesh, val = _frames(ae, XF, color, over)
    ends = np.cumsum(ae.aero.halves) - 1
    traces = joint_traces(ae.system, t, X)
    fine = np.linspace(0, t.size - 1, min(t.size, 3000)).astype(int)
    traces.append(("wing tip, normal displacement [m]", t[fine], ae.mesh(X[:, fine], **over)["EA"][:, 2, ends].T))

    fig = plt.figure(figsize=(10.0, 5.6), facecolor="white")
    grid = fig.add_gridspec(len(traces), 2, width_ratios=(1.25, 1), left=0.0, right=0.97, top=0.88, bottom=0.11, wspace=0.12, hspace=0.42)
    wing = WingView(fig.add_subplot(grid[:, 0], projection="3d", computed_zorder=False), ae, mesh, val, limit, view=view, label=LABELS[color], over=over)
    markers = []
    for i, (name, tt, ys) in enumerate(traces):
        ax = fig.add_subplot(grid[i, 1])
        for y, col in zip(ys, (ACCENT, "#f47230")):
            ax.plot(tt, y, color=FAINT, lw=1.2)
            markers.append((ax.plot([], [], color=col, lw=1.6)[0], ax.plot([], [], "o", color=col, ms=7, mec="white", mew=1.2)[0], tt, y))
        ax.set_title(name, loc="left", color=INK, fontsize=10)
        ax.set_xlim(t[0], t[-1])
        ax.grid(color="#efefef", lw=0.8)
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        if i == len(traces) - 1:
            ax.set_xlabel("time [s]", color=MUTED, fontsize=9)
    if title:
        fig.text(0.03, 0.94, title, color=INK, fontsize=12)
    if speed != 1:
        fig.text(0.97, 0.94, f"{1 / speed:g} x slower" if speed < 1 else f"{speed:g} x faster", color=MUTED, fontsize=9, ha="right")

    def draw(k):
        wing.move(k)
        for line, dot, tt, y in markers:
            n = np.searchsorted(tt, frames[k] + 1e-12)
            now = np.interp(frames[k], tt, y)
            line.set_data(np.append(tt[:n], frames[k]), np.append(y[:n], now))
            dot.set_data([frames[k]], [now])

    FuncAnimation(fig, draw, frames=len(frames)).save(file, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return file
