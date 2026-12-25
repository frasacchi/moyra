"""Dimensions of the iso-Froude A320 wing for the CAD, in the axes of the CAD note (x aft, y outboard, z up, origin on the spar at the plane of symmetry; mm, g, deg).

    python cad_brief.py [file]          # Markdown; default: data/new_wing_for_cad.md
"""
import pathlib
import sys

import numpy as np

from a320 import HERE, SPAN, Aircraft, factors
from assembly import SCREWS, clamp
from spar import THICKNESS, TIP_BAR, panels, straight

a = Aircraft()
MASS = factors("froude", aircraft=a)["mass"]
k = 1e3 * SPAN / a.semispan  # mm of the model per m of the aircraft
yr, yh, tan = k * a.y0, k * a.y1, a.slope
c = np.array(a.chord) * k
out = []
say = lambda *s: out.append(" ".join(s))
row = lambda *v: out.append("| " + " | ".join(str(q) for q in v) + " |")


def head(*names):
    row(*names)
    row(*["---"] * len(names))


say("# New wing for the CAD: A320 wing scaled to the tunnel (iso-Froude)\n")
say("For the Onshape document `VFWFWT`. **Make it on a new branch `B2`; leave `B1` and Main untouched.** Create `B2` from `B1` only when `B1` has no unsaved code.\n")
say("Source: `Examples/a320_scaled` of moyra. Units mm, g, deg. Axes as in the CAD note: x aft, y outboard, z up; origin on the spar line at the plane of symmetry (tunnel wall).\n")
say("## 1. Planform\n")
head("station", "y", "chord", "x leading edge", "x spar line", "x trailing edge", "thickness of the aerofoil")
for name, y in (("wall", 0.0), ("kink, sweep begins", yr), *((f"wing {q} %", yr + q / 100 * (yh - yr)) for q in (25, 50, 75)), ("hinge", yh)):
    s = max(y - yr, 0) / (yh - yr)
    ch, x, t = c[0] + s * (c[1] - c[0]), tan * max(y - yr, 0), THICKNESS[0] + s * (THICKNESS[1] - THICKNESS[0])
    row(name, f"{y:.1f}", f"{ch:.1f}", f"{x - 0.3 * ch:.1f}", f"{x:.1f}", f"{x + 0.7 * ch:.1f}", f"{ch * t:.1f} ({100 * t:.1f} %)")
le = np.degrees(np.arctan((tan * (yh - yr) - 0.3 * (c[1] - c[0])) / (yh - yr)))
say(f"\n- Spar line at 30 % of the chord everywhere, swept {np.degrees(np.arctan(tan)):.2f} deg; quarter chord -25.00 deg; leading edge {le:.2f} deg.")
say(f"- Hinge axis: through the spar line at y = {yh:.1f}, flare 10 deg from the airstream (outboard end forward).")
say(f"- Wingtip: chord {c[1]:.1f} at the hinge, {c[2]:.1f} at its end, thickness 10.5 %. End of its spar line from the hinge point: x = {k * a.stick:.1f} sin(rake) - {k * a.shift:.1f}, y = {k * a.stick:.1f} cos(rake). Rakes of the study: -60 to 60 deg; without folding flutter: 4 to 20 deg.\n")
say("## 2. Spar\n")
b0, h0 = (1e3 * v for v in straight(0.0))
b1, h1 = (1e3 * v for v in straight(1.0))
say(f"- Wing: solid 7075-T6 bar **on edge**, {k * a.L:.0f} long, straight taper on four flat faces from {b0:.1f} wide x {h0:.1f} high (kink) to {b1:.1f} x {h1:.1f} (hinge). Straight stub 12.1 x 18.6 from the wall to the kink.")
say(f"- Wingtip: stock bar {1e3 * TIP_BAR[0]:.0f} wide x {1e3 * TIP_BAR[1]:.0f} high, shell glued on.")
say("- The flat 50 x 4 spar of B1 cannot be used: with the right bending stiffness it is 4 to 5 times too stiff in torsion.\n")
say("## 3. Panels, pads, screws\n")
say("Each panel is fixed at one place, by a pad of two printed halves that clamp the bar (drawing: `results/a320_assembly_A4.png`). Pads 12 long along the bar; wings 4.0 above and 2.5 below half height, gap 0.3; hole for a hardened steel pin of 2 mm across the bar at half height; pockets for M3 nuts in the upper half.\n")
head("panel", "y from", "y to", "pad at y", "bar there (w x h)", "pad width", "screws from the bar axis", "screw", "pin", "panel with ballast (g)")
P = panels(a)
for j, p in enumerate(P[:8]):
    q, (b, h) = clamp(j), (1e3 * v for v in straight((j + 0.5) / 8))
    row(j + 1, *(f"{1e3 * y:.1f}" for y in p["y"]), f"{500 * sum(p['y']):.1f}", f"{b:.1f} x {h:.1f}", f"{q['wide']:.0f}", f"+-{q['x']:.0f}", f"M3 x {SCREWS[j]}", f"2 x {q['pin']:.0f}", f"{1e3 * p['allowed']:.0f}")
say(f"\nGaps between panels 1 to 1.5. Whole wingtip with everything that folds: **at most {1e3 * a.m_tip * MASS:.0f} g** (3 % more removes the range of rake without flutter). Engine {1e3 * a.lumps['engine'][0] * MASS:.0f} g, landing gear {1e3 * a.lumps['gear'][0] * MASS:.0f} g and hinge 78 g are separate masses on the bar:")
for n in ("engine", "gear"):
    m, X, _ = a.lumps[n]
    say(f"- {n}: at y = {yr + a.at[n] * (yh - yr):.0f}, {abs(k * X[0]):.0f} {'ahead of' if X[0] < 0 else 'behind'} and {abs(k * X[2]):.0f} below the spar line")
say("\n## 4. What the features of B1 cannot do yet\n")
for line in (f"**Hinge hardware does not fit.** Its parts are 10 mm round and need 11 mm of free radius; this wing is only {c[1] * THICKNESS[1]:.1f} mm thick at the hinge.",
             "**Wingtip mass.** The folding parts of B1 weigh 283 g (bracket, shaft and collars alone 40 g). Here 96 g are allowed. The adjustable rake joint has to go or shrink; one light wingtip per rake is the way out.",
             f"**Planform.** `Wing Parameters` knows one straight taper. This wing has a kink at y = {yr:.1f} and another change of taper at the hinge.",
             "**Spar.** Thickness 4 mm and widths 50 to 30 mm are fixed in the code of `Wing Panel Feature`; the new bar stands on edge.",
             "**Aerofoil.** B1 has NACA 0014 throughout; here the thickness falls from 13.5 to 10.5 %. The real section of the aircraft is still missing.",
             "**Pads.** B1 prints the pad into the panel and screws down through the spar; here the pad is a clamp of its own and the screws come from below. No aileron."):
    say("-", line)
file = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data" / "new_wing_for_cad.md"
file.write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
