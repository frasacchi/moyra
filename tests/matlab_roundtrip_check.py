"""Round-trip check of the generated MATLAB class: evaluate ``get_M``, ``get_f``, ``get_kin``, ``get_fwt_*`` in MATLAB and
compare with the same expressions evaluated in Python (run as a script, or via pytest when MATLAB is installed).

    python tests/matlab_roundtrip_check.py            # prints max |MATLAB - Python| for every function

MATLAB is located through the ``MATLAB_EXE`` environment variable or the usual Windows install folders.
"""
import glob
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import sympy as sym

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from moyra.intrinsic.symbolic import IntrinsicFFWTSymbolic  # noqa: E402
import test_intrinsic_symbolic as T  # noqa: E402


def find_matlab():
    exe = os.environ.get("MATLAB_EXE")
    if exe and os.path.exists(exe):
        return exe
    hits = sorted(glob.glob("C:/Program Files/MATLAB/R*/bin/matlab.exe"))
    return hits[-1] if hits else None


def run(nm=4, workdir=None):
    work = pathlib.Path(workdir or tempfile.mkdtemp(prefix="moyra_matlab_"))
    S = IntrinsicFFWTSymbolic(Nm=nm, verbose=False)
    S.set_values(**T._values(nm))
    S.export_matlab(str(work), "INTR_CHECK", None)
    n = S.n
    rng = np.random.default_rng(21)
    U, Xi, W = rng.normal(size=2 * n) * 0.3, rng.normal(size=3), rng.normal(size=6)
    rep = {**{k: float(x) for k, x in S.substitutions().items()},
           **{S.p.q[i]: float(U[i]) for i in range(n)}, **{S.p.qd[i]: float(U[n + i]) for i in range(n)},
           **{S.Xi[i, 0]: float(Xi[i]) for i in range(3)}, **{S.W[i, 0]: float(W[i]) for i in range(6)}}
    ev = lambda e: np.array(sym.Matrix(e if hasattr(e, "shape") else [e]).xreplace(rep).evalf().tolist(), dtype=float)
    fn = dict(S.funcs)
    ref = {"M": ev(S.M), "f": ev(S.f), "kin": ev(fn["get_kin"]), "Q_R": ev(fn["get_fwt_Q_R"]), "Vb_L": ev(fn["get_fwt_V_b_L"]),
           "posg_R": ev(fn["get_pos_fwt2global_R"]), "A_L": ev(fn["get_fwt_A_L"]), "KE": ev(S.T), "PE": ev(S.U)}
    for k, x in ref.items():
        np.savetxt(work / f"ref_{k}.csv", np.atleast_2d(x), delimiter=",")
    for k, x in dict(U=U, Xi=Xi, W=W).items():
        np.savetxt(work / f"{k}.csv", x, delimiter=",")
    d = str(work).replace("\\", "/")
    (work / "check.m").write_text(f"""
D = '{d}'; addpath(D); p = INTR_CHECK();
U = readmatrix([D '/U.csv']); U = U(:); Xi = readmatrix([D '/Xi.csv']); Xi = Xi(:); W = readmatrix([D '/W.csv']); W = W(:);
names = {{'M','f','kin','Q_R','Vb_L','posg_R','A_L','KE','PE'}};
out = {{get_M(p,U), get_f(p,U), get_kin(p,U), get_fwt_Q_R(p,U,W,Xi), get_fwt_V_b_L(p,U,Xi), get_pos_fwt2global_R(p,U,Xi), get_fwt_A_L(p,U), get_KE(p,U), get_PE(p,U)}};
fid = fopen([D '/matlab_result.txt'],'w');
for i = 1:numel(names)
    ref = readmatrix([D '/ref_' names{{i}} '.csv']); a = out{{i}};
    fprintf(fid,'%s %.3e\\n', names{{i}}, max(abs(a(:)-ref(:))));
end
fclose(fid); exit(0);
""")
    subprocess.run([find_matlab(), "-batch", f"run('{d}/check.m')"], cwd=work, check=True, capture_output=True, timeout=600)
    res = {}
    for line in (work / "matlab_result.txt").read_text().split("\n"):
        if line.strip():
            k, v = line.split()
            res[k] = float(v)
    return res


@pytest.mark.skipif(find_matlab() is None, reason="MATLAB not found")
def test_generated_matlab_matches_python():
    res = run()
    assert max(res.values()) < 1e-10, res


if __name__ == "__main__":
    for k, v in run().items():
        print(f"{k:7s} max|MATLAB - Python| = {v:.3e}")
