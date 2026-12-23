"""C code of a function that JAX can trace.  The code needs no library besides ``math.h``.

    src = c_function("rhs", f, (y0, P0))          # void rhs(const double *x0, const double *x1, double *y0, double *w)
    lib = compile_c([src])                        # for Python: needs gcc or clang
    f = lib.function("rhs")

The list of operations recorded by JAX (jaxpr) is simplified -- constants, zeros, repeated operations, parts of arrays that have just been put together --
and written as loops over a work array ``w``: slices, transposes and broadcasts are index arithmetic, neighbouring elementwise operations of the same shape
share a loop, memory is reused.  Everything is double precision; shapes are fixed when the function is traced; loops and branches of JAX (``scan``, ``while``,
``cond``) and indexing with computed integers are not supported.
"""
import ctypes
import heapq
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import jax
import numpy as np

# expression in C and function in NumPy of the elementwise operations
ELEMENTWISE = {
    "add": ("{0} + {1}", np.add), "add_any": ("{0} + {1}", np.add), "sub": ("{0} - {1}", np.subtract), "mul": ("{0}*{1}", np.multiply), "div": ("{0}/{1}", np.divide), "neg": ("-{0}", np.negative),
    "sin": ("m_sin({0})", np.sin), "cos": ("m_cos({0})", np.cos), "tan": ("tan({0})", np.tan), "asin": ("asin({0})", np.arcsin), "acos": ("acos({0})", np.arccos), "atan": ("atan({0})", np.arctan),
    "atan2": ("atan2({0}, {1})", np.arctan2), "sinh": ("sinh({0})", np.sinh), "cosh": ("cosh({0})", np.cosh), "tanh": ("tanh({0})", np.tanh), "exp": ("exp({0})", np.exp), "log": ("log({0})", np.log),
    "sqrt": ("sqrt({0})", np.sqrt), "rsqrt": ("1.0/sqrt({0})", lambda x: 1 / np.sqrt(x)), "abs": ("fabs({0})", np.abs), "square": ("{0}*{0}", np.square), "pow": ("pow({0}, {1})", np.power),
    "max": ("fmax({0}, {1})", np.maximum), "min": ("fmin({0}, {1})", np.minimum), "sign": ("(({0} > 0) - ({0} < 0))", np.sign), "floor": ("floor({0})", np.floor),
    "lt": ("({0} < {1})", np.less), "le": ("({0} <= {1})", np.less_equal), "gt": ("({0} > {1})", np.greater), "ge": ("({0} >= {1})", np.greater_equal), "eq": ("({0} == {1})", np.equal), "ne": ("({0} != {1})", np.not_equal),
    "and": ("({0} && {1})", np.logical_and), "or": ("({0} || {1})", np.logical_or), "not": ("(!{0})", np.logical_not), "select_n": ("({0} ? {2} : {1})", lambda c, a, b: np.where(np.asarray(c) != 0, b, a)),
}
SAME = {"copy", "copy_p", "stop_gradient", "convert_element_type", "real", "optimization_barrier"}
CALLS = {"jit", "pjit", "custom_jvp_call", "custom_vjp_call", "custom_vjp_call_jaxpr", "remat", "remat2", "checkpoint", "closed_call", "core_call", "xla_call"}
VIEWS = {"slice", "transpose", "broadcast", "reshape"}

HELPERS = """#include <math.h>
#include <string.h>
#if defined(_MSC_VER)
#define RESTRICT __restrict
#define INLINE static __forceinline
#else
#define RESTRICT restrict
#define INLINE static __inline__ __attribute__((always_inline))
#endif
/* Sine and cosine without branches, so that loops over them can be vectorised; error below 2e-16 for |x| < 1e5.
   x = k pi/2 + r with pi/2 in three parts; the Taylor-like polynomials for |r| < pi/4 are those of fdlibm.  Needs strict floating-point rules. */
#define M_BIG 6755399441055744.0
INLINE double m_quadrant(double x, double quarter)
{
    const double k = (x*0.63661977236758134308 + M_BIG) - M_BIG;
    const double r = ((x - k*1.57079632673412561417e+00) - k*6.07710050630396597660e-11) - k*2.02226624879595063154e-21;
    const double z = r*r, j = (k + quarter)*0.25, q = j - ((j + M_BIG) - M_BIG);   /* quadrant/4: 0, 1/4, +-1/2, -1/4 */
    const double s = r + r*z*(-1.66666666666666324348e-01 + z*(8.33333333332248946124e-03 + z*(-1.98412698298579493134e-04 + z*(2.75573137070700676789e-06
                   + z*(-2.50507602534068634195e-08 + z*1.58969099521155010221e-10)))));
    const double c = (1.0 - 0.5*z) + z*z*(4.16666666666666019037e-02 + z*(-1.38888888888741095749e-03 + z*(2.48015872894767294178e-05
                   + z*(-2.75573143513906633035e-07 + z*(2.08757232129817482790e-09 - z*1.13596475577881948265e-11)))));
    const double a = fabs(q), v = a == 0.25 ? c : s;
    return (a == 0.5 || q == -0.25) ? -v : v;
}
INLINE double m_sin(double x) { return m_quadrant(x, 0.0); }
INLINE double m_cos(double x) { return m_quadrant(x, 1.0); }
/* Cholesky factor (lower) of the symmetric matrix a, n x n by rows, in place */
static void cholesky(int n, double *a)
{
    int i, j, k;
    for (j = 0; j < n; j++) {
        double d = a[j*n+j], *RESTRICT r = a + j*n;
        for (k = 0; k < j; k++) d -= r[k]*r[k];
        r[j] = d = sqrt(d);
        for (i = j + 1; i < n; i++) {
            double s = a[i*n+j];
            const double *q = a + i*n;
            for (k = 0; k < j; k++) s -= q[k]*r[k];
            a[i*n+j] = s/d;
        }
        for (k = j + 1; k < n; k++) r[k] = 0;
    }
}
/* Solve l x = b (up = 0: l lower triangular, up = 1: upper), x = b at entry; strides (row, column) of l and x; x has m columns */
static void triangular(int n, int m, int up, int unit, const double *l, int lr, int lc, double *x, int xr, int xc)
{
    int e, f, i, k, c;
    for (e = 0; e < n; e++) {
        double *RESTRICT xi = x + xr*(i = up ? n - 1 - e : e);
        double d = unit ? 1.0 : 1.0/l[i*lr+i*lc];
        for (f = 0; f < e; f++) {
            const double *xk = x + xr*(k = up ? n - 1 - f : f);
            double t = l[i*lr+k*lc];
            if (t == 0) continue;
            if (xc == 1) for (c = 0; c < m; c++) xi[c] -= t*xk[c];
            else for (c = 0; c < m; c++) xi[c*xc] -= t*xk[c*xc];
        }
        for (c = 0; c < m; c++) xi[c*xc] *= d;
    }
}
"""


class Node:
    __slots__ = ("id", "op", "args", "par", "shape", "value", "view", "buf")

    def __init__(self, id, op, args, par, shape, value=None):
        self.id, self.op, self.args, self.par, self.shape, self.value, self.view, self.buf = id, op, args, par, tuple(int(s) for s in shape), value, None, None


def _c_strides(shape):
    return tuple(int(np.prod(shape[k + 1 :], dtype=int)) for k in range(len(shape)))


class Graph:
    """Operations of a traced function, simplified while they are added."""

    def __init__(self):
        self.nodes, self.known = [], {}

    def add(self, op, args, par=(), shape=(), value=None):
        key = (op, tuple(a.id for a in args), par, tuple(shape)) if value is None else ("const", value.shape, value.tobytes())
        if op in ("add", "add_any", "mul") and value is None:
            key = (op, tuple(sorted(key[1])), par, tuple(shape))
        if key not in self.known:
            self.known[key] = Node(len(self.nodes), op, args, par, shape, value)
            self.nodes.append(self.known[key])
        return self.known[key]

    def const(self, value):
        value = np.array(value, dtype=float, order="C")
        return self.add("const", (), (), value.shape, value + 0.0)

    # ------------------------------------------------------------------ simplifications
    def elementwise(self, op, args, shape):
        fun = ELEMENTWISE[op][1]
        args = [a if a.shape == tuple(shape) else self.broadcast(a, range(len(shape) - len(a.shape), len(shape)), shape) for a in args]
        if all(a.value is not None for a in args):
            with np.errstate(all="ignore"):
                return self.const(np.broadcast_to(np.asarray(fun(*(a.value for a in args)), dtype=float), shape))
        uniform = [a.value.flat[0] if a.value is not None and a.value.size and (a.value == a.value.flat[0]).all() else None for a in args]
        if op == "mul":
            for u, other in zip(uniform, args[::-1]):
                if u == 0.0:
                    return self.const(np.zeros(shape))
                if u == 1.0:
                    return other
                if u == -1.0:
                    return self.elementwise("neg", [other], shape)
        elif op in ("add", "add_any", "sub"):
            if uniform[1] == 0.0:
                return args[0]
            if uniform[0] == 0.0:
                return args[1] if op != "sub" else self.elementwise("neg", [args[1]], shape)
            if args[1].op == "neg" and args[1].args[0].value is None:  # a + (-b) = a - b
                return self.elementwise("add" if op == "sub" else "sub", [args[0], args[1].args[0]], shape)
            if op == "sub" and args[0] is args[1]:
                return self.const(np.zeros(shape))
        elif op == "div" and uniform[1] == 1.0 or op == "neg" and args[0].op == "neg":
            return args[0] if op == "div" else args[0].args[0]
        elif op == "div" and uniform[0] == 0.0:
            return self.const(np.zeros(shape))
        elif op == "select_n" and uniform[0] is not None:
            return args[2 if uniform[0] else 1]
        return self.add(op, tuple(args), (), shape)

    def slice(self, a, start, stop, step=None):
        step = tuple(step or (1,) * len(start))
        shape = tuple(-(-(e - s) // d) for s, e, d in zip(start, stop, step))
        if shape == a.shape:
            return a
        if a.value is not None:
            return self.const(a.value[tuple(slice(s, e, d) for s, e, d in zip(start, stop, step))])
        if a.op == "concatenate":
            ax, at = a.par[0], 0
            for part in a.args:
                n = part.shape[ax]
                if at <= start[ax] and stop[ax] <= at + n:
                    s, e = list(start), list(stop)
                    s[ax], e[ax] = s[ax] - at, e[ax] - at
                    return self.slice(part, s, e, step)
                at += n
        if a.op == "slice":
            s0, _, d0 = a.par
            s = tuple(x + d * y for x, d, y in zip(s0, d0, start))
            d = tuple(x * y for x, y in zip(d0, step))
            return self.slice(a.args[0], s, tuple(x + (n - 1) * k + 1 for x, n, k in zip(s, shape, d)), d)
        if a.op == "broadcast":
            dims, src = a.par[0], a.args[0]
            s, e, d = [0] * len(src.shape), list(src.shape), [1] * len(src.shape)
            for k, dim in enumerate(dims):
                if src.shape[k] != 1:
                    s[k], e[k], d[k] = start[dim], stop[dim], step[dim]
            return self.broadcast(self.slice(src, s, e, d), dims, shape)
        return self.add("slice", (a,), (tuple(start), tuple(stop), step), shape)

    def broadcast(self, a, dims, shape):
        dims, shape = tuple(dims), tuple(shape)
        if a.shape == shape and dims == tuple(range(len(shape))):
            return a
        if a.value is not None:
            tmp = [1] * len(shape)
            for k, d in enumerate(dims):
                tmp[d] = a.shape[k]
            return self.const(np.broadcast_to(a.value.reshape(tmp), shape))
        if a.op == "broadcast":
            return self.broadcast(a.args[0], [dims[d] for d in a.par[0]], shape)
        return self.add("broadcast", (a,), (dims,), shape)

    def reshape(self, a, shape):
        shape = tuple(shape)
        if a.shape == shape:
            return a
        if a.value is not None:
            return self.const(a.value.reshape(shape))
        if a.op == "reshape":
            return self.reshape(a.args[0], shape)
        ones = [k for k, n in enumerate(a.shape) if n == 1]
        rest = tuple(n for n in a.shape if n != 1)
        if rest == tuple(n for n in shape if n != 1):  # only dimensions of length one appear or disappear
            if len(a.shape) > len(rest) and a.op == "broadcast" and a.args[0].shape == shape:
                return a.args[0]
            if a.op == "concatenate" and a.shape[a.par[0]] != 1:  # push into the parts, so that later slices find them
                new = [k for k, n in enumerate(shape) if n != 1][sum(1 for k in range(a.par[0]) if k not in ones)]
                return self.concatenate([self.reshape(p, shape[:new] + (p.shape[a.par[0]],) + shape[new + 1 :]) for p in a.args], new)
            if len(shape) > len(a.shape) or not ones:
                dims, k = [], 0
                for n in a.shape:
                    while shape[k] != n:
                        k += 1
                    dims.append(k)
                    k += 1
                return self.broadcast(a, dims, shape)
        return self.add("reshape", (a,), (), shape)

    def transpose(self, a, perm):
        perm = tuple(perm)
        if perm == tuple(range(len(perm))):
            return a
        if a.value is not None:
            return self.const(a.value.transpose(perm))
        if a.op == "transpose":
            return self.transpose(a.args[0], [a.par[0][k] for k in perm])
        if a.op == "concatenate":
            return self.concatenate([self.transpose(p, perm) for p in a.args], perm.index(a.par[0]))
        return self.add("transpose", (a,), (perm,), [a.shape[k] for k in perm])

    def concatenate(self, parts, axis):
        parts = [p for p in parts if p.shape[axis]]
        flat = []
        for p in parts:
            flat += p.args if p.op == "concatenate" and p.par[0] == axis else [p]
        if len(flat) == 1:
            return flat[0]
        shape = list(flat[0].shape)
        shape[axis] = sum(p.shape[axis] for p in flat)
        if all(p.value is not None for p in flat):
            return self.const(np.concatenate([p.value for p in flat], axis))
        # neighbouring constants, and neighbouring slices of the same array
        out = [flat[0]]
        for p in flat[1:]:
            q = out[-1]
            if p.value is not None and q.value is not None:
                out[-1] = self.const(np.concatenate([q.value, p.value], axis))
            elif p.op == q.op == "slice" and p.args[0] is q.args[0] and p.par[2] == q.par[2] == (1,) * len(shape) and q.par[1][axis] == p.par[0][axis] and all(
                    p.par[e][k] == q.par[e][k] for e in (0, 1) for k in range(len(shape)) if k != axis):
                out[-1] = self.slice(p.args[0], q.par[0], p.par[1])
            else:
                out.append(p)
        return out[0] if len(out) == 1 else self.add("concatenate", tuple(out), (axis,), shape)

    def dot(self, a, b, contract, batch, shape):
        if any(x.value is not None and not x.value.any() for x in (a, b)):
            return self.const(np.zeros(shape))
        (ca, cb), (ba, bb) = contract, batch
        fa, fb = ([k for k in range(len(x.shape)) if k not in (*c, *d)] for x, c, d in ((a, ca, ba), (b, cb, bb)))
        par = tuple(tuple(int(i) for i in v) for v in (ca, cb, ba, bb, fa, fb))
        if a.value is not None and b.value is not None:
            letters = iter("abcdefghijklmnopqrstuvwxyz")
            la, lb = {}, {}
            for i, j in (*zip(ba, bb), *zip(ca, cb)):
                la[i] = lb[j] = next(letters)
            la.update({i: next(letters) for i in fa})
            lb.update({i: next(letters) for i in fb})
            word = lambda n, d: "".join(d[i] for i in n)
            return self.const(np.einsum(f"{word(range(len(a.shape)), la)},{word(range(len(b.shape)), lb)}->{word(ba, la)}{word(fa, la)}{word(fb, lb)}", a.value, b.value))
        if not ca and not a.shape and not b.shape:
            return self.elementwise("mul", [a, b], ())
        return self.add("dot", (a, b), par, shape)

    # ------------------------------------------------------------------ translation of the jaxpr
    def run(self, jaxpr, consts, args):
        env = {}
        read = lambda v: self.const(v.val) if hasattr(v, "val") else env[v]
        env.update(zip(jaxpr.constvars, consts))
        env.update(zip(jaxpr.invars, args))
        for eqn in jaxpr.eqns:
            ins = [read(v) for v in eqn.invars]
            out = self.apply(eqn, ins)
            for v, o in zip(eqn.outvars, out):
                if o is not None and o.shape != tuple(v.aval.shape):
                    raise AssertionError(f"{eqn.primitive.name}: shape {o.shape} instead of {v.aval.shape}")
                env[v] = o
        return [read(v) for v in jaxpr.outvars]

    def apply(self, eqn, a):
        op, par = eqn.primitive.name, eqn.params
        shape = tuple(eqn.outvars[0].aval.shape)
        if op in CALLS:
            sub = par.get("jaxpr") or par.get("call_jaxpr") or par.get("fun_jaxpr")
            inner = getattr(sub, "jaxpr", sub)
            return self.run(inner, [self.const(c) for c in getattr(sub, "consts", [])], a)
        if op in SAME:
            if op == "convert_element_type" and not np.issubdtype(par["new_dtype"], np.floating) and a[0].value is None and np.issubdtype(eqn.invars[0].aval.dtype, np.floating):
                raise NotImplementedError("conversion of a computed number to an integer")
            return a
        if op in ELEMENTWISE:
            return [self.elementwise(op, a, shape)]
        if op == "integer_pow":
            return [self._power(a[0], par["y"], shape)]
        if op == "broadcast_in_dim":
            return [self.broadcast(a[0], par["broadcast_dimensions"], shape)]
        if op in ("reshape", "squeeze", "expand_dims"):
            return [self.reshape(a[0], shape)]
        if op == "transpose":
            return [self.transpose(a[0], par["permutation"])]
        if op == "slice":
            return [self.slice(a[0], par["start_indices"], par["limit_indices"], par["strides"])]
        if op == "concatenate":
            return [self.concatenate(a, par["dimension"])]
        if op == "stack":
            ax = par.get("axis", par.get("dimension", 0)) % len(shape)
            return [self.concatenate([self.reshape(x, shape[:ax] + (1,) + shape[ax + 1 :]) for x in a], ax)]
        if op in ("unstack", "split"):
            ax, out, at = par.get("axis", par.get("dimension", 0)) % len(a[0].shape), [], 0
            for v in eqn.outvars:
                n = 1 if op == "unstack" else v.aval.shape[ax]
                s, e = [0] * len(a[0].shape), list(a[0].shape)
                s[ax], e[ax] = at, at + n
                out.append(self.reshape(self.slice(a[0], s, e), v.aval.shape))
                at += n
            return out
        if op == "iota":
            r = np.arange(shape[par["dimension"]], dtype=float)
            return [self.const(np.broadcast_to(r.reshape([-1 if k == par["dimension"] else 1 for k in range(len(shape))]), shape))]
        if op == "pad":
            if a[1].value is not None and not any(c for _, _, c in par["padding_config"]) and all(l >= 0 and h >= 0 for l, h, _ in par["padding_config"]):
                x = a[0]
                for k, (l, h, _) in enumerate(par["padding_config"]):
                    side = lambda n: self.const(np.full(x.shape[:k] + (n,) + x.shape[k + 1 :], a[1].value))
                    x = self.concatenate([side(l), x, side(h)], k)
                return [x]
        if op == "dot_general":
            contract, batch = par["dimension_numbers"][:2]
            return [self.dot(*a, contract, batch, shape)]
        if op == "reduce_sum":
            axes = tuple(sorted(par["axes"]))
            if a[0].value is not None:
                return [self.const(a[0].value.sum(axes))]
            if all(a[0].shape[k] == 1 for k in axes):
                return [self.reshape(a[0], shape)]
            return [self.add("sum", (a[0],), axes, shape)]
        if op == "cholesky":
            return [self.add("cholesky", (a[0],), (), shape)]
        if op == "triangular_solve":
            if a[1].value is not None and not a[1].value.any():
                return [a[1]]
            return [self.add("triangular", (a[0], a[1]), (par["left_side"], par["lower"], bool(par["transpose_a"]), par["unit_diagonal"]), shape)]
        raise NotImplementedError(f"JAX operation '{op}' has no C code: {str(eqn)[:200]}")

    def _power(self, a, n, shape):
        if a.value is not None:
            return self.const(a.value ** float(n))
        if n < 0:
            return self.elementwise("div", [self.const(np.ones(shape)), self._power(a, -n, shape)], shape)
        out, sq = None, a
        while n:
            if n & 1:
                out = sq if out is None else self.elementwise("mul", [out, sq], shape)
            n >>= 1
            sq = self.elementwise("mul", [sq, sq], shape) if n else sq
        return self.const(np.ones(shape)) if out is None else out


class _Writer:
    """Order of the operations, memory and C code."""

    def __init__(self, name, graph, inputs, outputs, group=30, chunk=300):
        self.name, self.g, self.inputs, self.outputs, self.group_size, self.chunk = name, graph, inputs, outputs, group, chunk
        self.consts, self.const_names = [], {}

    # ------------------------------------------------------------------ views
    def view(self, n):
        """``(base, offset, strides)`` of a node; only the base owns memory."""
        if n.view is None:
            if n.op not in VIEWS:
                n.view = (n, 0, _c_strides(n.shape))
            else:
                b, off, st = self.view(n.args[0])
                src = n.args[0].shape
                if n.op == "slice":
                    s, _, d = n.par
                    n.view = (b, off + sum(i * k for i, k in zip(s, st)), tuple(i * k for i, k in zip(d, st)))
                elif n.op == "transpose":
                    n.view = (b, off, tuple(st[k] for k in n.par[0]))
                elif n.op == "broadcast":
                    new = [0] * len(n.shape)
                    for k, d in enumerate(n.par[0]):
                        new[d] = st[k] if src[k] == n.shape[d] else 0
                    n.view = (b, off, tuple(new))
                else:
                    real = [(m, s) for m, s in zip(src, st) if m != 1]
                    flat = all(real[k][1] == real[k + 1][1] * real[k + 1][0] for k in range(len(real) - 1))
                    if flat:
                        u = real[-1][1] if real else 0
                        n.view = (b, off, tuple(u * s for s in _c_strides(n.shape)))
                    else:
                        n.op, n.view = "copy", (n, 0, _c_strides(n.shape))
        return n.view

    # ------------------------------------------------------------------ order
    def schedule(self):
        need, stack = set(), list(self.outputs)
        while stack:
            n = stack.pop()
            if n.id not in need:
                need.add(n.id)
                stack += n.args
        nodes = [n for n in self.g.nodes if n.id in need]
        for n in nodes:
            self.view(n)
        work = [n for n in nodes if n.op not in VIEWS and n.op not in ("const", "input")]
        ids = {n.id for n in work}
        waits, users = {}, {n.id: [] for n in work}
        for n in work:
            deps = {(a.id if a.op not in VIEWS else self.view(a)[0].id, a.op in VIEWS) for a in n.args}
            deps = {d for d in deps if d[0] in ids}
            waits[n.id] = len(deps)
            for d, through_view in deps:
                users[d].append((n, through_view))
        ready = {}  # shape or None (other operations) -> nodes in order of creation

        def push(n):
            heapq.heappush(ready.setdefault(n.shape if n.op in ELEMENTWISE else None, []), (n.id, n))

        for n in work:
            if waits[n.id] == 0:
                push(n)
        groups = []
        while any(ready.values()):
            # the oldest waiting operation decides, so that the order stays close to that of the traced function
            shape = min((k for k in ready if ready[k]), key=lambda k: ready[k][0][0])
            if shape is None:
                n = heapq.heappop(ready[None])[1]
                groups.append([n])
                done = [(n, users[n.id])]
            else:
                members, inside, held = [], set(), []
                queue = ready.pop(shape)
                while queue and len(members) < self.group_size:
                    n = heapq.heappop(queue)[1]
                    members.append(n)
                    inside.add(n.id)
                    later = []
                    for u, through_view in users[n.id]:
                        if not through_view and u.op in ELEMENTWISE and u.shape == shape:
                            waits[u.id] -= 1
                            if waits[u.id] == 0:
                                heapq.heappush(queue, (u.id, u))
                        else:
                            later.append((u, through_view))
                    held.append((n, later))
                for _, n in queue:
                    push(n)
                groups.append(members)
                done = held
            for _, us in done:
                for u, _ in us:
                    waits[u.id] -= 1
                    if waits[u.id] == 0:
                        push(u)
        return groups

    # ------------------------------------------------------------------ memory
    def allocate(self, groups):
        where = {n.id: i for i, g in enumerate(groups) for n in g}
        last, keep = {}, set()
        for i, g in enumerate(groups):
            for n in g:
                for a in n.args:
                    b = self.view(a)[0]
                    if b.id in where and (where[b.id] != i or len(g) == 1):
                        last[b.id] = i
                        keep.add(b.id)
        for o in self.outputs:
            b = self.view(o)[0]
            if b.id in where:
                last[b.id] = len(groups)
                keep.add(b.id)
        self.keep, free, self.size, ends = keep, [], 0, {}
        for i, g in enumerate(groups):
            for n in g:
                if n.id in keep:
                    size = int(np.prod(n.shape, dtype=int))
                    fit = [k for k, (_, s) in enumerate(free) if s >= size]
                    if fit:
                        k = min(fit, key=lambda k: free[k][1])
                        n.buf, s = free[k][0], free[k][1]
                        free[k : k + 1] = [(n.buf + size, s - size)] if s > size else []
                    else:
                        n.buf, self.size = self.size, self.size + size
                    ends.setdefault(last[n.id], []).append((n.buf, size))
            for b in ends.pop(i, []):
                free.append(b)
            free.sort()
            merged = []
            for b in free:
                if merged and merged[-1][0] + merged[-1][1] == b[0]:
                    merged[-1] = (merged[-1][0], merged[-1][1] + b[1])
                else:
                    merged.append(b)
            free = merged

    # ------------------------------------------------------------------ code
    @staticmethod
    def number(v):
        if not np.isfinite(v):  # e.g. in the guarded derivative of arctan2
            return "NAN" if np.isnan(v) else "INFINITY" if v > 0 else "(-INFINITY)"
        s = repr(float(v))
        return f"({s})" if s[0] == "-" else s

    def access(self, n):
        """``(name of the array, offset, strides)`` or ``(number, None, None)`` for a uniform constant."""
        b, off, st = self.view(n)
        if b.op == "const":
            if b.value.size and (b.value == b.value.flat[0]).all():
                return self.number(b.value.flat[0]), None, None
            if b.id not in self.const_names:
                self.const_names[b.id] = f"{self.name}_c{len(self.consts)}"
                v = [self.number(v) for v in b.value.flat]
                rows = ",\n".join(",".join(v[k : k + 12]) for k in range(0, len(v), 12))
                self.consts.append(f"static const double {self.const_names[b.id]}[{b.value.size}] = {{{rows}}};")
            return self.const_names[b.id], off, st
        if b.op == "input":
            return f"x{b.par[0]}", off, st
        return "w", b.buf + off, st

    @staticmethod
    def index(off, st, var):
        t = [str(off)] if off else []
        t += [v if s == 1 else f"{s}*{v}" for s, v in zip(st, var) if s and v is not None]
        return "+".join(t) or "0"

    @staticmethod
    def loops(shape, strides):
        """Merge dimensions that are contiguous in all arrays: ``(sizes, [strides])``."""
        dims = [k for k, n in enumerate(shape) if n != 1]
        size, st = [], [[] for _ in strides]
        for k in dims:
            if size and all(s and s[-1] == t[k] * shape[k] for s, t in zip(st, strides)):
                size[-1] *= shape[k]
                for s, t in zip(st, strides):
                    s[-1] = t[k]
            else:
                size.append(shape[k])
                for s, t in zip(st, strides):
                    s.append(t[k])
        return size, st

    def nest(self, size, body, ind="    "):
        var = [f"i{k}" for k in range(len(size))]
        out = []
        for k, n in enumerate(size):
            out.append(f"{ind}{'    ' * k}for (i{k} = 0; i{k} < {n}; i{k}++) {{")
        out += [ind + "    " * len(size) + line for line in body(var)]
        out += [f"{ind}{'    ' * k}}}" for k in range(len(size) - 1, -1, -1)]
        return out

    def code(self, g):
        n = g[0]
        if n.op in ELEMENTWISE:
            return self.code_elementwise(g)
        st = _c_strides(n.shape)
        if n.op == "copy":
            return self.copy(n.args[0], n.buf, _c_strides(n.args[0].shape))
        if n.op == "concatenate":
            out, at = [], 0
            for p in n.args:
                out += self.copy(p, n.buf + at * st[n.par[0]], st)
                at += p.shape[n.par[0]]
            return out
        if n.op == "sum":
            a, (name, off, sa) = n.args[0], self.access(n.args[0])
            full, k = [], 0
            for d in range(len(a.shape)):
                full.append(0 if d in n.par else st[k])
                k += d not in n.par
            size, (s_out, s_in) = self.loops(a.shape, [full, sa])
            order = sorted(range(len(size)), key=lambda d: s_out[d] == 0) if not s_out or s_out[-1] else range(len(size))
            size, s_out, s_in = [size[d] for d in order], [s_out[d] for d in order], [s_in[d] for d in order]
            total = int(np.prod(n.shape, dtype=int))
            return [f"    for (i0 = 0; i0 < {total}; i0++) w[{n.buf}+i0] = 0;"] + self.nest(size, lambda v: [f"w[{self.index(n.buf, s_out, v)}] += {name}[{self.index(off, s_in, v)}];"])
        if n.op == "cholesky":
            return self.copy(n.args[0], n.buf, st) + [f"    cholesky({n.shape[0]}, w+{n.buf});"]
        if n.op == "triangular":
            left, lower, trans, unit = n.par
            name, off, sl = self.access(n.args[0])
            lr, lc = sl[::-1] if trans == left else sl  # x l = b is l^T x^T = b^T
            up = int(lower == (trans == left))
            xr, xc = st if left else st[::-1]
            m = n.shape[1] if left else n.shape[0]
            return self.copy(n.args[1], n.buf, st) + [f"    triangular({n.args[0].shape[0]}, {m}, {up}, {int(unit)}, {name}+{off}, {lr}, {lc}, w+{n.buf}, {xr}, {xc if m > 1 else 1});"]
        if n.op == "dot":
            return self.code_dot(n)
        raise NotImplementedError(n.op)

    def copy(self, a, buf, st, target="w"):
        name, off, sa = self.access(a)
        size, s = self.loops(a.shape, [st] + ([sa] if off is not None else []))
        if name == target and sa is not None and off == buf and list(s[0]) == list(s[1]):
            return []
        return self.nest(size, lambda v: [f"{target}[{self.index(buf, s[0], v)}] = {name if off is None else f'{name}[{self.index(off, s[1], v)}]'};"])

    def code_elementwise(self, g):
        inside = {n.id for n in g}
        shape, reads = g[0].shape, {}
        for n in g:
            for a in n.args:
                if a.id not in inside and a.id not in reads:
                    reads[a.id] = self.access(a)
        arrays = [k for k, r in reads.items() if r[1] is not None]
        stored = [n for n in g if n.id in self.keep]
        size, st = self.loops(shape, [reads[k][2] for k in arrays] + [_c_strides(n.shape) for n in stored])
        used = {}
        for n in g:
            for a in n.args:
                used[a.id] = used.get(a.id, 0) + 1

        def body(v):
            text, lines = {k: r[0] for k, r in reads.items() if r[1] is None}, []
            for k, s in zip(arrays, st):
                name, off, _ = reads[k]
                text[k] = f"{name}[{self.index(off, s, v)}]"
                if used[k] > 1:
                    lines.append(f"const double r{k} = {text[k]};")
                    text[k] = f"r{k}"
            where = {n.id: f"w[{self.index(n.buf, s, v)}]" for n, s in zip(stored, st[len(arrays) :])}
            for n in g:
                e = ELEMENTWISE[n.op][0].format(*(text[a.id] for a in n.args))
                if used.get(n.id, 0) == 1 and n.id not in where and len(e) < 300 and n.op != "square":
                    text[n.id] = f"({e})"
                elif used.get(n.id):
                    lines.append(f"const double t{n.id} = {e};")
                    text[n.id] = f"t{n.id}"
                    if n.id in where:
                        lines.append(f"{where[n.id]} = t{n.id};")
                else:
                    lines.append(f"{where[n.id]} = {e};")
            return lines

        return self.nest(size, body) if size else ["    {"] + ["        " + s for s in body([])] + ["    }"]

    def code_dot(self, n):
        a, b = n.args
        ca, cb, ba, bb, fa, fb = n.par
        (na, oa, sa), (nb, ob, sb) = self.access(a), self.access(b)
        sa, sb = sa or (0,) * len(a.shape), sb or (0,) * len(b.shape)
        term = lambda name, off, s, v: name if off is None else f"{name}[{self.index(off, s, v)}]"
        st = _c_strides(n.shape)
        nb_, nl = len(ba), len(fa)
        batch = [a.shape[k] for k in ba]
        # strides of (out, a, b) over batch, free a, free b and contracted dimensions
        parts = [(batch, [st[:nb_], [sa[k] for k in ba], [sb[k] for k in bb]]), ([a.shape[k] for k in fa], [st[nb_ : nb_ + nl], [sa[k] for k in fa], [0] * nl]),
                 ([b.shape[k] for k in fb], [st[nb_ + nl :], [0] * len(fb), [sb[k] for k in fb]]), ([a.shape[k] for k in ca], [[0] * len(ca), [sa[k] for k in ca], [sb[k] for k in cb]])]
        parts = [self.loops(s, t) for s, t in parts]
        (zb, tb), (zl, tl), (zr, tr), (zk, tk) = parts
        K = int(np.prod(zk, dtype=int))
        cat = lambda *q: (sum((list(p[0]) for p in q), []), [sum((list(p[1][e]) for p in q), []) for e in range(3)])
        if K <= 8:  # sum written out, loops over the result
            size, s = cat(parts[0], parts[1], parts[2])
            size, s = self.loops(size, s)
            index = list(np.ndindex(*zk)) or [()]
            shift = lambda off, t, i: None if off is None else off + sum(x * y for x, y in zip(i, t))
            return self.nest(size, lambda v: [f"w[{self.index(n.buf, s[0], v)}] = " + " + ".join(
                f"{term(na, shift(oa, tk[1], i), s[1], v)}*{term(nb, shift(ob, tk[2], i), s[2], v)}" for i in index) + ";"])
        total, Nr, Nl = int(np.prod(n.shape, dtype=int)), int(np.prod(zr, dtype=int)), int(np.prod(zl, dtype=int))
        zero = [f"    for (i0 = 0; i0 < {total}; i0++) w[{n.buf}+i0] = 0;"]
        order = (0, 1, 3, 2) if Nr >= max(Nl, 2) or Nr >= 4 else ((0, 2, 3, 1) if Nl > 1 else (0, 1, 2, 3))
        size, s = cat(*(parts[k] for k in order))
        return zero + self.nest(size, lambda v: [f"w[{self.index(n.buf, s[0], v)}] += {term(na, oa, s[1], v)}*{term(nb, ob, s[2], v)};"])

    def write(self):
        groups = self.schedule()
        self.allocate(groups)
        blocks = [self.code(g) for g in groups]
        for k, o in enumerate(self.outputs):  # results in column-major order (MATLAB)
            blocks.append(self.copy(o, 0, _c_strides(o.shape[::-1])[::-1], f"y{k}"))
        args = ", ".join([f"const double *RESTRICT x{k}" for k in range(len(self.inputs))] + [f"double *RESTRICT y{k}" for k in range(len(self.outputs))] + ["double *RESTRICT w"])
        names = ", ".join([f"x{k}" for k in range(len(self.inputs))] + [f"y{k}" for k in range(len(self.outputs))] + ["w"])
        parts, lines = [], []
        for b in blocks:
            lines += b
            if len(lines) > self.chunk:
                parts.append(lines)
                lines = []
        parts.append(lines)
        out = list(self.consts)
        for k, lines in enumerate(parts):
            depth = max([int(l.split("for (i")[1].split(" ")[0]) + 1 for l in lines if "for (i" in l], default=0)
            var = f"    int {', '.join(f'i{d}' for d in range(depth))};\n" if depth else ""
            out.append(f"static void {self.name}_{k}({args})\n{{\n{var}" + "\n".join(lines) + "\n}")
        out.append(f"void {self.name}({args})\n{{\n" + "\n".join(f"    {self.name}_{k}({names});" for k in range(len(parts))) + "\n}")
        return "\n".join(out)


class CFunction:
    """``source``: C code; ``inputs``, ``outputs``: shapes; ``work``: length of the work array."""

    def __init__(self, name, source, inputs, outputs, work, operations):
        self.name, self.source, self.inputs, self.outputs, self.work, self.operations = name, source, inputs, outputs, work, operations


def c_function(name, fun, args, **options):
    """C code of ``fun(*args)`` for arrays with the shapes of ``args``; ``fun`` returns an array or a tuple of arrays.

    ``void name(const double *x0, ..., double *y0, ..., double *w)``: several dimensions are stored by columns, as in MATLAB."""
    return write_c(name, trace(fun, args), **options)


def trace(fun, args):
    """``(graph, inputs, outputs)`` of ``fun(*args)``."""
    closed = jax.make_jaxpr(lambda *a: fun(*a))(*(np.asarray(a, dtype=float) for a in args))
    g = Graph()
    ins = []
    for k, a in enumerate(args):
        n = np.shape(a)
        x = g.add("input", (), (k,), n[::-1])  # by columns: reversed dimensions
        ins.append(x if len(n) < 2 else g.transpose(x, range(len(n))[::-1]))
    return g, ins, g.run(closed.jaxpr, [g.const(c) for c in closed.consts], ins)


def write_c(name, traced, **options):
    if not re.fullmatch(r"[A-Za-z]\w*", name) or name in ("auto", "const", "double", "float", "int", "long", "main", "register", "static", "sin", "cos"):
        raise ValueError(f"'{name}' cannot be the name of a C function")
    g, ins, outs = traced
    w = _Writer(name, g, ins, outs, **options)
    src = w.write()
    return CFunction(name, src, [n.shape for n in ins], [o.shape for o in outs], max(w.size, 1), len(g.nodes))


# ====================================================================== use from Python
class Library:
    def __init__(self, path, functions):
        self.path, self._lib, self.functions = path, ctypes.CDLL(str(path)), {f.name: f for f in functions}

    def function(self, name):
        """Python function of the compiled code; returns an array, or a list of arrays."""
        f, c = self.functions[name], getattr(self._lib, name)
        pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        c.argtypes, c.restype = [pointer] * len(f.inputs) + [ctypes.c_void_p] * (len(f.outputs) + 1), None
        w = np.zeros(f.work)

        def call(*args):
            args = [np.ascontiguousarray(np.asarray(a, dtype=float).T) for a in args]
            if [a.shape[::-1] for a in args] != [tuple(s) for s in f.inputs]:
                raise ValueError(f"{name}: arguments of shape {f.inputs} expected")
            out = [np.empty(s[::-1]) for s in f.outputs]
            c(*args, *(o.ctypes.data for o in out), w.ctypes.data)
            return out[0].T if len(out) == 1 else [o.T for o in out]

        return call


FLAGS = ["-O1", "-ftree-loop-vectorize", "-march=native", "-fno-math-errno", "-fno-trapping-math"]  # -O2 compiles much longer for at most 10 % of speed


def compile_c(functions, folder=None, compiler=None):
    """Shared library of several :class:`CFunction`, made with gcc; for MATLAB see :mod:`.matlab`."""
    compiler = compiler or shutil.which("gcc") or shutil.which("clang")
    if compiler is None:
        raise RuntimeError("no C compiler (gcc, clang) found")
    folder = pathlib.Path(folder or tempfile.mkdtemp(prefix="moyra_"))
    pic = [] if os.name == "nt" else ["-fPIC"]

    def job(f):
        src = folder / f"{f.name}.c"
        src.write_text(HELPERS + f.source)
        subprocess.run([compiler, *FLAGS, *pic, "-c", "-o", str(src.with_suffix(".o")), str(src)], check=True)
        return str(src.with_suffix(".o"))

    with ThreadPoolExecutor(4) as ex:
        objects = list(ex.map(job, functions))
    lib = folder / ("model.dll" if os.name == "nt" else "model.so")
    subprocess.run([compiler, "-shared", "-o", str(lib), *objects, "-lm"], check=True)
    return Library(lib, functions)
