"""Common-subexpression elimination for every ``sympy.lambdify`` call (monkey patch installed by ``moyra/__init__``).

``moyra`` lambdifies very large symbolic matrices (``M``, ``f``, ...).  Without common-subexpression elimination
(CSE) these functions are slow to generate and to run, so ``_EvaluatorPrinter.doprint`` is wrapped such that the
expression is passed through :func:`sympy.cse` first.

The wrapper delegates the printing itself to sympy's own ``doprint`` (stored by ``moyra/__init__`` as
``_EvaluatorPrinter._orig_doprint``); it only supplies the ``cses=`` argument that sympy >= 1.12 provides for this.
If ``cses`` is already given (``lambdify(..., cse=True)``) or CSE fails for an exotic expression type, the original
behaviour is kept, so the patch can never make a ``lambdify`` call fail that works without it.

Arguments that are functions of time or their derivatives are replaced by plain symbols *before* the CSE.  It would otherwise pull ``q(t)`` out of
``Derivative(q(t), t)``, which is then no longer recognised as an argument.
"""

import inspect

from sympy import Basic, Derivative, Dummy, Function, MatrixBase, NDimArray, Symbol, cse
from sympy.utilities.iterables import flatten, iterable


class _SymbolIterator:
    """Endless supply of ``rep_1, rep_2, ...`` symbols for :func:`sympy.cse`."""

    def __init__(self):
        self.num = 0

    def __iter__(self):
        return self

    def __next__(self):
        self.num += 1
        return Symbol(f"rep_{self.num}")


def _plain_arguments(args, expr):
    """``(args, expr)`` with plain symbols in place of functions and derivatives among the (nested) arguments."""
    rep = {a: Dummy(f"arg{i}") for i, a in enumerate(flatten(args)) if isinstance(a, (Function, Derivative))}
    if not rep:
        return args, expr

    def swap(e):
        if isinstance(e, MatrixBase) or not iterable(e):
            return e.xreplace(rep) if hasattr(e, "xreplace") else e
        return type(e)(swap(x) for x in e) if isinstance(e, (list, tuple)) else e

    return swap(args), swap(expr)


def make_doprint(original):
    """Return a replacement for ``_EvaluatorPrinter.doprint`` that applies CSE and then calls ``original``."""

    accepts_cses = "cses" in inspect.signature(original).parameters  # sympy >= 1.12

    def doprint(self, funcname, args, expr, *, cses=()):
        """Function definition code as a string (``original`` plus common-subexpression elimination)."""
        if cses:
            return original(self, funcname, args, expr, cses=cses)
        if not accepts_cses:  # older sympy: no hook for CSE, use the plain printer
            return original(self, funcname, args, expr)
        if not isinstance(expr, (Basic, MatrixBase, NDimArray, list, tuple)):
            # strings, dicts, ...: cse() would iterate over them and return something else than the expression
            return original(self, funcname, args, expr)
        try:
            args, expr = _plain_arguments(args, expr)
            replacements, reduced = cse(expr, symbols=_SymbolIterator())
        except Exception:  # exotic expression types: behave like plain sympy
            return original(self, funcname, args, expr)
        if isinstance(expr, tuple):
            new_expr = tuple(reduced)
        elif isinstance(expr, list):
            new_expr = list(reduced)
        else:
            new_expr = reduced[0]
        return original(self, funcname, args, new_expr, cses=replacements)

    return doprint
