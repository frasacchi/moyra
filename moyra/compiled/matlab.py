"""Run-ready MATLAB folder of a compiled model.

    folder/
        @NAME/                  class with the parameters as properties
            get_dXdt.m          state derivative, one state per column
            get_dFdX.m          exact Jacobian, one page per column
            get_dFdP.m          exact derivative with respect to parameters
            get_<output>.m      further outputs, e.g. the energy
            private/            MEX file
        source/                 C code (one file per function, no library) and the MEX gateway
        start.mat               start state X0, scaling T and reference values
        check.m                 compares the MEX file with the reference values
        build.m                 compiles the MEX file again (other computer, other operating system)

Calling convention of continuation codes, the same as that of :meth:`moyra.multibody.aero.AeroelasticSystem.export_matlab`::

    p = NAME();
    F  = get_dXdt(p, X, {'U_inf','Aoa'}, [U; a]);     % n x K
    J  = get_dFdX(p, X, {'U_inf','Aoa'}, [U; a]);     % n x n x K
    Jp = get_dFdP(p, X, {'U_inf','Aoa'}, [U; a]);     % n x 2 x K

``names`` and ``values`` are optional and replace parameters of ``p``; an entry of ``names`` may be a cell array of names that share a value.  MATLAB needs neither
Python nor JAX.  Several states are computed in parallel.
"""
import pathlib
import subprocess

import numpy as np

from .ccode import HELPERS, c_function

GATEWAY = """#include "mex.h"
#ifdef _OPENMP
#include <omp.h>
#endif
/* [y0, y1, ...] = <NAME>_mex(k, x0, x1, ...): function k for the columns of the inputs; an input with one column is used for all of them */
<PROTOTYPES>
#define MAXIN <MAXIN>
#define MAXOUT <MAXOUT>
typedef struct { int n_in, n_out, work; int in[MAXIN]; int dims[MAXOUT][3]; } info;
static const info table[] = {
<TABLE>
};
static void call(int k, const double **x, double **y, double *w)
{
    switch (k) {
<CASES>
    }
}
void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[])
{
    const double *x[MAXIN]; double *y[MAXOUT], *w;
    int step[MAXIN], size[MAXOUT], i, j, k, K = 1, threads = 1;
    const info *f;
    k = nrhs > 0 ? (int)mxGetScalar(prhs[0]) - 1 : -1;
    if (k < 0 || k >= (int)(sizeof(table)/sizeof(table[0]))) mexErrMsgIdAndTxt("moyra:function", "unknown function");
    f = table + k;
    if (nrhs != f->n_in + 1) mexErrMsgIdAndTxt("moyra:inputs", "%d inputs expected", f->n_in);
    for (i = 0; i < f->n_in; i++) {
        const mxArray *a = prhs[i+1];
        if (!mxIsDouble(a) || mxIsComplex(a) || mxIsSparse(a) || (int)mxGetM(a) != f->in[i])
            mexErrMsgIdAndTxt("moyra:inputs", "input %d: real matrix with %d rows expected", i + 1, f->in[i]);
        x[i] = mxGetPr(a);
        step[i] = mxGetN(a) == 1 ? 0 : f->in[i];
        if (step[i]) {
            if (K > 1 && K != (int)mxGetN(a)) mexErrMsgIdAndTxt("moyra:inputs", "input %d: %d columns expected", i + 1, K);
            K = (int)mxGetN(a);
        }
    }
    for (i = 0; i < f->n_out; i++) {
        mwSize d[4]; int n = 0;
        for (size[i] = 1, j = 0; j < 3 && f->dims[i][j] >= 0; j++) size[i] *= (int)(d[n++] = f->dims[i][j]);
        d[n++] = K;
        plhs[i] = mxCreateNumericArray(n, d, mxDOUBLE_CLASS, mxREAL);
        y[i] = mxGetPr(plhs[i]);
        if (i + 1 >= nlhs && i + 1 < f->n_out) mexErrMsgIdAndTxt("moyra:outputs", "%d outputs expected", f->n_out);
    }
#ifdef _OPENMP
    threads = omp_get_num_procs()/2;
    if (threads > 8) threads = 8;
    if (threads > K) threads = K;
    if (threads < 1) threads = 1;
#endif
    w = (double *)mxMalloc((size_t)threads*(f->work + 16)*sizeof(double));
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
    for (j = 0; j < K; j++) {
        const double *xj[MAXIN]; double *yj[MAXOUT]; int e, thread = 0;
#ifdef _OPENMP
        thread = omp_get_thread_num();
#endif
        for (e = 0; e < f->n_in; e++) xj[e] = x[e] + (size_t)j*step[e];
        for (e = 0; e < f->n_out; e++) yj[e] = y[e] + (size_t)j*size[e];
        call(k, xj, yj, w + (size_t)thread*(f->work + 16));
    }
    mxFree(w);
}
"""

BUILD = """function build(compiler)
%BUILD Compile the MEX file of <NAME> from the C code in the folder source
%   build                  MinGW (gcc) if it is installed, otherwise the compiler selected in MATLAB
%   build('MinGW')         a compiler whose name contains the given text; see mex.getCompilerConfigurations('C','Installed')
% The default compiler of MATLAB is not changed.  gcc is recommended: Visual C++ needs many minutes for the Jacobian.
here = fileparts(mfilename('fullpath'));  source = fullfile(here,'source');
all = mex.getCompilerConfigurations('C','Installed');
assert(~isempty(all),'No C compiler: install "MATLAB Support for MinGW-w64 C/C++ Compiler" (Add-Ons)')
if nargin < 1, compiler = 'MinGW'; end
k = find(contains({all.Name},compiler,'IgnoreCase',true),1);
if isempty(k), cc = mex.getCompilerConfigurations('C','Selected'); else, cc = all(k); end
if strcmpi(cc.Manufacturer,'Microsoft')
	flags = {'COMPFLAGS=$COMPFLAGS /arch:AVX2 /openmp'};  link = {};
else
	flags = {'COPTIMFLAGS=-O1 -ftree-loop-vectorize -march=native -fno-math-errno -fno-trapping-math -DNDEBUG','CFLAGS=$CFLAGS -fopenmp'};  link = {'LDFLAGS=$LDFLAGS -fopenmp'};
end
option = {'-silent'};
if ispc, option = [option {'-f',cc.MexOpt}]; end
files = dir(fullfile(source,'*.c'));  files = fullfile(source,{files.name});
t = tic;  tmp = tempname;  mkdir(tmp);  clean = onCleanup(@() rmdir(tmp,'s'));
for i = 1:numel(files), mex('-c','-outdir',tmp,option{:},flags{:},files{i}); end
objects = dir(fullfile(tmp,'*.o*'));  objects = fullfile(tmp,{objects.name});
clear <NAME>_mex                                          % a loaded MEX file cannot be replaced
mex(option{:},link{:},'-outdir',fullfile(here,'@<NAME>','private'),'-output','<NAME>_mex',objects{:})
fprintf('<NAME>_mex.%s compiled with %s in %.0f s\\n',mexext,cc.Name,toc(t))
end
"""

CHECK = """function ok = check
%CHECK Compare the MEX file with values of an independent evaluation in Python (start.mat), and measure its speed
here = fileparts(mfilename('fullpath'));  addpath(here)
s = load(fullfile(here,'start.mat'));  p = <NAME>();  r = s.reference;  ok = true;
F = get_dXdt(p,r.X);  J = get_dFdX(p,r.X);  G = get_dFdP(p,r.X,r.names,repmat(r.values,1,size(r.X,2)));
c = {'state derivative',F,r.F; 'Jacobian',J,r.J; 'parameter derivative',G,r.G};
for i = 1:size(c,1)
	d = max(abs(c{i,2}(:)-c{i,3}(:)))/max(abs(c{i,3}(:)));  ok = ok && d < 1e-9;
	fprintf('%-21s largest relative difference to Python %.1e\\n',c{i,1},d);
end
X = repmat(r.X(:,1),1,100);
fprintf('one state: %.3f ms, Jacobian %.3f ms;  100 states: %.2f ms, Jacobians %.1f ms\\n',1e3*[timeit(@() get_dXdt(p,X(:,1))) timeit(@() get_dFdX(p,X(:,1))) timeit(@() get_dXdt(p,X)) timeit(@() get_dFdX(p,X))])
end
"""

DXDT = """function dX = get_dXdt(p,X,names,values)
\t%GET_DXDT State derivative, one state per column of X (compiled)
\t%  names, values (optional): parameters that replace those of p, one row of values per name, one column per state.
\t%  An entry of names may be a cell array of names that share the value.
\tif nargin < 3, names = {};  values = []; end
\tdX = <NAME>_mex(<K>,X,parameter_vector(p,names,values));
end
"""

DFDX = """function J = get_dFdX(p,X,names,values)
\t%GET_DFDX Exact Jacobian of get_dXdt with respect to X, one page per column of X (compiled)
\tif nargin < 3, names = {};  values = []; end
\tJ = <NAME>_mex(<K>,X,parameter_vector(p,names,values));
end
"""

DFDP = """function J = get_dFdP(p,X,names,values)
\t%GET_DFDP Exact derivative of get_dXdt with respect to the parameters names, n x numel(names) x size(X,2) (compiled)
\t[P,at] = parameter_vector(p,names,values);
\tJ = zeros(size(X,1),numel(names),size(X,2));
\tfor i = 1:numel(names)
\t\tJ(:,i,:) = <NAME>_mex(<K>,X,P,double(at == i));
\tend
end
"""

OUTPUT = """function out = <FUN>(p,X,names,values)
\t%<UPPER> <TEXT> (compiled)
\tif nargin < 3, names = {};  values = []; end
\tout = <NAME>_mex(<K>,X,parameter_vector(p,names,values));
end
"""

VECTOR = """function [P,at] = parameter_vector(p,names,values)
\t%PARAMETER_VECTOR All parameters in one column (order of the C code), with the rows of values in place of the parameters names
\t%  at(k) = i if entry k belongs to names{i}, otherwise 0
\tpersistent place
\tif isempty(place)
\t\tplace = struct(<PLACE>);
\tend
\tP = [<LIST>];
\tif numel(P) ~= <N>, error('moyra:parameters','A parameter of the class has the wrong size'), end
\tat = zeros(<N>,1);
\tif isempty(names), return, end
\tP = repmat(P,1,size(values,2));
\tfor i = 1:numel(names)
\t\tfor name = cellstr(names{i})
\t\t\tk = place.(name{1});
\t\t\tif k(2) > 1, error('moyra:parameters','%s is not a scalar',name{1}), end
\t\t\tP(k(1),:) = values(i,:);  at(k(1)) = i;
\t\tend
\tend
end
"""


def _number(v):
    v = np.asarray(v, dtype=float)
    if v.ndim == 0:
        return repr(float(v))
    row = lambda r: " ".join(repr(float(a)) for a in r)
    return f"[{row(v)}]" if v.ndim == 1 else "[" + "; ".join(row(r) for r in v) + "]"


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, newline="\n")


def export(model, folder, name, X0, outputs=None, free=(), T=None, class_folder=None, states=None, extra=None, build=True, matlab="matlab"):
    """Write the folder described above for ``model`` (:class:`.multibody.CompiledSystem`, :class:`.wing.CompiledWing`); returns its path.

    outputs : ``{name: (function of (X, P), description)}``, functions ``get_<name>``.
    free : names of parameters whose derivative is part of the check.
    T : scaling of the states for continuation codes, ``X = T Y`` (stored in ``start.mat``).
    class_folder : existing class folder ``@name`` whose ``get_dXdt, get_dFdX, get_dFdP`` are replaced; by default a new class is written.
    states : columns of states for the check (default: three states near ``X0``).
    extra : further variables for ``start.mat``.
    build : compile the MEX file (about one minute); otherwise run ``build`` in MATLAB.
    """
    from scipy.io import savemat

    folder = pathlib.Path(folder)
    cls = folder / f"@{name}"
    P, X0 = model.vector(), np.asarray(X0, dtype=float)
    functions = [("rhs", model.rhs, (X0, P)), ("jacobian", model.jacobian, (X0, P)), ("parameter_derivative", model.parameter_derivative, (X0, P, P))]
    functions += [(f"out_{k}", f, (X0, P)) for k, (f, _) in (outputs or {}).items()]
    code = [c_function(f"{name}_{k}", f, a) for k, f, a in functions]
    # ---- C code
    for c in code:
        _write(folder / "source" / f"{c.name}.c", HELPERS + c.source + "\n")
    maxin, maxout = max(len(c.inputs) for c in code), max(len(c.outputs) for c in code)
    pad = lambda v, n, fill: list(v) + [fill] * (n - len(v))
    dims = lambda s: "{" + ",".join(map(str, pad(s, 3, -1))) + "}"
    rep = {"NAME": name, "MAXIN": maxin, "MAXOUT": maxout,
           "PROTOTYPES": "\n".join(f"void {c.name}({', '.join(['const double *'] * len(c.inputs) + ['double *'] * (len(c.outputs) + 1))});" for c in code),
           "TABLE": ",\n".join(f"    {{{len(c.inputs)}, {len(c.outputs)}, {c.work}, {{{','.join(map(str, pad([int(np.prod(s)) for s in c.inputs], maxin, 0)))}}}, {{{','.join(dims(s) for s in pad(c.outputs, maxout, ()))}}}}}" for c in code),
           "CASES": "\n".join(f"        case {k}: {c.name}({', '.join([f'x[{i}]' for i in range(len(c.inputs))] + [f'y[{i}]' for i in range(len(c.outputs))] + ['w'])}); break;" for k, c in enumerate(code))}

    def fill(text, **more):
        for k, v in {**rep, **more}.items():
            text = text.replace(f"<{k}>", str(v))
        return text

    _write(folder / "source" / f"{name}_mex.c", fill(GATEWAY))
    # ---- class
    if class_folder is None:
        comments = getattr(model, "comments", {})
        lines = [f"\t\t{k} = {_number(v)}\t\t% {comments.get(k, '')}".rstrip(" %") for k, v in model.parameters.items()]
        _write(cls / f"{name}.m", f"classdef {name}\n\tproperties\n" + "\n".join(lines) + "\n\tend\nend\n")
    elif pathlib.Path(class_folder).resolve() != cls.resolve():
        raise ValueError(f"class_folder has to be {cls}")
    for k, (f, text) in enumerate((("get_dXdt", DXDT), ("get_dFdX", DFDX), ("get_dFdP", DFDP)), 1):
        _write(cls / f"{f}.m", fill(text, K=k))
    for k, (f, (_, text)) in enumerate((outputs or {}).items(), 4):
        _write(cls / f"get_{f}.m", fill(OUTPUT, K=k, FUN=f"get_{f}", UPPER=f"GET_{f.upper()}", TEXT=text))
    place, items, at = [], [], 1
    for k, v in model.parameters.items():
        place.append(f"'{k}',[{at} {v.size}]")
        items.append(f"p.{k}(:)")
        at += v.size
    _write(cls / "parameter_vector.m", fill(VECTOR, PLACE=", ...\n\t\t\t".join(place), LIST="; ".join(items), N=at - 1))
    # ---- check and start values
    if states is None:
        states = X0[:, None] + 1e-2 * np.random.default_rng(0).standard_normal((X0.size, 3)) * np.array([0.0, 1.0, 1.0])
    names = list(free)
    F, J, G = model.reference(states, names)
    ref = dict(X=states, F=F, J=J, G=G, names=np.array(names, dtype=object), values=np.array([float(model.parameters[n]) for n in names])[:, None])
    savemat(folder / "start.mat", dict(X0=X0[:, None], T=np.eye(X0.size) if T is None else T, reference=ref, **(extra or {})))
    _write(folder / "check.m", fill(CHECK))
    _write(folder / "build.m", fill(BUILD))
    if build:
        run_matlab(folder, "build; assert(check,'check failed')", matlab)
    return folder


def run_matlab(folder, command, matlab="matlab"):
    r = subprocess.run([matlab, "-batch", f"cd('{pathlib.Path(folder).resolve().as_posix()}'); {command}"], capture_output=True, text=True)
    print(r.stdout[-3000:])
    if r.returncode:
        raise RuntimeError(f"MATLAB: {r.stderr[-2000:]}")
