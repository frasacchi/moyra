from .model_parameters import ModelParameters, ModelMatrix, ModelSymbol,ModelMatrixSymbol, ModelVector, ModelVectorSymbol, ModelExpr, ModelValue, VarVector, VarElement, OctaveZero
from .dynamic_model_parameters import DynamicModelParameters
from .helper_funcs import linearise_matrix, extract_eigen_value_data, Vee, Vee4, Wedge, Wedge4, partial_wrt_t, trigsimp
from .symbolic_model import SymbolicModel
from .numeric_model import NumericModel

from . import frames as frames
from . import elements as elements
from . import forces as forces
from . import intrinsic as intrinsic

# monkey patch lambdify to use common sub expression reduction
from sympy.utilities.lambdify import _EvaluatorPrinter
from .lambdify_extension import make_doprint
if not hasattr(_EvaluatorPrinter, "_orig_doprint"):  # keep sympy's own printer (code that needs it can restore it); patch once
    _EvaluatorPrinter._orig_doprint = _EvaluatorPrinter.doprint
    _EvaluatorPrinter.doprint = make_doprint(_EvaluatorPrinter._orig_doprint)
