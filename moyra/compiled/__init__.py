"""Compiled models: the right-hand sides of moyra traced with JAX, with exact derivatives, for Python and as C code for MATLAB.

* :mod:`.multibody`  -- a :class:`~moyra.multibody.system.MultibodySystem` (rigid bodies, exact beams, joints) as JAX functions
* :mod:`.wing`       -- an :class:`~moyra.multibody.aero.AeroelasticSystem` as JAX functions
* :mod:`.ccode`      -- C code of a traced function, without any library
* :mod:`.matlab`     -- run-ready MATLAB class folder: the C code as MEX file, state derivative, exact Jacobians, parameters

JAX is an optional dependency of this package only, and neither JAX nor Python is needed to use an exported folder.
"""
import jax

jax.config.update("jax_enable_x64", True)
