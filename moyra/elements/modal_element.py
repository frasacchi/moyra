from functools import cache
from moyra.elements.mass_matrix import MassMatrix
from moyra.frames.homogenous_frame import HomogenousFrame
from moyra.frames.reference_frame import ReferenceFrame
from moyra.helper_funcs import Wedge
import sympy as sym
from sympy.abc import t
from .base_element import BaseElement
from sympy.physics.mechanics import msubs,dot
from collections.abc import Iterable

class ModalElement(BaseElement):
    """Linear modal body: diagonal generalised mass and stiffness on the modal coordinates ``q_f``.

    ``S_g`` (3 x len(q_f), optional) and ``grav_vec`` (gravity vector) add the weight of the flexible body: ``S_g`` holds the
    mass-weighted displacement of every mode, ``int phi_k dm`` (see :meth:`mass_weighted_modes`), so that the displacement of
    the mode shapes does the work ``grav_vec . S_g q_f``.  The weight of the undeformed body is constant and left out.
    """
    def __init__(self,q,frame,q_f,M_trace,K_trace,simplify=True, name="default", S_g=None, grav_vec=None):

        self._frame = frame
        self._q_f = sym.Matrix(q_f) if isinstance(q_f,Iterable) else sym.Matrix([q_f])
        self._M_trace = M_trace
        self._K_trace = K_trace
        if (S_g is None) != (grav_vec is None):
            raise ValueError('S_g and grav_vec must be given together')
        self._S_g = None if S_g is None else sym.Matrix(S_g)
        self._grav_vec = None if grav_vec is None else sym.Matrix(grav_vec)
        if S_g is not None and self._S_g.shape != (3,len(self._q_f)):
            raise ValueError(f'S_g must have shape {(3,len(self._q_f))}, got {self._S_g.shape}')

        if isinstance(frame,HomogenousFrame):
            q = q
        else:
            raise ValueError('Invlaid Transform type')

        super(ModalElement, self).__init__(q,name)
        self._simplify = simplify
    
    q_f = property(lambda self: self._q_f)
    frame = property(lambda self: self._frame)
    M_trace = property(lambda self: self._M_trace)
    K_trace = property(lambda self: self._K_trace)
    simplify = property(lambda self: self._simplify)

    @property
    @cache
    def ke(self):
        # calculate the K.E
        T = sym.Rational(1,2)*self.qd.T*self.M*self.qd
        return T[0]
    
    @property
    @cache
    def pe(self):
        return self.elastic_pe + self.grav_pe

    @property
    @cache
    def elastic_pe(self):
        U = sym.Rational(1,2)*self.q_f.T*sym.diag(*self.K_trace)*self.q_f
        return U[0]
    
    @property
    @cache
    def grav_pe(self):
        if self._S_g is None:
            return sym.Integer(0)
        return -(self._grav_vec.T*self._S_g*self.q_f)[0]

    @staticmethod
    def mass_weighted_modes(masses,phi_t,phi_r=None,offsets=None):
        """``S_g = sum_n m_n (phi_t[n] + phi_r[n] x offset_n)`` of lumped nodal masses (e.g. CONM2 entries).

        ``masses`` (Nn,), ``phi_t``/``phi_r`` (Nn, 3, Nm) modal translations/rotations of the nodes, ``offsets`` (Nn, 3) centre of
        mass relative to the node; all in the axes of the gravity vector.  With a full mass matrix the equivalent is
        ``T.T @ M_gg @ Phi``, ``T`` being the three rigid-body translations.
        """
        import numpy as np
        phi = np.asarray(phi_t,dtype=float)
        if offsets is not None:
            phi = phi + np.cross(np.asarray(phi_r,dtype=float),np.asarray(offsets,dtype=float)[:,:,None],axis=1)
        return np.einsum('n,nik->ik',np.asarray(masses,dtype=float),phi)

    @property
    def rdf(self):
        return sym.Integer(0)

    @property
    @cache
    def M(self):
        """Diagonal generalised mass: ``M_trace[k]`` sits on the position, *in the full coordinate list* ``q``, of the
        modal coordinate ``q_f[k]`` (``q_f`` may be any subset of ``q``, e.g. one wing's modes).  Modal coordinates
        that are not part of ``q`` carry no kinetic energy here, as before."""
        q_list = list(self.q)
        M = sym.zeros(len(q_list))
        for k, coord in enumerate(self.q_f):
            if coord in q_list:
                i = q_list.index(coord)
                M[i, i] = self.M_trace[k]
        return M

    def _trigsimp(self,expr):
        return sym.trigsimp(sym.powsimp(sym.cancel(sym.expand(expr))))



            
