"""Strain-integrated node frames of an intrinsic-modal body (numpy port of FENIAX).

Given the modal forces ``q2`` the local curvature/strain at every node follows from the strain modes,
``X3 = psi2l . q2`` (6 x Nn, ``[strain; curvature]``).  The rotation of each node frame is obtained by
marching along the load path with exponential-map updates (FENIAX ``postprocess.integrate_strainsCab`` /
``functions.H0``), starting from the base rotation ``Rab0``; positions use ``H1`` (``integrate_strains``)::

    Cab_k  = Cab_{k-1} C0ab_{k-1}^T C0ab_k  H0(|kappa_k ds_k|, kappa_k ds_k)
    r_k    = r_{k-1} + Cab_{k-1} C0ab_{k-1}^T C0ab_k  H1(.., ds_k) (strain_k + e1)

Each update is a rotation matrix (Rodrigues), so the node frames stay exactly orthonormal -- this is the
"exact tip triad" used by hinge/joint residuals, as opposed to the linearised ``I + [phi]x``.
"""

import numpy as np


def tilde(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def H0(theta, psi):
    """Rodrigues exponential map of the rotation vector ``psi`` (``theta = |psi|``)."""
    if abs(theta) <= 1e-9:
        return np.eye(3)
    T = tilde(psi)
    return np.eye(3) + np.sin(theta) / theta * T + (1.0 - np.cos(theta)) / theta**2 * (T @ T)


def H1(theta, psi, ds):
    """Position integral kernel (FENIAX ``functions.H1``)."""
    if abs(theta) <= 1e-9:
        return ds * np.eye(3)
    T = tilde(psi)
    return ds * (
        np.eye(3) + (1.0 - np.cos(theta)) / theta**2 * T + (theta - np.sin(theta)) / theta**3 * (T @ T)
    )


def quaternion_rotation(q):
    """Rotation matrix of a unit quaternion (scalar first), FENIAX convention."""
    l0, l1, l2, l3 = q
    return np.array(
        [
            [l0**2 + l1**2 - l2**2 - l3**2, -2 * l0 * l3 + 2 * l1 * l2, 2 * l0 * l2 + 2 * l1 * l3],
            [2 * l0 * l3 + 2 * l1 * l2, l0**2 - l1**2 + l2**2 - l3**2, -2 * l0 * l1 + 2 * l2 * l3],
            [-2 * l0 * l2 + 2 * l1 * l3, 2 * l0 * l1 + 2 * l2 * l3, l0**2 - l1**2 - l2**2 + l3**2],
        ]
    )


class StrainChain:
    """Node rotations/positions from ``q2`` for an intrinsic body (single or multi-component load path).

    Parameters
    ----------
    psi2l : (Nm, 6, Nn)
        Strain modes (local frames).
    X_xdelta : (Nn,)
        Arc-length increments (``ds`` of the segment ending at each node).
    C0ab : (3, 3, Nn)
        Undeformed local-to-global node rotations.
    component_nodes, component_father : lists
        Node lists per component (first component starts at node 0) and father component (or ``None``).
    """

    def __init__(self, psi2l, X_xdelta, C0ab, component_nodes=None, component_father=None):
        self.psi2l = np.asarray(psi2l, dtype=float)
        self.ds = np.asarray(X_xdelta, dtype=float)
        self.C0ab = np.asarray(C0ab, dtype=float)
        self.num_nodes = self.C0ab.shape[2]
        if component_nodes is None:
            component_nodes = [list(range(self.num_nodes))]
        self.component_nodes = [list(map(int, c)) for c in component_nodes]
        self.component_father = list(component_father) if component_father is not None else [None] * len(self.component_nodes)

    def strains(self, q2):
        return np.tensordot(self.psi2l, np.asarray(q2, dtype=float), axes=(0, 0))  # (6, Nn)

    def _march(self, q2, Rab0, ra0, positions):
        X3 = self.strains(q2)
        C0 = self.C0ab
        Cab = np.zeros((3, 3, self.num_nodes))
        ra = np.zeros((3, self.num_nodes))
        Cab[:, :, 0] = Rab0
        ra[:, 0] = ra0
        for ic, nodes in enumerate(self.component_nodes):
            if ic == 0:
                chain, Cprev, rprev, C0prev = nodes[1:], Rab0, np.asarray(ra0, float), C0[:, :, 0]
            else:
                fa = self.component_father[ic]
                node_father = 0 if fa is None else self.component_nodes[fa][-1]
                chain, Cprev, rprev, C0prev = nodes, Cab[:, :, node_father], ra[:, node_father], C0[:, :, node_father]
            for k in chain:
                ds = self.ds[k]
                kappa = X3[3:, k]
                ipsi = kappa * ds
                ith = np.linalg.norm(ipsi)
                step = Cprev @ C0prev.T @ C0[:, :, k]
                Cnew = step @ H0(ith, ipsi)
                if positions:
                    rnew = rprev + step @ (H1(ith, ipsi, ds) @ (X3[:3, k] + np.array([1.0, 0.0, 0.0])))
                    ra[:, k] = rnew
                    rprev = rnew
                Cab[:, :, k] = Cnew
                Cprev, C0prev = Cnew, C0[:, :, k]
        return (Cab, ra) if positions else Cab

    def rotations(self, q2, Rab0=None):
        """Node rotations ``Cab`` (3, 3, Nn); ``Rab0`` = base rotation (default identity, clamped base)."""
        Rab0 = np.eye(3) if Rab0 is None else np.asarray(Rab0, dtype=float)
        return self._march(q2, Rab0, np.zeros(3), positions=False)

    def rotations_positions(self, q2, Rab0=None, ra0=None):
        Rab0 = np.eye(3) if Rab0 is None else np.asarray(Rab0, dtype=float)
        ra0 = np.zeros(3) if ra0 is None else ra0
        return self._march(q2, Rab0, ra0, positions=True)
