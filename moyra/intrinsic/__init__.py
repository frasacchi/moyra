"""Intrinsic-modal flexible bodies with rigid bodies attached through hinges (quasi-velocity form)."""

from .body import IntrinsicModalBody
from .attachment import HingedRigidBody, ad_matrix
from .model import QuasiVelocityModel
from .chain import StrainChain

__all__ = ["IntrinsicModalBody", "HingedRigidBody", "QuasiVelocityModel", "ad_matrix", "StrainChain"]
