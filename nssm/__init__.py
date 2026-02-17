"""
Neural State-Space Models with Meta-Learning

Implementation based on:
"Meta-Learning for Physically-Constrained Neural System Identification"
Chakrabarty et al., Neurocomputing 2025
"""

from .models.nssm import NSSM_IO, NSSM_State
from .models.encoder import Encoder
from .models.decoder import StateDecoder, OutputDecoder
from .models.state_transition import StateTransition
from .models.constraints import PolytopicConstraint, CurlFreeConstraint
from .meta_learning.maml import MAML
from .meta_learning.anil import ANIL
from .estimation.ekf import ExtendedKalmanFilter
from .losses import NSSMLoss

__version__ = "0.1.0"
__all__ = [
    "NSSM_IO",
    "NSSM_State",
    "Encoder",
    "StateDecoder",
    "OutputDecoder",
    "StateTransition",
    "PolytopicConstraint",
    "CurlFreeConstraint",
    "MAML",
    "ANIL",
    "ExtendedKalmanFilter",
    "NSSMLoss",
]
