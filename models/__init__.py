"""The two live neighbor-selection policy models.

NeighborSelectionPPORLlib is the binary edge-selection head ((N,N,2) logits);
DynamicKNNPPORLlib is the cutoff-pointer head ((N,N) logits -> per-ego pointer).
Dormant variants (ppo_centralized, beta_dist) were retired to git history
(tag pre-cleanup-20261206).
"""
from models.ppo import NeighborSelectionPPORLlib
from models.ppo_dynamic_k_nn import DynamicKNNPPORLlib

__all__ = [
    "NeighborSelectionPPORLlib",
    "DynamicKNNPPORLlib",
]
