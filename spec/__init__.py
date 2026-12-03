"""SPEC: budgeted evidence delivery ranked by the retriever's own trajectory.

The package is self-contained (numpy + scipy). It covers
  * the joint trajectory query q_J and the SPEC-J / SPEC-C selectors (``spec.selectors``),
  * the first-fit token-budget packing rule (``spec.packing``),
  * complete-support coverage CS@B, the deliverable ceiling and the late-gold AUC (``spec.metrics``),
  * McNemar / Holm / question-clustered bootstrap (``spec.stats``),
  * loaders for the released frozen pools and reader outputs (``spec.io``),
  * an optional Qwen3-Reranker scorer for new trajectories (``spec.scoring``; needs torch + transformers).
"""
from .packing import pack, unit_tokens
from .selectors import SELECTORS, joint_query, order, spec_c, spec_j

__all__ = ["SELECTORS", "joint_query", "order", "pack", "spec_c", "spec_j", "unit_tokens"]
__version__ = "1.0.0"
