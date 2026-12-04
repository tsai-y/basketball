"""Isolated Exp 3B: Two-step optimizer ladder on promoted Swin3D-T 8-class + Section 3.1 baseline (seed20261024):
  - Arm 1 (`adam_cosine`):  Pure single-factor Adam + step-level Cosine LR decay (1e-4 -> 1e-6 over 12 epochs, clamped)
  - Arm 2 (`adamw_cosine`): Single-factor AdamW (wd=1e-2 with Transformer no_decay on LN/bias/pos_bias) + same Cosine LR.
"""
