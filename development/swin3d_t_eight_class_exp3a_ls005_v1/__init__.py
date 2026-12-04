"""Isolated Exp 3A: Pure single-factor Label Smoothing (eps=0.05) on promoted Swin3D-T 8-class + Section 3.1 baseline.

Train backward uses F.cross_entropy(..., label_smoothing=0.05); validation and epoch selection strictly
use unsmoothed standard 8-class CE (label_smoothing=0.0) for apples-to-apples comparison.
"""
