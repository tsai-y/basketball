"""Isolated Exp 7: Single-factor Section 3.1 (Median3 + LAB L CLAHE 3x3 0.8) on Swin3D-T 8-class baseline.

Exact 1:1 comparison against completed `swin3d_t_eight_class_spatial_seed20261024_labelrev1_v1`.
Applies deterministic native-320x240 Median3 + LAB L CLAHE BEFORE INTER_AREA resize (120x160)
and BEFORE train-only spatial augmentation (`clip_flip_color_light_v2`) consistently on both train & validation.
"""
