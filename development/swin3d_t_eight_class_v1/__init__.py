"""Isolated Priority-1 formal package: Swin3D-T 8-class single-head baseline (Game-Grouped 70:15:15, labelrev1).

Uses audited dynamic relative position index Swin3D-T (locked Kinetics-400 weights),
Temporal50 + clip_flip_color_light_v2 spatial augmentation on train, fixed uniform 50-frame
raw 120x160 on validation, lowest full 8-class validation CE selection, and zero test access.
"""
