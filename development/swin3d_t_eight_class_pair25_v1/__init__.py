"""Paired 2nd-seed (seed20261025) confirmation for Swin3D-T 8-class single-head: Raw vs Section 3.1 Median3+CLAHE.

Exact 1:1 paired comparison on Game-Grouped 70:15:15 (`labelrev1`, zero test access):
  - Arm `raw`: Swin3D-T 8-class single-head + Temporal50 + Spatial (`seed=20261025`, `head_seed=20264025`, `mode="bypass"`)
  - Arm `preproc31`: identical model/init/seed/sampling/aug + native-320x240 Median3 + LAB L CLAHE 3x3 0.8 (`mode="median_clahe"`)
"""
