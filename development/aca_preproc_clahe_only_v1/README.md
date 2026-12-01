# `aca_preproc_clahe_only_v1` — Section 3.1 Single-Factor Ablation (`clahe_only`)

Isolated ablation package testing **native `320×240` LAB-L CLAHE (`3×3, clipLimit=0.8`)**
with **`cv2.medianBlur` removed**, applied identically to both `train` and `validation`
before `cv2.INTER_AREA` resize (`160×120`) on ACA 8-class (`labelrev1`, `seed20261024`,
original TSCI BN `momentum=0.1`, fresh ImageNet V1 init).

Zero modification to protected files or to the completed `aca_preproc_v1` (`median_clahe`) package.
