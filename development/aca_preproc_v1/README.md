# `aca_preproc_v1` — Section 3.1 Native-Resolution (`320×240`) Preprocessing

Isolated, deterministic on-the-fly implementation of Section 3.1 preprocessing
(Median Filter + CLAHE) applied to native `320×240` `uint8` BGR frames **before**
any spatial resize (`160×120`) or model input, identically across `train` and
`validation` (`test` strictly forbidden).

## Candidate Pipeline (`mode="median_clahe"`)
1. Decode authorized original `320×240` `uint8` BGR frame (`VideoScope` / `FoundationScope`).
2. `cv2.medianBlur(bgr, ksize=3)` — *assumption: `ksize=3`, per-channel OpenCV `BORDER_REPLICATE`*.
3. `BGR → LAB` (`cv2.COLOR_BGR2LAB`), apply `cv2.createCLAHE(clipLimit=0.8, tileGridSize=(3, 3))`
   to the `L` channel only, then `LAB → BGR` (`cv2.COLOR_LAB2BGR`) — *assumption: OpenCV uint8 LAB `L`
   and OpenCV `clipLimit=0.8` scale (not equivalent to MATLAB/skimage normalized `[0,1]` scale)*.
4. Convert `BGR → RGB`, apply existing `cv2.INTER_AREA` resize to `(160, 120)` and ImageNet normalization.

Explicit `mode="bypass"` reproduces historical `decode_uniform50` + `normalize_rgb` bit-for-bit
(`clipLimit <= 0` is rejected and never used as bypass).
