# Basketball-51 投籃進球二元分類：目前進度與研究路線總覽

> 最後更新：2026-12-09（**Exp 7A 跨架構系統比較與異質 50:50 融合大幅突破（待 Codex 唯讀複查）**：純 3D CNN `R(2+1)D-18`（原生 `240×320`＋Section 3.1＋`LS=0.05`＋37 層凍結 BN 統計量、`s24`）單模達 Val CE **`0.6078`**、8 類 Acc **`82.29%`**、Macro-F1 **`0.7697`**、衍生二元 **`94.89%`**、Make AUC **`0.9810`**；與 `Swin3D-T s24` 做無調參 50:50 機率平均融合更一舉達 Val CE **`0.5452`**、8 類 Acc **`84.36%`**、Macro-F1 **`0.7954`**、衍生二元 **`94.57%`**、Make AUC **`0.9822`**，於完整 8 場大幅超越同質雙模型 `Swin s24+s25` 集成之 `0.6340 / 79.38% / 0.7390`）
> 對應活躍分支：`research/video-action-baseline`（舊 `origin/codex/*` 實驗分支已全數打上 `archive/codex/*` tag 封存，GitHub 僅維持 `main` 與單一活躍研究分支）

## 1. 任務定義與評估原則

- **任務**：Basketball-51 單片段（50 幀、`120×160` RGB）直接二元分類（`Miss` vs `Make`）。
- **評估與選模**：於 8 場未見比賽組成的驗證集（1,547 clips；`Miss=740`、`Make=807`）進行評估，統一以**最低 validation Cross-Entropy (CE)** 作為選模準則與 early stopping 指標。
- **評估揭露與限制**：
  - 下表皆為**反覆用於選模與研究決策之有限 validation 證據**；近期所有實驗皆未接觸 `test` split（`test_run: false`）。
  - 本專案早期已有歷史 `test` 接觸紀錄，因此既有 `test` 不宜宣稱為從未使用的獨立最終測試。
  - **兩組 random seed 共享同一份資料而非兩份獨立資料**；其平均僅為描述性摘要，不代表統計顯著，亦尚未宣稱達成目標泛化或 90% 準確率。
  - 表中 ECE 均為以正類 Make 機率 $P(\text{Make})$ 等寬切分 10 區間的校準誤差（Make-probability 10-bin ECE），非最高類別信心 ECE。

---

## 2. 近期正式驗證結果（Validation, N = 1,547）

| 模型／實驗組 | Seed | Best Epoch / Total | Val CE ↓ | Accuracy | Macro-F1 | Miss Recall | Make Recall | 備註／結論 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `MixNet-I3D` (50-frame binary, 49 BN3d frozen) | `20261024` | 3 / 8 | 0.440891 | 80.16% | 0.8003 | 75.54% | 84.39% | 較早過擬合、FP32 `microbatch=1` 峰值顯存 9.58 GB reserved，**已關閉此線** |
| `ACA Temporal50`（時間增強基準） | `20261024` | 7 / 12 | 0.417718 | 81.64% | 0.8159 | 79.86% | 83.27% | ROC-AUC `0.8992`、Brier `0.1322`、ECE `0.0549` |
| `ACA Spatial + Temporal50`（加空間增強） | `20261024` | 10 / 15 | 0.409121 | 80.87% | 0.8050 | 70.14% | 90.71% | CE 改善、ROC-AUC `0.9074`，但 Miss recall 明顯下降、Brier/ECE 變差、8 場 4 升 4 降 |
| `ACA Temporal50`（時間增強基準） | `20261025` | 5 / 10 | 0.385870 | 82.48% | 0.8246 | 82.84% | 82.16% | ROC-AUC `0.9116`、Brier `0.1237`、ECE `0.0508` |
| `ACA Spatial + Temporal50`（加空間增強） | `20261025` | 7 / 12 | 0.374929 | 82.93% | 0.8293 | 84.59% | 81.41% | CE、Acc、F1 同步改善且雙類 recall 平衡；Exp 1 補算 ROC-AUC `0.9167`、AP `0.9207`、Brier `0.1199`、ECE `0.0462` |
| `Swin3D-T Temporal50`（修正版＋K400，無空間增強） | `20261024` | 5 / 10 | 0.411293 | 84.62% | 0.8455 | 81.89% | 87.11% | ROC-AUC `0.9181`（+0.0189）、Brier `0.1189`、ECE `0.0732`；6/8 場 AUC 改善 |
| `Swin3D-T Temporal50`（修正版＋K400，無空間增強） | `20261025` | 3 / 8 | 0.397231 | 84.29% | 0.8416 | 78.51% | 89.59% | ROC-AUC `0.9231`（+0.0115）、Brier `0.1204`、ECE `0.0717`；6/8 場 AUC 改善 |
| **`Swin3D-T Spatial + Temporal50`（單因子＋空間增強）** | `20261024` | 6 / 11 | 0.355902 | 85.07% | 0.8506 | **85.95%** | 84.26% | 整體 CE `-0.0554`、ROC-AUC **`0.9389`**、Brier `0.1066`、ECE `0.0722`；7/8 場 CE/AUC 改善，但 Make recall `-2.85 pp`、8 場 Acc 3 升 1 平 4 降 |
| **`Swin3D-T Spatial + Temporal50`（單因子＋空間增強）** | `20261025` | 3 / 8 | **0.342713** | 85.84% | 0.8576 | 81.76% | 89.59% | **主線最佳**：CE `-0.0545`、ROC-AUC `0.9308`、Brier **`0.1054`**、ECE **`0.0392`**；8/8 場 CE 改善、7/8 場 Acc 改善 |
| *探索性：`Swin3D-T Spatial + AdamW (wd=1e-2)`* | `20261024` | 6 / 11 | 0.385291 | 86.36% | 0.8623 | 80.27% | **91.95%** | Acc/F1 提升（`+20` 支）、ECE `0.0635`，但 CE `+0.0294`、AUC `0.9319`（`-0.0070`）、Miss recall 退步、8 場 4 升 4 降；**尚未取代主線基準** |
| *探索性：`Swin3D-T Spatial + 224×224 (INTER_AREA)`* | `20261024` | 5 / 10 | 0.358751 | **86.94%** | **0.8686** | 82.43% | 91.08% | Acc/F1 創單輪新高、Brier(`0.1041`) 偏低（淨 `+29` 支 = `ft1 +59`、`ft0 -24`、運動戰 `-6`；8 場 CE 3 降改善 5 升惡化）、ECE `0.0627`，但 CE `+0.0028`、AUC `0.9385` 未優於原規格，`ft0` 降至 `33.33%`；**保留為探索候選、未取代主線** |
| *探索性：`Swin3D-T Spatial + Gated Temporal Attention`* | `20261024` | 6 / 11 | 0.351489 | 85.91% | 0.8578 | 79.86% | 91.45% | 整體指標皆小幅優於 `s24` 基底（CE `-0.0044`、ROC-AUC **`0.9394`**／AP **`0.9430`** 新高、Brier **`0.1033`** 新低、ECE `0.0571` 仍高於 `s25` 之 `0.0392`）；惟淨 `+13` 支為 `ft1 +47` / `ft0 -21` / 運動戰 `-13`、MissR 與 `ft0`（`36.67%`）退步，群體平均權重偏重末段 token `[20..24]` 且分布仍分散（有效位置 `21.35/25`）；**保留平均池化主線，列為可做 `s25` 確認之有限候選** |
| *描述性兩 seed 平均（ACA Temporal50）* | *2 seeds* | — | *0.401794* | *82.06%* | *0.8203* | *81.35%* | *82.71%* | *Mean AUC `0.9054` / Brier `0.1279` / ECE `0.0528`* |
| *描述性兩 seed 平均（ACA Spatial + Temporal50）* | *2 seeds* | — | *0.392025* | *81.90%* | *0.8171* | *77.36%* | *86.06%* | *Mean AUC `0.9121` / Brier `0.1263` / ECE `0.0590`；CE 跨 seed 一致改善、Acc/F1 方向分歧* |
| *描述性兩 seed 平均（Swin3D-T Temporal50）* | *2 seeds* | — | *0.404262* | *84.45%* | *0.8436* | *80.20%* | *88.35%* | *Mean AUC `0.9206` / Brier `0.1196` / ECE `0.0725`* |
| ***描述性兩 seed 平均（Swin3D-T Spatial + Temporal50）*** | ***2 seeds*** | — | ***0.349307*** | ***85.46%*** | ***0.8541*** | ***83.85%*** | ***86.93%*** | ***Mean AUC `0.9349` / Brier `0.1060` / ECE `0.0557`（兩 seed 整體彙總指標皆改善；類別與場次仍有取捨，平均 ECE 仍略高於 ACA）*** |

> 空間增強設定（`clip_flip_color_light_v2`）：整段 clip 一致性隨機水平翻轉（`p=0.5`）與亮度／對比／飽和度微調（`[0.95, 1.05]`）。

---

## 3. Stage B 成果：含動態位置索引修正的 Swin3D-T（已完成對稱 4×2 雙種子驗證）

為進行影片預訓練骨幹的**系統比較**（同時改變架構、Kinetics-400 預訓練來源、LayerNorm／StochasticDepth，非純骨幹消融），已完成全部工程關卡與七組正式訓練（對稱 4×2 主線四組＋3 組 1-seed 探索實驗：`AdamW(wd=1e-2)`、`224×224` 整幀 `INTER_AREA`、`Gated Temporal Attention Pooling`，全數保存逐片 logits 並以 ties-aware 公式重算 ROC-AUC／AP／Brier／Make-prob ECE）：

1. **動態位置索引修正（`development/swin3d_t_binary50_v1/`）**：保留原 `relative_position_bias_table`、`relative_position_index` 與全部鍵名，於空間視窗縮小時依實際 `(t, h, w)` 座標選取對應行列（修正 `(8, 4, 5)` 下原版截取 `24,980 / 25,600` 錯位；完整 `(8, 7, 7)` 視窗輸出與 173 組梯度與原版逐值一致），`120×160` 單模型 FP32 峰值顯存為 **`3.39 GiB` allocated / `4.36 GiB` reserved**。
2. **雙 seed 系統比較（`Swin3D-T Temporal50` vs `ACA Temporal50`）**：在關閉空間增強、固定 `Adam(lr=1e-4, wd=0)` 的 1:1 條件下，`Swin3D-T` 兩組 seed 皆優於 ACA（`84.62%` / `84.29%` vs `81.64%` / `82.48%`，平均 **`+2.39 pp`**；兩 seed 皆在 6/8 場提升 ROC-AUC），但第 3–5 輪後出現明顯後期過擬合（Train CE 降、Val CE 升），平均 Make-prob ECE 為 `0.0725`。
3. **雙 seed 單因子空間增強消融（`Swin3D-T + clip_flip_color_light_v2`, `seed20261024` & `seed20261025`）**：僅加入已驗證之空間增強，**兩個 seed 的整體彙總指標（CE、Accuracy、Macro-F1、ROC-AUC、Brier、Make-prob ECE）皆改善**——描述性平均 **Val CE `0.349307`（`-0.0550` vs Swin Temp50 / `-0.0525` vs ACA）、Accuracy `85.46%`（`+3.39 pp` vs ACA）、Macro-F1 `0.8541`、ROC-AUC `0.9349`、Brier `0.1060`、Make-prob ECE `0.0557`**；惟類別與場次仍有取捨（`s24` Make recall `-2.85 pp`、8 場 Acc 3 升 1 平 4 降），且平均 Make-prob ECE 仍略高於 `ACA Temporal50`（`0.0528`）、跨種子校準波動明顯（`0.0722` vs `0.0392`）。

---

## 4. 上游前處理實證（2026-11-28 ～ 2026-12-01，依教授兩頁方法節錄）

為檢驗「未先做原尺寸前處理是否低估 ACA」與「YOLOv8 追蹤可行性」，在嚴格不動既有受保護檔案（256/256 PASS）與不接觸 `test` 的前提下，拆成兩階段獨立驗證（詳見 `docs/research/20261201_section_3_1_and_3_2_preprocessing_audit_report.md`）：

1. **Section 3.1（原尺寸 `320×240` 畫質前處理，ACA 八類無增強、`labelrev1`、`seed20261024`，Validation `N=1,547`）**：
   - **原片直縮（歷史對照，Ep 7/12）**：Val CE `1.062138` ｜ 8 類 Acc **`61.99%`** ｜ Macro-F1 **`0.487019`**（`ft0: 20/90`、`mp0: 24/123`）
   - **`Median(3×3) + LAB L CLAHE(3×3, 0.8)`（Ep 5/10）**：Val CE `1.054843` ｜ 8 類 Acc `60.83%` ｜ Macro-F1 `0.452824`（`ft0: 21/90`、`mp0: 7/123`）
   - **`CLAHE only`（移除 Median，Ep 5/10）**：Val CE **`1.038149`** ｜ 8 類 Acc `61.34%` ｜ Macro-F1 `0.446817`（`ft0: 10/90`、`mp0: 9/123`）
   - **結論**：兩種原尺寸前處理均降低了最低 Val CE（`CLAHE only` 為本輪 CE 最低），但未同步改善 8 類 Accuracy 與 Macro-F1 且部分弱勢類別退步；**暫保留「原片直縮」作為共同基準，不擴大跑第二 seed**（不否定所有前處理方法）。
2. **Section 3.2（`YOLOv8n + 人物候選專用 ByteTrack` 有上限可行性稽核，固定 32 支 `train` / `4,909` 原生幀、`0` validation／test）**：
   - 採用經官方 `v8.4.0` GitHub Release SHA-256 核實之本機 `yolov8n.pt`，實測 `1` 次合成暖機 ＋ `4,909` 次真實推論（預扣原子帳本 `4,909/4,909/0`）。
   - **Stage A/B 實測**：人物候選覆蓋率 `100.0%`（每片中位全域人物 ID `70.5`，切鏡重置 `46` 次）；但球（`cls=32`）偵測框出現率於 `conf ≥ 0.10` 僅 **`3.28%`**（`161/4,909`）、於鎖定門檻 `conf ≥ 0.25` 僅 **`1.24%`**（`61/4,909`，集中於 `10/32` 支、其中 `41/61` 在第 19 支），**未達 15% 探索門檻**。
   - **Stage C/D 狀態**：維持 **`PENDING_HUMAN_REVIEW`**（已產出 32 張 6 幀審查圖與空白審查表；尚未完成人工審查、未鎖定 ROI 規則）。
   - **結論**：**本預訓練候選（`YOLOv8n + ByteTrack`）暫不接入 ACA**。
3. **Section 3.2 Pilot-64 人工標註診斷（固定 `train` 16 支先前結果可判影片 × 4 個固定比例抽幀 `20%/45%/65%/85%` = 64 張原生 `320×240` PNG；Codex 唯讀複查通過）**：
   - 本試點標註出現率：`rim` `58/64 (90.6%, med 16.56×20.21 px)`、`ball` `32/64 (50.0%, med 10.23×11.20 px)`、`target_shooter` `26/64 (40.6%)`（YOLO `.txt` 匯出不含圖片級 `not_visible`/`uncertain` 區分）。
   - `YOLOv8n` 對 32 個已標球框於 `conf ≥ 0.25`（0/2）與 `conf ≥ 0.10`（0/4）均為 **`0 / 32` 零命中（即使放寬至 `IoU ≥ 0.01`）**；人物候選對 `target_shooter (N=26)` 之 `IoU ≥ 0.5` 覆蓋為原始 `19/26`、追蹤後 `16/26`。
   - **Oracle 人工出手者框裁切**：放大至 `2.0×` 時 **`25/25` 均未保留至少一半籃框面積**（`23/25` 完全裁掉、`2/25` 局部殘留），`3.0×` 亦僅 `4/25` 達標；支持暫停純出手者裁切。
4. **方案 1：零 `test` 片段隨機切分單因子對照（ACA 8 類 `labelrev1`, `seed20261024`, `split_seed=20261202`；Codex 唯讀複查通過）**：
   - 嚴格鎖定原 `train + validation`（8,739 支，`test` 影片開啟 0、僅 CPU 驗收讀 manifest ID 做零交集與拒收測試），保持完全相同 `7,192 / 1,547` 逐類數量與原始像素張量 SHA，將 35/8 場嚴格分組改為 43/43 場全數共享（雙向互換 1,280 支，兩組 validation 僅 267/1,547 支重疊）。
   - 依最低八類 Val CE 選模：**8 類 Val CE `1.062138 → 0.939005`（`-0.1231`）、8 類 Acc `61.99% → 65.03%`（`+3.04 pp`；Ep 11 最高 `66.90%` / Macro-F1 `0.5815`）、8 類 Macro-F1 `0.487019 → 0.485461`（`-0.0016`）**；另一衍生二元指標 `82.35% → 83.65%`（`+1.30 pp`）。
   - **混淆矩陣關鍵拆解**：原場次分組 `mp1`（`N=91`）有 `0/91` 被判為任何 `mp` 類，但 **`86/91 (94.5%)`** 衍生判定為 Make（方案 1 亦為 `2/91` `mp`、`78/91` Make）——掉分主因為投籃類型（區域）辨識而非命中判定。

---

## 5. 八類主線進展：`Swin3D-T` 八類單頭 vs 教授版 Section 3.1（2×2 雙種子成對確認，2026-12-03）

詳見完整報告：[20261203_swin3d_t_eight_class_and_preproc31_paired_report.md](research/20261203_swin3d_t_eight_class_and_preproc31_paired_report.md)。全部 4 組均維持嚴格 70:15:15 跨場次分組、`labelrev1`、8 場未見比賽（`N=1,547`）、最低完整 8 類 Val CE 選模、`test_run: false`、獨立 `post_eval` 重算誤差 `< 1.4×10⁻⁹` 且 8×8 混淆矩陣吻合：

| 模型／實驗組（`120×160`, `Temporal50+Spatial`） | Seed | Best Ep | 8 類 Val CE ↓ | 8 類 Acc ↑ | 8 類 Macro-F1 ↑ | `ft0`/`mp0`/`mp1` Recall | 衍生二元 Acc | 二元 ROC-AUC ↑ | 二元 Brier ↓ | Make ECE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Swin3D-T` 八類原片 (`raw`) | `20261024` | 4 / 9 | `0.861576` | `68.52%` | `0.5477` | `25.6% / 15.4% / 11.0%` | `86.75%` | `0.9428` | `0.0972` | `0.0512` |
| **`Swin3D-T` 八類＋3.1 (`preproc31`)** | `20261024` | 6 / 11 | **`0.803021`** | **`71.49%`** | **`0.6064`** | **`46.7% / 27.6% / 11.0%`** | **`87.33%`** | **`0.9467`** | **`0.0955`** | `0.0512` |
| `Swin3D-T` 八類原片 (`raw`) | `20261025` | 3 / 8 | `0.867527` | `68.33%` | `0.5390` | `30.0% / 13.8% / 2.2%` | **`87.52%`** | `0.9409` | `0.0956` | **`0.0292`** |
| **`Swin3D-T` 八類＋3.1 (`preproc31`)** | `20261025` | 5 / 10 | **`0.809838`** | **`70.65%`** | **`0.5799`** | **`38.9% / 17.9% / 6.6%`** | `86.62%` | **`0.9469`** | **`0.0952`** | `0.0427` |
| *描述性兩 seed 平均（原片）* | *2 seeds* | — | *`0.864551`* | *`68.42%`* | *`0.5433`* | — | *`87.14%`* | *`0.9419`* | *`0.0964`* | *`0.0402`* |
| ***描述性兩 seed 平均（＋3.1）*** | ***2 seeds*** | — | ***`0.806430` (`-0.0581`)*** | ***`71.07%` (`+2.65 pp`)*** | ***`0.5932` (`+0.0498`)*** | ***`mp0`/`ft0` 均升、`mp1` 一平一升*** | *`86.97%`* | ***`0.9468` (`+0.0050`)*** | ***`0.0954`*** | *`0.0469`* |

- **晉級與瓶頸診斷（已通過 Codex 唯讀複查）**：Section 3.1 在兩個種子與 16 個 seed×場次觀察中的 13 個穩定降低八類 CE 與提升 Macro-F1（`v113` CE 兩次均略退），且 Make 機率總和 ROC-AUC 兩 seed 均升（`s24 +0.00388`、`s25 +0.00603`；衍生二元 argmax Acc 與 ECE 在 `s25` 略有取捨）。依八類 validation 準則（獨立 `test` 仍未知），**正式晉升為八類共同基底**；跨種子 `mp0/mp1` 拆解顯示命中判定已達 `83.5%–93.5%`，主要殘餘瓶頸為 `mp` 投籃區域辨識（3.1 基底之 4 類類型 CE 為 `0.4863` / `0.5030`），且在固定 `lr=1e-4` 下觀察到後期 Val CE 反彈。

- **Exp 9（條件分解雙頭 $p(t\mid x)p(m\mid t,x)$，`seed20261024`，等容量 `27,856,622` 參數）**：在晉級基底上測得 `Ep 5/10` Val CE `0.879550`（`+0.0765`，其中 4 類類型 CE `0.4863 → 0.5608` 佔 97% 退步）、8 類 Acc `68.97%`、Macro-F1 `0.5333`、`mp` 區域命中 `10/214`，未達預先登錄晉級門檻（不進 `s25`）；**維持單頭八類＋3.1 為共同基底**。
- **Exp 3A & Exp 3B（Loss／優化器排程單因子對照，`seed20261024`，詳見 [20261204_swin3d_t_eight_class_exp3a_exp3b_optimizer_report.md](research/20261204_swin3d_t_eight_class_exp3a_exp3b_optimizer_report.md)）**：
  - **Exp 3A (`Adam + Label Smoothing ε=0.05`)**：`Ep 6/11` 未平滑 Val CE `0.844041`（`+0.0410`，4 類 CE `0.5312`）、8 類 Acc `70.07%`、Macro-F1 `0.5930`、Make AUC `0.9431`、ECE **`0.0362`** → `advance_to_seed20261025 = False`。
  - **Exp 3B-1 (`Adam + 純 Cosine LR`, `wd=0`)**：`Ep 5/10` Val CE `0.874716`（`+0.0717`，4 類 CE `0.5569`）、8 類 Acc `70.72%`、Macro-F1 `0.5701`、Make AUC `0.9457`、Brier **`0.0950`**、ECE `0.0489`（逐場 CE 3/8）→ `advance_to_seed20261025 = False`。
  - **Exp 3B-2 (`AdamW wd=1e-2 no_decay + Cosine LR`)**：`Ep 3/8` Val CE `0.884963`（`+0.0819`，4 類 CE `0.5430`）、8 類 Acc `68.00%`、Macro-F1 `0.5656`、Make AUC `0.9319`、Brier `0.1038`、ECE `0.0445`（逐場 CE 1/8）→ `advance_to_seed20261025 = False`。
  - **實證與機制假說**：實測上，兩組 Cosine 在第 6–10 輪的訓練 CE 降得更低（`0.55 → 0.24`），但跨 8 場未見比賽的 validation CE 較差；機制假說為在 35 場訓練賽微調 27.86M 參數模型時，提早降 LR 可能加劇對訓練場次的貼合（待後續架構對照進一步觀察）。Exp 3A 本 seed 的 Make 10-bin ECE 降至 `0.0362`，惟 Brier 略升（`0.0955 → 0.0965`）且未平滑八類 CE 退步。
- **Exp 4（Stage 4 輸出端池化前零初始化殘差 `LSTA + TSCI`，`seed20261024`，`28,711,931` 參數，詳見 [20261204_swin3d_t_eight_class_exp4_stage4_aca_report.md](research/20261204_swin3d_t_eight_class_exp4_stage4_aca_report.md)）**：
  - `Ep 6/11` 八類 Val CE `0.857237`（`+0.0542`，4 類 CE `0.4863 → 0.5688`）、8 類 Acc `69.42%`、Macro-F1 `0.5697`、`mp` 區域命中 `27/214`（逐場 8 類 CE 3/8、F1 2/8）→ `advance_to_seed20261025 = False`。
  - **跨任務指標分歧**：同一模型條件結果 CE 降至 **`0.2884`**（`-0.0282`）；相較同 seed 基底，依八類 CE 選出的第 6 輪模型在 `s24` validation 上之衍生 Make 排序與 Brier 改善（Make ROC-AUC **`0.9515`**、AP **`0.9559`**、Brier **`0.0897`**、ECE **`0.0413`**），惟 `mp` 區域命中下降（衍生命中率 `91.6%`），空間解析度影響將由 Exp 5A 驗證。
- **Exp 5A（整幀 `224×224 INTER_AREA`＋Section 3.1，`seed20261024`，詳見 [20261205_swin3d_t_eight_class_exp5a_224_report.md](research/20261205_swin3d_t_eight_class_exp5a_224_report.md)）**：
  - **官方選模（Ep 4/9，最低未校準八類 CE）**：Val CE `0.813279`（`+0.0103`）、8 類 Acc `71.17%`、Macro-F1 `0.5841`、`mp` 區域命中 `40/214` → `advance_to_seed20261025 = False`；惟同輪條件結果 CE 降至 **`0.2763`**，衍生二元大幅躍升（Acc **`88.30%`**、Make ROC-AUC **`0.9593`** 6/8 場勝、AP **`0.9611`**、Brier **`0.0843`** 6/8 場勝）。
  - **關鍵事後唯讀診斷（不改變官方選模）**：Ep 9 達 **`74.01%` 8 類 Acc、`0.6738` Macro-F1、`97/214` `mp` 區域命中**，惟平均 logit 範數膨脹至 `12.92`（基底 `9.66`）且未校準 CE 為 `0.8984`；全八場共同擬合 `T=1.8881` 對應樣本內 CE `0.7195`，LOGO-8 各折分別擬合（`T∈[1.6276, 1.9451]`）之留出場次 CE 為 **`0.7386`**（校準後冠軍基底為 `0.7709`），支持過度自信是未校準 CE 上升的一項解釋。
- **Exp 5A-2A（整幀 `224×224 INTER_AREA`＋Section 3.1＋訓練 `Label Smoothing ε=0.05`，雙種子成對確認並獲 Codex 同意晉升，詳見 [20261206_swin3d_t_eight_class_exp5a2_224_ls005_paired_report.md](research/20261206_swin3d_t_eight_class_exp5a2_224_ls005_paired_report.md)）**：
  - **`seed20261024`（Ep 9/14，未平滑選模）**：Val CE **`0.751244`**（`-0.0518`）、4 類 CE `0.4662`、8 類 Acc **`76.92%`**（`+5.43 pp`）、Macro-F1 **`0.7067`**（`+0.1003`）、`mp` 區域命中 **`112/214`**（`mp0 69 / mp1 37`）、衍生二元 Acc **`89.46%`**、Make AUC **`0.9570`**、Brier **`0.0805`**（8/8 場勝）、ECE **`0.0423`** → 規則 1 & 2 通過。
  - **`seed20261025`（Ep 5/10，未平滑選模）**：Val CE **`0.809644`**（`-0.0002`）、4 類 CE `0.4945`、8 類 Acc **`72.20%`**（`+1.55 pp`）、Macro-F1 **`0.6196`**（`+0.0397`）、`mp` 區域命中 **`72/214`**（`mp0 49 / mp1 17`）、衍生二元 Acc **`87.33%`**、Make AUC `0.9460`、Brier `0.0957`、ECE `0.0519` → 規則 1 & 2 通過（`dual_seed_confirmed = True`）。
  - **描述性兩 seed 平均**：Val CE **`0.780444`**（`-0.0260`）、4 類 CE `0.4803`（`-0.0144`）、8 類 Acc **`74.56%`**（`+3.49 pp`）、Macro-F1 **`0.6632`**（`+0.0700`，13/16 seed×場次改善）、`mp` 區域命中 **`92/214`**（`2.42×`）、衍生二元 Acc **`88.40%`**（`+1.42 pp`）、Make AUC **`0.9515`**、Brier **`0.0881`**；**正式晉升為後續八類比較之共同基底**（獨立 `test` 表現仍未知）。
- **Exp 5B（新冠軍基底＋零初始化 2×2 空間保留殘差頭，`seed20261024`，`27,887,342` 參數，詳見 [20261206_swin3d_t_eight_class_exp5b_spatial_pool_report.md](research/20261206_swin3d_t_eight_class_exp5b_spatial_pool_report.md)）**：
  - `Ep 6/11` 未平滑 Val CE `0.767632`（`+0.0164`）、4 類 CE `0.4963`、條件結果 CE `0.2713`、8 類 Acc `74.08%`、Macro-F1 `0.6247`、`mp` 區域命中 `65/214`（空間支路輸出範數壓過全域支路 `5.14×`；逐場 8 類 CE 4/8、F1 1/8；衍生 Make AUC `0.9580`、ECE `0.0245`）→ `advance_to_seed20261025 = False`，維持標準全域平均池化單頭冠軍基底。
- **Exp 5C（原生 `240×320` 零縮放 4:3＋Section 3.1＋`LS=0.05`，雙種子成對確認並獲 Codex 唯讀複查正式晉升，詳見 [20261207_swin3d_t_eight_class_exp5c_native240x320_paired_report.md](research/20261207_swin3d_t_eight_class_exp5c_native240x320_paired_report.md)）**：
  - **`seed20261024`（Ep 12/17，未平滑選模）**：Val CE **`0.691696`**（`-0.0595` vs `224×224`；6/8 場勝）、4 類 CE **`0.4478`**、條件結果 CE **`0.2439`**、8 類 Acc **`79.31%`**（`+2.39 pp`）、Macro-F1 **`0.7301`**（`+0.0234`）、`mp` 區域命中 `92/214`（`mp0 56 / mp1 30`）、衍生二元 Acc **`91.92%`**、Make ROC-AUC **`0.9651`**、Brier **`0.0647`**（7/8 場勝）、ECE **`0.0314`** → 規則 1 & 2 通過。
  - **`seed20261025`（Ep 8/13，未平滑選模）**：Val CE **`0.733040`**（`-0.0766` vs `224×224`；6/8 場勝）、4 類 CE **`0.4753`**、條件結果 CE **`0.2577`**、8 類 Acc **`75.95%`**（`+3.75 pp`）、Macro-F1 **`0.7061`**（`+0.0864`，8/8 類 F1 全升）、`mp` 區域命中 **`116/214`**（`mp0 69 / mp1 37`，`+44`）、衍生二元 Acc **`90.11%`**（`+2.78 pp`）、Make ROC-AUC **`0.9618`**、Brier **`0.0745`**（7/8 場勝）、ECE **`0.0324`** → 規則 1 & 2 通過（`dual_seed_confirmed = True`）。
  - **描述性兩 seed 平均**：Val CE **`0.712368`**（`-0.0681`；12/16 勝）、4 類 CE **`0.4615`**（`-0.0188`）、條件結果 CE **`0.2508`**（`-0.0493`）、8 類 Acc **`77.63%`**（`+3.07 pp`；12/16 勝）、Macro-F1 **`0.7181`**（`+0.0549`；12/16 勝）、`mp` 區域命中 **`104.0/214`**（`+12.0`）、衍生二元 Acc **`91.01%`**（`+2.62 pp`；**13 勝 3 平 0 敗**）、Make ROC-AUC **`0.9635`**（12/16 勝）、Make AP **`0.9639`**、Brier **`0.0696`**（14/16 勝）、Make ECE **`0.0319`**；**已正式晉升為新一代八類共同基底**（獨立 `test` 仍未接觸；晉升不依賴排除 `v113`；另純 CPU 唯讀 `s24+s25` 雙種子機率平均集成達 CE **`0.6340`**、8 類 Acc `79.38%`、Macro-F1 **`0.7390`**、衍生二元 `92.05%`、Make AUC **`0.9712`**、Brier **`0.0611`**、ECE **`0.0188`**）。
- **Exp 6A（Exp 5C 冠軍基底＋零初始化 Gated Temporal Attention Pooling，`seed20261024`，`28,053,614` 參數，詳見 [20261207_swin3d_t_eight_class_exp6a_tattn_report.md](research/20261207_swin3d_t_eight_class_exp6a_tattn_report.md)）**：
  - `Ep 6/11` 未平滑 Val CE **`0.681111`**（`-0.0106`，惟主要來自 `v113` 單場 `-0.2704`，其餘七場 CE 反自 `0.5428` 升至 `0.5733`）、4 類 CE `0.4328`、條件結果 CE `0.2484`、8 類 Acc `77.25%`（`-2.06 pp`）、Macro-F1 `0.6915`（`-0.0386`，1/8 場勝）、`mp` 區域命中 `81/214`（`mp0 60 / mp1 18`）、Make AUC `0.9648`、ECE **`0.0196`**（時間注意力平均有效長度 `22.96/25`，略偏重中後段 token `[12..19]`）→ `advance_to_seed20261025 = False`，維持標準平均池化 `Exp 5C` 冠軍基底。
- **Exp 7A（跨架構系統比較與異質 50:50 融合：`R(2+1)D-18` 純 3D CNN，原生 `240×320`＋Section 3.1＋`LS=0.05`＋37 層凍結 BN 統計量，雙種子跨架構確認完成，詳見 [20261209_r2plus1d_18_eight_class_exp7a_report.md](research/20261209_r2plus1d_18_eight_class_exp7a_report.md) 與 [20261210_r2plus1d_18_eight_class_exp7a_paired_report.md](research/20261210_r2plus1d_18_eight_class_exp7a_paired_report.md)）**：
  - **`seed20261024`（Ep 17/22，9,900 updates，111 個 BN 統計張量逐位元不變）**：單模 Val CE **`0.607788`**（`-0.0839` vs `Swin s24`；7/8 場勝）、4 類 CE `0.4385`、條件結果 CE `0.1692`、8 類 Acc **`82.29%`**、Macro-F1 **`0.7697`**、`mp` 區域 `109/214`、衍生二元 **`94.89%`**、Make AUC **`0.9810`**、Brier `0.0434`、ECE `0.0229`；**50:50 異質融合（`Swin s24 + R(2+1)D s24`）** Val CE **`0.545177`**（`-0.0888` vs 雙 Swin `0.634025`；7/8 場勝）、8 類 Acc **`84.36%`**（`+4.98 pp`）、Macro-F1 **`0.7954`**（`+0.0564`）、Make AUC `0.9822`、ECE `0.0247` → **A／B 皆通過**。
  - **`seed20261025`（Ep 16/21，9,450 updates，best 與 final 共 111 個 BN 統計張量逐位元不變）**：單模 Val CE **`0.691172`**（`-0.0419` vs `Swin s25` `0.733040`；5/8 場勝）、4 類 CE `0.4610`、條件結果 CE `0.2302`、8 類 Acc **`77.50%`**、Macro-F1 **`0.7146`**（`+0.0085` vs `0.7061`）、`mp` 區域 `111/214`、衍生二元 `91.66%`、Make AUC `0.9705`、Brier `0.0642`、ECE `0.0481`；**50:50 異質融合（`Swin s25 + R(2+1)D s25`）** Val CE **`0.615206`**（`-0.0188` vs 雙 Swin `0.634025`；門檻 `< 0.634025`）、8 類 Acc `79.38%`（與雙 Swin 持平，`61/61`）、Macro-F1 **`0.7403`**（`+0.0013` vs `0.7390`；門檻 `≥ 0.7390`）、`mp` 區域 `115/214`、衍生二元 `91.98%`、Make AUC `0.9753`、Brier `0.0582`、ECE `0.0343`（`4/8` 場 CE 勝，主由 `v113` 貢獻）→ **A／B 皆通過**（雙種子確認完成；結論限定於兩訓練種子與同一組 8 場 validation，獨立 `test` 零接觸）。

---

## 6. 目前決策與下一步計畫

1. **新一代八類共同基底已正式鎖定（雙種子確認＋Codex 複查通過）**：`Swin3D-T` 八類單頭＋Section 3.1＋**原生 `240×320` 零縮放 4:3**＋訓練 `Label Smoothing ε=0.05`（未平滑八類 CE 選模、`Temporal50 + aug240x320`、`Adam(1e-4, wd=0)`、`70:15:15` 跨場次分組、`labelrev1`、零 `test` 接觸）。
2. **下一階段方向**：
   - **人工盲評診斷**：先由判讀者 A 完成固定 24 支 `train` 之 `2p/mp/3p` 盲評（先看 224 並鎖定封存，再看原尺寸補記，維持 `PENDING_SECOND_REVIEW` 待獨立判讀者 B 補完解盲）。
   - **專題系統端**：以新冠軍模型建構畢業專題實驗（一）第 15 週口試系統雛形（目標實例區域／分割視覺化＋圖文教學回看介面）。
3. **已結案／關閉／延後路線**：Exp 9、Exp 3A、Exp 3B、Exp 4、Exp 5A（裸 `224`）、Exp 5B（2×2 空間保留殘差頭）、Exp 6A（零初始化 Gated Temporal Attention）均已完成單因子實證並歸檔；取消全資料 8:1:1 隨機重切（Exp 2）與雙 3D 蒸餾／SpinalNet（Exp 6）；延後 Exp 8；純 `MixNet-I3D`、ACA 3.1 與預訓練 `YOLOv8n + ByteTrack` 直接接入 ACA 均維持關閉／暫緩。

---

## 6. 主要目錄導覽

- `development/adjudicated_input_v1/`、`development/aca_eight_class_data_v1/`：資料裁決清單、50 幀載入與基礎檢查。
- `development/aca_binary_v1/`、`development/aca_temporal_v1/`、`development/aca_temporal_pair_v1/`：ACA 二元基準與時間增強（`seed20261024` / `seed20261025`）。
- `development/mixnet_binary50_v1/`、`development/mixnet_binary50_formal_v1/`：MixNet-I3D 50 幀二元封裝與正式訓練腳本（已結案）。
- `development/aca_spatial_v1/`、`development/aca_spatial_pair_v1/`：ACA 空間增強（`clip_flip_color_light_v2`）與雙 seed 正式訓練／readiness 腳本。
- `development/swin3d_t_binary50_v1/`、`development/swin3d_t_binary50_formal_v1/`、`development/swin3d_t_binary50_pair_v1/`、`development/swin3d_t_binary50_spatial_v1/`、`development/swin3d_t_binary50_spatial_pair_v1/`、`development/swin3d_t_binary50_spatial_adamw_v1/`、`development/swin3d_t_binary50_spatial_224_v1/`、`development/swin3d_t_binary50_spatial_tattn_v1/`：含動態位置索引修正的 Swin3D-T 隔離套件、雙 seed 主線、雙 seed 空間增強與三組探索性單因子入口（`AdamW`、`224×224`、`Gated Temporal Attention`）。
- `development/aca_preproc_v1/`、`development/aca_preproc_clahe_only_v1/`：Section 3.1 原尺寸（`320×240`）畫質前處理隔離套件（`Median+CLAHE` 與 `CLAHE only` 單因子對照）。
- `development/section_3_2_probe_v1/`：Section 3.2 固定 32 支 `train` 有上限 `YOLOv8n + 人物候選專用 ByteTrack` 可行性稽核隔離套件。
- `docs/research/`：各階段工程規格、研究筆記與歷史審計紀錄。
- `outputs/` 與 `development/*/artifacts/`：訓練產物、checkpoint 與預訓練權重（皆由 `.gitignore` 排除，不上傳 GitHub）。
