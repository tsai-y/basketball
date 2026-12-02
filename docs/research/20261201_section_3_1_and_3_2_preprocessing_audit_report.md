# Basketball-51 上游前處理實證總結報告：Section 3.1（原尺寸畫質前處理）＋ Section 3.2（YOLOv8 偵測／追蹤可行性稽核）

> **日期**：2026-12-01  
> **活躍分支**：`research/video-action-baseline`  
> **審計狀態**：Section 3.1 全部兩組正式訓練（`Median+CLAHE`、`CLAHE only`）與 Section 3.2 Step 0／Step 0b／Step 1（32 支固定 `train`、4,909 幀）皆已完成 **Codex 獨立唯讀複查**；**256 / 256 受保護檔案 PASS**；全程 `test_run: false`（未接觸 `test`；Section 3.2 亦未開啟任何 `validation` 影片）。  
> **定位聲明**：本報告評估的是依教授兩頁方法節錄設計之**候選實作**，**不宣稱**已核實為 ACA 原作者之完整前處理，亦**尚未**將 Section 3.2 接入 ACA。

---

## 一、核心總結（給教授與後續研究決策）

> **3.1** 的兩種原尺寸前處理在單 seed ACA 八類驗證中皆降低了最低 Validation CE，但未帶來一致的分類 Accuracy／Macro-F1 改善，且部分弱勢類別退步；**3.2** 的第一個通用預訓練候選（官方 `v8.4.0` `YOLOv8n` ＋ 人物候選專用 `ByteTrack`）在固定 32 支 `train` 上球框訊號過於稀疏（`conf ≥ 0.25` 僅 `1.24%`，且 `41/61` 個出現幀集中於單一影片），未達預定接入門檻。  
> 因此現階段**暫保留「原片直縮」作為共同輸入基準，尚不將 3.1 或本 3.2 候選接入 ACA**。此結論限於單 seed 驗證集與單一預訓練候選，**不構成對所有前處理方法、較大 YOLOv8 或籃球專用偵測器的否定**。

---

## 二、Section 3.1：原尺寸（`320×240`）畫質前處理三方單因子比較

### 2.1 實驗契約（嚴格單因子控制）
- **任務與切分**：ACA 八類無增強（`basketball51_eight_class`、`labelrev1`：`train=7,192`、`validation=1,547`、`seed20261024`、固定均勻 50 幀、原八類 TSCI BN `momentum=0.1`、fresh ImageNet V1 初始化、Adam `lr=1e-4`、`micro=1 / effective=16 / tail=8`、FP32、patience=5、各依最低完整八類 Val CE 選模）。
- **唯一變動**：在原生 `320×240` uint8 BGR 解碼後、既有 `cv2.INTER_AREA` 縮放至 `160×120` 之前，對 `train` 與 `validation` 一致套用確定性 on-the-fly 前處理：
  1. **原片直縮（歷史對照）**：`aca_reconstruction_v2_aca_seed20261024_labelrev1_v1`（plan SHA `9c405ffb…373d`）。
  2. **`Median + CLAHE`（3.1 組合）**：`cv2.medianBlur(ksize=3)` → `BGR→LAB` → 僅 `L` 通道 OpenCV `CLAHE(tileGridSize=(3,3), clipLimit=0.8)` → `LAB→BGR`（隔離套件 `development/aca_preproc_v1/`；plan SHA `dfd8f764…0a60`）。
  3. **`CLAHE only`（移除 Median 消融）**：移除 `medianBlur`，保留相同 `LAB L` `CLAHE(3×3, 0.8)`（隔離套件 `development/aca_preproc_clahe_only_v1/`；plan SHA `69df46ab…80ec`）。

### 2.2 三方驗證結果（Validation `N = 1,547`，各依最低完整八類 Val CE 選模）

| 指標 | 原片直縮（對照）<br>`Ep 7/12` (5,400 upd) | `Median + CLAHE`<br>`Ep 5/10` (4,500 upd) | `CLAHE only`<br>`Ep 5/10` (4,500 upd) |
| :--- | :---: | :---: | :---: |
| **8 類 Val CE ↓（主指標）** | 1.062138 | 1.054843 (-0.0073) | **1.038149** (-0.0240) |
| **8 類 Accuracy ↑** | **61.99%** | 60.83% (-1.16 pp) | 61.34% (-0.65 pp) |
| **8 類 Macro-F1 ↑** | **0.487019** | 0.452824 (-0.0342) | 0.446817 (-0.0402) |
| `ft0` Recall (`N=90`) | 22.22% (20/90) | **23.33%** (21/90) | **11.11%** (10/90) |
| `mp0` Recall (`N=123`) | **19.51%** (24/123) | 5.69% (7/123) | 7.32% (9/123) |
| `3p0` Recall (`N=356`) | 62.08% (221/356) | 85.11% (303/356) | **85.39%** (304/356) |
| 衍生二元 Acc（argmax 映射） | 82.35% | **82.68%** (+0.32 pp) | 82.16% (-0.19 pp) |
| 衍生二元 Miss / Make Recall | 70.81% / **92.94%** | **77.84%** / 87.11% | 77.57% / 86.37% |

### 2.3 關鍵觀察、決策區分與紀錄勘誤
1. **重要區分**：**`CLAHE only` 仍是本輪最低 CE 方案（`1.038149`）**；暫留原片直縮是兼顧準確率、弱勢類別均衡（`ft0`、`mp0`）與流程簡潔的研究決策，不宣稱原片在所有指標均最優，也不重改選模輪次。
2. **歸因邊界**：移除 `Median(3×3)` 後 Macro-F1 仍較原片下降 `-0.0402`，顯示退步不能單獨歸因於 Median 柔化；兩組 3.1 均在第 5 輪觸底後快速過擬合（Ep 10 Val CE 分別升至 `1.3239` 與 `1.4462`）。
3. **執行紀錄勘誤（保留原檔未覆寫）**：
   - `Median + CLAHE` 首 attempt 於 Epoch 6（`cursor=3600, updates=2475`）checkpoint 保存後，標準輸出 `print(..., flush=True)` 發生 `OSError(5, Input/output error)`，隨後以同 `boot_id` 執行 `cli resume`（`attempt_57b8122cbbe6`）無損接續至 10 輪／4,500 updates 自然早停（不稱宿主伺服器重啟）。
   - `CLAHE only` 前置 CPU 驗收報告之 `optimizer_updates=0` 實為「0 ACA 模型訓練更新、0 GPU 更新；另有 4 次微型合成模型 CPU `optimizer.step()`（來自選模邊界測試）」。

---

## 三、Section 3.2：YOLOv8n ＋ 人物專用 ByteTrack 有上限可行性稽核

### 3.1 隔離實作與核實規格（`development/section_3_2_probe_v1/`）
- **權重官方核實（零下載）**：經 GitHub Releases API（`ultralytics/assets` `v8.4.0`）核對，本機 `/home/tsai/Downloads/Yolov11/.yolo_test_runtime/weights/yolov8n.pt`（`6,549,796` bytes，SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`）與官方發布資產逐位元吻合；標準 `yolov8.yaml` 不含節錄文字提及之「頭部自我注意力」。
- **固定範圍**：僅使用既有固定 32 支 `train`（原始標籤 8 類各 4 支；`labelrev1` 有效分布 `2p1=5, 3p1=3`、其餘各 4；合計 **4,909 原生幀**；`0` validation、`0` test）。
- **核心設計（已通過 0 模型合成接線檢查）**：
  - 單次 `DetectionModel` 推論（`eval()`、`no_grad()`、`augment=False`、`LetterBox 640×640` `rect=False`、FP32、`conf=0.10, iou=0.70, max_det=100`），同時保存 `cls=0`（人物候選）與 `cls=32`（球）全部原始框。
  - **類別隔離**：僅將 `cls=0` 送入 `BYTETracker`（每幀含 0 偵測皆 `update()`，全域 ID `clip:seg:tid`）；`cls=32` 保留逐幀原始框不進 tracker。
  - **預扣原子帳本與精確 Forward 計數**：`reserved = completed = 4,909`、`failed_or_uncertain = 0`、唯一 `(clip, frame) = 4,909`；實際模型 `forward()` 為 **`1` 次合成零張量暖機 ＋ `4,909` 次真實影格 ＝ `4,910`**（無隱藏 `AutoBackend.warmup()`）。

### 3.2 固定 32 支 `train`（4,909 幀）A/B 實測結果（無 bbox 真值，不宣稱 mAP）

| 項目 | 全部 32 支 (4,909 幀) | 既有結果可判 `N=18` (2,729 幀) | 既有結果未知 `N=14` (2,180 幀) |
| :--- | :---: | :---: | :---: |
| 人物候選（`cls=0`）影格覆蓋率 | `100.0%`（平均 `25.21` 框／幀） | `100.0%` | `100.0%` |
| 球框出現率 `conf ≥ 0.10`（非 recall） | **`3.28%`**（`161 / 4,909`，174 框） | `3.08%` | `3.53%` |
| **球框出現率 `conf ≥ 0.25`（鎖定 15% 門檻）** | **`1.24%`**（`61 / 4,909`，63 框；**`False`**） | `1.61%` | `0.78%` |
| 追蹤人物框 / 原始人物框（未關聯率） | `43,823 / 123,773`（`64.59%`） | — | — |
| 每片全域人物 ID 數（min / med / max） | `26` / **`70.5`** / `161` | med `66.5` | med `81.5` |
| 切鏡重置觸發次數（涉片數） | **`46`**（`18 / 32` 支） | `18` | `28` |

- **極端集中現象**：`conf ≥ 0.25` 的 61 個球框出現幀僅分布於 **10 / 32 支**影片，其中 **41 / 61（67%）集中於第 19 支**（其餘 31 支合計僅 20 幀）。
- **C / D 狀態與三項勘誤／限制**：
  1. **C / D 維持 `PENDING_HUMAN_REVIEW`**（已產出 32 張 6 幀聯絡表與空白審查表；6 幀不足以完成事件與結果保留驗收，未鎖定 ROI 時不執行 30% 裁切損失判定，**不可稱為「3.2 完整驗收通過」**）。
  2. **`CD_REVIEW_TEMPLATE.md` SHA-256 勘誤**：實檔 SHA-256 為 `51725b9ef798e93a7b38e3081224d7c9a915e207d781bcfef68366425a3fb060`（交付文字曾誤貼，A/B 數值未受影響）。
  3. **`track_lifespan` 定義勘誤**：實為「該 ID 有追蹤輸出的影格數」，非首末跨度或連續追蹤長度（其中 1,115 個 ID 輸出中間有缺口）。
  4. **未來重用備註**：若未來重用 `run_step1.py`，應將「推論完成」與「產物寫入失敗」拆分帳務狀態。

---

## 四、追加診斷實證（2026-12-02，均已通過 Codex 獨立唯讀複查）

### 4.1 Section 3.2 Pilot-64 人工標註診斷（固定 `train` 16 支先前結果可判影片 × 4 固定比例抽幀 `20%/45%/65%/85%`）
- **產物位置**：`outputs/01_current/section_3_2_labelstudio_pilot64_20261201_v1/`（`pilot64_analysis.json`、`PILOT64_ANALYSIS_REPORT.md`；YOLO `.txt` 匯出 64/64 對齊，不含圖片級 `not_visible`/`uncertain` 區分）。
- **人工標註出現率與尺度**：本試點 `rim` 標註出現率 `58/64 (90.6%)`（中位 `16.56 × 20.21 px`）、`ball` `32/64 (50.0%)`（中位 `10.23 × 11.20 px`）、`target_shooter` `26/64 (40.6%)`。
- **`YOLOv8n` 對已標球框與出手者候選表現**：
  - 球框匹配（放寬至 `IoU ≥ 0.01`）：`conf ≥ 0.25` 為 `0/2` 匹配、`conf ≥ 0.10` 為 `0/4` 匹配，**32 個已標球框均未命中（Recall `0.00%`）**；4 個預測皆落於 `clip19` 之 3 幀（其中 3 框 `best_iou = 0.0`，`f123` 無 GT 球框記為 unmatched／FP；誤偵結論限於抽樣已標幀，不直接外推至 Step 1 其餘未標幀）。
  - 出手者候選覆蓋（`IoU ≥ 0.50`）：原始人物框 `19/26`、經 `ByteTrack` 後 `16/26`（量測候選覆蓋，尚未量測自動選對人）。
- **Oracle 人工出手者框裁切空間保留**：放大至 `2.0×` 時 **`25/25` 均未保留至少一半籃框面積**（`23/25` 完全裁掉、`2/25` 局部殘留），`3.0×` 僅 `4/25` 達標；`ball` 於 `2.0×` 為 `11/19` 達半數面積。結果支持暫停純出手者裁切。

### 4.2 方案 1：零 `test` 接觸之片段級隨機切分單因子對照（ACA 8 類 `labelrev1`, `seed20261024`, `split_seed=20261202`）
- **隔離套件與產物**：`development/aca_random_split_option1_v1/`、`outputs/01_current/aca_reconstruction_v2_aca_random_split_opt1_seed20261024_labelrev1_v1/`（`test` 影片開啟 0、訓練與評估均未使用 `test`；僅 CPU 驗收讀取 manifest `test` ID 核對零交集與拒收；47 個 plan 鎖定檔與 256 保護檔全數吻合；註記 `split_policy.py` 開頭註解 `42 場` 筆誤，實際名單與統計皆為 `43` 場）。
- **選模對照（最低 8 類 Val CE）**：原場次分組（35/8 場、共享 0 場，`Ep 7/12`）Val CE `1.062138`、8 類 Acc `61.99%`、Macro-F1 `0.487019`、衍生二元 `82.35%`；方案 1 片段隨機（43/43 場全共享、雙向互換 1,280 支、兩組 validation 僅 267/1,547 支重疊，`Ep 6/11`）Val CE **`0.939005`**（`-0.1231`）、8 類 Acc **`65.03%`**（`+3.04 pp`；Ep 11 曲線最高 `66.90%` / Macro-F1 `0.5815`）、Macro-F1 `0.485461`（`-0.0016`）、另一衍生二元指標 `83.65%`（`+1.30 pp`）。
- **混淆矩陣拆解與結論**：原場次分組 `mp1 (N=91)` 有 `0/91` 判為任何 `mp` 類、卻有 `86/91 (94.5%)` 衍生判為 Make（方案 1 亦為 `2/91` `mp`、`78/91` Make），顯示 `mp1` 掉分主因為投籃類型辨識。綜合支持**維持嚴格跨場次分組（70:15:15）、全畫面、八類主任務**，下一個正式實驗鎖定為 **`Swin3D-T` 八類單頭基準**，再視混淆矩陣與匯報時程接續評估 4×2 雙頭分解（Exp 9）與 `Swin3D-T` 3.1 前處理對照（Exp 7）。
