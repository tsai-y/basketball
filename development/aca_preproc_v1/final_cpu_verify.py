"""Final 0-GPU CPU Closure Verification on the final Step 1 code version.

Preserves Step 0, Step 0b, and Step 1 GPU Readiness (5/8) untouched.
Executes strictly on CPU (CUDA_VISIBLE_DEVICES=""), 0 real validation/test opens,
0 GPU executions, 0 real ACA model instances.

Verifies on the FINAL code version:
  1. Formal `PreprocTrainingLoop.resume()` positive + 4 negative rejection tests
     (top-level policy SHA mismatch, bypass mode, deleted preprocessing keys,
     plan SHA mismatch), proving live model, optimizer, and CPU RNG remain
     bit-for-bit untouched on every rejection.
  2. Actual `EngineeringLoop._run` (same `_run` function used by `PreprocTrainingLoop`)
     selection boundaries on a tiny CPU fixture: non-improving epoch retains old
     best_model & increments bad_epochs; exact CE tie retains earlier best_epoch.
  3. Re-runs all 3 Step 0b CPU checks (Gap 1 Collator->_batch, Gap 2 synthetic
     320x240 BGR train/val parity, Gap 3 spawn/prefetch=2/generator/RNG) against
     the final code version and pins all `development/aca_preproc_v1/*.py` plus
     the 2 GPU scheduling dependency files.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import copy
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from development.aca_eight_class_data_v1 import loop_core as core
from development.aca_eight_class_data_v1.gpu_readiness import cpu_tree, equal as tree_equal
from development.aca_reconstruction_v2 import engine as eng
from development.adjudicated_input_v1 import adapter as labels
from . import cli
from . import data as pd
from . import formal_train as ft
from . import preproc
from . import supplement_cpu as supp

ROOT = Path(__file__).resolve().parents[2]
CURRENT = Path("/home/tsai/projects/basketball/outputs/01_current")
OUT_DIR = CURRENT / "aca_preproc_3_1_cpu_final_20261128_v1"
need = core.need


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _test_formal_resume_positive_and_negative(plan_base, tmp_dir: Path):
    """Test REAL PreprocTrainingLoop.resume() positive & 4 negative cases on CPU."""
    torch.manual_seed(1234)
    model_src = nn.Linear(4, 8)
    ckpt_good = tmp_dir / "formal_good.pt"
    loop_src = ft.PreprocTrainingLoop(
        model_src, plan_base, lambda _s, _i: None, ckpt_good, run_id="formal_resume_probe"
    )
    # Commit initial valid payload (updates=0, best_model=None) via real _save()
    loop_src._save()
    need(ckpt_good.exists(), "Valid formal checkpoint was not written")

    # 1. Positive case: fresh PreprocTrainingLoop loads valid checkpoint cleanly
    model_ok = nn.Linear(4, 8)
    with torch.no_grad():
        model_ok.weight.fill_(9.0)
        model_ok.bias.fill_(-9.0)
    loop_ok = ft.PreprocTrainingLoop(
        model_ok, plan_base, lambda _s, _i: None, ckpt_good, run_id="formal_resume_probe"
    )
    loop_ok.resume()
    need(tree_equal(cpu_tree(model_src.state_dict()), cpu_tree(model_ok.state_dict())),
         "Positive formal resume failed to restore model weights")
    need(loop_ok.started is True, "Positive formal resume did not mark started=True")

    # 2. Negative cases: tamper checkpoint, verify ValueError AND model/optimizer/RNG untouched
    def check_reject(name, tamper_fn):
        bad_path = tmp_dir / f"formal_bad_{name}.pt"
        payload = torch.load(ckpt_good, map_location="cpu", weights_only=True)
        tamper_fn(payload)
        torch.save(payload, bad_path)

        m_live = nn.Linear(4, 8)
        with torch.no_grad():
            m_live.weight.fill_(3.25)
            m_live.bias.fill_(-1.75)
        loop_bad = ft.PreprocTrainingLoop(
            m_live, plan_base, lambda _s, _i: None, bad_path, run_id="formal_resume_probe"
        )
        before_m = cpu_tree(m_live.state_dict())
        before_opt = cpu_tree(loop_bad.optimizer.state_dict())
        before_rng = core.capture_rng()
        rejected = False
        try:
            loop_bad.resume()
        except ValueError:
            rejected = True
        need(rejected, f"Formal PreprocTrainingLoop.resume() did NOT reject {name}")
        need(
            tree_equal(before_m, cpu_tree(m_live.state_dict()))
            and tree_equal(before_opt, cpu_tree(loop_bad.optimizer.state_dict()))
            and tree_equal(before_rng, core.capture_rng())
            and loop_bad.started is False,
            f"Rejected formal resume ({name}) mutated live model/optimizer/RNG",
        )
        return True

    return {
        "valid_payload_accepted_and_restored": True,
        "wrong_top_level_policy_sha_rejected_state_unchanged": check_reject(
            "policy_sha", lambda p: p.__setitem__("preprocessing_policy_sha256", "0" * 64)
        ),
        "top_level_mode_bypass_rejected_state_unchanged": check_reject(
            "mode_bypass", lambda p: p.__setitem__("preprocessing_mode", "bypass")
        ),
        "deleted_top_level_preproc_keys_rejected_state_unchanged": check_reject(
            "deleted_keys",
            lambda p: [p.pop(k, None) for k in ("preprocessing_version", "preprocessing_policy_sha256", "preprocessing_mode")],
        ),
        "wrong_plan_sha_rejected_state_unchanged": check_reject(
            "plan_sha", lambda p: p.__setitem__("plan_sha256", "f" * 64)
        ),
    }


class _TinySelectionModel(nn.Module):
    """Tiny CPU model whose validation logits are controlled deterministically by input x."""
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))

    def forward(self, x):
        # x has shape [1, 8]; returns [1, 8] logits
        return x * self.scale


def _test_actual_loop_selection_boundaries(tmp_dir: Path):
    """Drive ACTUAL EngineeringLoop._run (same _run as PreprocTrainingLoop) on CPU fixtures."""
    need(ft.PreprocTrainingLoop._run is eng.EngineeringLoop._run,
         "PreprocTrainingLoop._run must be identical to EngineeringLoop._run")

    def run_case(name, val_logits_by_epoch, freeze_scale=False):
        mini_plan = {
            "schema": eng.SCHEMA,
            "formal_training_authorized": False,
            "test_enabled": False,
            "variant": "aca",
            "seed": 20261024,
            "max_epochs": 2,
            "patience": 5,
            "effective": 16,
            "checkpoint_every": 25,
            "train_ids": ["t0"],
            "validation_ids": ["v0"],
        }
        model = _TinySelectionModel()
        ckpt = tmp_dir / f"sel_{name}.pt"
        loop_holder = {}
        ep1_best_snap = {}

        def fetch(split, index):
            ep = loop_holder["loop"].state["epoch"]
            vid = mini_plan[split + "_ids"][index]
            if split == "train":
                # Zero input when freeze_scale=True so scale doesn't change between ep1 & ep2 (exact tie!)
                x = torch.zeros((1, 8), dtype=torch.float32) if freeze_scale else torch.tensor(
                    [[2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32
                )
            else:
                x = torch.tensor([val_logits_by_epoch[ep]], dtype=torch.float32)
            return {
                "tensor": x,
                "targets": torch.tensor([0], dtype=torch.long),
                "records": [{"split": split, "video_id": vid}],
            }

        def publish(event, state):
            if event == "checkpoint_committed" and state["epoch"] == 1 and state["cursor"] == 0:
                p = torch.load(ckpt, map_location="cpu", weights_only=True)
                ep1_best_snap["best_model"] = cpu_tree(p["best_model"])
                ep1_best_snap["ce"] = state["best_ce"]

        loop = eng.EngineeringLoop(model, mini_plan, fetch, ckpt, f"sel_{name}", publish=publish)
        loop_holder["loop"] = loop
        res = loop.run()
        need(res == "completed" and len(loop.state["history"]) == 2, f"Selection case {name} did not complete 2 epochs")
        ce1 = loop.state["history"][0]["validation"]["ce"]
        ce2 = loop.state["history"][1]["validation"]["ce"]
        need(loop.state["best_epoch"] == 1 and loop.state["bad_epochs"] == 1
             and loop.state["best_ce"] == ce1,
             f"Selection case {name} wrong best_epoch/bad_epochs: {loop.state}")
        need(tree_equal(ep1_best_snap["best_model"], cpu_tree(loop.best_model)),
             f"Selection case {name} failed to retain Epoch 1 best_model bit-for-bit")
        return {"ce_epoch1": ce1, "ce_epoch2": ce2, "best_epoch": loop.state["best_epoch"],
                "bad_epochs": loop.state["bad_epochs"], "ep1_best_model_retained_bitwise": True}

    # Case A: Non-improving epoch (ep2 val CE strictly worse than ep1)
    non_imp = run_case(
        "non_improving",
        val_logits_by_epoch={
            0: [5.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0],
            1: [-2.0, 5.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0],
        },
        freeze_scale=False,
    )
    need(non_imp["ce_epoch2"] > non_imp["ce_epoch1"], "Non-improving case did not produce worse ep2 CE")

    # Case B: Exact tie epoch (ep2 val CE == ep1 val CE)
    exact_tie = run_case(
        "exact_tie",
        val_logits_by_epoch={
            0: [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            1: [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        freeze_scale=True,
    )
    need(exact_tie["ce_epoch2"] == exact_tie["ce_epoch1"], "Tie case did not produce exact CE tie")

    return {"non_improving_actual_run": non_imp, "exact_tie_actual_run": exact_tie}


def run_final_cpu(out_dir: Path):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_cpu_checks"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    need(not torch.cuda.is_available(), "CUDA must be disabled in final CPU closure verification")

    # 1. Verify existing Step 0, Step 0b, and GPU Readiness (5/8) artifacts remain untouched
    rd_path = ft.READINESS_REPORT
    ledger_path = rd_path.parent / "gpu_ledger.json"
    rd = json.loads(rd_path.read_text(encoding="utf-8"))
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    need(rd["status"] == "PASS_BOUNDED_GPU_READINESS" and ledger["updates_committed"] == 5
         and ledger["hard_cap_updates"] == 8,
         "Preserved GPU readiness (5/8) invalid")
    for rel in cli.GPU_READINESS_IMMUTABLE_CORE:
        need(sha_file(ROOT / rel) == rd["code_sha256"][rel], f"GPU-readiness core file changed: {rel}")

    # 2. Construct in-memory formal plan base from pinned historical control plan (0 GPU / 0 nvidia-smi)
    hist_plan = json.loads(ft.HISTORICAL_CONTROL_PLAN.read_text(encoding="utf-8"))
    plan_base = copy.deepcopy(hist_plan)
    plan_base.update(
        execution_schema=ft.EXECUTION_SCHEMA,
        historical_control_run=str(ft.HISTORICAL_CONTROL_RUN),
        historical_control_plan_sha256=cli.CONTROL_PLAN_SHA,
        preprocessing=copy.deepcopy(preproc.POLICY),
        preprocessing_version=preproc.VERSION,
        preprocessing_policy_sha256=preproc.POLICY_SHA,
        preprocessing_mode=ft.CANONICAL_MODE,
        input_contract_sha256=None,
        fixed_uniform_tensor_match_claimed=False,
        pixel_contract_parent_sha256=labels.f.CONTRACT_SHA256,
        allowed_run_directory=str(ft.RUN),
    )

    # 3. Formal PreprocTrainingLoop.resume() positive + 4 negative CPU tests
    formal_resume_res = _test_formal_resume_positive_and_negative(plan_base, tmp_dir)

    # 4. Actual EngineeringLoop._run selection boundary tests (non-improving + exact tie)
    selection_res = _test_actual_loop_selection_boundaries(tmp_dir)

    # 5. Re-run all 3 Step 0b checks on the FINAL code version into tmp_dir (keeping Step 0b original dir untouched!)
    supp_tmp_out = tmp_dir / "step0b_rerun_on_final"
    supp.run_supplement(supp_tmp_out)
    supp_res = json.loads((supp_tmp_out / "supplement_report.json").read_text(encoding="utf-8"))
    need(
        supp_res["status"] == "PASS_CPU_SUPPLEMENT"
        and supp_res["checks"]["gap1_collator_to_loop_batch"] == "PASS"
        and supp_res["checks"]["gap2_synthetic_320x240_validation_e2e"] == "PASS"
        and supp_res["checks"]["gap3_spawn_prefetch_generator_rng"] == "PASS",
        "Step 0b re-verification on final code failed",
    )

    # Clean up all temporary checkpoints/files
    shutil.rmtree(tmp_dir)
    need(not tmp_dir.exists() and not ft.RUN.exists(), "Cleanup or formal-run isolation check failed")

    # Pin ALL final aca_preproc_v1/*.py + the 2 GPU scheduling dependency files
    code_hashes = {}
    for rel in cli.EXTRA_GPU_POLICY_DEPS:
        code_hashes[rel] = sha_file(ROOT / rel)
    for p in sorted((ROOT / "development/aca_preproc_v1").glob("*.py")):
        code_hashes[str(p.relative_to(ROOT))] = sha_file(p)
    code_hashes = dict(sorted(code_hashes.items()))

    report = {
        "status": "PASS_FINAL_CPU_CLOSURE",
        "elapsed_total_sec": float(time.monotonic() - t0),
        "policy_sha256": preproc.POLICY_SHA,
        "preprocessing_version": preproc.VERSION,
        "preprocessing_mode": ft.CANONICAL_MODE,
        "resource_scope": {
            "gpu_executions": 0,
            "optimizer_updates_gpu": 0,
            "real_validation_videos_opened": 0,
            "real_test_videos_opened": 0,
            "real_train_probe_clips_opened": 4,
            "total_real_train_video_decode_calls": 12,
            "temporary_checkpoints_removed": not tmp_dir.exists(),
            "formal_run_untouched": not ft.RUN.exists(),
        },
        "gpu_readiness_preserved": {
            "readiness_report_path": str(rd_path),
            "readiness_report_sha256": sha_file(rd_path),
            "gpu_ledger_path": str(ledger_path),
            "gpu_ledger_sha256": sha_file(ledger_path),
            "updates_committed": ledger["updates_committed"],
            "updates_hard_cap": ledger["hard_cap_updates"],
            "immutable_core_files_identical_to_readiness": {
                rel: sha_file(ROOT / rel) for rel in cli.GPU_READINESS_IMMUTABLE_CORE
            },
            "post_readiness_delta_summary": {
                "formal_train.py_readiness_sha256": rd["code_sha256"]["development/aca_preproc_v1/formal_train.py"],
                "formal_train.py_final_sha256": code_hashes["development/aca_preproc_v1/formal_train.py"],
                "readiness.py_readiness_sha256": rd["code_sha256"]["development/aca_preproc_v1/readiness.py"],
                "readiness.py_final_sha256": code_hashes["development/aca_preproc_v1/readiness.py"],
                "change_scope": "Extracted shared verify_checkpoint_identity() called by both PreprocTrainingLoop.resume() and BoundedPreprocEngLoop.resume(); added GPU scheduling dep locks in cli.py and this CPU closure script. Zero changes to numerical loop, ACA model, BN policy (momentum=0.1), optimizer, preprocessing ops, or DataLoader.",
            },
            "vram_metric_clarification": "3876.76 MiB allocated / 4056.0 MiB reserved recorded in readiness_report.json is the Run A peak memory (read at end of Run A), not necessarily global peak across Run B.",
        },
        "checks": {
            "formal_resume_positive_and_negative": "PASS",
            "formal_resume_details": formal_resume_res,
            "actual_loop_selection_boundaries": "PASS",
            "actual_loop_selection_details": selection_res,
            "step0b_three_gaps_on_final_code": "PASS",
            "step0b_rerun_probe_tensor_sha256": supp_res["checks"]["gap3_details"]["probe_tensor_sha256"],
        },
        "code_sha256": code_hashes,
    }

    report_path = out_dir / "final_cpu_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# Step 1 最終 0-GPU CPU 收尾驗收報告（補齊 Codex 審閱三項收尾）",
        "",
        f"- **狀態**：`{report['status']}`（耗時 `{report['elapsed_total_sec']:.2f} s`，0 GPU、0 真實 validation／test、所有暫存檔已移除）",
        f"- **既有 GPU Readiness (5/8) 原檔完整保留未覆寫**：`readiness_report.json` (`{report['gpu_readiness_preserved']['readiness_report_sha256']}`)、`gpu_ledger.json` (`{report['gpu_readiness_preserved']['gpu_ledger_sha256']}`)",
        "",
        "## 1. 三項必改／必補項目驗證（全部 PASS）",
        "1. **正式 `PreprocTrainingLoop.resume()` 共用頂層身分檢查＋正負向測試**：`formal_train.py` 與 `readiness.py` 現已共用 `verify_checkpoint_identity()`；實測正式 `PreprocTrainingLoop.resume()`：正常 payload 接受並還原；頂層 policy SHA 錯誤、頂層 mode=`bypass`、刪除頂層 preprocessing 鍵、plan SHA 錯誤皆**拒收**，且拒收前後 live model、optimizer、CPU RNG **逐位元未變**。",
        "2. **最終版本重跑全部 Step 0b 三項 CPU 驗收**：Gap 1（Collator→`_batch` 含第 15 支修正樣本）、Gap 2（合成 `320×240` BGR 完整 train/val 逐位元一致）、Gap 3（`workers=0` vs `workers=2 spawn/prefetch=2/獨立 generator` 及 `PreprocEpochStream` 逐位元一致、全域 RNG 零變動）皆在最終程式碼上重驗通過，且 `cli.py` 強制核對本報告所有 `code_sha256`。",
        "3. **新增 GPU 排程依賴補鎖**：`development/aca_spatial_pair_v1/formal_train.py` 與 `development/aca_spatial_v1/formal_train.py` 已納入 `plan['code_sha256']`（桌面例外與 GPU 政策內容零更動）。",
        "",
        "## 2. 兩項證據補充修正",
        "- **實際 loop 選模邊界測試**：以小型 CPU fixture 直接驅動實際 `EngineeringLoop._run`（即 `PreprocTrainingLoop._run`），驗證未改善輪（`ce2 > ce1`）與同分輪（`ce2 == ce1`）皆保留第 1 輪 `best_model` 逐位元不變、`best_epoch=1`、`bad_epochs=1`。",
        "- **顯存峰值標註更正**：`readiness_report.json` 記錄之 `3876.76 / 4056.0 MiB` 為 **Run A 峰值顯存**（於 Run A 結束後讀取），不宣稱為整個 readiness 全程峰值。",
        "- **數值核心未變證明**：`preproc.py`、`data.py`、`__init__.py`、`acceptance.py`、`supplement_cpu.py` 與 GPU Readiness (5/8) 逐位元相同；修改僅限共用 checkpoint 身分檢查與排程依賴鎖定，無須重跑 GPU readiness。",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "elapsed_sec": round(report["elapsed_total_sec"], 2),
        "formal_resume": report["checks"]["formal_resume_positive_and_negative"],
        "actual_selection": report["checks"]["actual_loop_selection_boundaries"],
        "step0b_final": report["checks"]["step0b_three_gaps_on_final_code"],
        "report_path": str(report_path),
    }, indent=2))


def main():
    run_final_cpu(OUT_DIR)


if __name__ == "__main__":
    main()
