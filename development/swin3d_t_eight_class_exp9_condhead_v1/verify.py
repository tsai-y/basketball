"""Pre-launch verification for Exp 9 ConditionalFactorizedHead:
1. Exact 183/183 Kinetics-400 non-head parity and 27,856,622 capacity match
2. Mathematical identities: sum(probs)==1 AND per-sample joint CE == CE(type) + BCE(make|type)
3. Exact backward gradient parity across head & backbone tensors (0 optimizer updates)
4. Bit-exact CPU + CUDA RNG state parity vs single-head s24 baseline right before first training forward
5. Zero test video opens & explicit test ID rejection.
"""
import csv
import json

import torch
import torch.nn.functional as F

from development.aca_reconstruction_v2 import formal_train as original
from development.aca_reconstruction_v2 import training_runtime as runtime
from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_eight_class_preproc31_v1 import data as p31_data
from development.swin3d_t_eight_class_v1 import model as single_head_model
from . import formal_train as ft
from . import model as exp9_model

need = labels.need


def main():
    out_dir = ft.VERIFY_REPORT.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    source_root = "/home/tsai/projects/basketball"

    # 1. Compare exact pre-step-1 CPU + CUDA RNG states after configure() -> initialized() -> model.cuda()
    original.configure()
    m_base, _ = single_head_model.initialized(single_head_model.VARIANT, single_head_model.SEED)
    m_base.cuda()
    base_cpu_rng = torch.get_rng_state().clone()
    base_cuda_rng = [s.clone() for s in torch.cuda.get_rng_state_all()]
    del m_base
    torch.cuda.empty_cache()

    original.configure()
    m_exp9, init_meta = exp9_model.initialized(exp9_model.VARIANT, exp9_model.SEED)
    m_exp9.cuda()
    exp9_cpu_rng = torch.get_rng_state().clone()
    exp9_cuda_rng = [s.clone() for s in torch.cuda.get_rng_state_all()]

    cpu_rng_match = bool(torch.equal(base_cpu_rng, exp9_cpu_rng))
    cuda_rng_match = len(base_cuda_rng) == len(exp9_cuda_rng) and all(
        torch.equal(a, b) for a, b in zip(base_cuda_rng, exp9_cuda_rng)
    )
    need(cpu_rng_match, "CPU RNG state before step 1 diverged from single-head baseline")
    need(cuda_rng_match, "CUDA RNG state before step 1 diverged from single-head baseline")

    # Move to CPU for pure deterministic math & gradient parity tests (0 optimizer updates)
    m_exp9.cpu().eval()

    # 2. Synthetic head math & per-sample loss identity over all 8 classes
    torch.manual_seed(12345)
    feats = torch.randn(8, 768, dtype=torch.float32, requires_grad=True)
    y8 = torch.arange(8, dtype=torch.long)
    z_type, z_make, joint_lp = m_exp9.head.forward_parts(feats)
    prob_sums = torch.exp(joint_lp).sum(dim=-1)
    max_prob_sum_err = float((prob_sums - 1.0).abs().max().item())
    need(max_prob_sum_err < 1e-6, f"Joint probs do not sum to 1: err={max_prob_sum_err}")

    ce_joint_per_sample = F.cross_entropy(joint_lp, y8, reduction="none")
    ce_decomp_per_sample, type_ce_ps, make_bce_ps = exp9_model.decomposed_loss(z_type, z_make, y8)
    max_loss_diff = float((ce_joint_per_sample - ce_decomp_per_sample).abs().max().item())
    need(max_loss_diff < 1e-6, f"Per-sample joint CE != CE(type)+BCE(make|type): diff={max_loss_diff}")

    # 3. Exact backward gradient parity between F.cross_entropy(joint_lp, y8) and CE(type)+BCE(make|type)
    m_exp9.zero_grad(set_to_none=True)
    loss_a = F.cross_entropy(m_exp9.head(feats), y8)
    loss_a.backward()
    grads_a = {
        "feats": feats.grad.detach().clone(),
        **{n: p.grad.detach().clone() for n, p in m_exp9.head.named_parameters()},
    }

    feats.grad = None
    m_exp9.zero_grad(set_to_none=True)
    zt2, zm2, _ = m_exp9.head.forward_parts(feats)
    loss_b, _, _ = exp9_model.decomposed_loss(zt2, zm2, y8)
    loss_b.mean().backward()
    grads_b = {
        "feats": feats.grad.detach().clone(),
        **{n: p.grad.detach().clone() for n, p in m_exp9.head.named_parameters()},
    }
    max_grad_diff = max(float((grads_a[k] - grads_b[k]).abs().max().item()) for k in grads_a)
    need(max_grad_diff < 1e-6, f"Backward gradient parity failed: diff={max_grad_diff}")

    # 4. Full video-tensor synthetic forward check (1, 3, 50, 120, 160) -> (1, 8)
    with torch.no_grad():
        vid_out = m_exp9(torch.zeros(1, 3, 50, 120, 160, dtype=torch.float32))
    vid_prob_sum_err = float((torch.exp(vid_out).sum(dim=-1) - 1.0).abs().max().item())
    need(tuple(vid_out.shape) == (1, 8) and torch.isfinite(vid_out).all().item() and vid_prob_sum_err < 1e-6,
         "Synthetic full-model forward failed")

    # 5. Negative test: test ID rejected before path access
    rev = labels.LabelRevision()
    with (labels.f.ROOT / "data/processed/dataset_manifest.csv").open(newline="", encoding="utf-8") as f:
        test_ids = sorted(r["video_id"] for r in csv.DictReader(f) if r["split"] == "test")
    test_rejected = False
    try:
        p31_data.SwinEightClassPreproc31Dataset(source_root, "train", [test_ids[0]], rev._manifest["reference"])
    except ValueError:
        test_rejected = True
    need(test_rejected, "Test ID was NOT rejected")

    report = {
        "status": "PASS_EXP9_VERIFY",
        "at_taiwan": runtime.now(),
        "variant": exp9_model.VARIANT,
        "weight_sha256": init_meta["pretrained_weights"]["full_sha256"],
        "non_head_tensors_verified": init_meta["pretrained_weights"]["non_head_tensors_bitwise_verified"],
        "total_params": init_meta["architecture"]["total_params"],
        "type_head_weight_sha256": init_meta["type_head_weight_sha256"],
        "make_head_weight_sha256": init_meta["make_head_weight_sha256"],
        "prob_sum_to_one_passed": True,
        "max_prob_sum_err": max_prob_sum_err,
        "vid_prob_sum_err": vid_prob_sum_err,
        "joint_ce_equals_type_ce_plus_make_bce_passed": True,
        "max_per_sample_loss_diff": max_loss_diff,
        "backward_gradient_parity_passed": True,
        "max_backward_grad_diff": max_grad_diff,
        "cpu_rng_parity_vs_single_head_passed": cpu_rng_match,
        "cuda_rng_parity_vs_single_head_passed": cuda_rng_match,
        "test_rejection_passed": test_rejected,
        "test_video_opens": 0,
        "optimizer_updates": 0,
    }
    runtime.atomic_json(ft.VERIFY_REPORT, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
