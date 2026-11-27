"""Equivalence (<1e-5 vs original repos) and patch/invariant regression tests."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from qat_bench.core.device import configure_cpu_threads, load_configs
from qat_bench.core.eval import evaluate_ppl
from qat_bench.core.losses import chunked_cross_entropy_loss
from qat_bench.core.model_utils import freeze_non_target_params, verify_model_invariants
from qat_bench.methods import get_method
from qat_bench.methods.bitdistiller.autoclip import auto_2clip_layer, run_autoclip
from qat_bench.methods.bitdistiller.cakld import cakld_loss, chunked_cakld_loss, compute_cakld_gamma
from qat_bench.methods.bitdistiller.quantizers import (
    QLinear,
    SteInt2AsymQuantizer,
    SteInt3AsymQuantizer,
    SteN2F3Quantizer,
)
from qat_bench.methods.efficientqat.block_ap import evaluate_minmax_step0
from qat_bench.methods.efficientqat.fake_e2e_linear import FakeE2EQuantLinear
from qat_bench.methods.efficientqat.quantizer import QuantLinearS1, UniformAffineQuantizer
from qat_bench.methods.lr_qat.linear import LRQATLinear
from qat_bench.methods.lr_qat.range_est import estimate_range_lp_asym, estimate_range_lp_sym

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module_from_file(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Category A: Direct < 1e-5 Equivalence Against Original Repo Implementations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("wbits", [2, 3])
def test_equiv_efficientqat_uniform_affine_quantizer(wbits: int) -> None:
    orig_mod = _load_module_from_file(
        "orig_effqat_quantizer", REPO_ROOT / "EfficientQAT" / "quantize" / "quantizer.py"
    )
    torch.manual_seed(0)
    w = torch.randn(64, 256, dtype=torch.float32)

    w_orig = nn.Parameter(w.clone())
    w_port = nn.Parameter(w.clone())
    q_orig = orig_mod.UniformAffineQuantizer(n_bits=wbits, group_size=128, weight=w_orig)
    q_port = UniformAffineQuantizer(n_bits=wbits, group_size=128, weight=w_port)

    out_orig = q_orig(w_orig)
    out_port = q_port(w_port)
    assert (out_orig - out_port).abs().max().item() < 1e-5

    probe = torch.randn_like(w)
    (out_orig * probe).sum().backward()
    (out_port * probe).sum().backward()

    assert (w_orig.grad - w_port.grad).abs().max().item() < 1e-5
    assert (q_orig.scale.grad - q_port.scale.grad).abs().max().item() < 1e-5
    assert (q_orig.zero_point.grad - q_port.zero_point.grad).abs().max().item() < 1e-5


def test_equiv_lrqat_sym_1d_lp4_and_fixed_point8() -> None:
    lrqat_dir = str(REPO_ROOT / "lr-qat")
    inserted = False
    if lrqat_dir not in sys.path:
        sys.path.insert(0, lrqat_dir)
        inserted = True
    try:
        from quantization.quantizers.uniform_quantizers import SymmetricUniformQuantizer
        from quantization.range_estimators import LPnorm_Estimator, OptMethod
        from quantization.hijacker import QuantizationHijacker
        from quantization.quantizers.rounding_utils import round_ste_func as orig_round_ste
        from utils.enums import LR_QAT_Method
    finally:
        if inserted and lrqat_dir in sys.path:
            sys.path.remove(lrqat_dir)

    torch.manual_seed(1)
    w = torch.randn(32, 256, dtype=torch.float32)
    w_g = w.reshape(-1, 128)

    # 1. Compare 1D LP_p4 range estimator
    orig_q = SymmetricUniformQuantizer(n_bits=3, per_channel=True)
    orig_est = LPnorm_Estimator(
        norm=4.0,
        range_margin=0,
        num_candidates=100,
        opt_method=OptMethod.grid,
        per_channel=True,
        quantizer=orig_q,
    )
    orig_est.initialize_parameters(w_g)
    xmin_orig, xmax_orig = orig_est(w_g)
    orig_q.set_quant_range(xmin_orig, xmax_orig)
    scale_orig = orig_q.scale.reshape(-1, 1)

    xmin_port, xmax_port, scale_port = estimate_range_lp_sym(
        w, n_bits=3, group_size=128, lp_norm=4.0, num_candidates=100
    )
    assert (xmin_orig.reshape(-1, 1) - xmin_port).abs().max().item() < 1e-5
    assert (xmax_orig.reshape(-1, 1) - xmax_port).abs().max().item() < 1e-5
    assert (scale_orig - scale_port).abs().max().item() < 1e-5

    # 2. Compare int8 Q3.5 fixed-point forward & gradients
    class _DummyHijacked(QuantizationHijacker, nn.Linear):
        def run_forward(self, x, weight, bias, offsets=None):
            return F.linear(x, weight, bias)

    torch.manual_seed(2)
    lin_base = nn.Linear(256, 32, bias=False)
    lin_base.weight.data.copy_(w)

    lr_port = LRQATLinear(
        lin_base,
        n_bits=3,
        group_size=128,
        symmetric=True,
        r=8,
        alpha=1.0,
        num_candidates=100,
        lp_norm=4.0,
        use_checkpointing=False,
    )
    # Give A non-zero values so gradients flow into A, Bt, and scale
    with torch.no_grad():
        lr_port.lora_A.normal_(std=0.05)

    # Reference formula matching QuantizationHijacker._apply_lora_qat_w_phi
    phi_0_ref = torch.round(torch.clamp(w_g / scale_orig, -4, 3) * (2 ** 5)).to(torch.int8)
    assert torch.equal(lr_port.phi_0, phi_0_ref.reshape(32, 256))

    s_ref = nn.Parameter(scale_orig.clone())
    A_ref = nn.Parameter(lr_port.lora_A.detach().clone())
    Bt_ref = nn.Parameter(lr_port.lora_Bt.detach().clone())

    x = torch.randn(2, 8, 256, dtype=torch.bfloat16)
    phi_fp_ref = phi_0_ref.float() / (2 ** 5)
    z_ref = phi_fp_ref.reshape(32, 256) + (A_ref @ Bt_ref) * (1.0 / 8.0)
    w_int_ref = torch.clamp(orig_round_ste(z_ref), -4, 3).reshape(-1, 128)
    w_hat_ref = (s_ref * w_int_ref).reshape(32, 256).to(x.dtype)
    out_ref = F.linear(x, w_hat_ref)

    out_port = lr_port(x)
    assert out_port.dtype == torch.bfloat16
    assert (out_ref.float() - out_port.float()).abs().max().item() < 1e-5

    out_ref.float().sum().backward()
    out_port.float().sum().backward()
    assert (A_ref.grad - lr_port.lora_A.grad).abs().max().item() < 1e-5
    assert (Bt_ref.grad - lr_port.lora_Bt.grad).abs().max().item() < 1e-5
    assert (s_ref.grad - lr_port.scale.grad).abs().max().item() < 1e-5


def test_equiv_bitdistiller_quantizers_and_cakld() -> None:
    orig_q_mod = _load_module_from_file(
        "orig_bd_quantizer", REPO_ROOT / "BitDistiller" / "quantization" / "quantizer.py"
    )
    orig_tr_mod = _load_module_from_file(
        "orig_bd_mytrainer", REPO_ROOT / "BitDistiller" / "train" / "mytrainer.py"
    )

    torch.manual_seed(3)
    # Mixed-sign non-zero groups so original SteN2F3Quantizer has non-zero scale_pos/scale_neg
    w = torch.randn(16, 256, dtype=torch.float32)

    for OrigCls, PortCls in [
        (orig_q_mod.SteInt2AsymQuantizer, SteInt2AsymQuantizer),
        (orig_q_mod.SteInt3AsymQuantizer, SteInt3AsymQuantizer),
        (orig_q_mod.SteN2F3Quantizer, SteN2F3Quantizer),
    ]:
        w1 = nn.Parameter(w.clone())
        w2 = nn.Parameter(w.clone())
        q1 = OrigCls(q_group_size=128)
        q2 = PortCls(q_group_size=128)
        o1 = q1(w1)
        o2 = q2(w2)
        assert (o1 - o2).abs().max().item() < 1e-5

        probe = torch.randn_like(w)
        (o1 * probe).sum().backward()
        (o2 * probe).sum().backward()
        assert (w1.grad - w2.grad).abs().max().item() < 1e-5

    # Compare CAKLD forward + backward
    s_logits1 = nn.Parameter(torch.randn(2, 16, 128, dtype=torch.float32))
    s_logits2 = nn.Parameter(s_logits1.detach().clone())
    t_logits = torch.randn(2, 16, 128, dtype=torch.float32)
    labels = torch.randint(0, 128, (2, 16))
    labels[0, :3] = -100
    gamma = 0.63

    # Bypass HF Trainer __init__ by invoking unbound cakld_loss with dummy self
    class _Dummy:
        pass

    loss_orig = orig_tr_mod.KDTrainer.cakld_loss(_Dummy(), labels, s_logits1, t_logits, gamma)
    loss_port = cakld_loss(s_logits2, t_logits, gamma, mask=(labels != -100))

    assert abs(loss_orig.item() - loss_port.item()) < 1e-5
    loss_orig.backward()
    loss_port.backward()
    assert (s_logits1.grad - s_logits2.grad).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# Category B: Patch, Bug-Fix, and Invariant Regression Tests
# ---------------------------------------------------------------------------


def test_patch_efficientqat_handoff_zero_clamp_and_step0_nonmutating() -> None:
    torch.manual_seed(4)
    lin = nn.Linear(128, 32, bias=True).to(torch.bfloat16)
    qlin = QuantLinearS1(lin, wbits=2, group_size=128)
    qlin.set_quant_state(weight_quant=True)
    # Force negative and over-max zero_points to reproduce potential AdamW drift
    with torch.no_grad():
        qlin.weight_quantizer.zero_point[0, 0] = -2.4
        qlin.weight_quantizer.zero_point[1, 0] = 5.9
        qlin.weight_quantizer.scale[2, 0] = 1e-9

    e2e = FakeE2EQuantLinear.from_quant_linear(qlin)
    assert e2e.zeros.dtype == torch.uint8
    assert e2e.w_int.dtype == torch.uint8
    assert int(e2e.zeros.min().item()) >= 0
    assert int(e2e.zeros.max().item()) <= 3
    assert int(e2e.w_int.min().item()) >= 0
    assert int(e2e.w_int.max().item()) <= 3

    x = torch.randn(2, 4, 128, dtype=torch.bfloat16)
    with torch.no_grad():
        y_s1 = qlin(x)
        y_s2 = e2e(x)
    assert (y_s1.float() - y_s2.float()).abs().max().item() < 1e-6

    # Check step=0 Min-Max eval does not mutate original weights
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(cfg).to(torch.bfloat16)
    orig_q = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    tokens = torch.randint(0, 64, (2, 16))
    res = evaluate_minmax_step0(
        model,
        lambda: {"wt_ppl": evaluate_ppl(model, tokens, device="cpu", chunk_size=8)},
        wbits=2,
        group_size=128,
    )
    assert res["wt_ppl"] > 0.0
    assert torch.equal(model.model.layers[0].self_attn.q_proj.weight, orig_q)


def test_patch_lrqat_asym_uint8_2d_lp4_and_lossless_merge() -> None:
    torch.manual_seed(5)
    # Create strongly positively-skewed weight groups where asym must beat sym
    w_skew = torch.abs(torch.randn(16, 128)) + 0.5
    w_skew[:, 0] = -0.05

    for n_bits in (2, 3):
        _, _, scale_sym = estimate_range_lp_sym(w_skew, n_bits=n_bits, group_size=128)
        xmin_a, xmax_a, scale_a, z_0 = estimate_range_lp_asym(w_skew, n_bits=n_bits, group_size=128)

        # Verify integer z_0
        assert torch.equal(z_0, z_0.round())
        assert (z_0 >= 0).all() and (z_0 <= (2 ** n_bits - 1)).all()
        assert (xmin_a <= 0).all() and (xmax_a > 0).all()

        # Verify asym L4 error < sym L4 error on skewed data
        qmax_s = float(2 ** (n_bits - 1) - 1) if n_bits == 3 else 1.0
        qmin_s = float(-(2 ** (n_bits - 1)))
        y_sym = torch.clamp(torch.round(w_skew / scale_sym), qmin_s, qmax_s) * scale_sym
        err_sym = ((w_skew - y_sym).abs() ** 4).sum()

        qmax_a = float(2 ** n_bits - 1)
        y_asym = (torch.clamp(torch.round(w_skew / scale_a) + z_0, 0.0, qmax_a) - z_0) * scale_a
        err_asym = ((w_skew - y_asym).abs() ** 4).sum()
        assert err_asym < err_sym

    # Check LRQATLinear uint8 Q3.5 & Q2.6 no-overflow, step=0 A@Bt==0, lossless merge
    for n_bits, max_packed in [(2, 192), (3, 224)]:
        lin = nn.Linear(128, 32, bias=True).to(torch.bfloat16)
        lin.weight.data.copy_(w_skew[:32] if w_skew.shape[0] >= 32 else torch.cat([w_skew, w_skew], dim=0))
        lr_asym = LRQATLinear(
            lin,
            n_bits=n_bits,
            group_size=128,
            symmetric=False,
            r=8,
            alpha=1.0,
            use_checkpointing=False,
        )
        assert lr_asym.phi_0.dtype == torch.uint8
        assert int(lr_asym.phi_0.max().item()) <= max_packed
        assert torch.equal(lr_asym.lora_A @ lr_asym.lora_Bt, torch.zeros(32, 128))

        # Perturb lora_A and verify merge_to_int matches forward identically
        with torch.no_grad():
            lr_asym.lora_A.normal_(std=0.2)
        lr_asym.eval()
        x = torch.randn(2, 4, 128, dtype=torch.bfloat16)
        with torch.no_grad():
            y_fwd = lr_asym(x)
            w_int, s, z0 = lr_asym.merge_to_int()
            assert w_int.dtype == torch.uint8 and z0 is not None
            w_merged = ((w_int.reshape(-1, 128).float() - z0) * s).reshape(32, 128).to(x.dtype)
            y_merged = F.linear(x, w_merged, lr_asym.bias.to(x.dtype))
        assert (y_fwd.float() - y_merged.float()).abs().max().item() < 1e-6


def test_patch_bitdistiller_sten2f3_edge_cases_gamma_and_autoclip() -> None:
    # Edge cases: all-zero, all-positive, all-negative groups must have 0 NaNs
    w_edge = nn.Parameter(
        torch.cat(
            [
                torch.zeros(2, 128),
                torch.rand(2, 128) + 0.1,
                -(torch.rand(2, 128) + 0.1),
            ],
            dim=0,
        )
    )
    q = SteN2F3Quantizer(q_group_size=128)
    out = q(w_edge)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert torch.isfinite(w_edge.grad).all()

    # Verify cakld_steps exact loop bound (never > 1.0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    teacher = LlamaForCausalLM(cfg).to(torch.bfloat16)
    tokens = torch.randint(0, 64, (20, 16))
    gamma = compute_cakld_gamma(
        teacher_model=teacher,
        tokens=tokens,
        cakld_steps=10,
        effective_batch_size=1,
        micro_batch_size=1,
        device=torch.device("cpu"),
    )
    assert 0.0 < gamma <= 1.0

    # Verify autoclip skips q_proj/k_proj and handles micro_batch=8 with rotary_emb
    calib = torch.randint(0, 64, (12, 16))
    clip_res = run_autoclip(
        model=teacher,
        calib_tokens=calib,
        wbits=2,
        quant_type="int",
        group_size=128,
        micro_batch=8,
        n_grid=4,
        max_shrink=0.5,
        n_sample_token=32,
        device=torch.device("cpu"),
    )
    clipped_names = [name for name, _, _ in clip_res["clip"]]
    assert not any("q_proj" in n or "k_proj" in n for n in clipped_names)
    assert any("v_proj" in n and "down_proj" in m for n in clipped_names for m in clipped_names)


@pytest.mark.parametrize("arch", ["llama", "qwen2"])
def test_global_invariants_and_chunked_eval_on_llama_and_qwen2(arch: str) -> None:
    torch.manual_seed(6)
    if arch == "llama":
        cfg = LlamaConfig(
            vocab_size=64,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=True,
        )
        base_model = LlamaForCausalLM(cfg).to(torch.bfloat16)
    else:
        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=True,
        )
        base_model = Qwen2ForCausalLM(cfg).to(torch.bfloat16)

    # Verify chunked evaluate_ppl matches unchunked FP32 CE < 1e-5 (same batch=1 forward)
    import math
    eval_tokens = torch.randint(0, 64, (2, 24))
    ppl_chunked = evaluate_ppl(base_model, eval_tokens, device="cpu", chunk_size=7)
    with torch.no_grad():
        total_nll = 0.0
        total_tok = 0
        for i in range(eval_tokens.shape[0]):
            logits = base_model(input_ids=eval_tokens[i : i + 1], use_cache=False).logits
            shift_logits = logits[:, :-1, :].float()
            shift_labels = eval_tokens[i : i + 1, 1:]
            total_nll += float(
                F.cross_entropy(shift_logits.reshape(-1, 64), shift_labels.reshape(-1), reduction="sum").item()
            )
            total_tok += shift_labels.numel()
        ce_ref = total_nll / total_tok
        ppl_ref = math.exp(ce_ref)
    assert abs(math.log(ppl_chunked) - ce_ref) < 1e-5
    assert abs(ppl_chunked - ppl_ref) / ppl_ref < 1e-5

    # Check LR-QAT and BitDistiller freeze invariants (including Qwen2 QKV bias=True)
    common_cfg = load_configs("lr_qat")
    lq = get_method("lr_qat")
    m_lq = lq.prepare_model(
        LlamaForCausalLM(cfg).to(torch.bfloat16) if arch == "llama" else Qwen2ForCausalLM(cfg).to(torch.bfloat16),
        wbits=2,
        group_size=128,
        symmetric=False,
        cfg=common_cfg,
    )
    info_lq = verify_model_invariants(m_lq, group_size=128)
    assert info_lq["trainable_params"] > 0

    bd_cfg = load_configs("bitdistiller")
    bd = get_method("bitdistiller")
    m_bd = bd.prepare_model(
        LlamaForCausalLM(cfg).to(torch.bfloat16) if arch == "llama" else Qwen2ForCausalLM(cfg).to(torch.bfloat16),
        wbits=3,
        grid="NF3-Asym",
        group_size=128,
        clip_results=None,
        cfg=bd_cfg,
    )
    info_bd = verify_model_invariants(m_bd, group_size=128)
    assert info_bd["trainable_params"] > 0


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-3)])
def test_patch_chunked_cross_entropy_loss_and_grad(dtype: torch.dtype, tol: float) -> None:
    torch.manual_seed(7)
    bsz, seqlen, hdim, vocab = 2, 17, 64, 128
    lm_head = nn.Linear(hdim, vocab, bias=False).to(dtype)
    for p in lm_head.parameters():
        p.requires_grad_(False)

    h_base = torch.randn(bsz, seqlen, hdim, dtype=dtype)
    h1 = h_base.clone().detach().requires_grad_(True)
    h2 = h_base.clone().detach().requires_grad_(True)
    labels = torch.randint(0, vocab, (bsz, seqlen))
    labels[0, :5] = -100
    labels[1, -3:] = -100

    logits_ref = lm_head(h1).float()
    loss_ref = F.cross_entropy(logits_ref.reshape(-1, vocab), labels.reshape(-1), ignore_index=-100)
    (loss_ref * 0.25).backward()

    loss_chunk = chunked_cross_entropy_loss(h2, labels, lm_head, chunk_size=7, ignore_index=-100)
    (loss_chunk * 0.25).backward()

    assert abs(loss_ref.item() - loss_chunk.item()) < tol
    assert h1.grad is not None and h2.grad is not None
    assert (h1.grad.float() - h2.grad.float()).abs().max().item() < tol


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-3)])
@pytest.mark.parametrize("use_mask", [True, False])
def test_patch_chunked_cakld_loss_and_grad(dtype: torch.dtype, tol: float, use_mask: bool) -> None:
    orig_tr_mod = _load_module_from_file(
        "orig_bd_mytrainer_chunk", REPO_ROOT / "BitDistiller" / "train" / "mytrainer.py"
    )

    class _Dummy:
        pass

    torch.manual_seed(8)
    bsz, seqlen, hdim, vocab = 2, 15, 64, 128
    s_head = nn.Linear(hdim, vocab, bias=False).to(dtype)
    t_head = nn.Linear(hdim, vocab, bias=False).to(dtype)
    for p in list(s_head.parameters()) + list(t_head.parameters()):
        p.requires_grad_(False)

    sh_base = torch.randn(bsz, seqlen, hdim, dtype=dtype)
    th = torch.randn(bsz, seqlen, hdim, dtype=dtype)
    s_h1 = sh_base.clone().detach().requires_grad_(True)
    s_h2 = sh_base.clone().detach().requires_grad_(True)

    labels = torch.randint(0, vocab, (bsz, seqlen))
    if use_mask:
        labels[0, :4] = -100
        labels[1, 10:] = -100
    mask = (labels != -100) if use_mask else None
    gamma = 0.58

    s_logits_ref = s_head(s_h1).float()
    with torch.no_grad():
        t_logits_ref = t_head(th).float()
    loss_ref = orig_tr_mod.KDTrainer.cakld_loss(_Dummy(), labels, s_logits_ref, t_logits_ref, gamma)
    (loss_ref * 0.25).backward()

    loss_chunk = chunked_cakld_loss(s_h2, th, s_head, t_head, gamma=gamma, mask=mask, chunk_size=7)
    (loss_chunk * 0.25).backward()

    assert abs(loss_ref.item() - loss_chunk.item()) < tol
    assert s_h1.grad is not None and s_h2.grad is not None
    assert (s_h1.grad.float() - s_h2.grad.float()).abs().max().item() < tol


def test_patch_configure_cpu_threads() -> None:
    import sys
    from qat_bench.core.device import _sysctl_int

    threads = configure_cpu_threads()
    if sys.platform == "darwin":
        p0 = _sysctl_int("hw.perflevel0.physicalcpu")
        p1 = _sysctl_int("hw.perflevel1.physicalcpu")
        p2 = _sysctl_int("hw.perflevel2.physicalcpu")
        if p2 > 0:
            assert threads == p0 + p1 == 6
        elif p0 > 0:
            assert threads >= p0
    else:
        assert threads >= 1
