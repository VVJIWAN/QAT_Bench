"""BitDistiller BF16 teacher self-generation with explicit attention_mask & 4-gram diversity check."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerBase

from qat_bench.core.device import seed_everything


def compute_unique_ngram_ratio(token_seqs: torch.Tensor, n: int = 4) -> float:
    """Compute ratio of unique n-grams across all generated token sequences."""
    total = 0
    unique_grams: set[tuple[int, ...]] = set()
    seqs = token_seqs.tolist()
    for seq in seqs:
        if len(seq) < n:
            continue
        for i in range(len(seq) - n + 1):
            unique_grams.add(tuple(seq[i : i + n]))
            total += 1
    if total == 0:
        return 0.0
    return len(unique_grams) / float(total)


@torch.no_grad()
def generate_teacher_data(
    teacher_model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    train_tokens: torch.Tensor,
    cache_path: Path | None,
    gen_cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Generate (num_samples, 512) sequences from 64-token SlimPajama prefixes using BF16 teacher."""
    num_samples = int(gen_cfg.get("num_samples", 4000))
    prefix_len = int(gen_cfg.get("prefix_len", 64))
    new_tokens = int(gen_cfg.get("new_tokens", 448))
    batch_size = int(gen_cfg.get("batch_size", 32))
    temperature = float(gen_cfg.get("temperature", 0.7))
    top_p = float(gen_cfg.get("top_p", 1.0))
    top_k = int(gen_cfg.get("top_k", 0))
    repetition_penalty = float(gen_cfg.get("repetition_penalty", 1.0))
    do_sample = bool(gen_cfg.get("do_sample", True))
    seed = int(gen_cfg.get("seed", 42))
    min_ratio = float(gen_cfg.get("min_unique_4gram_ratio", 0.65))

    if cache_path is not None and cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        assert cached.shape == (num_samples, prefix_len + new_tokens)
        ratio = compute_unique_ngram_ratio(cached[:, prefix_len:], n=4)
        return {
            "tokens": cached,
            "unique_4gram_ratio": ratio,
            "from_cache": True,
        }

    seed_everything(seed)
    teacher_model.eval()
    teacher_model.to(device)

    prefixes = train_tokens[:num_samples, :prefix_len].contiguous()
    eos_id = int(tokenizer.eos_token_id)

    generated_batches: list[torch.Tensor] = []
    gen_t0 = time.perf_counter()
    for b_idx, start in enumerate(range(0, num_samples, batch_size), start=1):
        inp = prefixes[start : start + batch_size].to(device)
        attn_mask = torch.ones_like(inp, dtype=torch.long)
        out = teacher_model.generate(
            input_ids=inp,
            attention_mask=attn_mask,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            min_new_tokens=new_tokens,
            max_new_tokens=new_tokens,
            use_cache=True,
            pad_token_id=eos_id,
        )
        assert out.shape == (inp.shape[0], prefix_len + new_tokens), (
            f"Unexpected generate output shape {out.shape}"
        )
        generated_batches.append(out.cpu())
        done = min(start + batch_size, num_samples)
        if b_idx % 8 == 0 or done == num_samples:
            dt = time.perf_counter() - gen_t0
            eta = dt * (num_samples - done) / max(1, done)
            print(
                f"  [teacher_gen] {done:4d}/{num_samples} ({100.0 * done / num_samples:5.1f}%) "
                f"elapsed={dt:.1f}s eta={eta:.0f}s",
                flush=True,
            )

    gen_tokens = torch.cat(generated_batches, dim=0).to(torch.long).contiguous()
    assert gen_tokens.shape == (num_samples, prefix_len + new_tokens)

    ratio = compute_unique_ngram_ratio(gen_tokens[:, prefix_len:], n=4)
    samples_preview = [
        tokenizer.decode(gen_tokens[i], skip_special_tokens=False)[:300]
        for i in range(min(5, gen_tokens.shape[0]))
    ]
    if ratio < min_ratio:
        print(
            f"[WARN] Teacher generated unique 4-gram ratio={ratio:.3f} < {min_ratio:.3f}. "
            "Check decoded samples for repetition."
        )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(gen_tokens, cache_path)

    return {
        "tokens": gen_tokens,
        "unique_4gram_ratio": ratio,
        "samples_preview": samples_preview,
        "from_cache": False,
    }
