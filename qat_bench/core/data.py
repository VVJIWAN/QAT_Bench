"""Dataset preparation, non-overlapping OOD sharding, and PyTorch dataset wrapper."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from qat_bench.core.device import QAT_BENCH_ROOT, model_slug


class TokenDataset(Dataset):
    """Simple tensor-backed token sequence dataset."""

    def __init__(self, tokens: torch.Tensor) -> None:
        assert tokens.ndim == 2 and tokens.dtype == torch.long
        self.tokens = tokens

    def __len__(self) -> int:
        return self.tokens.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {"input_ids": self.tokens[idx]}


def get_cache_dir(backbone: str, base_dir: Path | str | None = None) -> Path:
    """Return backbone-isolated data_cache directory."""
    root = Path(base_dir) if base_dir is not None else (QAT_BENCH_ROOT / "artifacts" / "data_cache")
    d = root / model_slug(backbone)
    d.mkdir(parents=True, exist_ok=True)
    return d


def prepare_training_shards(
    tokenizer: PreTrainedTokenizerBase,
    cache_dir: Path,
    cfg: dict[str, Any],
    overwrite: bool = False,
) -> dict[str, Path]:
    """Stream SlimPajama-6B and create non-overlapping calib/val/train shards."""
    calib_path = cache_dir / "calib.pt"
    val_path = cache_dir / "val.pt"
    train_path = cache_dir / "train.pt"
    if not overwrite and calib_path.exists() and val_path.exists() and train_path.exists():
        return {"calib": calib_path, "val": val_path, "train": train_path}

    seqlen = int(cfg.get("seqlen", 512))
    n_calib = int(cfg.get("calib_samples", 128))
    n_val = int(cfg.get("val_samples", 128))
    n_train = int(cfg.get("train_samples", 16000))
    seed = int(cfg.get("seed", 42))
    shuffle_buffer = int(cfg.get("dataset_shuffle_buffer", 10000))
    max_tokens_per_doc = int(cfg.get("max_tokens_per_doc", 4096))
    total_seqs = n_calib + n_val + n_train
    needed_tokens = total_seqs * seqlen

    dataset_name = cfg.get("dataset_primary", "DKYoon/SlimPajama-6B")
    stream = load_dataset(dataset_name, split="train", streaming=True)
    if shuffle_buffer > 0:
        stream = stream.shuffle(seed=seed, buffer_size=shuffle_buffer)
    eos_id = int(tokenizer.eos_token_id)

    token_buf: list[int] = []
    for row in stream:
        text = row.get("text", "")
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            continue
        if max_tokens_per_doc > 0 and len(ids) > max_tokens_per_doc:
            ids = ids[:max_tokens_per_doc]
        token_buf.extend(ids)
        token_buf.append(eos_id)
        if len(token_buf) >= needed_tokens:
            break

    if len(token_buf) < needed_tokens:
        raise RuntimeError(
            f"Streamed only {len(token_buf)} tokens from {dataset_name}, needed {needed_tokens}"
        )

    all_tokens = torch.tensor(token_buf[:needed_tokens], dtype=torch.long).view(total_seqs, seqlen)
    calib = all_tokens[0:n_calib].clone()
    val = all_tokens[n_calib : n_calib + n_val].clone()
    train = all_tokens[n_calib + n_val : total_seqs].clone()

    assert calib.shape == (n_calib, seqlen)
    assert val.shape == (n_val, seqlen)
    assert train.shape == (n_train, seqlen)

    torch.save(calib, calib_path)
    torch.save(val, val_path)
    torch.save(train, train_path)
    return {"calib": calib_path, "val": val_path, "train": train_path}


def prepare_eval_shards(
    tokenizer: PreTrainedTokenizerBase,
    cache_dir: Path,
    cfg: dict[str, Any],
    overwrite: bool = False,
) -> dict[str, Path]:
    """Create WikiText-2 test and C4 validation OOD evaluation shards (seqlen=2048)."""
    wt_path = cache_dir / "eval_wikitext2.pt"
    c4_path = cache_dir / "eval_c4_val.pt"
    eval_seqlen = int(cfg.get("eval_seqlen", 2048))
    c4_chunks = int(cfg.get("c4_val_chunks", 256))

    if overwrite or not wt_path.exists():
        wt_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        wt_enc = tokenizer("\n\n".join(wt_ds["text"]), return_tensors="pt").input_ids[0]
        nsamples = wt_enc.numel() // eval_seqlen
        wt_tokens = wt_enc[: nsamples * eval_seqlen].view(nsamples, eval_seqlen).to(torch.long).contiguous()
        assert wt_tokens.ndim == 2 and wt_tokens.shape[1] == eval_seqlen and nsamples > 0
        torch.save(wt_tokens, wt_path)

    if overwrite or not c4_path.exists():
        c4_file = cfg.get("c4_val_file", "en/c4-validation.00000-of-00008.json.gz")
        c4_ds = load_dataset("allenai/c4", data_files={"validation": c4_file}, split="validation")
        rng = random.Random(0)
        crops: list[torch.Tensor] = []
        n_docs = len(c4_ds)
        while len(crops) < c4_chunks:
            doc_idx = rng.randint(0, n_docs - 1)
            ids = tokenizer(c4_ds[doc_idx]["text"], return_tensors="pt").input_ids[0]
            if ids.numel() < eval_seqlen:
                continue
            # Fixed off-by-one boundary from original EfficientQAT datautils_block.py
            start = rng.randint(0, ids.numel() - eval_seqlen)
            crops.append(ids[start : start + eval_seqlen])
        c4_tokens = torch.stack(crops, dim=0).to(torch.long).contiguous()
        assert c4_tokens.shape == (c4_chunks, eval_seqlen)
        torch.save(c4_tokens, c4_path)

    return {"wikitext2": wt_path, "c4_val": c4_path}


def load_shard(path: Path | str) -> torch.Tensor:
    """Load a cached integer token shard safely."""
    return torch.load(path, map_location="cpu", weights_only=True)
