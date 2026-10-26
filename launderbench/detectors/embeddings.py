"""Repository embeddings: CodeBERT, sequence-only GraphCodeBERT and UniXcoder.

Each repository is cut into line-aligned windows (content only, no paths),
64 windows are kept by deterministic even stride, each window is encoded
(512-token limit, masked mean pooling, L2-normalised), and a pair is scored by
the mean of the top-8 query-window nearest-candidate cosines. UniXcoder uses
its documented encoder-only input format at a pinned checkpoint revision;
GraphCodeBERT receives no data-flow inputs and is therefore a sequence-only
ablation. Window selection and pooling are benchmark adaptations.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .base import Detector, Unavailable


def window_lines(text: str, chunk_chars: int) -> list[str]:
    windows, buf, size = [], [], 0
    for line in text.splitlines(keepends=True):
        if buf and size + len(line) > chunk_chars:
            windows.append("".join(buf))
            buf, size = [], 0
        buf.append(line)
        size += len(line)
    if buf and "".join(buf).strip():
        windows.append("".join(buf))
    return windows


def stride_select(items: list[str], limit: int) -> list[str]:
    if len(items) <= limit:
        return items
    return [items[int(round(i))] for i in np.linspace(0, len(items) - 1, num=limit)]


def repository_windows(files: dict[str, str], chunk_chars: int, max_windows: int) -> list[str]:
    chunks: list[str] = []
    for path in sorted(files):
        if files[path].strip():
            chunks.extend(window_lines(files[path], chunk_chars))
    return stride_select(chunks, max_windows)


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    return mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)


def topk_pool(query: np.ndarray, cand: np.ndarray, top_k: int) -> float:
    """Mean of the top-k best-match cosines of the query windows."""
    if query.size == 0 or cand.size == 0:
        raise Unavailable("no encodable windows")
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        best = (query @ cand.T).max(axis=1)
    k = int(min(max(top_k, 1), best.size))
    return float(np.partition(best, best.size - k)[-k:].mean())


class _Encoder:
    """HuggingFace encoder with masked mean pooling (CodeBERT / GraphCodeBERT)."""

    def __init__(self, name: str, revision: str | None, max_tokens: int, batch_size: int):
        self.name, self.revision = name, revision
        self.max_tokens, self.batch_size = max_tokens, batch_size
        self.model = self.tok = self.torch = None

    def _device(self):
        torch = self.torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(self.name, revision=self.revision)
        self.model = AutoModel.from_pretrained(self.name, revision=self.revision).to(self._device()).eval()

    def encode(self, texts: list[str]) -> np.ndarray:
        self.load()
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                enc = self.tok(texts[i:i + self.batch_size], padding=True, truncation=True,
                               max_length=self.max_tokens, return_tensors="pt")
                enc = {k: v.to(self.model.device) for k, v in enc.items()}
                hidden = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                out.append(((hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)).float().cpu().numpy())
        return l2_normalize(np.vstack(out).astype(np.float32))


class _UniXcoderEncoder(_Encoder):
    """UniXcoder encoder-only recipe: ``<cls> <encoder-only> <sep> code <sep>``."""

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import RobertaConfig, RobertaModel, RobertaTokenizer
        self.torch = torch
        config = RobertaConfig.from_pretrained(self.name, revision=self.revision)
        config.is_decoder = True
        self.tok = RobertaTokenizer.from_pretrained(self.name, revision=self.revision)
        self.tok.add_tokens(["<mask0>"], special_tokens=True)
        self.model = RobertaModel.from_pretrained(self.name, revision=self.revision, config=config,
                                                  attn_implementation="eager").to(self._device()).eval()

    def _ids(self, text: str) -> list[int]:
        code = self.tok.tokenize(text)[: self.max_tokens - 4]
        seq = [self.tok.cls_token, "<encoder-only>", self.tok.sep_token, *code, self.tok.sep_token]
        return self.tok.convert_tokens_to_ids(seq)

    def encode(self, texts: list[str]) -> np.ndarray:
        self.load()
        torch, out = self.torch, []
        pad = self.model.config.pad_token_id
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                rows = [self._ids(t) for t in texts[i:i + self.batch_size]]
                width = max(map(len, rows))
                ids = torch.tensor([r + [pad] * (width - len(r)) for r in rows], device=self.model.device)
                valid = ids.ne(pad)
                hidden = self.model(ids, attention_mask=valid.unsqueeze(1) & valid.unsqueeze(2)).last_hidden_state
                out.append(((hidden * valid.unsqueeze(-1)).sum(1) / valid.sum(1).unsqueeze(-1)).float().cpu().numpy())
        return l2_normalize(np.vstack(out))


class EmbeddingDetector(Detector):
    family = "embedding"

    def __init__(self, store, cfg):
        super().__init__(store, cfg)
        e = cfg["evaluate"]["embedding"]
        ck = e["checkpoints"][self.name]
        cls = _UniXcoderEncoder if ck.get("recipe") == "encoder-only" else _Encoder
        self.encoder = cls(ck["name"], ck.get("revision"), int(e["max_tokens"]), int(e["batch_size"]))
        self.windows, self.window_chars, self.top_k = int(e["windows"]), int(e["window_chars"]), int(e["top_k"])
        self.cache_dir = Path(cfg.path("data_root")) / "cache" / "embeddings" / self.name
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._vecs: dict[str, np.ndarray] = {}

    def _cache_key(self, chunks: list[str]) -> str:
        meta = json.dumps([self.encoder.name, self.encoder.revision, self.encoder.max_tokens], sort_keys=True)
        h = hashlib.sha256(meta.encode())
        for c in chunks:
            h.update(hashlib.sha256(c.encode("utf-8", "replace")).digest())
        return h.hexdigest()

    def vectors(self, key: str) -> np.ndarray:
        if key not in self._vecs:
            chunks = repository_windows(self.store.files(key), self.window_chars, self.windows)
            if not chunks:
                self._vecs[key] = np.zeros((0, 0), np.float32)
            else:
                f = self.cache_dir / f"{self._cache_key(chunks)}.npy"
                if f.is_file():
                    self._vecs[key] = np.load(f)
                else:
                    self._vecs[key] = self.encoder.encode(chunks)
                    np.save(f, self._vecs[key])
        return self._vecs[key]

    def similarity(self, query: str, candidate: str) -> float:
        return topk_pool(self.vectors(query), self.vectors(candidate), self.top_k)


class UniXcoder(EmbeddingDetector):
    name = "unixcoder"


class CodeBERT(EmbeddingDetector):
    name = "codebert"


class GraphCodeBERT(EmbeddingDetector):
    name = "graphcodebert"
