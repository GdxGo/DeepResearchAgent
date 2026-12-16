"""Local, revision-pinned multilingual E5 encoder. No downloads at import or query time."""

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
DIM = 384
MAX_TOKENS = 512
ENCODER_ID = f"{MODEL}@{REVISION}:mean-l2:query-passage-v1"
FILES = {
    "1_Pooling/config.json": "987f7a67a38fa564c849bb5d277c52ab9088a84368fc0be31a354125aebb12a0",
    "config.json": "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959",
    "model.safetensors": "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
    "modules.json": "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04",
    "sentence_bert_config.json": "948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529",
    "special_tokens_map.json": "d05497f1da52c5e09554c0cd874037a083e1dc1b9cfd48034d1c717f1afc07a7",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "tokenizer_config.json": "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b",
}


class Encoder(Protocol):
    encoder_id: str

    def length(self, text: str) -> int: ...
    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


def download(directory: Path) -> Path:
    target = directory / REVISION

    def valid(name):
        path = target / name
        if not path.is_file():
            return False
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest() == FILES[name]

    missing = [name for name in FILES if not valid(name)]
    if missing:
        from huggingface_hub import snapshot_download

        snapshot_download(
            MODEL, revision=REVISION, allow_patterns=missing, local_dir=target, force_download=True
        )
        if not all(valid(name) for name in missing):
            raise ValueError("E5 file checksum mismatch")
    return target


def checked(values, count):
    vectors = np.asarray(values, dtype=np.float32)
    if vectors.shape != (count, DIM) or not np.isfinite(vectors).all():
        raise ValueError(f"Expected {count} finite vectors of dimension {DIM}")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Invalid embedding norm")
    return vectors / norms


class E5:
    encoder_id = ENCODER_ID

    def __init__(self, directory: Path):
        self.path = directory / REVISION
        self._model = None

    @property
    def model(self):
        if self._model is None:
            if not all((self.path / name).is_file() for name in FILES):
                raise FileNotFoundError("Run deep-research-kb download to cache E5 first")
            import torch
            from sentence_transformers import SentenceTransformer

            torch.set_num_threads(min(4, torch.get_num_threads()))
            self._model = SentenceTransformer(
                str(self.path.resolve()),
                device="cpu",
                local_files_only=True,
                model_kwargs={"use_safetensors": True},
            )
            if self._model.get_embedding_dimension() != DIM:
                raise ValueError("Unexpected E5 embedding dimension")
        return self._model

    def length(self, text):
        return len(self.model.tokenizer.encode(text, truncation=False, verbose=False))

    def encode(self, texts):
        if any(self.length(t) > MAX_TOKENS for t in texts):
            raise ValueError("E5 input exceeds its 512-token window")
        return self.model.encode(
            list(texts),
            batch_size=len(texts),
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )


def query_vector(encoder: Encoder, query: str):
    if not query.strip():
        raise ValueError("Empty query")
    return checked(encoder.encode(["query: " + query.strip()]), 1)[0]


def passage_input(text: str, headings: list[str], header: str) -> str:
    return "passage: " + "\n".join([*headings, *([header] if header else []), text])
