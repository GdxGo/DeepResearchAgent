"""Optional local cross-encoders. Never fetch remote weights during research."""

from pathlib import Path
from threading import Lock


class PairModel:
    """One logit for relevance, or explicitly named three-way NLI logits."""

    def __init__(self, directory: Path):
        self.path = directory
        self.lock = Lock()
        self._model = None

    def predict(self, pairs: list[tuple[str, str]], *, nli: bool) -> list[float]:
        if not self.path.is_dir():
            raise FileNotFoundError("Missing local pair model")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        with self.lock, torch.inference_mode():
            if self._model is None:
                directory = str(self.path.resolve())
                self.tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    directory, local_files_only=True, use_safetensors=True
                ).eval()
            labels = [
                self._model.config.id2label[i].lower() for i in range(self._model.config.num_labels)
            ]
            if nli and (
                len(labels) != 3 or set(labels) != {"entailment", "neutral", "contradiction"}
            ):
                raise ValueError("NLI model needs explicit id2label")
            if not nli and len(labels) != 1:
                raise ValueError("Expected a single relevance logit")
            scores = []
            for start in range(0, len(pairs), 4):
                batch = self.tokenizer(
                    pairs[start : start + 4],
                    padding=True,
                    truncation=not nli,
                    max_length=None if nli else 512,
                    return_tensors="pt",
                )
                if nli and batch["input_ids"].shape[1] > 512:
                    # Cropping a premise or a hypothesis can reverse its meaning.
                    raise ValueError("NLI pair exceeds context window")
                logits = self._model(**batch).logits
                if not torch.isfinite(logits).all():
                    raise ValueError("Non-finite pair score")
                if nli:
                    scores.extend(logits.softmax(-1)[:, labels.index("contradiction")].tolist())
                else:
                    scores.extend(logits[:, 0].tolist())
            return scores
