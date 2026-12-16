"""Task-local BM25 and deterministic per-question candidate merging."""

import math
import re
from collections import Counter
from dataclasses import dataclass

from deep_research_agent.chunking import Chunk

_TERMS = re.compile(r"[\u3400-\u9fff]+|(?:--)?[a-z0-9_]+(?:[.-][a-z0-9_]+)*")


def terms(text: str) -> list[str]:
    result = []
    for word in _TERMS.findall(text.casefold()):
        if "\u3400" <= word[0] <= "\u9fff" and len(word) > 1:
            result.extend(word[i : i + 2] for i in range(len(word) - 1))
        else:
            result.append(word)
    result.extend(re.findall(r"\bmcs\s+\d+\b", text.casefold()))
    return result


@dataclass
class Ranking:
    ordered: list[Chunk]


class BM25Index:
    """Immutable statistics reusable across queries against the same release."""

    def __init__(self, chunks: list[Chunk]):
        frequencies = []
        df = Counter()
        for chunk in chunks:
            span = chunk.span
            features = [*span.heading_path, chunk.header.text if chunk.header else "", span.text]
            counts = Counter(terms("\n".join(features)))
            frequencies.append(counts)
            df.update(counts.keys())
        n = len(chunks)
        avg = sum(c.total() for c in frequencies) / max(n, 1) or 1
        idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

        self.chunks = chunks
        self.statistics = (frequencies, idf, avg)

    def rank(self, question: str, queries: list[str]) -> Ranking:
        frequencies, idf, avg = self.statistics
        chunks = self.chunks
        n = len(chunks)
        scores = [0.0] * n
        preferred = []
        for q in dict.fromkeys([*queries, question]):
            tokens = sorted(set(terms(q)) & idf.keys())
            values = []
            for index, counts in enumerate(frequencies):
                norm = 1.5 * (0.25 + 0.75 * counts.total() / avg)
                score = sum(idf[t] * counts[t] * 2.5 / (counts[t] + norm) for t in tokens)
                values.append(score)
                scores[index] = max(scores[index], score)
            if any(values) and q in queries:
                preferred.append(max(range(n), key=values.__getitem__))
        order = sorted(range(n), key=lambda i: -scores[i])
        # Remove duplicate locations. Content duplicates are suppressed when packing.
        return Ranking([chunks[i] for i in dict.fromkeys(preferred + order) if scores[i]])


def rank(chunks: list[Chunk], question: str, queries: list[str]) -> Ranking:
    return BM25Index(chunks).rank(question, queries)
