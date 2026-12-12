"""Text-overlap metrics for generated answers vs reference answers."""

import math
import re
from collections import Counter
from typing import List

_WORD = re.compile(r"\w+|[^\w\s]")


def tokenize(text: str) -> List[str]:
    return _WORD.findall(text.lower())


def corpus_bleu(references: List[str], hypotheses: List[str], max_n: int = 4) -> float:
    """Corpus-level BLEU-4 (Papineni et al. 2002), one reference per hypothesis, 0-100."""
    matches = [0] * max_n
    totals = [0] * max_n
    ref_len = hyp_len = 0
    for ref, hyp in zip(references, hypotheses):
        r, h = tokenize(ref), tokenize(hyp)
        ref_len += len(r)
        hyp_len += len(h)
        for n in range(1, max_n + 1):
            r_ngrams = Counter(tuple(r[i : i + n]) for i in range(len(r) - n + 1))
            h_ngrams = Counter(tuple(h[i : i + n]) for i in range(len(h) - n + 1))
            matches[n - 1] += sum((h_ngrams & r_ngrams).values())
            totals[n - 1] += max(len(h) - n + 1, 0)
    if hyp_len == 0 or min(matches) == 0:
        return 0.0
    log_precision = sum(math.log(m / t) for m, t in zip(matches, totals)) / max_n
    brevity = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    return 100 * brevity * math.exp(log_precision)


def token_f1(reference: str, hypothesis: str) -> float:
    """SQuAD-style word-overlap F1 between two answers, 0-1."""
    r, h = Counter(tokenize(reference)), Counter(tokenize(hypothesis))
    common = sum((r & h).values())
    if common == 0:
        return 0.0
    precision, recall = common / sum(h.values()), common / sum(r.values())
    return 2 * precision * recall / (precision + recall)
