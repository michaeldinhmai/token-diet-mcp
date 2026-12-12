"""Measure where the semantic-cache threshold should sit for the active embedder.

Each pair is (stored query, new query, should_hit). should_hit pairs ask the same thing in
other words; the rest are near misses that share most of their words but need a different
answer, which is exactly what a too-low threshold would wrongly serve from cache.
"""

from __future__ import annotations

from dataclasses import dataclass

from tokendiet.result_cache.embeddings import Embedder

PAIRS: list[tuple[str, str, bool]] = [
    # same question, reworded
    ("how do I sort a list of dicts by a key in python", "python sort list of dictionaries by key", True),
    ("what does git rebase --onto do", "explain git rebase --onto", True),
    ("how to read a file line by line in go", "golang read file line by line", True),
    ("react useEffect cleanup function example", "example of a cleanup function in a React useEffect", True),
    ("fastapi how to add CORS middleware", "how do I enable CORS in FastAPI", True),
    ("difference between let and const in javascript", "javascript let vs const", True),
    ("how to undo the last git commit but keep changes", "git undo last commit keep changes", True),
    ("sqlite enable WAL mode", "how do I turn on write-ahead logging in sqlite", True),
    ("docker remove all stopped containers", "how to delete every stopped docker container", True),
    ("what is the default port for postgres", "postgresql default port number", True),
    ("typescript make all properties optional", "how to make every field of a type optional in TypeScript", True),
    ("pandas drop rows with NaN", "remove rows containing NaN values from a pandas dataframe", True),
    # near misses: same topic and words, different answer
    ("how do I sort a list of dicts by a key in python", "how do I sort a dict by value in python", False),
    ("what does git rebase --onto do", "what does git merge --squash do", False),
    ("how to read a file line by line in go", "how to read a file line by line in rust", False),
    ("react useEffect cleanup function example", "react useMemo example", False),
    ("fastapi how to add CORS middleware", "flask how to add CORS headers", False),
    ("difference between let and const in javascript", "difference between let and var in javascript", False),
    ("how to undo the last git commit but keep changes", "how to undo the last git push", False),
    ("sqlite enable WAL mode", "sqlite enable foreign keys", False),
    ("docker remove all stopped containers", "docker remove all unused images", False),
    ("what is the default port for postgres", "what is the default port for mysql", False),
    ("typescript make all properties optional", "typescript make all properties readonly", False),
    ("pandas drop rows with NaN", "pandas fill NaN with zero", False),
]


@dataclass(frozen=True, slots=True)
class Calibration:
    model: str
    rows: list[tuple[float, bool, str, str]]
    min_hit: float       # lowest similarity among should-hit pairs
    max_miss: float      # highest similarity among near misses
    suggested: float     # threshold that separates them, or the safest one if they overlap
    hits_at: dict[float, tuple[int, int]]  # threshold -> (paraphrases served, near misses wrongly served)


def calibrate(embedder: Embedder, current: float) -> Calibration:
    texts = sorted({t for a, b, _ in PAIRS for t in (a, b)})
    vecs = dict(zip(texts, embedder.embed(texts), strict=True))
    rows = []
    for a, b, should in PAIRS:
        va, vb = vecs[a], vecs[b]
        rows.append((round(sum(x * y for x, y in zip(va, vb, strict=True)), 4), should, a, b))
    rows.sort(key=lambda r: -r[0])
    hits = [s for s, ok, _, _ in rows if ok]
    misses = [s for s, ok, _, _ in rows if not ok]
    min_hit, max_miss = min(hits), max(misses)
    # Never suggest a threshold that serves a near miss: a wrong cached answer costs more than a miss.
    suggested = round(max_miss + 0.01, 2) if min_hit <= max_miss else round((min_hit + max_miss) / 2, 2)
    suggested = min(max(suggested, 0.5), 1.0)
    grid = sorted({0.8, 0.85, 0.88, 0.9, 0.92, 0.95, current, suggested})
    hits_at = {t: (sum(s >= t for s in hits), sum(s >= t for s in misses)) for t in grid}
    return Calibration(embedder.model, rows, min_hit, max_miss, suggested, hits_at)


def render(cal: Calibration, current: float) -> str:
    n_hit = sum(1 for r in cal.rows if r[1])
    n_miss = len(cal.rows) - n_hit
    out = [f"embedder: {cal.model}", "", "  sim   want  pair"]
    for sim, ok, a, b in cal.rows:
        out.append(f"  {sim:.3f} {'hit ' if ok else 'miss'}  {a!r} ~ {b!r}")
    out += ["", f"lowest paraphrase {cal.min_hit:.3f}, highest near miss {cal.max_miss:.3f}", "",
            "threshold  paraphrases served  near misses served (wrong answers)"]
    for t, (h, m) in cal.hits_at.items():
        mark = "  <- current" if t == current else ("  <- suggested" if t == cal.suggested else "")
        out.append(f"  {t:.2f}     {h:>2}/{n_hit}               {m:>2}/{n_miss}{mark}")
    out.append("")
    out.append(f"suggested TOKENDIET_SIMILARITY={cal.suggested:.2f} (the lowest value that serves no near miss)")
    return "\n".join(out)
