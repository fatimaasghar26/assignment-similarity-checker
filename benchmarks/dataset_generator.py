"""Synthetic submission datasets with planted plagiarism, for benchmarks and demos.

Each dataset mixes original documents with plagiarised copies of some of them.
A copy takes part (or all) of its source and disguises it with:
    - word insertions   (an extra random word after some words)
    - word deletions    (some words dropped)
    - synonym swaps     ("use" -> "utilize", "fast" -> "quick", ...)
and fills the rest with its own new text. Because the planted pairs are
known, the benchmark can measure precision and recall.

Usage (writes .txt files + ground_truth.csv, e.g. for a demo upload):
    python -m benchmarks.dataset_generator --docs 20 --out data/samples
"""

from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass, field
from pathlib import Path

# ---- word pools ---------------------------------------------------------------

# Topic words: shared by every document, as in a real class answering one prompt.
CONTENT_WORDS = """
algorithm array element index value key list node tree graph edge vertex path
cycle root leaf child parent height depth level search sort merge split divide
conquer combine recursion base case problem subproblem solution answer table
memo cache store result compute calculate time space memory complexity bound
growth input output size length string pattern text window hash function bucket
collision chain probe load factor prime modulus base power polynomial rolling
match compare equal different sequence subsequence substring common longest
shortest distance weight cost greedy choice optimal dynamic programming
approach method technique strategy step phase pass loop iteration nested
outer inner constant linear quadratic cubic logarithmic exponential worst
average best analysis proof induction invariant correctness termination heap
priority queue stack push pop insert delete remove update maximum minimum
parent swap pivot partition quick bubble selection insertion stable order
ascending descending binary half middle left right boundary range interval
matrix row column cell fill bottom top backtrack trace record count frequency
number integer total sum product difference ratio fraction percentage score
similarity document word phrase sentence paragraph student assignment report
submission check detect copy plagiarism filter rank threshold signal noise
efficient fast slow simple complex important useful clear show explain
describe consider assume suppose obtain produce require use need make build
create design implement test run measure observe improve reduce increase
""".split()

FUNCTION_WORDS = """
the a an of to in is it that this and or but for on with as by at from be are
was were we each which when then so if can will must also only every all some
""".split()

# Synonym swaps used to disguise copies (each key is in CONTENT_WORDS).
SYNONYMS: dict[str, str] = {
    "use": "utilize", "fast": "quick", "slow": "sluggish", "show": "demonstrate",
    "explain": "clarify", "describe": "outline", "compute": "evaluate",
    "calculate": "determine", "problem": "task", "solution": "answer",
    "method": "procedure", "approach": "strategy", "technique": "way",
    "important": "crucial", "simple": "basic", "complex": "complicated",
    "efficient": "effective", "result": "outcome", "build": "construct",
    "create": "generate", "make": "produce", "need": "require",
    "improve": "enhance", "reduce": "decrease", "increase": "raise",
    "check": "verify", "detect": "identify", "store": "keep", "remove": "erase",
    "maximum": "largest", "minimum": "smallest", "total": "overall",
    "step": "stage", "phase": "period", "useful": "helpful", "clear": "obvious",
    "observe": "notice", "measure": "assess", "design": "plan", "test": "examine",
    "obtain": "get", "consider": "examine", "list": "sequence", "number": "quantity",
    "split": "divide", "combine": "join", "record": "note", "middle": "center",
}


def _zipf_weights(size: int, exponent: float = 1.0) -> list[float]:
    """Weight 1/(rank+1)^exponent: a few common words, a long tail of rare ones."""
    return [1.0 / (rank + 1) ** exponent for rank in range(size)]


# ---- documents ------------------------------------------------------------------

def generate_sentences(word_count: int, rng: random.Random) -> list[list[str]]:
    """Random sentences (lists of words) totalling about word_count words.

    About a third of the words are function words (removed later as stop
    words); topic words follow a Zipf distribution, so unrelated documents
    still share common words, as real essays on one topic do.

    Time:  O(word_count).
    """
    topic = CONTENT_WORDS[:]
    rng.shuffle(topic)
    weights = _zipf_weights(len(topic))
    sentences: list[list[str]] = []
    produced = 0
    while produced < word_count:
        length = min(rng.randint(8, 18), word_count - produced)
        sentence = [rng.choice(FUNCTION_WORDS) if rng.random() < 0.33
                    else rng.choices(topic, weights)[0] for _ in range(length)]
        sentences.append(sentence)
        produced += length
    return sentences


def sentences_to_text(sentences: list[list[str]]) -> str:
    """Join sentences into text with capitals, full stops and paragraphs."""
    out: list[str] = []
    for index, words in enumerate(sentences):
        if not words:
            continue
        sentence = " ".join(words)
        out.append(sentence[0].upper() + sentence[1:] + ".")
        if index % 6 == 5:
            out.append("\n\n")
    return " ".join(out).replace(" \n\n ", "\n\n").strip()


@dataclass
class CopyParams:
    """How a plagiarised copy was disguised (recorded in the ground truth)."""

    copy_fraction: float     # share of the source's sentences copied
    insert_rate: float
    delete_rate: float
    synonym_rate: float


def disguise(words: list[str], params: CopyParams, rng: random.Random) -> list[str]:
    """Apply deletions, synonym swaps and insertions to a copied sentence.

    Time:  O(len(words)).
    """
    out: list[str] = []
    for word in words:
        if rng.random() < params.delete_rate:
            continue
        if word in SYNONYMS and rng.random() < params.synonym_rate:
            word = SYNONYMS[word]
        out.append(word)
        if rng.random() < params.insert_rate:
            out.append(rng.choice(CONTENT_WORDS))
    return out or words[:1]


def make_plagiarised_copy(source: list[list[str]], params: CopyParams,
                          rng: random.Random) -> list[list[str]]:
    """Copy a contiguous block of the source's sentences, disguise them, and
    surround them with new text so the copy has about the source's length.

    Time:  O(L).
    """
    count = max(1, round(len(source) * params.copy_fraction))
    start = rng.randint(0, len(source) - count)
    copied = [disguise(s, params, rng) for s in source[start:start + count]]
    own_words = sum(len(s) for s in source) - sum(len(s) for s in copied)
    own = generate_sentences(own_words, rng) if own_words > 0 else []
    cut = rng.randint(0, len(own))
    return own[:cut] + copied + own[cut:]


# ---- datasets --------------------------------------------------------------------

@dataclass
class Dataset:
    """A batch of submissions and the pairs that were deliberately plagiarised."""

    documents: list[tuple[str, str]]                       # (filename, text)
    planted: set[tuple[int, int]] = field(default_factory=set)   # (i, j), i < j
    params: dict[tuple[int, int], CopyParams] = field(default_factory=dict)


def generate_dataset(num_docs: int, min_words: int = 300, max_words: int = 800,
                     plagiarism_rate: float = 0.2, seed: int = 42,
                     edit_level: str = "mixed") -> Dataset:
    """Generate a reproducible dataset with planted plagiarised pairs.

    Args:
        num_docs: Number of documents d.
        min_words, max_words: Length range of each original document.
        plagiarism_rate: Share of documents that are copies (at least 1 copy
            when num_docs >= 2). Each source is copied at most once, so the
            planted pairs are exactly the (source, copy) pairs.
        seed: Random seed.
        edit_level: "light", "heavy" or "mixed" (random per copy).

    Returns:
        Dataset with shuffled documents named student_001.txt, ...

    Time:  O(num_docs * max_words).
    """
    rng = random.Random(seed)
    copies = min(num_docs // 2, max(1 if num_docs >= 2 else 0, round(num_docs * plagiarism_rate)))
    originals = num_docs - copies

    docs: list[list[list[str]]] = [generate_sentences(rng.randint(min_words, max_words), rng)
                                   for _ in range(originals)]
    sources = rng.sample(range(originals), copies)
    pairs: list[tuple[int, int, CopyParams]] = []
    for source in sources:
        level = edit_level if edit_level != "mixed" else rng.choice(["light", "heavy"])
        if level == "light":
            params = CopyParams(rng.uniform(0.8, 1.0), rng.uniform(0.0, 0.05),
                                rng.uniform(0.0, 0.05), rng.uniform(0.1, 0.3))
        else:
            params = CopyParams(rng.uniform(0.5, 0.8), rng.uniform(0.05, 0.12),
                                rng.uniform(0.05, 0.12), rng.uniform(0.3, 0.6))
        docs.append(make_plagiarised_copy(docs[source], params, rng))
        pairs.append((source, len(docs) - 1, params))

    order = list(range(num_docs))
    rng.shuffle(order)                       # position -> original index
    new_index = {old: new for new, old in enumerate(order)}
    documents = [(f"student_{pos + 1:03d}.txt", sentences_to_text(docs[old]))
                 for pos, old in enumerate(order)]
    dataset = Dataset(documents=documents)
    for source, copy, params in pairs:
        i, j = sorted((new_index[source], new_index[copy]))
        dataset.planted.add((i, j))
        dataset.params[(i, j)] = params
    return dataset


def write_dataset(dataset: Dataset, directory: str | Path) -> None:
    """Save each document as a .txt file plus ground_truth.csv of planted pairs."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    for name, text in dataset.documents:
        (out / name).write_text(text, encoding="utf-8")
    with open(out / "ground_truth.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["doc_a", "doc_b", "copy_fraction", "insert_rate",
                         "delete_rate", "synonym_rate"])
        for (i, j) in sorted(dataset.planted):
            p = dataset.params[(i, j)]
            writer.writerow([dataset.documents[i][0], dataset.documents[j][0],
                             f"{p.copy_fraction:.2f}", f"{p.insert_rate:.2f}",
                             f"{p.delete_rate:.2f}", f"{p.synonym_rate:.2f}"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write a synthetic submission dataset.")
    parser.add_argument("--docs", type=int, default=20)
    parser.add_argument("--out", default="data/samples")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    dataset = generate_dataset(args.docs, seed=args.seed)
    write_dataset(dataset, args.out)
    print(f"Wrote {args.docs} documents and {len(dataset.planted)} planted pairs to {args.out}")


if __name__ == "__main__":
    main()
