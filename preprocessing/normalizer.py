"""Normalise raw text into tokens, keeping each token's position in the original.

Pipeline: tokenize_with_offsets -> normalize_token -> remove_stop_words.

The offsets are what make highlighting possible: the algorithms work on token
indices, and offsets[i] maps token i back to its characters in raw_text.

Example:
    text   = "The Student's  answer, copied!"
    tokens = ["students", "answer", "copied"]      ("the" is a stop word)
    offsets= [(4, 13), (15, 21), (23, 29)]          text[4:13] == "Student's"
"""

from __future__ import annotations

import unicodedata
from typing import AbstractSet

from preprocessing.stopwords import STOP_WORDS

# Straight and typographic apostrophes, which Word inserts automatically.
APOSTROPHES = frozenset("'’")


def _is_word_char(ch: str) -> bool:
    """True for letters, digits, apostrophes and combining accents.

    Combining marks (Unicode category M*) are kept so a decomposed "é"
    (e + U+0301) stays one word.

    Time:  O(1).
    """
    return ch.isalnum() or ch in APOSTROPHES or unicodedata.category(ch)[0] == "M"


def tokenize_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Split text into words with one left-to-right scan.

    A word is a maximal run of letters, digits or apostrophes; everything else
    (spaces, punctuation, hyphens, line breaks) separates words, which also
    removes extra whitespace. Apostrophes at the edges of a word are quotes,
    not part of the word, so they are trimmed and the offsets exclude them.

    Args:
        text: Raw document text.

    Returns:
        (word, start, end) triples in order; text[start:end] == word.

    Time:  O(L), L = len(text). Each character is visited once by the scan
           and at most once more by the edge trimming.
    Space: O(L).
    """
    tokens: list[tuple[str, int, int]] = []
    length = len(text)
    i = 0
    while i < length:
        # Skip separators.
        if not _is_word_char(text[i]):
            i += 1
            continue

        # Extend the run of word characters.
        start = i
        while i < length and _is_word_char(text[i]):
            i += 1
        end = i

        # Trim quote marks at the edges: 'hello' -> hello.
        while start < end and text[start] in APOSTROPHES:
            start += 1
        while end > start and text[end - 1] in APOSTROPHES:
            end -= 1

        if start < end:
            tokens.append((text[start:end], start, end))
    return tokens


def normalize_token(word: str) -> str:
    """Lower-case a word and strip apostrophes ("Student's" -> "students").

    Args:
        word: One raw word.

    Returns:
        The normalised word (may be empty).

    Time:  O(len(word)).
    Space: O(len(word)).
    """
    chars = []
    for ch in word.lower():
        if ch not in APOSTROPHES:
            chars.append(ch)
    return "".join(chars)


def remove_stop_words(tokens: list[tuple[str, int, int]],
                      stop_words: AbstractSet[str]) -> list[tuple[str, int, int]]:
    """Drop tokens whose word is a stop word, keeping order and offsets.

    Args:
        tokens: (word, start, end) triples, already normalised.
        stop_words: Words to drop (lower-case, without apostrophes).

    Returns:
        The remaining triples.

    Time:  O(t) average, t = number of tokens (set lookup is O(1) average).
    Space: O(t).
    """
    kept = []
    for token in tokens:
        if token[0] not in stop_words:
            kept.append(token)
    return kept


def preprocess(text: str, remove_stopwords: bool = True,
               stop_words: AbstractSet[str] | None = None
               ) -> tuple[list[str], list[tuple[int, int]]]:
    """Full preprocessing of one document.

    Args:
        text: Raw document text.
        remove_stopwords: Whether to drop stop words.
        stop_words: Custom stop-word set; defaults to STOP_WORDS.

    Returns:
        (tokens, offsets): tokens[i] is a normalised word and offsets[i] its
        (start, end) span in text. Words that are empty after normalising
        are dropped.

    Time:  O(L).
    Space: O(L).
    """
    normalized: list[tuple[str, int, int]] = []
    for word, start, end in tokenize_with_offsets(text):
        word = normalize_token(word)
        if word:
            normalized.append((word, start, end))

    if remove_stopwords:
        normalized = remove_stop_words(
            normalized, STOP_WORDS if stop_words is None else stop_words)

    tokens = [word for word, _, _ in normalized]
    offsets = [(start, end) for _, start, end in normalized]
    return tokens, offsets
