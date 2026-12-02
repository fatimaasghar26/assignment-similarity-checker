"""Tests for preprocessing/normalizer.py and preprocessing/stopwords.py."""

import pytest

from preprocessing.normalizer import (
    normalize_token,
    preprocess,
    remove_stop_words,
    tokenize_with_offsets,
)
from preprocessing.stopwords import STOP_WORDS


# ---- tokenize_with_offsets ----------------------------------------------

@pytest.mark.parametrize("text", [
    "Hello,   World! It's DAA.",
    "  leading and trailing  ",
    "line one\nline two\r\n\ttabbed",
    "‘Quoted’ words and \"double quotes\"",
    "",
])
def test_offsets_point_back_to_original_text(text):
    for word, start, end in tokenize_with_offsets(text):
        assert text[start:end] == word


def test_tokenize_splits_on_punctuation_and_whitespace():
    words = [w for w, _, _ in tokenize_with_offsets("a,b;c  d\n\ne--f(g)")]
    assert words == ["a", "b", "c", "d", "e", "f", "g"]


def test_tokenize_keeps_inner_apostrophes_but_trims_quote_marks():
    text = "'hello' it's ’world’"
    tokens = tokenize_with_offsets(text)
    assert [w for w, _, _ in tokens] == ["hello", "it's", "world"]
    # The quote marks around 'hello' are outside the highlighted span.
    assert tokens[0][1:] == (1, 6)


def test_tokenize_keeps_digits_and_unicode_letters():
    words = [w for w, _, _ in tokenize_with_offsets("café naïve O(n2) 2024")]
    assert words == ["café", "naïve", "O", "n2", "2024"]


def test_tokenize_keeps_decomposed_accents_in_one_word():
    text = "café au lait"  # "café" written as e + combining accent
    assert tokenize_with_offsets(text)[0] == ("café", 0, 5)


def test_tokenize_only_punctuation_gives_no_tokens():
    assert tokenize_with_offsets("... !!! --- ' ''") == []


# ---- normalize_token ----------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("Hello", "hello"),
    ("Student's", "students"),
    ("DON’T", "dont"),
    ("ABC123", "abc123"),
])
def test_normalize_token(raw, expected):
    assert normalize_token(raw) == expected


# ---- remove_stop_words --------------------------------------------------

def test_remove_stop_words_keeps_order_and_offsets():
    tokens = [("the", 0, 3), ("cat", 4, 7), ("and", 8, 11), ("dog", 12, 15)]
    assert remove_stop_words(tokens, {"the", "and"}) == [("cat", 4, 7), ("dog", 12, 15)]


# ---- preprocess ---------------------------------------------------------

def test_preprocess_normalises_and_removes_stop_words():
    tokens, offsets = preprocess("The Quick, brown FOX!", remove_stopwords=True)
    assert tokens == ["quick", "brown", "fox"]
    assert offsets == [(4, 9), (11, 16), (17, 20)]


def test_preprocess_offsets_map_tokens_to_original_words():
    text = "Dynamic   Programming,\nand HASHING are taught in DAA."
    tokens, offsets = preprocess(text)
    assert len(tokens) == len(offsets)
    for token, (start, end) in zip(tokens, offsets):
        assert normalize_token(text[start:end]) == token


def test_preprocess_can_keep_stop_words():
    tokens, _ = preprocess("The cat and the hat", remove_stopwords=False)
    assert tokens == ["the", "cat", "and", "the", "hat"]


def test_preprocess_removes_contractions_listed_as_stop_words():
    tokens, _ = preprocess("I don't think it's copied")
    assert tokens == ["think", "copied"]


def test_preprocess_custom_stop_words():
    tokens, _ = preprocess("alpha beta gamma", stop_words={"beta"})
    assert tokens == ["alpha", "gamma"]


@pytest.mark.parametrize("text", ["", "   \n\t ", "!!! ...", "the and of"])
def test_preprocess_empty_results(text):
    assert preprocess(text) == ([], [])


def test_preprocess_same_tokens_despite_formatting_differences():
    # Copying with changed case, punctuation and spacing must still match.
    original = "Merge sort divides the array into two halves."
    disguised = "MERGE-SORT   divides THE array, into two halves!!"
    assert preprocess(original)[0] == preprocess(disguised)[0]


# ---- stop-word list -----------------------------------------------------

def test_stop_words_are_in_normalised_form():
    for word in STOP_WORDS:
        assert word == normalize_token(word)
        assert word.isalnum()


def test_real_words_are_not_stop_words():
    # Apostrophe-free forms of I'll / we'll / she'll are real words.
    for word in ["ill", "well", "shell", "algorithm", "data"]:
        assert word not in STOP_WORDS
