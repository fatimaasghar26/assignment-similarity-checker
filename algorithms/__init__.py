"""Hand-written similarity algorithms (no difflib or plagiarism libraries).

All functions work on token-code lists (list[int]) produced by
algorithms.hashing.encode_tokens, so every word comparison is an O(1) int
comparison.
"""
