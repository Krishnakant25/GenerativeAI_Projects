"""Guards against the semantic cache's known failure class.

The cache eval (``docs/cache-eval.md``) shows embedding cosine cannot separate a specific class
of prompt pairs from genuine paraphrases: **polarity flips** (enable/disable, start/stop, scale
up/down) and **argument swaps** (``convert 10 km to miles`` vs ``convert 10 miles to km``). These
differ by one token or word order yet mean the opposite, and score 0.98+ — above real paraphrases.

Rather than push the threshold so high the cache does nothing, we accept a high-recall threshold
and reject a candidate hit when a cheap lexical guard fires. This trades a little recall (genuine
hits that happen to contain an antonym) for driving the false-hit rate toward zero — the right
trade, since a wrong hit is worse than a miss.

Deliberately simple and explainable, not a learned model. Its cost is measured, not assumed:
the eval reports recall both with and without the guard.
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+")

# Relational words whose operands are order-sensitive ("A to B" ≠ "B to A"). Only when one of
# these is present does a token reordering signal an argument swap rather than a harmless
# rephrasing ("please reset password" vs "reset password please").
_DIRECTIONAL = {"to", "from", "into", "than", "versus", "vs", "over", "minus"}

# Order-insensitive antonym / polarity pairs. If one prompt contains a word and the other
# contains its opposite, they request opposite actions and must not share a cached answer.
_ANTONYMS: list[frozenset[str]] = [
    frozenset(p)
    for p in [
        ("up", "down"),
        ("increase", "decrease"),
        ("enable", "disable"),
        ("start", "stop"),
        ("start", "end"),
        ("begin", "end"),
        ("open", "close"),
        ("add", "remove"),
        ("create", "delete"),
        ("install", "uninstall"),
        ("encrypt", "decrypt"),
        ("zip", "unzip"),
        ("mount", "unmount"),
        ("connect", "disconnect"),
        ("import", "export"),
        ("read", "write"),
        ("buy", "sell"),
        ("apply", "rollback"),
        ("merge", "delete"),
        ("freezing", "boiling"),
        ("maximum", "minimum"),
        ("first", "last"),
        ("before", "after"),
        ("more", "less"),
        ("allow", "deny"),
        ("lock", "unlock"),
        ("show", "hide"),
        ("forward", "backward"),
        ("login", "logout"),
        ("grant", "revoke"),
        ("accept", "reject"),
        ("valid", "invalid"),
    ]
]


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def is_suspicious_pair(text_a: str, text_b: str) -> bool:
    """True if the pair looks like a polarity flip or argument swap and must NOT be a cache hit."""
    ta, tb = _tokens(text_a), _tokens(text_b)
    set_a, set_b = set(ta), set(tb)

    # Argument swap: identical bag of tokens in a different order, *and* an order-sensitive
    # relational word or two numbers present (e.g. "10 km to miles" vs "10 miles to km").
    # Without a directional cue a reordering is just a rephrasing and is left alone.
    if set_a == set_b and ta != tb:
        numbers = sum(tok.isdigit() for tok in ta)
        if (set_a & _DIRECTIONAL) or numbers >= 2:
            return True

    # Polarity flip: one side has a word, the other its antonym.
    for anto in _ANTONYMS:
        x = anto & set_a
        y = anto & set_b
        # A flip means each side carries a *different* member of the antonym pair.
        if x and y and x != y:
            return True

    return False
