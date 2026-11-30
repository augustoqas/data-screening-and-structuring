"""Grounding: make sure the model did not invent an order number or an amount.

The extracted entities (:attr:`~triage.schemas.TriageResult.order_ids` and
:attr:`~triage.schemas.TriageResult.amounts_brl`) are the fields a downstream system acts
on literally: it looks up that order, it refunds that amount. A hallucinated value there is
worse than a wrong category, because nothing downstream can tell it apart from a real one.

Schema validation cannot catch this: ``"99999"`` is a perfectly valid order id. The only
way to know whether it is real is to check it against the message the customer actually
sent. That is what this module does, for the two fields that must be grounded verbatim:

* ``order_ids`` - an identifier; it has to appear in the text, allowing for the same
  normalisation the schema applies (``#`` and whitespace removed, upper-cased).
* ``amounts_brl`` - a number; some number in the text has to equal it, allowing for
  Brazilian money formatting (``"R$ 1.299,90"`` is the amount ``1299.9``).

``products`` are deliberately *not* grounded: the taxonomy asks for a short paraphrased
name ("fone bluetooth"), which need not appear literally in the message.

A failed grounding check is recorded as a :class:`~triage.schemas.Violation` with severity
``error`` and left on the outcome. We flag rather than silently drop: removing an invented
value would hide the fact that the model fabricated one, and the whole point of this
project is that bad answers become visible data, not silent corrections. A team that would
rather strip the value can do so from the violation list; the detection is the hard part.
"""

from __future__ import annotations

import contextlib
import re

from triage.schemas import Severity, TriageResult, Violation

# Amounts are compared with a small tolerance so float formatting never causes a false
# "ungrounded": 0.5 cent is far below any real price difference.
_AMOUNT_TOLERANCE = 0.005

# A run of digits possibly containing thousands/decimal separators (e.g. "1.299,90", "50").
_NUMBER_TOKEN = re.compile(r"\d[\d.,]*\d|\d")


def _normalise_haystack(message: str) -> str:
    """Normalise the message the same way :class:`TriageResult` normalises an order id.

    Order ids are stored with whitespace and leading ``#`` removed and upper-cased, so the
    message is squashed the same way before the substring check. ``"pedido # 48 213"`` then
    contains the stored id ``"48213"``.
    """
    return re.sub(r"\s+", "", message).replace("#", "").upper()


def _parse_number_token(token: str) -> list[float]:
    """Every plausible numeric value a message token could denote.

    Brazilian notation uses ``.`` for thousands and ``,`` for decimals, but customers are
    inconsistent, so a token is read in more than one way and any reading counts as a
    match:

    * ``"349,90"`` -> ``349.9`` (comma is the decimal separator).
    * ``"1.299"``  -> ``1.299`` *and* ``1299`` (a dotted number is ambiguous: a decimal in
      one message, thousands in another).
    * ``"50"``     -> ``50``.
    """
    token = token.strip(".,")
    if not token:
        return []
    values: list[float] = []
    if "," in token:
        # A comma is unambiguously the decimal separator in pt-BR; dots are thousands.
        with contextlib.suppress(ValueError):
            values.append(float(token.replace(".", "").replace(",", ".")))
    else:
        with contextlib.suppress(ValueError):
            values.append(float(token))  # plain integer, or a dot read as a decimal point
        if "." in token:
            with contextlib.suppress(ValueError):
                values.append(float(token.replace(".", "")))  # dots read as thousands
    return values


def _candidate_amounts(message: str) -> list[float]:
    """Every numeric value that appears in the message, in any plausible reading."""
    candidates: list[float] = []
    for token in _NUMBER_TOKEN.findall(message):
        candidates.extend(_parse_number_token(token))
    return candidates


def check_grounding(message: str, result: TriageResult) -> list[Violation]:
    """Flag any extracted order id or amount that is not present in ``message``.

    Args:
        message: The exact customer text the model was given (before wrapping).
        result: The validated result whose entities are being checked.

    Returns:
        One :class:`Violation` per ungrounded value, in output order, order ids first.
        An empty list means every extracted entity is backed by the message.
    """
    violations: list[Violation] = []

    haystack = _normalise_haystack(message)
    for order_id in result.order_ids:
        if order_id not in haystack:
            violations.append(
                Violation(
                    rule="ungrounded_order_id",
                    severity=Severity.ERROR,
                    message=f"order id '{order_id}' does not appear in the message",
                )
            )

    candidates = _candidate_amounts(message)
    for amount in result.amounts_brl:
        if not any(abs(amount - c) < _AMOUNT_TOLERANCE for c in candidates):
            violations.append(
                Violation(
                    rule="ungrounded_amount",
                    severity=Severity.ERROR,
                    message=f"amount {amount} does not appear in the message",
                )
            )

    return violations
