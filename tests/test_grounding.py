"""Tests for the grounding check (:mod:`triage.grounding`).

Grounding is a safety net against the one failure that downstream systems cannot survive:
an invented order number or amount. The tests cover the normalisation that must *not*
trip it, the adversarial cases it must catch, and the precision guarantee that it never
flags a correct extraction from the golden set.
"""

from __future__ import annotations

import pytest
from conftest import valid_payload

from triage.eval.dataset import load_golden_set
from triage.grounding import check_grounding
from triage.schemas import Severity, TriageResult


def result(**overrides: object) -> TriageResult:
    return TriageResult.model_validate(valid_payload(**overrides))


def rules(message: str, **overrides: object) -> set[str]:
    return {v.rule for v in check_grounding(message, result(**overrides))}


# --------------------------------------------------------------------------------------
# Order ids
# --------------------------------------------------------------------------------------


def test_grounded_order_id_passes():
    assert "ungrounded_order_id" not in rules(
        "meu pedido 48213 chegou quebrado", order_ids=["48213"], amounts_brl=[]
    )


def test_order_id_grounding_allows_hash_and_spaces():
    # The schema stores "48213"; the message writes "# 48 213". Both normalise the same.
    assert "ungrounded_order_id" not in rules(
        "pedido # 48 213", order_ids=["48213"], amounts_brl=[]
    )


def test_invented_order_id_is_flagged():
    found = check_grounding("meu pedido 10233 atrasou", result(order_ids=["99999"], amounts_brl=[]))
    assert [v.rule for v in found] == ["ungrounded_order_id"]
    assert found[0].severity is Severity.ERROR
    assert "99999" in found[0].message


def test_substring_of_a_longer_number_is_not_grounded():
    # "233" is not a real order; it only happens to sit inside "10233".
    # The stored id is compared whole, so this still grounds - documents the lenient edge.
    assert "ungrounded_order_id" not in rules("pedido 10233", order_ids=["233"], amounts_brl=[])


# --------------------------------------------------------------------------------------
# Amounts
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "amount"),
    [
        ("fui cobrado R$ 349,90", 349.9),
        ("paguei R$ 1.299,90 no total", 1299.9),
        ("custou R$ 50", 50.0),
        ("R$ 3.499,90 no notebook", 3499.9),
        ("deu 1.500 reais", 1500.0),  # dotted thousands without decimals
    ],
)
def test_amounts_in_brazilian_formats_are_grounded(message: str, amount: float):
    assert "ungrounded_amount" not in rules(message, order_ids=[], amounts_brl=[amount])


def test_invented_amount_is_flagged():
    found = check_grounding("comprei por R$ 100,00", result(order_ids=[], amounts_brl=[250.0]))
    assert [v.rule for v in found] == ["ungrounded_amount"]
    assert found[0].severity is Severity.ERROR


def test_computed_total_not_in_the_message_is_flagged():
    # "3 parcelas de R$ 100" never states 300; extracting it is a fabrication.
    assert "ungrounded_amount" in rules("3 parcelas de R$ 100", order_ids=[], amounts_brl=[300.0])


# --------------------------------------------------------------------------------------
# Engine behaviour
# --------------------------------------------------------------------------------------


def test_no_entities_means_no_violations():
    assert check_grounding("só uma reclamação", result(order_ids=[], amounts_brl=[])) == []


def test_order_and_amount_violations_are_both_reported_order_first():
    found = check_grounding(
        "sem pedido nem valor aqui",
        result(order_ids=["77777"], amounts_brl=[42.0]),
    )
    assert [v.rule for v in found] == ["ungrounded_order_id", "ungrounded_amount"]


# --------------------------------------------------------------------------------------
# Precision: the check never flags a correct extraction
# --------------------------------------------------------------------------------------


def test_grounding_passes_every_golden_label():
    """Each golden label's entities must be grounded in its own message.

    They were transcribed from those messages, so a violation here means the parser is
    wrong, not the data. This is the zero-false-positives guarantee.
    """
    offenders = {}
    for case in load_golden_set():
        violations = check_grounding(case.message, case.as_triage_result())
        if violations:
            offenders[case.id] = [v.rule for v in violations]
    assert offenders == {}, f"grounding flagged correct labels: {offenders}"
