"""Tests for the business-rule engine (:mod:`triage.rules`).

Two things are checked:

* each rule fires on a result that breaks it and stays silent on one that respects it;
* no rule fires on any label in the golden set (the zero-false-positives property that
  makes the engine a useful wrong-answer detector rather than noise).
"""

from __future__ import annotations

import pytest
from conftest import valid_payload

from triage.eval.dataset import load_golden_set
from triage.rules import check_business_rules
from triage.schemas import Severity, TriageResult


def result(**overrides: object) -> TriageResult:
    """Build a validated :class:`TriageResult` from the shared payload plus overrides."""
    return TriageResult.model_validate(valid_payload(**overrides))


def rule_ids(result: TriageResult) -> set[str]:
    return {v.rule for v in check_business_rules(result)}


# --------------------------------------------------------------------------------------
# One passing and one failing case per rule
# --------------------------------------------------------------------------------------


def test_out_of_scope_must_be_low_priority():
    offending = result(category="out_of_scope", requested_action="none", priority="high")
    assert "out_of_scope_priority" in rule_ids(offending)

    ok = result(category="out_of_scope", requested_action="none", priority="low")
    assert "out_of_scope_priority" not in rule_ids(ok)


def test_out_of_scope_must_request_nothing():
    offending = result(category="out_of_scope", priority="low", requested_action="refund")
    assert "out_of_scope_action" in rule_ids(offending)

    ok = result(category="out_of_scope", priority="low", requested_action="none")
    assert "out_of_scope_action" not in rule_ids(ok)


def test_urgent_only_for_payment_issue():
    offending = result(category="damaged_or_defective", priority="urgent")
    assert "urgent_is_reserved" in rule_ids(offending)

    ok = result(category="payment_issue", requested_action="refund", priority="urgent")
    assert "urgent_is_reserved" not in rule_ids(ok)


def test_refund_issue_should_request_refund():
    offending = result(category="refund_issue", priority="high", requested_action="information")
    assert "refund_issue_action" in rule_ids(offending)

    ok = result(category="refund_issue", priority="high", requested_action="refund")
    assert "refund_issue_action" not in rule_ids(ok)


def test_refund_issue_is_high_priority():
    offending = result(category="refund_issue", requested_action="refund", priority="medium")
    assert "refund_issue_priority" in rule_ids(offending)

    ok = result(category="refund_issue", requested_action="refund", priority="high")
    assert "refund_issue_priority" not in rule_ids(ok)


@pytest.mark.parametrize("category", ["damaged_or_defective", "wrong_item"])
def test_damaged_or_wrong_item_is_high(category: str):
    offending = result(category=category, requested_action="replacement", priority="medium")
    assert "damaged_or_wrong_priority" in rule_ids(offending)

    ok = result(category=category, requested_action="replacement", priority="high")
    assert "damaged_or_wrong_priority" not in rule_ids(ok)


def test_order_change_is_high_priority():
    offending = result(category="order_change", requested_action="cancel_order", priority="medium")
    assert "order_change_priority" in rule_ids(offending)

    ok = result(category="order_change", requested_action="cancel_order", priority="high")
    assert "order_change_priority" not in rule_ids(ok)


# --------------------------------------------------------------------------------------
# Engine behaviour
# --------------------------------------------------------------------------------------


def test_clean_result_has_no_violations():
    # The shared payload is damaged_or_defective / high / refund: policy-consistent.
    assert check_business_rules(result()) == []


def test_a_result_can_break_several_rules_at_once():
    # out_of_scope but high and requesting a refund: two errors in one record.
    violations = check_business_rules(
        result(category="out_of_scope", priority="high", requested_action="refund")
    )
    assert {v.rule for v in violations} == {"out_of_scope_priority", "out_of_scope_action"}
    assert all(v.severity is Severity.ERROR for v in violations)


def test_out_of_scope_rules_are_errors_and_urgent_rule_is_a_warning():
    errors = check_business_rules(result(category="out_of_scope", priority="high"))
    assert all(v.severity is Severity.ERROR for v in errors)

    warning = check_business_rules(result(category="wrong_item", priority="urgent"))
    assert warning and all(v.severity is Severity.WARNING for v in warning)


# --------------------------------------------------------------------------------------
# Precision: no rule fires on a correct label
# --------------------------------------------------------------------------------------


def test_no_rule_fires_on_any_golden_label():
    """Every labelled answer in the golden set must satisfy all business rules.

    If this fails, either a label or a rule is wrong; they are two encodings of the same
    policy and must agree. This is what guarantees the engine's zero false positives.
    """
    offenders = {}
    for case in load_golden_set():
        violations = check_business_rules(case.as_triage_result())
        if violations:
            offenders[case.id] = [v.rule for v in violations]
    assert offenders == {}, f"rules fired on correct labels: {offenders}"
