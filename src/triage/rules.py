"""Business-rule validation: catch outputs that are schema-valid but policy-inconsistent.

Pydantic (see :mod:`triage.schemas`) guarantees the *shape* of the model's answer: the
right fields, the right types, allowed enum values, no invented keys. It cannot tell
whether the answer is *coherent with our triage policy*. ``out_of_scope`` with priority
``urgent`` is valid JSON and a nonsense record; a damaged item rated ``urgent`` passes
every type check while breaking the rule (documented in :doc:`docs/taxonomy`) that a
damaged item is ``high``.

This module encodes that policy as a small set of rules. Each rule reads a validated
:class:`~triage.schemas.TriageResult` and either stays silent or returns a
:class:`Violation`. :func:`check_business_rules` runs them all and returns the list.

Two severities:

* ``error``   - the output contradicts the taxonomy and *cannot* be right as it stands
  (e.g. ``out_of_scope`` is defined as ``low`` priority, so any other value is wrong).
* ``warning`` - the output is *probably* miscalibrated and should be confirmed by a human
  (e.g. priority ``urgent`` on a non-financial category), but a rare legitimate case
  exists (a legal threat can make anything urgent, and we cannot see that structurally).

Every rule here was checked against the labelled golden set: none of them fires on a
single correct label (zero false positives). That is the property that makes a rule
useful as a wrong-answer detector instead of noise. The ``message`` on each violation is
deliberately short and specific, because phase 3's retry step (issue #14) feeds it back
to the model as the instruction for what to fix.
"""

from __future__ import annotations

from collections.abc import Callable

from triage.schemas import (
    Category,
    Priority,
    RequestedAction,
    Severity,
    TriageResult,
    Violation,
)

# A rule is a function from a validated result to an optional violation. Returning ``None``
# means "this rule has nothing to say about this result".
Rule = Callable[[TriageResult], Violation | None]


# --------------------------------------------------------------------------------------
# The rules
# --------------------------------------------------------------------------------------
#
# Each rule is tiny and single-purpose so it can be tested and explained on its own, and
# so a violation points at one concrete thing to fix. The docstrings cite the taxonomy
# rule each one enforces.


def _out_of_scope_priority(result: TriageResult) -> Violation | None:
    """out_of_scope messages are defined as ``low`` priority (taxonomy: Priority).

    Spam, unrelated chatter and injection attempts carry no business urgency, so any
    priority above ``low`` is a contradiction, not a judgement call.
    """
    if result.category is Category.OUT_OF_SCOPE and result.priority is not Priority.LOW:
        return Violation(
            rule="out_of_scope_priority",
            severity=Severity.ERROR,
            message=(
                f"out_of_scope messages must be priority 'low', got '{result.priority.value}'"
            ),
        )
    return None


def _out_of_scope_action(result: TriageResult) -> Violation | None:
    """out_of_scope messages request nothing, so requested_action must be ``none``.

    A record that classifies a message as out of scope while also saying the customer
    wants a refund or a replacement is self-contradictory.
    """
    if (
        result.category is Category.OUT_OF_SCOPE
        and result.requested_action is not RequestedAction.NONE
    ):
        return Violation(
            rule="out_of_scope_action",
            severity=Severity.ERROR,
            message=(
                "out_of_scope messages must have requested_action 'none', got "
                f"'{result.requested_action.value}'"
            ),
        )
    return None


def _urgent_is_reserved(result: TriageResult) -> Violation | None:
    """``urgent`` is reserved for financial loss in progress (taxonomy: Priority).

    The only category that structurally represents money leaving the account right now is
    ``payment_issue`` (e.g. a duplicate charge). Other categories top out at ``high``: a
    damaged item, a late delivery or an overdue refund are serious but not actively
    draining the customer. A legal threat can make anything urgent and we cannot detect it
    from the fields, so this is a ``warning`` for review, not a hard error.
    """
    if result.priority is Priority.URGENT and result.category is not Category.PAYMENT_ISSUE:
        return Violation(
            rule="urgent_is_reserved",
            severity=Severity.WARNING,
            message=(
                "priority 'urgent' is reserved for financial loss in progress "
                f"(payment_issue); category '{result.category.value}' is 'high' at most "
                "unless there is an explicit legal threat"
            ),
        )
    return None


def _refund_issue_action(result: TriageResult) -> Violation | None:
    """A refund that has not arrived means the customer wants their money (``refund``).

    ``refund_issue`` is defined as a refund already promised but not paid. The matching
    action is ``refund``; anything else suggests the category or the action was misread.
    """
    if (
        result.category is Category.REFUND_ISSUE
        and result.requested_action is not RequestedAction.REFUND
    ):
        return Violation(
            rule="refund_issue_action",
            severity=Severity.WARNING,
            message=(
                "refund_issue usually requests action 'refund', got "
                f"'{result.requested_action.value}'"
            ),
        )
    return None


def _refund_issue_priority(result: TriageResult) -> Violation | None:
    """An overdue refund is ``high`` (taxonomy: Priority).

    The customer is owed money and has waited, so it is above ``medium``; nothing is
    actively draining the account, so it is not ``urgent``. Either deviation is flagged.
    """
    if result.category is Category.REFUND_ISSUE and result.priority is not Priority.HIGH:
        return Violation(
            rule="refund_issue_priority",
            severity=Severity.WARNING,
            message=(
                f"overdue refunds (refund_issue) are priority 'high', got '{result.priority.value}'"
            ),
        )
    return None


def _damaged_or_wrong_priority(result: TriageResult) -> Violation | None:
    """A damaged or wrong item is ``high`` (taxonomy: Priority).

    These are listed explicitly under ``high``. The common failure, seen in the v1
    baseline, is the model following the customer's wording ("URGENTE") and rating a
    broken item ``urgent`` instead of ``high``. The under-rated direction (``low`` or
    ``medium``) is caught here too.
    """
    affected = {Category.DAMAGED_OR_DEFECTIVE, Category.WRONG_ITEM}
    if result.category in affected and result.priority is not Priority.HIGH:
        return Violation(
            rule="damaged_or_wrong_priority",
            severity=Severity.WARNING,
            message=(
                f"a {result.category.value} item is priority 'high', got '{result.priority.value}'"
            ),
        )
    return None


def _order_change_priority(result: TriageResult) -> Violation | None:
    """Changing or cancelling before shipping is ``high``: a closing window (taxonomy).

    Low severity, but once the order ships the request becomes impossible and turns into a
    return. Acting inside the window prevents the worse outcome, so it is ``high``, not
    ``medium`` (the model's common miss) and not ``urgent``.
    """
    if result.category is Category.ORDER_CHANGE and result.priority is not Priority.HIGH:
        return Violation(
            rule="order_change_priority",
            severity=Severity.WARNING,
            message=(
                "order_change is time-sensitive (closing window before shipping) and is "
                f"priority 'high', got '{result.priority.value}'"
            ),
        )
    return None


# Order matters only for how violations are listed; it has no effect on behaviour. Errors
# are listed before warnings so the most serious inconsistency shows first.
BUSINESS_RULES: tuple[Rule, ...] = (
    _out_of_scope_priority,
    _out_of_scope_action,
    _urgent_is_reserved,
    _refund_issue_priority,
    _refund_issue_action,
    _damaged_or_wrong_priority,
    _order_change_priority,
)


def check_business_rules(result: TriageResult) -> list[Violation]:
    """Run every business rule over a validated result and collect the violations.

    Args:
        result: A :class:`~triage.schemas.TriageResult` that already passed schema
            validation.

    Returns:
        The violations found, in rule order. An empty list means the record is consistent
        with the taxonomy. The function never raises: a result that satisfies every rule
        simply yields ``[]``.
    """
    violations = [rule(result) for rule in BUSINESS_RULES]
    return [v for v in violations if v is not None]
