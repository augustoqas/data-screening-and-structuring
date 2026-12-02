"""The triage pipeline: customer message in, validated :class:`TriageOutcome` out.

Flow for one message:

    build prompt -> LLM (structured output) -> Pydantic validation
                 -> grounding check -> business-rule check

If the answer parses and passes both checks, it is returned. If it does not, and attempts
remain, the pipeline tells the model exactly what was wrong and asks again (retry with
error feedback). The best attempt is returned and every attempt is recorded.

The pipeline never raises for problems caused by the model or the provider. Those become
an outcome with ``status=failed`` and a readable ``error``, because in production a bad
answer to one message must not crash a batch of thousands. It *does* raise for caller
mistakes (an empty message), which are bugs to fix rather than conditions to handle.

Two checks run over a parsed result and record their findings on ``rule_violations``:

* :func:`triage.grounding.check_grounding` confirms every extracted order id and amount
  appears in the original message, so the model cannot invent one;
* :mod:`triage.rules` confirms the result is coherent with the triage policy (for example,
  ``out_of_scope`` must be ``low`` priority).

Those same findings, phrased for the model, are what a retry feeds back. If violations
survive every retry, the result is routed to ``needs_review`` instead of ``success``: it is
a usable draft, but a human confirms it before it is trusted. Only a parsed, violation-free
answer is auto-accepted. Nothing invalid reaches ``success``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import ValidationError

from triage.grounding import check_grounding
from triage.llm import LLMClient, LLMError, LLMResponse
from triage.prompts import build_messages, load_prompt
from triage.rules import check_business_rules
from triage.schemas import (
    Attempt,
    Status,
    TriageOutcome,
    TriageResult,
    Violation,
    to_openai_json_schema,
)


def _review_reason(violations: list[Violation]) -> str:
    """One-line summary of why a parsed result was routed to human review."""
    rules = sorted({v.rule for v in violations})
    noun = "issue" if len(violations) == 1 else "issues"
    return f"{len(violations)} unresolved {noun} after retries: {', '.join(rules)}"


MAX_MESSAGE_CHARS = 5_000
SCHEMA_NAME = "triage_result"


@dataclass
class _Candidate:
    """An internal, richer view of one attempt used to pick the best one and build feedback.

    ``result`` is ``None`` when the attempt did not parse. ``problems`` is the list of
    error strings to feed back if we retry (a validation error, or the violation messages).
    """

    result: TriageResult | None
    violations: list[Violation]
    error: str | None
    raw_output: str | None
    model: str
    problems: list[str] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        """A parsed result with no violations: nothing to fix, stop retrying."""
        return self.result is not None and not self.violations

    @property
    def _rank(self) -> tuple[int, int]:
        """Lower is better: parsed beats unparsed, then fewer violations beats more."""
        if self.result is None:
            return (1, 0)
        return (0, len(self.violations))

    def at_least_as_good_as(self, other: _Candidate) -> bool:
        return self._rank <= other._rank


class TriagePipeline:
    """Turns one customer message into a :class:`TriageOutcome`.

    Args:
        client: Any :class:`~triage.llm.LLMClient` - the real OpenAI client in
            production, a fake in tests.
        prompt_version: Which file under ``triage/prompts`` to use as the system prompt.
        max_attempts: How many times the model may be called for one message. ``1`` (the
            default) disables retries. With more, a parse failure or a rule or grounding
            violation triggers another call that is told what to fix. Clean output, or a
            provider error (which a retry cannot repair), stops the loop early.
    """

    def __init__(
        self, client: LLMClient, prompt_version: str = "v1", max_attempts: int = 1
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.client = client
        self.prompt_version = prompt_version
        self.max_attempts = max_attempts
        self._system_prompt = load_prompt(prompt_version)
        # The schema never changes at runtime, so build it once.
        self._json_schema = to_openai_json_schema(TriageResult)

    def run(self, message: str) -> TriageOutcome:
        """Triage one message, retrying with error feedback up to ``max_attempts`` times.

        Raises:
            ValueError: if ``message`` is blank or longer than ``MAX_MESSAGE_CHARS``.
        """
        text = message.strip()
        if not text:
            raise ValueError("message must not be empty")
        if len(text) > MAX_MESSAGE_CHARS:
            raise ValueError(f"message exceeds {MAX_MESSAGE_CHARS} characters")

        messages = build_messages(self._system_prompt, text)
        attempts: list[Attempt] = []
        best: _Candidate | None = None

        for attempt_no in range(1, self.max_attempts + 1):
            try:
                response = self.client.complete(messages, self._json_schema, SCHEMA_NAME)
            except LLMError as exc:
                # A provider failure has no answer to correct, and the SDK already retried
                # transient ones, so feeding anything back is pointless: stop here.
                attempts.append(
                    Attempt(
                        status=Status.FAILED, error=f"llm_error: {exc}", latency_ms=exc.latency_ms
                    )
                )
                candidate = _Candidate(
                    result=None,
                    violations=[],
                    error=f"llm_error: {exc}",
                    raw_output=None,
                    model=self.client.model,
                )
                best = candidate if best is None else best
                break

            candidate = self._evaluate(text, response)
            attempts.append(self._record(candidate, response))
            if best is None or candidate.at_least_as_good_as(best):
                best = candidate
            if candidate.is_clean:
                break

            # More attempts left: show the model its own answer and what was wrong with it.
            if attempt_no < self.max_attempts:
                messages = [
                    *messages,
                    {"role": "assistant", "content": response.content},
                    {"role": "user", "content": _retry_instruction(candidate.problems)},
                ]

        assert best is not None  # the loop always runs at least once
        return self._finalize(best, attempts)

    def _evaluate(self, text: str, response: LLMResponse) -> _Candidate:
        """Parse and check one model answer, producing a candidate with any problems."""
        try:
            result = TriageResult.model_validate_json(response.content)
        except ValidationError as exc:
            error = f"validation_error: {_format_validation_error(exc)}"
            return _Candidate(
                result=None,
                violations=[],
                error=error,
                raw_output=response.content,
                model=response.model,
                problems=[error],
            )

        violations = check_grounding(text, result) + check_business_rules(result)
        return _Candidate(
            result=result,
            violations=violations,
            error=None,
            raw_output=response.content,
            model=response.model,
            problems=[v.message for v in violations],
        )

    @staticmethod
    def _record(candidate: _Candidate, response: LLMResponse) -> Attempt:
        """Build the auditable :class:`Attempt` record for one model call."""
        return Attempt(
            status=Status.SUCCESS if candidate.result is not None else Status.FAILED,
            error=candidate.error,
            rule_violations=candidate.violations,
            raw_output=response.content,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_ms=response.latency_ms,
        )

    def _finalize(self, best: _Candidate, attempts: list[Attempt]) -> TriageOutcome:
        """Assemble the outcome from the chosen attempt, summing cost over all attempts.

        Routing: an answer that never parsed is ``failed``; one that parsed but still has
        violations after every retry is ``needs_review`` (a usable draft a human confirms);
        only a parsed, violation-free answer is ``success`` and auto-accepted.
        """
        input_tokens = sum(a.input_tokens for a in attempts)
        output_tokens = sum(a.output_tokens for a in attempts)
        latency_ms = sum(a.latency_ms for a in attempts)

        if best.result is None:
            status, review_reason = Status.FAILED, None
        elif best.violations:
            status, review_reason = Status.NEEDS_REVIEW, _review_reason(best.violations)
        else:
            status, review_reason = Status.SUCCESS, None

        return TriageOutcome(
            status=status,
            result=best.result,
            error=best.error,
            review_reason=review_reason,
            raw_output=best.raw_output,
            rule_violations=best.violations,
            attempts=attempts,
            model=best.model,
            prompt_version=self.prompt_version,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
        )


def _retry_instruction(problems: list[str]) -> str:
    """The follow-up message that asks the model to fix the problems just found.

    Specific and directive, but it allows a genuinely correct value to stand: some rules
    are warnings with rare legitimate exceptions (a legal threat can make anything urgent).
    """
    listed = "; ".join(problems)
    return (
        f"A validation step found these problems with your previous answer: {listed}. "
        "Re-read the customer message and return a corrected answer that resolves them, "
        "changing only what is needed. Keep a flagged value only if the message clearly "
        "justifies it."
    )


def _format_validation_error(exc: ValidationError) -> str:
    """Compress a Pydantic error into one line, e.g. ``summary: must not be empty``.

    Kept short and field-specific on purpose: this exact text is fed back to the model on
    retry, telling it precisely what to fix.
    """
    parts = []
    for err in exc.errors():
        location = ".".join(str(piece) for piece in err["loc"]) or "<root>"
        parts.append(f"{location}: {err['msg']}")
    return "; ".join(parts)
