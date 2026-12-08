"""Basic deterministic response evaluators."""

from dataclasses import dataclass


@dataclass
class BasicEvaluationResult:
    """Result of a basic response evaluation."""

    passed: bool
    actual: str
    expected: str
    error: str | None = None
    failure_type: str | None = None


class BasicEvaluator:
    """Evaluate responses using simple string comparisons."""

    @staticmethod
    def exact_match(response: str, expected: str) -> BasicEvaluationResult:
        passed = response.strip() == expected

        return BasicEvaluationResult(
            passed=passed,
            actual=response.strip(),
            expected=expected,
            error=None if passed else "Response does not match expected value.",
            failure_type=None if passed else "exact_mismatch",
        )

    @staticmethod
    def contains(response: str, expected: str) -> BasicEvaluationResult:
        passed = expected in response

        return BasicEvaluationResult(
            passed=passed,
            actual=response,
            expected=expected,
            error=None if passed else "Expected text was not found.",
            failure_type=None if passed else "missing_content",
        )