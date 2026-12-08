from ollama_benchmark.basic_evaluators import BasicEvaluator


def test_exact_match_passes():
    result = BasicEvaluator.exact_match("Hello\n", "Hello")

    assert result.passed is True
    assert result.failure_type is None


def test_exact_match_fails():
    result = BasicEvaluator.exact_match("Hello", "Goodbye")

    assert result.passed is False
    assert result.failure_type == "exact_mismatch"


def test_contains_passes():
    result = BasicEvaluator.contains(
        "The answer is 42.",
        "42",
    )

    assert result.passed is True


def test_contains_fails():
    result = BasicEvaluator.contains(
        "The answer is 41.",
        "42",
    )

    assert result.passed is False
    assert result.failure_type == "missing_content"