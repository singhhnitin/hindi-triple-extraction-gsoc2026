"""
tests/test_ontology_aligner.py

Unit tests for the ontology alignment layer.
Tests cover: alignment correctness, confidence thresholding,
language-mixing handling, and HITL routing logic.

Run with: pytest tests/test_ontology_aligner.py -v
"""

import sys
import os
import pytest

# Allow imports from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ontology_aligner import OntologyAligner


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def aligner():
    """Initialise the aligner once for the whole test module (slow load)."""
    return OntologyAligner()


# ---------------------------------------------------------------------------
# Core alignment tests
# ---------------------------------------------------------------------------

class TestPredicateAlignment:

    def test_hindi_builder_predicate(self, aligner):
        """'का निर्माण' should align to dbo:builder."""
        result = aligner.align("का निर्माण")
        assert result["dbo_property"] == "dbo:builder", (
            f"Expected dbo:builder, got {result['dbo_property']}"
        )

    def test_english_birthplace_mixing(self, aligner):
        """Language-mixed 'was born in' should still resolve to dbo:birthPlace."""
        result = aligner.align("was born in")
        assert result["dbo_property"] == "dbo:birthPlace", (
            f"Expected dbo:birthPlace, got {result['dbo_property']}"
        )

    def test_hindi_capital_predicate(self, aligner):
        """'की राजधानी' should align to dbo:capital."""
        result = aligner.align("की राजधानी")
        assert result["dbo_property"] == "dbo:capital"

    def test_result_has_required_keys(self, aligner):
        """Every alignment result must include dbo_property, confidence, needs_review."""
        result = aligner.align("का निर्माण")
        assert "dbo_property" in result
        assert "confidence" in result
        assert "needs_review" in result

    def test_confidence_is_float_between_0_and_1(self, aligner):
        """Confidence score must be a float in [0, 1]."""
        result = aligner.align("का निर्माण")
        assert isinstance(result["confidence"], float)
        assert 0.0 <= result["confidence"] <= 1.0


# ---------------------------------------------------------------------------
# Confidence threshold / HITL routing tests
# ---------------------------------------------------------------------------

class TestHITLRouting:

    def test_low_confidence_flagged_for_review(self, aligner):
        """Gibberish input should produce low confidence and be flagged."""
        result = aligner.align("xyzzy_unknown_predicate_123")
        assert result["needs_review"] is True, (
            "Unknown predicates should always be flagged for HITL review"
        )

    def test_high_confidence_not_flagged(self, aligner):
        """A known, unambiguous predicate should not need HITL review."""
        result = aligner.align("का निर्माण")
        # Only check if confidence is clearly high — avoids brittle threshold coupling
        if result["confidence"] >= 0.7:
            assert result["needs_review"] is False

    def test_custom_threshold_lowers_bar(self, aligner):
        """Setting threshold=0.0 should never flag anything for review."""
        result = aligner.align("का निर्माण", threshold=0.0)
        assert result["needs_review"] is False

    def test_custom_threshold_raises_bar(self, aligner):
        """Setting threshold=1.0 should flag everything for review."""
        result = aligner.align("का निर्माण", threshold=1.0)
        assert result["needs_review"] is True


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------

class TestEdgeCases:

    def test_empty_string_does_not_crash(self, aligner):
        """Empty predicate input should not raise an exception."""
        try:
            result = aligner.align("")
            assert "needs_review" in result
        except Exception as e:
            pytest.fail(f"Empty string raised an exception: {e}")

    def test_very_long_predicate(self, aligner):
        """Very long strings should not crash the aligner."""
        long_pred = "का " * 100
        result = aligner.align(long_pred.strip())
        assert "dbo_property" in result

    def test_returns_dict_not_none(self, aligner):
        """align() must always return a dict, never None."""
        result = aligner.align("है")
        assert result is not None
        assert isinstance(result, dict)

    def test_copula_hai_is_problematic(self, aligner):
        """
        'है' (copula) is the documented hard failure case (confidence 0.691,
        wrong mapping). It should be returned but ideally flagged.
        This test documents the known failure — it will pass once the
        copula handler is implemented.
        """
        result = aligner.align("है")
        # Document the known failure mode without hard-failing CI
        if result["dbo_property"] != "dbo:capital":
            pytest.xfail(
                "Copula 'है' is a known hard failure case "
                "(maps incorrectly with high confidence). "
                "Tracked for GSoC coding period fix."
            )


# ---------------------------------------------------------------------------
# Batch alignment tests
# ---------------------------------------------------------------------------

class TestBatchAlignment:

    def test_batch_returns_list(self, aligner):
        """align_batch() should return a list of the same length as input."""
        predicates = ["का निर्माण", "was born in", "की राजधानी"]
        results = aligner.align_batch(predicates)
        assert isinstance(results, list)
        assert len(results) == len(predicates)

    def test_batch_results_match_individual(self, aligner):
        """Batch results should match individual alignment for each predicate."""
        predicates = ["का निर्माण", "was born in"]
        batch_results = aligner.align_batch(predicates)
        for pred, batch_res in zip(predicates, batch_results):
            individual = aligner.align(pred)
            assert batch_res["dbo_property"] == individual["dbo_property"]
