"""
Tests for request validation in the Pydantic schemas.
"""

import pytest
from pydantic import ValidationError

from app.schemas import BatchPredictionRequest, PredictionRequest


class TestPredictionRequest:
    """Validation of single sequence requests."""

    def test_sequence_is_uppercased_and_stripped(self):
        request = PredictionRequest(sequence="  mktv  ")

        assert request.sequence == "MKTV"

    @pytest.mark.parametrize("sequence", [" ", "   ", "\t\n"])
    def test_whitespace_only_sequence_is_rejected(self, sequence):
        with pytest.raises(ValidationError, match="empty"):
            PredictionRequest(sequence=sequence)

    def test_invalid_characters_are_rejected(self):
        with pytest.raises(ValidationError, match="Invalid amino acid"):
            PredictionRequest(sequence="MKT123")

    def test_sequence_over_the_length_limit_is_rejected(self):
        with pytest.raises(ValidationError):
            PredictionRequest(sequence="M" * 1025)


class TestBatchPredictionRequest:
    """Validation of batch requests."""

    def test_whitespace_only_sequence_is_rejected(self):
        with pytest.raises(ValidationError, match="Empty sequence at index 1"):
            BatchPredictionRequest(sequences=["MKTV", "   "])

    def test_empty_batch_is_rejected(self):
        with pytest.raises(ValidationError):
            BatchPredictionRequest(sequences=[])

    def test_batch_over_the_size_limit_is_rejected(self):
        with pytest.raises(ValidationError):
            BatchPredictionRequest(sequences=["MKTV"] * 65)
