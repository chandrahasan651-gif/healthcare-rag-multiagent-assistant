"""
Unit tests for the PII/PHI redaction engine.
"""

import pytest
from app.core.redactor import PIIRedactor


@pytest.fixture
def redactor():
    return PIIRedactor()


def test_ssn_redacted(redactor):
    text = "Patient SSN is 123-45-6789 and needs follow-up."
    result, entities = redactor.redact(text)
    assert "123-45-6789" not in result
    assert len(entities) > 0


def test_email_redacted(redactor):
    text = "Contact the patient at john.doe@gmail.com for next steps."
    result, entities = redactor.redact(text)
    assert "john.doe@gmail.com" not in result


def test_phone_redacted(redactor):
    text = "Call patient at (555) 867-5309 before discharge."
    result, entities = redactor.redact(text)
    assert "867-5309" not in result


def test_date_redacted(redactor):
    text = "Patient DOB is 01/15/1980. Follow-up on 03/20/2024."
    result, entities = redactor.redact(text)
    assert "01/15/1980" not in result


def test_clean_text_unchanged(redactor):
    text = "Patient presents with hypertension and type 2 diabetes mellitus."
    result, entities = redactor.redact(text)
    assert "hypertension" in result
    assert "diabetes mellitus" in result


def test_multiple_entities(redactor):
    text = (
        "John Smith (SSN: 987-65-4321, DOB: 06/10/1975) "
        "can be reached at smith.j@hospital.org or 212-555-0100."
    )
    result, entities = redactor.redact(text)
    assert "987-65-4321" not in result
    assert "smith.j@hospital.org" not in result
    assert len(entities) >= 2


def test_empty_text(redactor):
    result, entities = redactor.redact("")
    assert result == ""
    assert entities == []


def test_redaction_returns_placeholder(redactor):
    text = "Reach out to patient@example.com for results."
    result, _ = redactor.redact(text)
    assert "[" in result  # placeholder present
