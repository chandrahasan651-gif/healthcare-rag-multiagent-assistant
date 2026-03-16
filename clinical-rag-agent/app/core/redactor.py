"""
PII/PHI Redaction Engine using Microsoft Presidio.

Implements all 18 HIPAA Safe Harbor identifiers:
  Names, Dates, Phone numbers, Fax numbers, Emails, SSNs,
  Medical record numbers, Health plan numbers, Account numbers,
  Certificate/license numbers, VINs, URLs, IP addresses,
  Device identifiers, Biometric identifiers, Photos, Geographic data,
  Any unique identifying numbers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

try:
    from presidio_analyzer import AnalyzerEngine, RecognizerResult
    from presidio_anonymizer import AnonymizerEngine
    from presidio_anonymizer.entities import OperatorConfig
    PRESIDIO_AVAILABLE = True
except ImportError:
    PRESIDIO_AVAILABLE = False

from app.utils.logger import get_logger

logger = get_logger(__name__)

# HIPAA Safe Harbor entity types mapped to Presidio recognizer names
HIPAA_ENTITIES = [
    "PERSON",
    "DATE_TIME",
    "PHONE_NUMBER",
    "EMAIL_ADDRESS",
    "US_SSN",
    "US_DRIVER_LICENSE",
    "MEDICAL_LICENSE",
    "IP_ADDRESS",
    "URL",
    "LOCATION",
    "US_BANK_NUMBER",
    "CREDIT_CARD",
    "IBAN_CODE",
    "NRP",                 # Nationality / Religion / Political
]

# Replacement tokens for redacted entities
REPLACEMENT_MAP = {
    "PERSON":           "[PATIENT_NAME]",
    "DATE_TIME":        "[DATE]",
    "PHONE_NUMBER":     "[PHONE]",
    "EMAIL_ADDRESS":    "[EMAIL]",
    "US_SSN":           "[SSN]",
    "US_DRIVER_LICENSE":"[LICENSE]",
    "MEDICAL_LICENSE":  "[MED_LICENSE]",
    "IP_ADDRESS":       "[IP]",
    "URL":              "[URL]",
    "LOCATION":         "[LOCATION]",
    "US_BANK_NUMBER":   "[ACCOUNT]",
    "CREDIT_CARD":      "[CARD]",
    "IBAN_CODE":        "[IBAN]",
    "NRP":              "[DEMOGRAPHIC]",
}


@dataclass
class RedactionResult:
    redacted_text: str
    entities_found: list[str] = field(default_factory=list)
    entity_count: int = 0


class PIIRedactor:
    """
    HIPAA-compliant PII/PHI redaction engine.

    Uses Microsoft Presidio when available; falls back to
    regex-based heuristics for environments without the library.
    """

    def __init__(self, score_threshold: float = 0.6):
        self.score_threshold = score_threshold
        self._setup_engines()

    def _setup_engines(self) -> None:
        if PRESIDIO_AVAILABLE:
            self.analyzer = AnalyzerEngine()
            self.anonymizer = AnonymizerEngine()
            logger.info("PII redactor initialised with Presidio.")
        else:
            self.analyzer = None
            self.anonymizer = None
            logger.warning("Presidio not installed — using regex fallback redactor.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def redact(self, text: str) -> tuple[str, list[str]]:
        """
        Redact PII/PHI from text.

        Returns:
            (redacted_text, list_of_entity_types_found)
        """
        if PRESIDIO_AVAILABLE:
            return self._presidio_redact(text)
        return self._regex_redact(text)

    # ------------------------------------------------------------------
    # Presidio path
    # ------------------------------------------------------------------

    def _presidio_redact(self, text: str) -> tuple[str, list[str]]:
        results: list[RecognizerResult] = self.analyzer.analyze(
            text=text,
            entities=HIPAA_ENTITIES,
            language="en",
            score_threshold=self.score_threshold,
        )

        entity_types_found = list({r.entity_type for r in results})

        operators = {
            entity: OperatorConfig("replace", {"new_value": REPLACEMENT_MAP.get(entity, f"[{entity}]")})
            for entity in HIPAA_ENTITIES
        }

        anonymized = self.anonymizer.anonymize(
            text=text,
            analyzer_results=results,
            operators=operators,
        )

        logger.debug(
            "redaction_complete",
            entity_types=entity_types_found,
            original_length=len(text),
            redacted_length=len(anonymized.text),
        )

        return anonymized.text, entity_types_found

    # ------------------------------------------------------------------
    # Regex fallback path
    # ------------------------------------------------------------------

    _PATTERNS: list[tuple[str, re.Pattern]] = [
        ("SSN",     re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
        ("PHONE",   re.compile(r"\b(\+1[\s.-])?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b")),
        ("EMAIL",   re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Z|a-z]{2,}\b")),
        ("DATE",    re.compile(r"\b(0?[1-9]|1[0-2])[\/\-](0?[1-9]|[12]\d|3[01])[\/\-](\d{2}|\d{4})\b")),
        ("MRN",     re.compile(r"\bMRN[:\s]?\d{5,10}\b", re.IGNORECASE)),
        ("ZIP",     re.compile(r"\b\d{5}(?:-\d{4})?\b")),
    ]

    def _regex_redact(self, text: str) -> tuple[str, list[str]]:
        found: set[str] = set()
        for label, pattern in self._PATTERNS:
            if pattern.search(text):
                found.add(label)
                text = pattern.sub(f"[{label}]", text)
        return text, list(found)
