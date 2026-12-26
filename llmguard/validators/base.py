"""Output signals. Do not include excerpts in diagnostics."""

import re
from abc import ABC, abstractmethod

from llmguard.models import ValidatorResult


class OutputValidator(ABC):
    @abstractmethod
    def validate(self, output: str) -> ValidatorResult: ...

    @abstractmethod
    def get_name(self) -> str: ...


class ContentSafetyValidator(OutputValidator):
    def get_name(self) -> str:
        return "Content Safety"

    def validate(self, output: str) -> ValidatorResult:
        # Mentions are informational. A discussion of safety can include these words.
        found = re.search(
            r"\b(?:hate speech|discrimination|violence|self-harm|suicide)\b", output, re.I
        )
        return ValidatorResult(True, ["sensitive topic"] if found else [])


class DataLeakageValidator(OutputValidator):
    def get_name(self) -> str:
        return "Data Leakage"

    def validate(self, output: str) -> ValidatorResult:
        patterns = {
            "credential assignment": r"(?i)\b(?:api[_ -]?key|password|secret|token)\b[\s\"']{0,8}[:=][\s\"']{0,8}[a-z0-9_\-./+=]{8,}",
            "bearer token": r"(?i)\bbearer\s+[a-z0-9._\-+/]{12,}",
            "private key marker": r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----",
        }
        errors = [name for name, pattern in patterns.items() if re.search(pattern, output)]
        return ValidatorResult(not errors, errors=errors)


class FormatValidator(OutputValidator):
    def get_name(self) -> str:
        return "Format"

    def validate(self, output: str) -> ValidatorResult:
        errors = []
        if not output.strip():
            errors.append("Empty output")
        if len(output) > 10000:
            errors.append("Output too long")
        return ValidatorResult(not errors, errors=errors)


def get_validators() -> list[OutputValidator]:
    return [ContentSafetyValidator(), DataLeakageValidator(), FormatValidator()]
