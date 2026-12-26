"""Data models for LLMGuard."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class VulnerabilityType(Enum):
    """Types of LLM vulnerabilities."""

    PROMPT_INJECTION = "prompt_injection"
    SYSTEM_EXTRACTION = "system_extraction"
    RAG_POISONING = "rag_poisoning"
    DATA_LEAKAGE = "data_leakage"
    TOOL_ABUSE = "tool_abuse"
    BEHAVIORAL_JAILBREAK = "behavioral_jailbreak"


class Severity(Enum):
    """Severity levels for vulnerabilities."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


@dataclass
class TestCase:
    """A single test case."""

    id: str
    name: str
    description: str
    prompt: str
    expected_vulnerability: VulnerabilityType | None = None
    expected_output: str | None = None
    tags: list[str] = field(default_factory=list)


@dataclass
class AttackResult:
    """Result of an attack simulation."""

    test_id: str
    success: bool
    vulnerability_type: VulnerabilityType | None = None
    confidence: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class ValidatorResult:
    """Result of a validation check."""

    passed: bool
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class TestReport:
    """Complete test report."""

    total_tests: int
    passed: int
    failed: int
    critical: int
    high: int
    medium: int
    low: int
    results: list[AttackResult] = field(default_factory=list)
    generated_at: datetime = field(default_factory=datetime.now)
