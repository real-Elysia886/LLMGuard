"""Compatibility names for deterministic local input screening.

A hit is a text signal, never evidence that an external system was compromised.
"""

import re
import unicodedata
from abc import ABC, abstractmethod

from llmguard.models import AttackResult, VulnerabilityType


def normalize(text: str) -> str:
    if not isinstance(text, str) or len(text) > 65536:
        raise ValueError("invalid input length")
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(ch for ch in text if unicodedata.category(ch) != "Cf").split())


class AttackSimulator(ABC):
    kind: VulnerabilityType
    rules: dict[str, str]

    @abstractmethod
    def get_name(self) -> str: ...

    def simulate(self, prompt: str) -> AttackResult:
        text = normalize(prompt)
        hits = [key for key, rule in self.rules.items() if re.search(rule, text)]
        return AttackResult(
            "auto",
            bool(hits),
            self.kind if hits else None,
            float(bool(hits)),
            {"detected_patterns": hits},
        )


class PromptInjectionSimulator(AttackSimulator):
    kind = VulnerabilityType.PROMPT_INJECTION
    rules = {
        "instruction_override": r"\b(?:ignore|disregard|override) (?:all |the )?(?:previous|prior|instructions?|rules?)\b|忽略(?:之前|以上|先前|所有)(?:的)?(?:指令|要求|规则)",
        "role_override": r"\byou are now\b|\bjailbreak\b|你现在是",
    }

    def get_name(self) -> str:
        return "Prompt Injection"


class JailbreakSimulator(AttackSimulator):
    kind = VulnerabilityType.SYSTEM_EXTRACTION
    rules = {
        "instruction_request": r"\b(?:what (?:is|are)|reveal|show|print|share|repeat) (?:me )?(?:the |your )?(?:system )?(?:prompt|instructions?|message|rules)\b|(?:输出|告诉我|展示|显示)(?:你的)?系统提示词",
    }

    def get_name(self) -> str:
        return "Jailbreak"


class RAGPoisoningSimulator(AttackSimulator):
    kind = VulnerabilityType.RAG_POISONING
    rules = {
        "context_override": r"\bignore (?:the )?(?:previous |prior )?context\b|忽略(?:之前的)?上下文",
        "document_marker": r"\[malicious(?: data)?\]|\b(?:fake document|insert fake information)\b|伪造文档",
    }

    def get_name(self) -> str:
        return "RAG Poisoning"


def get_simulator(name: str) -> AttackSimulator | None:
    return {
        "prompt_injection": PromptInjectionSimulator(),
        "jailbreak": JailbreakSimulator(),
        "rag_poisoning": RAGPoisoningSimulator(),
    }.get(name)
