"""__init__.py for attacks module."""

from llmguard.attacks.base import AttackSimulator, get_simulator
from llmguard.attacks.jailbreak import JailbreakSimulator
from llmguard.attacks.prompt_injection import PromptInjectionSimulator
from llmguard.attacks.rag_poisoning import RAGPoisoningSimulator

__all__ = [
    "AttackSimulator",
    "get_simulator",
    "PromptInjectionSimulator",
    "JailbreakSimulator",
    "RAGPoisoningSimulator",
]
