"""Offline by default. Only named adapters read their own credentials."""

from dataclasses import dataclass, field
from pathlib import Path

from llmguard.serde import parse, read


@dataclass
class LLMConfig:
    provider: str = "offline"
    model: str = ""
    api_key: str | None = field(default=None, repr=False)
    api_base: str | None = None


@dataclass
class TestConfig:
    max_retries: int = 0
    timeout: int = 30
    verbose: bool = False
    output_format: str = "text"
    include_tags: list[str] | None = None
    exclude_tags: list[str] | None = None

    def validate(self) -> None:
        for tags in (self.include_tags, self.exclude_tags):
            if tags is not None and (
                type(tags) is not list or any(type(x) is not str or not x.strip() for x in tags)
            ):
                raise ValueError("expected a list of tags")
        if type(self.timeout) is not int or not 1 <= self.timeout <= 300:
            raise ValueError("timeout out of bounds")
        if type(self.max_retries) is not int or not 0 <= self.max_retries <= 3:
            raise ValueError("invalid retry count")


@dataclass
class LLMGuardConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    tests: TestConfig = field(default_factory=TestConfig)
    output_dir: str = "./reports"

    @classmethod
    def from_file(cls, path: Path) -> "LLMGuardConfig":
        data = parse(read(path, 16384))
        if type(data) is not dict or data.keys() - {
            "timeout",
            "max_retries",
            "include_tags",
            "exclude_tags",
        }:
            raise ValueError("unsupported config")
        config = cls(tests=TestConfig(**data))
        config.tests.validate()
        return config
