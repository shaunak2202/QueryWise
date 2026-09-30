"""Experiment configuration (one YAML file per experiment under ``configs/``)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(_Strict):
    split: str = "dev"
    data_dir: Path | None = None  # default: <repo>/data/bird
    subset: Path | None = None  # JSON id file, e.g. data/subsets/dev_100.json
    limit: int | None = None


class LLMConfig(_Strict):
    backend: Literal["groq", "ollama"] = "groq"
    model: str = "openai/gpt-oss-120b"
    base_url: str | None = None
    api_key_env: str = "GROQ_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 4096
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)
    request_timeout_s: float = 120.0
    max_rate_limit_wait_s: float = 300.0
    # USD per 1M tokens, copied from the provider's price page; used only for cost reporting.
    price_input_per_mtok: float = 0.0
    price_output_per_mtok: float = 0.0


class LinkingConfig(_Strict):
    embedder: str = "BAAI/bge-small-en-v1.5"
    top_k: int = 20
    use_names: bool = True
    use_values: bool = True


class CorrectionConfig(_Strict):
    """Execution-guided self-correction (Phase 3)."""

    max_attempts: int = 3  # total LLM generations per question, including the first
    retry_on_error: bool = True  # SQL error or timeout
    retry_on_empty: bool = True  # zero rows returned
    retry_on_all_null: bool = True  # every returned value is NULL (e.g. aggregate over no rows)


class FewShotConfig(_Strict):
    """Few-shot examples retrieved from the BIRD train split (Phase 4)."""

    k: int = 3
    embedder: str = "BAAI/bge-small-en-v1.5"
    train_file: Path | None = None  # default: <repo>/data/bird/train/train.json


class AgentConfig(_Strict):
    strategy: Literal["zero_shot"] = "zero_shot"
    # "ddl": raw CREATE TABLE statements from sqlite_master (the Phase 1 baseline).
    # "annotated": synthesised CREATE TABLE with per-column BIRD descriptions / sample values.
    schema_format: Literal["ddl", "annotated"] = "ddl"
    sample_rows: int = 0  # "ddl" only: example rows per table appended to the schema prompt
    descriptions: bool = True  # "annotated" only
    sample_values: bool = True  # "annotated" only
    linking: LinkingConfig | None = None  # None = full schema, no pruning
    correction: CorrectionConfig | None = None  # None = single attempt
    fewshot: FewShotConfig | None = None  # None = zero-shot


class EvalConfig(_Strict):
    timeout_s: float = 30.0  # BIRD official default


class RunConfig(_Strict):
    run_name: str
    description: str = ""
    data: DataConfig = Field(default_factory=DataConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)

    @classmethod
    def from_yaml(cls, path: Path) -> RunConfig:
        with path.open(encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f))

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False)
