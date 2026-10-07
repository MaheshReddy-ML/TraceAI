"""Evidence contracts shared by artifact checks, reviewers, and monitoring gates."""

from typing import Any, Literal

from pydantic import Field

from traceai.schemas import ModelSpec, StrictModel

Severity = Literal["info", "warning", "critical"]


class Finding(StrictModel):
    id: str
    category: str
    code: str
    severity: Severity
    summary: str
    evidence_ids: list[str] = Field(default_factory=list)
    recommendation: str
    metrics: dict[str, Any] = Field(default_factory=dict)


class ArtifactRecord(StrictModel):
    id: str
    kind: str
    path: str
    sha256: str | None = None
    summary: dict[str, Any] = Field(default_factory=dict)


class AuditResult(StrictModel):
    findings: list[Finding] = Field(default_factory=list)
    artifacts: list[ArtifactRecord] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ReviewerConfig(StrictModel):
    model: ModelSpec
    required: bool = True
    max_input_chars: int = Field(default=6000, ge=1000, le=64000)
    max_new_tokens: int = Field(default=1024, ge=128, le=2048)
    max_evidence_records: int = Field(default=12, ge=1, le=100)


class ReviewerFinding(StrictModel):
    title: str = Field(min_length=1, max_length=500)
    severity: Severity
    evidence_ids: list[str] = Field(min_length=1, max_length=20)
    recommendation: str = Field(min_length=1, max_length=2000)


class ReviewerResult(StrictModel):
    status: Literal["complete", "skipped", "failed"]
    summary: str = ""
    findings: list[ReviewerFinding] = Field(default_factory=list)
    raw_output: str = ""
    system: str = ""
    prompt: str = ""
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
