"""Hash-verified evidence citations and deterministic Markdown reports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EvidenceError(RuntimeError):
    """Raised when a report attempts to cite absent or altered evidence."""


class ArtifactCitation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    citation_id: str = Field(pattern=r"^E[0-9]{3}$")
    path: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    description: str = Field(min_length=5, max_length=300)

    @model_validator(mode="after")
    def relative_safe_path(self) -> ArtifactCitation:
        parsed = PurePosixPath(self.path)
        if parsed.is_absolute() or ".." in parsed.parts or not parsed.parts:
            raise ValueError("citation path must be a safe relative POSIX path")
        return self


class EvidenceClaim(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    claim_id: str = Field(pattern=r"^C[0-9]{3}$")
    text: str = Field(min_length=10, max_length=1_000)
    citation_ids: tuple[str, ...] = Field(min_length=1, max_length=20)


class ReportSection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    heading: str = Field(min_length=2, max_length=100)
    claim_ids: tuple[str, ...] = Field(min_length=1)


class EvidenceReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal[1] = 1
    title: str = Field(min_length=5, max_length=200)
    task_id: Annotated[int, Field(gt=0)]
    report_kind: Literal["research_report", "model_card"]
    citations: tuple[ArtifactCitation, ...] = Field(min_length=1)
    claims: tuple[EvidenceClaim, ...] = Field(min_length=1)
    sections: tuple[ReportSection, ...] = Field(min_length=1)
    limitations: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def references_are_unique_and_resolved(self) -> EvidenceReport:
        citation_ids = [item.citation_id for item in self.citations]
        claim_ids = [item.claim_id for item in self.claims]
        if len(citation_ids) != len(set(citation_ids)):
            raise ValueError("citation IDs must be unique")
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("claim IDs must be unique")
        known_citations = set(citation_ids)
        for claim in self.claims:
            unknown = set(claim.citation_ids) - known_citations
            if unknown:
                raise ValueError(f"claim references unknown citations: {sorted(unknown)}")
        known_claims = set(claim_ids)
        for section in self.sections:
            unknown = set(section.claim_ids) - known_claims
            if unknown:
                raise ValueError(f"section references unknown claims: {sorted(unknown)}")
        return self


class EvidenceStore:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        if not self.root.is_dir():
            raise EvidenceError(f"evidence root does not exist: {self.root}")

    def resolve(self, citation: ArtifactCitation) -> Path:
        path = (self.root / citation.path).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise EvidenceError(f"citation is outside the store or missing: {citation.path}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != citation.sha256:
            raise EvidenceError(f"citation digest mismatch: {citation.path}")
        return path

    def verify_report(self, report: EvidenceReport) -> None:
        for citation in report.citations:
            self.resolve(citation)

    def cite(self, citation_id: str, path: str, description: str) -> ArtifactCitation:
        candidate = (self.root / path).resolve()
        if not candidate.is_relative_to(self.root) or not candidate.is_file():
            raise EvidenceError(f"cannot cite absent evidence: {path}")
        return ArtifactCitation(
            citation_id=citation_id,
            path=path,
            sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
            description=description,
        )


def render_markdown(report: EvidenceReport, store: EvidenceStore) -> str:
    store.verify_report(report)
    claims = {item.claim_id: item for item in report.claims}
    citations = {item.citation_id: item for item in report.citations}
    lines = [f"# {report.title}", "", f"Task: OpenML `{report.task_id}`", ""]
    for section in report.sections:
        lines.extend([f"## {section.heading}", ""])
        for claim_id in section.claim_ids:
            claim = claims[claim_id]
            markers = " ".join(f"[{citation_id}]" for citation_id in claim.citation_ids)
            lines.append(f"- {claim.text} {markers}")
        lines.append("")
    lines.extend(["## Limitations", ""])
    lines.extend(f"- {item}" for item in report.limitations)
    lines.extend(["", "## Evidence", ""])
    for citation_id in sorted(citations):
        citation = citations[citation_id]
        lines.append(
            f"- [{citation_id}] `{citation.path}` — {citation.description}; "
            f"SHA-256 `{citation.sha256}`"
        )
    return "\n".join(lines) + "\n"


def write_report_bundle(report: EvidenceReport, store: EvidenceStore, destination: Path) -> None:
    store.verify_report(report)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "report.json").write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (destination / "report.md").write_text(render_markdown(report, store), encoding="utf-8")
