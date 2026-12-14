import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from experimentforge.reporting.evidence import (
    ArtifactCitation,
    EvidenceClaim,
    EvidenceError,
    EvidenceReport,
    EvidenceStore,
    ReportSection,
    render_markdown,
    write_report_bundle,
)


def setup_store(tmp_path: Path) -> tuple[EvidenceStore, ArtifactCitation]:
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "result.json").write_text('{"score":0.91}\n', encoding="utf-8")
    store = EvidenceStore(evidence)
    citation = store.cite("E001", "result.json", "Locked evaluation result")
    return store, citation


def report(citation: ArtifactCitation) -> EvidenceReport:
    return EvidenceReport(
        title="ExperimentForge model card",
        task_id=7,
        report_kind="model_card",
        citations=(citation,),
        claims=(
            EvidenceClaim(
                claim_id="C001",
                text="The selected model achieved the recorded locked score.",
                citation_ids=("E001",),
            ),
        ),
        sections=(ReportSection(heading="Evaluation", claim_ids=("C001",)),),
        limitations=("The result applies only to the pinned public task and split.",),
    )


def test_report_renders_claim_level_hash_verified_citations(tmp_path: Path) -> None:
    store, citation = setup_store(tmp_path)
    markdown = render_markdown(report(citation), store)
    assert "[E001]" in markdown
    assert citation.sha256 in markdown
    assert "## Limitations" in markdown


def test_bundle_contains_machine_and_human_readable_reports(tmp_path: Path) -> None:
    store, citation = setup_store(tmp_path)
    destination = tmp_path / "bundle"
    write_report_bundle(report(citation), store, destination)
    assert (destination / "report.md").is_file()
    assert json.loads((destination / "report.json").read_text())["schema_version"] == 1
    with pytest.raises(FileExistsError):
        write_report_bundle(report(citation), store, destination)


def test_missing_changed_and_escaping_evidence_is_rejected(tmp_path: Path) -> None:
    store, citation = setup_store(tmp_path)
    (store.root / "result.json").write_text('{"score":0.1}\n')
    with pytest.raises(EvidenceError, match="digest mismatch"):
        store.verify_report(report(citation))
    with pytest.raises(EvidenceError, match="absent"):
        store.cite("E002", "missing.json", "Missing result")
    with pytest.raises(ValidationError, match="safe relative"):
        ArtifactCitation(
            citation_id="E002",
            path="../outside.json",
            sha256=hashlib.sha256(b"x").hexdigest(),
            description="Escaping evidence",
        )


def test_unknown_and_duplicate_references_are_rejected(tmp_path: Path) -> None:
    _store, citation = setup_store(tmp_path)
    with pytest.raises(ValidationError, match="unknown citations"):
        EvidenceReport(
            title="Invalid evidence report",
            task_id=7,
            report_kind="research_report",
            citations=(citation,),
            claims=(
                EvidenceClaim(
                    claim_id="C001",
                    text="This claim cites evidence that is unavailable.",
                    citation_ids=("E999",),
                ),
            ),
            sections=(ReportSection(heading="Results", claim_ids=("C001",)),),
            limitations=("Invalid fixture only.",),
        )
    with pytest.raises(ValidationError, match="citation IDs must be unique"):
        EvidenceReport(
            title="Duplicate evidence report",
            task_id=7,
            report_kind="research_report",
            citations=(citation, citation),
            claims=(
                EvidenceClaim(
                    claim_id="C001",
                    text="This otherwise valid claim has duplicate citation metadata.",
                    citation_ids=("E001",),
                ),
            ),
            sections=(ReportSection(heading="Results", claim_ids=("C001",)),),
            limitations=("Invalid fixture only.",),
        )
