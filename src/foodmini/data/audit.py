"""Dataset integrity, duplicate, provenance, and split leakage auditing."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from foodmini.utils.hashing import dhash_image, hamming_distance

from .models import ExampleRecord

UNKNOWN_LICENCES = {"", "unknown", "unspecified", "n/a", "none"}


@dataclass(frozen=True)
class AuditIssue:
    code: str
    severity: str
    message: str
    example_ids: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class AuditReport:
    record_count: int
    critical_count: int
    warning_count: int
    issues: tuple[AuditIssue, ...]
    perceptual_hashes: dict[str, str]

    @property
    def has_critical(self) -> bool:
        return self.critical_count > 0

    def to_dict(self) -> dict:
        return {
            "record_count": self.record_count,
            "critical_count": self.critical_count,
            "warning_count": self.warning_count,
            "has_critical": self.has_critical,
            "issues": [item.to_dict() for item in self.issues],
            "perceptual_hashes": dict(sorted(self.perceptual_hashes.items())),
        }


def _groups(records: Iterable[ExampleRecord], attribute: str) -> dict[str, list[ExampleRecord]]:
    groups: dict[str, list[ExampleRecord]] = {}
    for record in records:
        value = str(getattr(record, attribute))
        groups.setdefault(value, []).append(record)
    return groups


def audit_records(
    records: Iterable[ExampleRecord], *, perceptual_threshold: int = 5
) -> AuditReport:
    items = list(records)
    issues: list[AuditIssue] = []

    for example_id, group in _groups(items, "example_id").items():
        if len(group) > 1:
            issues.append(
                AuditIssue("duplicate_id", "critical", f"duplicate ID {example_id}", (example_id,))
            )

    for checksum, group in _groups(items, "sha256").items():
        if len(group) < 2:
            continue
        ids = tuple(sorted(item.example_id for item in group))
        roles = {item.role for item in group}
        severity = "critical" if len(roles) > 1 else "warning"
        code = "exact_checksum_leakage" if severity == "critical" else "exact_duplicate"
        issues.append(AuditIssue(code, severity, f"shared SHA-256 {checksum}", ids))

    hashes: dict[str, str] = {}
    for record in items:
        if record.local_image_path:
            path = Path(record.local_image_path)
            if not path.is_file():
                issues.append(
                    AuditIssue(
                        "missing_image",
                        "critical",
                        f"local image does not exist: {path}",
                        (record.example_id,),
                    )
                )
            else:
                try:
                    hashes[record.example_id] = dhash_image(path)
                    if (
                        record.perceptual_hash is not None
                        and hashes[record.example_id] != record.perceptual_hash
                    ):
                        issues.append(
                            AuditIssue(
                                "perceptual_hash_mismatch",
                                "critical",
                                "stored perceptual hash does not match the local image",
                                (record.example_id,),
                            )
                        )
                except (OSError, RuntimeError) as error:
                    issues.append(
                        AuditIssue(
                            "perceptual_hash_failed",
                            "warning",
                            str(error),
                            (record.example_id,),
                        )
                    )
        elif not record.image_path_or_url.startswith(("http://", "https://")):
            issues.append(
                AuditIssue(
                    "missing_image",
                    "critical",
                    "record has neither an existing local image nor an HTTP(S) source",
                    (record.example_id,),
                )
            )

        missing = []
        if not record.provenance_url.strip():
            missing.append("provenance_url")
        if not record.source_dataset.strip():
            missing.append("source_dataset")
        if not record.permitted_usage_notes.strip():
            missing.append("permitted_usage_notes")
        if not record.creator.strip():
            missing.append("creator")
        if missing:
            issues.append(
                AuditIssue(
                    "incomplete_provenance",
                    "critical",
                    f"missing {', '.join(missing)}",
                    (record.example_id,),
                )
            )
        if record.licence.strip().lower() in UNKNOWN_LICENCES:
            issues.append(
                AuditIssue(
                    "invalid_licence",
                    "critical",
                    "licence is unknown or unspecified",
                    (record.example_id,),
                )
            )

    hash_items = sorted(hashes.items())
    for index, (first_id, first_hash) in enumerate(hash_items):
        first = next(item for item in items if item.example_id == first_id)
        for second_id, second_hash in hash_items[index + 1 :]:
            distance = hamming_distance(first_hash, second_hash)
            if distance > perceptual_threshold:
                continue
            second = next(item for item in items if item.example_id == second_id)
            severity = "critical" if first.role != second.role else "warning"
            code = "perceptual_leakage" if severity == "critical" else "perceptual_duplicate"
            issues.append(
                AuditIssue(
                    code,
                    severity,
                    f"perceptual hash distance {distance}",
                    tuple(sorted((first_id, second_id))),
                )
            )

    ordered = tuple(sorted(issues, key=lambda item: (item.severity, item.code, item.example_ids)))
    return AuditReport(
        record_count=len(items),
        critical_count=sum(item.severity == "critical" for item in ordered),
        warning_count=sum(item.severity == "warning" for item in ordered),
        issues=ordered,
        perceptual_hashes=hashes,
    )
