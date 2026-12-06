"""Validate a clinician-confirmed four-class pilot split without assigning rows."""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


LABELS = {"esotropia", "exotropia", "pseudostrabismus", "normal"}
ROLES = {
    "development_train",
    "development_validation",
    "calibration",
    "internal_test",
    "external_test",
}
ELIGIBLE = "in_scope"
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
REQUIRED = {
    "participant_id",
    "visit_id",
    "image_id",
    "image_sha256",
    "target_eligibility",
    "target_label",
    "label_status",
    "consent_status",
    "site_id",
    "device_config_id",
    "split_group_id",
    "split_role",
}


class SplitAuditError(ValueError):
    pass


def audit_rows(rows: Iterable[dict[str, str]]) -> dict:
    rows = list(rows)
    if not rows:
        raise SplitAuditError("Manifest has no records; no clinical split can be audited or assigned.")

    participants: dict[str, set[str]] = defaultdict(set)
    participant_roles: dict[str, set[str]] = defaultdict(set)
    role_participants: dict[str, set[str]] = defaultdict(set)
    role_sites: dict[str, set[str]] = defaultdict(set)
    role_devices: dict[str, set[str]] = defaultdict(set)
    seen_image_ids: set[str] = set()
    seen_hashes: dict[str, str] = {}
    visit_reference: dict[tuple[str, str], tuple[str, str, str]] = {}
    label_counts: dict[str, Counter] = defaultdict(Counter)

    for line, row in enumerate(rows, start=2):
        missing = sorted(k for k in REQUIRED if not str(row.get(k, "")).strip())
        if missing:
            raise SplitAuditError(f"Row {line}: missing required fields: {', '.join(missing)}")
        pid = row["participant_id"].strip()
        group = row["split_group_id"].strip()
        role = row["split_role"].strip()
        eligibility = row["target_eligibility"].strip()
        label = row["target_label"].strip()
        sha = row["image_sha256"].strip().lower()
        if group != pid:
            raise SplitAuditError(f"Row {line}: split_group_id must equal the pseudonymous participant_id.")
        if role not in ROLES:
            raise SplitAuditError(f"Row {line}: invalid split_role {role!r}.")
        if row["consent_status"].strip() != "approved_research_use":
            raise SplitAuditError(f"Row {line}: only approved research-use records may enter this split manifest.")
        if not SHA256_RE.fullmatch(sha):
            raise SplitAuditError(f"Row {line}: image_sha256 must be 64 hexadecimal characters.")
        image_id = row["image_id"].strip()
        if image_id in seen_image_ids:
            raise SplitAuditError(f"Row {line}: duplicate image_id {image_id!r}.")
        seen_image_ids.add(image_id)
        if sha in seen_hashes:
            raise SplitAuditError(
                f"Row {line}: duplicate image SHA256 also appears on row {seen_hashes[sha]}; deduplicate/review before splitting."
            )
        seen_hashes[sha] = str(line)

        if eligibility == ELIGIBLE:
            if label not in LABELS:
                raise SplitAuditError(f"Row {line}: in-scope records require one of the four target labels.")
            if row["label_status"].strip() != "clinician_confirmed":
                raise SplitAuditError(f"Row {line}: four-class records require clinician-confirmed labels.")
            label_counts[role][label] += 1
        elif eligibility == "out_of_scope_or_indeterminate":
            if label or row["label_status"].strip() not in {"adjudication_pending", "not_confirmed"}:
                raise SplitAuditError(f"Row {line}: out-of-scope/indeterminate records need blank target_label and no confirmed four-class label.")
        else:
            raise SplitAuditError(f"Row {line}: invalid target_eligibility {eligibility!r}.")

        visit_key = (pid, row["visit_id"].strip())
        reference_signature = (eligibility, label, row["label_status"].strip())
        previous = visit_reference.setdefault(visit_key, reference_signature)
        if previous != reference_signature:
            raise SplitAuditError(f"Row {line}: visit-level clinical reference fields conflict within one visit.")

        participants[pid].add(role)
        participant_roles[pid].add(role)
        role_participants[role].add(pid)
        role_sites[role].add(row["site_id"].strip())
        role_devices[role].add(row["device_config_id"].strip())

    leaking = sorted(pid for pid, roles in participant_roles.items() if len(roles) > 1)
    if leaking:
        raise SplitAuditError(f"Participant leakage across split roles: {', '.join(leaking[:10])}")

    external_people = role_participants.get("external_test", set())
    if external_people:
        internal_roles = set(ROLES) - {"external_test"}
        internal_sites = set().union(*(role_sites[r] for r in internal_roles))
        internal_devices = set().union(*(role_devices[r] for r in internal_roles))
        shared_sites = internal_sites & role_sites["external_test"]
        shared_devices = internal_devices & role_devices["external_test"]
        if shared_sites:
            raise SplitAuditError(f"External test must use held-out site IDs; overlap: {', '.join(sorted(shared_sites))}")
        if shared_devices:
            raise SplitAuditError(f"External test must use held-out device configurations; overlap: {', '.join(sorted(shared_devices))}")

    summary = {
        "status": "PASS",
        "record_count": len(rows),
        "participant_count": len(participants),
        "participants_by_role": {r: len(role_participants[r]) for r in sorted(role_participants)},
        "records_by_role_and_label": {
            r: {label: label_counts[r][label] for label in sorted(LABELS)}
            for r in sorted(label_counts)
        },
        "site_ids_by_role": {r: sorted(v) for r, v in sorted(role_sites.items())},
        "device_config_ids_by_role": {r: sorted(v) for r, v in sorted(role_devices.items())},
        "participant_overlap": False,
        "duplicate_image_hashes": False,
        "external_site_device_disjoint": bool(external_people),
        "note": "Validation only; this script never assigns participants to splits or computes model performance.",
    }
    return summary


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not REQUIRED.issubset(set(reader.fieldnames)):
            missing = sorted(REQUIRED - set(reader.fieldnames or []))
            raise SplitAuditError(f"Manifest header missing required columns: {', '.join(missing)}")
        return list(reader)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Completed clinical split assignment CSV")
    args = parser.parse_args()
    try:
        result = audit_rows(read_manifest(args.manifest))
    except (OSError, SplitAuditError) as exc:
        parser.exit(2, f"SPLIT AUDIT FAIL: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
