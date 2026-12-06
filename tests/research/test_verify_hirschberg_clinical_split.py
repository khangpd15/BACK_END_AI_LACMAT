import hashlib

import pytest

from scripts.verify_hirschberg_clinical_split import SplitAuditError, audit_rows


def record(pid, role, *, site=None, device=None, label="esotropia", image_id="img"):
    return {
        "participant_id": pid,
        "visit_id": f"visit_{pid}",
        "image_id": image_id,
        "image_sha256": hashlib.sha256(image_id.encode()).hexdigest(),
        "target_eligibility": "in_scope",
        "target_label": label,
        "label_status": "clinician_confirmed",
        "consent_status": "approved_research_use",
        "site_id": site or "site_a",
        "device_config_id": device or "phone_a",
        "split_group_id": pid,
        "split_role": role,
    }


def test_accepts_patient_disjoint_internal_and_external_splits():
    rows = [
        record("person_01", "development_train", image_id="a"),
        record("person_02", "calibration", image_id="b", label="normal"),
        record("person_03", "internal_test", image_id="c", label="pseudostrabismus"),
        record("person_04", "external_test", image_id="d", site="site_b", device="phone_b", label="exotropia"),
    ]
    result = audit_rows(rows)
    assert result["status"] == "PASS"
    assert result["participant_overlap"] is False
    assert result["external_site_device_disjoint"] is True


def test_rejects_participant_leakage_across_roles():
    rows = [
        record("person_01", "development_train", image_id="a"),
        record("person_01", "internal_test", image_id="b"),
    ]
    with pytest.raises(SplitAuditError, match="Participant leakage"):
        audit_rows(rows)


@pytest.mark.parametrize("field,value", [("site_id", "site_a"), ("device_config_id", "phone_a")])
def test_rejects_external_test_overlap(field, value):
    external = record("person_02", "external_test", site="site_b", device="phone_b", image_id="b")
    external[field] = value
    with pytest.raises(SplitAuditError, match="External test"):
        audit_rows([record("person_01", "development_train", image_id="a"), external])


def test_rejects_unconfirmed_or_non_four_class_training_label():
    row = record("person_01", "development_train", image_id="a")
    row["label_status"] = "not_confirmed"
    with pytest.raises(SplitAuditError, match="clinician-confirmed"):
        audit_rows([row])


def test_rejects_duplicate_image_hash():
    first = record("person_01", "development_train", image_id="a")
    second = record("person_02", "internal_test", image_id="b")
    second["image_sha256"] = first["image_sha256"]
    with pytest.raises(SplitAuditError, match="duplicate image SHA256"):
        audit_rows([first, second])


def test_rejects_conflicting_labels_for_same_visit():
    first = record("person_01", "development_train", image_id="a")
    second = record("person_01", "development_train", image_id="b", label="exotropia")
    with pytest.raises(SplitAuditError, match="visit-level clinical reference"):
        audit_rows([first, second])


def test_rejects_empty_template_rows():
    with pytest.raises(SplitAuditError, match="no records"):
        audit_rows([])
