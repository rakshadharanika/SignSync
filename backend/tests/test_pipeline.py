"""Automated tests for SignSpeak backend, multi-dataset manager, ML pipeline, and API.

NOTE: Any training tests strictly use temporary directories (`tmp_path`) with
synthetic hand-landmark arrays to verify code correctness ONLY. They never
write fake metrics or models into the project's real `models/` or
`evaluation_results/` folders.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from backend.config import FEATURES_PER_FRAME, NUM_LANDMARKS, SEQUENCE_LENGTH
from backend.dataset.manager import (
    discover_media_entries,
    normalize_sign_label,
    scan_raw_dataset,
)
from backend.dataset.registry import get_dataset_registry
from backend.ml.preprocessing_utils import (
    normalize_single_hand,
    pack_hands_feature_vector,
    pad_or_resample_sequence,
    static_vector_to_sequence,
)


def _make_synthetic_hand(scale: float = 0.2, offset: float = 0.0, finger_spread: float = 0.0):
    pts = []
    for i in range(NUM_LANDMARKS):
        pts.append(
            [
                offset + (i * 0.01 + finger_spread * (i % 4)) * scale,
                offset + (i * 0.02) * scale,
                (i * 0.001) * scale,
            ]
        )
    return pts


def test_normalize_single_hand_invariance():
    h_small = _make_synthetic_hand(scale=0.1, offset=0.1)
    h_large = _make_synthetic_hand(scale=0.4, offset=0.7)
    v1 = normalize_single_hand(h_small)
    v2 = normalize_single_hand(h_large)
    assert v1.shape == (63,)
    assert np.allclose(v1[:3], 0.0)
    assert np.allclose(v1, v2, atol=1e-4)


def test_pack_two_hands_slot_order():
    left = _make_synthetic_hand(scale=0.2, offset=0.2, finger_spread=0.1)
    right = _make_synthetic_hand(scale=0.2, offset=0.6, finger_spread=0.3)
    vec = pack_hands_feature_vector([right, left], ["Right", "Left"])
    assert vec.shape == (FEATURES_PER_FRAME,)
    assert np.allclose(vec[:63], normalize_single_hand(left), atol=1e-5)
    assert np.allclose(vec[63:], normalize_single_hand(right), atol=1e-5)


def test_pad_and_resample_sequence():
    frame = np.ones(FEATURES_PER_FRAME, dtype=np.float32)
    short = [frame * i for i in range(1, 6)]
    padded = pad_or_resample_sequence(short, target_length=SEQUENCE_LENGTH)
    assert padded.shape == (SEQUENCE_LENGTH, FEATURES_PER_FRAME)
    assert np.allclose(padded[-1], frame * 5)

    long = [frame * i for i in range(1, 41)]
    sampled = pad_or_resample_sequence(long, target_length=SEQUENCE_LENGTH)
    assert sampled.shape == (SEQUENCE_LENGTH, FEATURES_PER_FRAME)

    rep = static_vector_to_sequence(frame, target_length=SEQUENCE_LENGTH)
    assert rep.shape == (SEQUENCE_LENGTH, FEATURES_PER_FRAME)


def test_dataset_registry_includes_islan_and_include():
    reg = get_dataset_registry()
    ids = {ds["id"] for ds in reg["datasets"]}
    assert "islan_mendeley" in ids
    assert "ai4bharat_include" in ids
    for ds in reg["datasets"]:
        assert ds["license"]
        assert ds["url"].startswith("https://")
        assert ds["identifier"]
    assert reg["existing_frontend_assets"]["used_for_training"] is False


def test_normalize_sign_label():
    assert normalize_sign_label("48. Hello") == "Hello"
    assert normalize_sign_label("01_Thank_You") == "Thank You"
    assert normalize_sign_label("a") == "A"
    assert normalize_sign_label("0") == "0"
    assert normalize_sign_label("9") == "9"


def test_multi_dataset_nested_islan_and_include(tmp_path: Path):
    """Verify ISLAN (Images + Videos) and INCLUDE (Category/Word/video) work together."""
    raw = tmp_path / "raw"

    # ISLAN static image (unique minimal PNG header per synthetic sample)
    islan_a = raw / "ISLAN" / "Images" / "A"
    islan_a.mkdir(parents=True)
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    (islan_a / "s1_a.png").write_bytes(png_bytes + b"_A")

    # ISLAN digit 0 image (distinct bytes)
    islan_0 = raw / "ISLAN" / "Images" / "0"
    islan_0.mkdir(parents=True)
    (islan_0 / "s1_0.png").write_bytes(png_bytes + b"_0")

    # ISLAN dynamic letter J video (distinct bytes)
    islan_j = raw / "ISLAN" / "Videos" / "J"
    islan_j.mkdir(parents=True)
    (islan_j / "s1_j.mp4").write_bytes(b"fake_mp4_payload_islan_j")

    # INCLUDE nested category -> numbered word folder -> video (distinct bytes)
    inc_hello = raw / "INCLUDE" / "Greetings" / "48. Hello"
    inc_hello.mkdir(parents=True)
    (inc_hello / "vid1.mp4").write_bytes(b"fake_mp4_payload_include_hello")

    # Intentional overlap test: INCLUDE also having a folder named "0" (distinct bytes)
    inc_zero = raw / "INCLUDE" / "Numbers" / "0"
    inc_zero.mkdir(parents=True)
    (inc_zero / "vid0.mp4").write_bytes(b"fake_mp4_payload_include_zero")

    # Corrupted empty file inside INCLUDE
    inc_bad = raw / "INCLUDE" / "Pronouns" / "You"
    inc_bad.mkdir(parents=True)
    (inc_bad / "empty.mp4").write_bytes(b"")

    discovered = discover_media_entries(raw)
    labels = sorted({e["label"] for e in discovered["entries"]})
    assert "A" in labels
    assert "0" in labels
    assert "J" in labels
    assert "Hello" in labels
    assert "You" in labels
    assert set(discovered["sources_found"]) == {"ISLAN", "INCLUDE"}

    # Validate=True catches empty.mp4 while keeping valid structure entries
    # (Skip Pillow verification only via direct header check fallback? Pillow rejects minimal stub PNG,
    #  so test validate_files=False for layout + separate validate_files=True corruption check.)
    layout = scan_raw_dataset(raw_dir=raw, validate_files=False)
    assert layout["raw_available"] is True
    assert layout["data_type"] == "mixed"
    assert layout["image_count"] == 2
    assert layout["video_count"] == 4
    assert set(layout["sources"]) == {"ISLAN", "INCLUDE"}
    assert layout["dataset_breakdown"]["ISLAN"]["images"] == 2
    assert layout["dataset_breakdown"]["ISLAN"]["videos"] == 1
    assert layout["dataset_breakdown"]["INCLUDE"]["videos"] == 3
    overlap_labels = {item["label"] for item in layout["overlapping_labels"]}
    assert "0" in overlap_labels
    assert any("multiple datasets" in w for w in layout["warnings"])


def test_scan_raw_dataset_empty_and_corrupted(tmp_path: Path):
    empty_dir = tmp_path / "empty_raw"
    empty_dir.mkdir()
    res = scan_raw_dataset(raw_dir=empty_dir, validate_files=True)
    assert res["raw_available"] is False
    assert res["total_samples"] == 0

    cls_dir = tmp_path / "raw_with_bad" / "A"
    cls_dir.mkdir(parents=True)
    (cls_dir / "broken.png").write_bytes(b"")
    (cls_dir / "not_an_image.jpg").write_bytes(b"corrupted data")

    res2 = scan_raw_dataset(raw_dir=tmp_path / "raw_with_bad", validate_files=True)
    assert res2["corrupted_count"] == 2
    assert res2["total_samples"] == 0


def test_mixed_modes_preserve_real_video_sequences_temp(tmp_path: Path):
    pytest.importorskip("sklearn")
    from backend.ml.mlp_model import load_mlp, predict_mlp
    from backend.ml.svm_model import load_svm, predict_svm
    from backend.ml.trainer import train_and_evaluate_models

    rng = np.random.default_rng(7)
    X_static, X_seq, y_labels, groups, sources, is_real = [], [], [], [], [], []

    # Static classes: A, B (ISLAN images)
    for cls_idx, cls_name in enumerate(["A", "B"]):
        center = np.zeros(FEATURES_PER_FRAME, dtype=np.float32)
        center[cls_idx * 10 : (cls_idx + 1) * 10] = 1.0
        for s in range(10):
            v = center + rng.normal(0, 0.05, size=FEATURES_PER_FRAME).astype(np.float32)
            X_static.append(v)
            X_seq.append(static_vector_to_sequence(v, SEQUENCE_LENGTH))
            y_labels.append(cls_name)
            groups.append(f"signer:ISLAN:s{s % 4}")
            sources.append("ISLAN")
            is_real.append(False)

    # Dynamic classes: J (ISLAN video), Hello (INCLUDE video)
    for cls_idx, (cls_name, src) in enumerate([("J", "ISLAN"), ("Hello", "INCLUDE")], start=2):
        center = np.zeros(FEATURES_PER_FRAME, dtype=np.float32)
        center[cls_idx * 10 : (cls_idx + 1) * 10] = 1.0
        for s in range(10):
            # Genuine moving sequence (t ramp)
            frames = [
                center * (0.5 + 0.05 * t) + rng.normal(0, 0.03, size=FEATURES_PER_FRAME).astype(np.float32)
                for t in range(SEQUENCE_LENGTH)
            ]
            seq_arr = np.stack(frames, axis=0)
            X_static.append(seq_arr[SEQUENCE_LENGTH // 2])
            X_seq.append(seq_arr)
            y_labels.append(cls_name)
            groups.append(f"signer:{src}:s{s % 4}")
            sources.append(src)
            is_real.append(True)

    classes = sorted(set(y_labels))
    lbl_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([lbl_map[c] for c in y_labels], dtype=np.int32)

    static_npz = tmp_path / "static.npz"
    seq_npz = tmp_path / "seq.npz"
    meta_json = tmp_path / "meta.json"
    np.savez_compressed(
        static_npz,
        X=np.stack(X_static),
        y=y_idx,
        y_labels=np.array(y_labels, dtype=object),
        groups=np.array(groups, dtype=object),
        sources=np.array(sources, dtype=object),
        is_real_sequence=np.array(is_real, dtype=bool),
        classes=np.array(classes, dtype=object),
    )
    np.savez_compressed(
        seq_npz,
        X=np.stack(X_seq),
        y=y_idx,
        y_labels=np.array(y_labels, dtype=object),
        groups=np.array(groups, dtype=object),
        sources=np.array(sources, dtype=object),
        is_real_sequence=np.array(is_real, dtype=bool),
        classes=np.array(classes, dtype=object),
    )
    meta_json.write_text(json.dumps({"sequence_length": SEQUENCE_LENGTH}), encoding="utf-8")

    # 1. Combined mode preserves real videos AND static images
    rep_comb = train_and_evaluate_models(
        selected_models=["svm", "mlp"],
        static_file=static_npz,
        sequence_file=seq_npz,
        metadata_file=meta_json,
        metrics_path=tmp_path / "metrics_comb.json",
        models_dir=tmp_path / "models_comb",
        dataset_mode="combined",
        test_size=0.25,
    )
    assert rep_comb["sequence_data_source"] == "mixed_real_and_static_replicated"
    assert rep_comb["real_video_sequences"] == 20
    assert rep_comb["static_image_samples"] == 20
    assert rep_comb["split_strategy"] == "group_signer_independent"
    assert rep_comb["is_signer_independent"] is True
    assert set(rep_comb["sources"]) == {"ISLAN", "INCLUDE"}

    # Verify save/load/predict
    sm, smeta = load_svm(tmp_path / "models_comb" / "svm_model.joblib", tmp_path / "models_comb" / "svm_metadata.json")
    assert predict_svm(sm, X_static[0], smeta["classes"])["label"] in classes
    mm, mmeta = load_mlp(tmp_path / "models_comb" / "mlp_model.joblib", tmp_path / "models_comb" / "mlp_metadata.json")
    assert predict_mlp(mm, X_static[-1], mmeta["classes"])["label"] in classes

    # 2. Dynamic-only mode restricts strictly to real video sequences (J, Hello)
    rep_dyn = train_and_evaluate_models(
        selected_models=["svm"],
        static_file=static_npz,
        sequence_file=seq_npz,
        metadata_file=meta_json,
        metrics_path=tmp_path / "metrics_dyn.json",
        models_dir=tmp_path / "models_dyn",
        dataset_mode="dynamic_only",
        test_size=0.25,
    )
    assert rep_dyn["sequence_data_source"] == "video_sequences"
    assert rep_dyn["real_video_sequences"] == 20
    assert rep_dyn["static_image_samples"] == 0
    assert set(rep_dyn["classes"]) == {"Hello", "J"}

    # 3. Static-only mode restricts strictly to images (A, B)
    rep_stat = train_and_evaluate_models(
        selected_models=["svm"],
        static_file=static_npz,
        sequence_file=seq_npz,
        metadata_file=meta_json,
        metrics_path=tmp_path / "metrics_stat.json",
        models_dir=tmp_path / "models_stat",
        dataset_mode="static_only",
        test_size=0.25,
    )
    assert rep_stat["sequence_data_source"] == "static_replicated_window"
    assert rep_stat["static_image_samples"] == 20
    assert set(rep_stat["classes"]) == {"A", "B"}


def test_fastapi_endpoints():
    fastapi_test = pytest.importorskip("fastapi.testclient")
    from backend.main import app

    client = fastapi_test.TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "healthy"
    assert r_health.json()["feature_dim"] == FEATURES_PER_FRAME

    r_reg = client.get("/api/dataset/registry")
    assert r_reg.status_code == 200
    ids = {d["id"] for d in r_reg.json()["datasets"]}
    assert "islan_mendeley" in ids and "ai4bharat_include" in ids

    r_ds = client.get("/api/dataset/status")
    assert r_ds.status_code == 200
    assert "dataset_breakdown" in r_ds.json()["raw"]
    assert "overlapping_labels" in r_ds.json()["raw"]

    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    mids = [m["model_id"] for m in r_models.json()["models"]]
    assert set(["svm", "mlp", "cnn1d", "rule_based"]).issubset(mids)

    r_sel = client.post("/api/models/select", json={"model_id": "svm"})
    if r_sel.status_code != 200:
        assert r_sel.status_code == 404
        assert "not found" in r_sel.json()["detail"].lower()

    r_pred = client.post(
        "/api/predict",
        json={"model_id": "cnn1d", "feature_vector": [0.0] * FEATURES_PER_FRAME},
    )
    if r_pred.status_code != 200:
        assert r_pred.status_code == 404


def test_islan_separate_single_double_numbers_and_no_bogus_classes(tmp_path: Path):
    """Verify ISLAN label rules, no bogus signer/folder classes, J/Z videos, and no invented 0."""
    from backend.dataset.manifest import build_manifest_records

    raw = tmp_path / "raw"
    # Single-Handed A (signer 1) & Double-Handed A (signer 1) -> DIFFERENT bytes
    sh_a = raw / "ISLAN" / "Alphabets" / "Alphabets" / "Single Handed" / "A"
    sh_a.mkdir(parents=True)
    (sh_a / "a1.jpg").write_bytes(b"single_hand_A_signer1")
    (sh_a / "._a1.jpg").write_bytes(b"macos_junk")
    (sh_a / ".picasa.ini").write_bytes(b"[Picasa]")

    dh_a = raw / "ISLAN" / "Alphabets" / "Alphabets" / "Double Handed" / "A"
    dh_a.mkdir(parents=True)
    (dh_a / "A1.jpg").write_bytes(b"double_hand_A_signer1")

    # Empty Double Handed/J folder (must NOT invent empty class)
    (raw / "ISLAN" / "Alphabets" / "Alphabets" / "Double Handed" / "J").mkdir(parents=True)

    # Numbers 1 and 10 only (NO 0)
    n1 = raw / "ISLAN" / "Numbers" / "Numbers" / "1"
    n1.mkdir(parents=True)
    (n1 / "11.jpg").write_bytes(b"num_1_signer1")
    n10 = raw / "ISLAN" / "Numbers" / "Numbers" / "10"
    n10.mkdir(parents=True)
    (n10 / "105.jpg").write_bytes(b"num_10_signer5")

    # Multi-Signers exact duplicate of A1 + J/Z dynamic videos + unpaired uncertain image
    ms_s1_dh = raw / "ISLAN" / "Multi-Signers" / "Multi-Signers" / "Signer_1" / "Double_Handed_Alphabets"
    ms_s1_dh.mkdir(parents=True)
    (ms_s1_dh / "A1.jpg").write_bytes(b"double_hand_A_signer1")  # exact dup of dh_a/A1.jpg
    (ms_s1_dh / "J1.mp4").write_bytes(b"video_J_signer1")

    ms_s1_sh = raw / "ISLAN" / "Multi-Signers" / "Multi-Signers" / "Signer_1" / "Single_Handed_Alphabets"
    ms_s1_sh.mkdir(parents=True)
    (ms_s1_sh / "z1.mp4").write_bytes(b"video_z_signer1")

    ms_s2 = raw / "ISLAN" / "Multi-Signers" / "Multi-Signers" / "Signer_2"
    ms_s2.mkdir(parents=True)
    (ms_s2 / "J2.mp4").write_bytes(b"video_J_signer2")
    (ms_s2 / "z2.mp4").write_bytes(b"video_z_signer2")

    ms_s6 = raw / "ISLAN" / "Multi-Signers" / "Multi-Signers" / "Signer_6"
    ms_s6.mkdir(parents=True)
    (ms_s6 / "d6.jpg").write_bytes(b"unpaired_d6_alternate")

    # INCLUDE Greetings video with unknown signer
    inc_hello = raw / "INCLUDE" / "Greetings" / "48. Hello"
    inc_hello.mkdir(parents=True)
    (inc_hello / "MVI_0029.MOV").write_bytes(b"include_hello_video")

    records, summary = build_manifest_records(raw_dir=raw, base_dir=tmp_path, compute_hashes=True)

    # Hidden macOS & picasa files skipped (not listed as media)
    assert all(not r["relative_path"].endswith(".ini") for r in records)
    assert all("/._" not in r["relative_path"] for r in records)
    assert summary["skipped_hidden_or_metadata_files"] == 2

    classes = {r["class_label"] for r in records}
    # Single & Double separated
    assert "A_single" in classes
    assert "A_double" in classes
    # Numbers 1 and 10 present, NO invented 0
    assert "1" in classes and "10" in classes and "0" not in classes
    # Bogus folder labels MUST NEVER appear
    for bogus in {"Signer_1", "Signer_2", "Signer 2", "Double Handed Alphabets", "Single Handed Alphabets", "Number"}:
        assert bogus not in classes

    # J/Z videos labeled properly as videos
    j_vids = [r for r in records if r["class_label"] == "J_double" and r["media_type"] == "video"]
    z_vids = [r for r in records if r["class_label"] == "Z_single" and r["media_type"] == "video"]
    assert len(j_vids) == 2
    assert len(z_vids) == 2

    # Signer IDs accurate; INCLUDE is 'unknown'
    by_name = {Path(r["relative_path"]).name: r for r in records}
    assert by_name["a1.jpg"]["signer_id"] == "signer_1"
    assert by_name["105.jpg"]["signer_id"] == "signer_5"
    assert by_name["J2.mp4"]["signer_id"] == "signer_2"
    assert by_name["MVI_0029.MOV"]["signer_id"] == "unknown"

    # Duplicate detected and linked via same group & split_group_id
    a1_dh_copies = [r for r in records if r["class_label"] == "A_double"]
    assert len(a1_dh_copies) == 2
    statuses = sorted(r["duplicate_status"] for r in a1_dh_copies)
    assert statuses == ["canonical", "duplicate"]
    assert a1_dh_copies[0]["duplicate_group_id"] == a1_dh_copies[1]["duplicate_group_id"]
    assert a1_dh_copies[0]["split_group_id"] == a1_dh_copies[1]["split_group_id"]

    # Unpaired Multi-Signers image flagged uncertain
    assert "uncertain" in by_name["d6.jpg"]["label_confidence"]

    # Missing digit 0 reported honestly
    assert any("number '0'" in msg.lower() for msg in summary["missing_expected_classes"])


def test_cross_folder_z1_duplicate_prefers_double_handed_canonical(tmp_path: Path):
    """Exact duplicate Z1.jpg across Single/Double/Multi-Signers becomes 1 canonical Z_double."""
    from backend.dataset.manifest import build_manifest_records

    raw = tmp_path / "raw"
    same_bytes = b"identical_Z1_bytes"
    for p in [
        raw / "ISLAN" / "Alphabets" / "Alphabets" / "Double Handed" / "Z" / "Z1.jpg",
        raw / "ISLAN" / "Alphabets" / "Alphabets" / "Single Handed" / "Z" / "Z1.jpg",
        raw / "ISLAN" / "Multi-Signers" / "Multi-Signers" / "Signer_1" / "Double_Handed_Alphabets" / "Z1.jpg",
    ]:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(same_bytes)

    records, summary = build_manifest_records(raw_dir=raw, base_dir=tmp_path, compute_hashes=True)
    assert len(records) == 3
    canon = [r for r in records if r["duplicate_status"] == "canonical"]
    dups = [r for r in records if r["duplicate_status"] == "duplicate"]
    assert len(canon) == 1
    assert canon[0]["class_label"] == "Z_double"
    assert len(dups) == 2
    assert summary["duplicate_files"] == 2
    assert len({r["split_group_id"] for r in records}) == 1


def test_split_leakage_prevention_and_unknown_signer_honesty():
    """Verify exact duplicate hashes never split, unknown signers never claim independence."""
    from backend.ml.trainer import _create_split_indices

    # 1. Exact duplicate hashes placed under DIFFERENT signer IDs must stay together
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    signer_ids = np.array(["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"])
    groups = np.array([f"signer:ISLAN:{s}" for s in signer_ids])
    sha256_hashes = np.array(["hA", "hA", "hB", "hC", "hD", "hE", "hF", "hG"])  # indices 0 & 1 are duplicates!

    tr, te, strat, _note, is_ind = _create_split_indices(
        y, groups, test_size=0.25, signer_ids=signer_ids, sha256_hashes=sha256_hashes
    )
    assert is_ind is True
    assert strat == "group_signer_independent"
    assert (0 in tr and 1 in tr) or (0 in te and 1 in te)

    # 2. Unknown signers must NEVER falsely claim signer-independent evaluation
    unk_signers = np.array(["unknown"] * 8)
    unk_groups = np.array([f"rec:v{i}.MOV" for i in range(8)])
    tr2, te2, strat2, note2, is_ind2 = _create_split_indices(
        y, unk_groups, test_size=0.25, signer_ids=unk_signers
    )
    assert is_ind2 is False
    assert strat2 == "recording_grouped_unknown_signer"
    assert "not signer-independent" in note2.lower()

    # 3. Insufficient data raises ValueError instead of silent random fallback
    with pytest.raises(ValueError):
        _create_split_indices(np.array([0, 1, 0]), None)


def test_resize_keep_aspect_and_separate_modality_selection():
    """Verify resize caps longest side at 960 px preserving aspect ratio & separates modalities."""
    pytest.importorskip("cv2")
    from backend.dataset.preprocessing import _select_entries, resize_keep_aspect

    huge = np.zeros((3456, 4608, 3), dtype=np.uint8)
    resized = resize_keep_aspect(huge, max_dim=960)
    assert resized.shape == (720, 960, 3)

    small = np.zeros((240, 320, 3), dtype=np.uint8)
    kept = resize_keep_aspect(small, max_dim=960)
    assert kept.shape == (240, 320, 3)

    entries = [
        {"source": "ISLAN", "media_type": "image", "duplicate_status": "canonical", "label_confidence": "verified", "class_label": "A_single"},
        {"source": "ISLAN", "media_type": "image", "duplicate_status": "duplicate", "label_confidence": "verified", "class_label": "A_single"},
        {"source": "ISLAN", "media_type": "image", "duplicate_status": "unique", "label_confidence": "uncertain_unpaired_multisigner_image", "class_label": "D_single"},
        {"source": "ISLAN", "media_type": "video", "duplicate_status": "unique", "label_confidence": "inferred_from_naming_convention", "class_label": "J_double"},
        {"source": "INCLUDE", "media_type": "video", "duplicate_status": "unique", "label_confidence": "verified", "class_label": "Hello"},
    ]
    static_sel, st_stats = _select_entries(entries, sources_filter=["ISLAN"], media_type_filter="image")
    assert len(static_sel) == 1 and static_sel[0]["class_label"] == "A_single"
    assert st_stats["excluded_duplicates"] == 1
    assert st_stats["excluded_uncertain"] == 1

    inc_dyn_sel, _ = _select_entries(entries, sources_filter=["INCLUDE"], media_type_filter="video")
    assert len(inc_dyn_sel) == 1 and inc_dyn_sel[0]["class_label"] == "Hello"
