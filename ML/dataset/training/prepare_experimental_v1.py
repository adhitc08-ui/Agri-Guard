"""Build a reversible, source-aware experimental dataset from pretrain_v2 evidence.

No source image is moved, deleted, relabeled or augmented. External examples are
admitted only through the explicit source/class rules below. This is an internal
experimental baseline and not a diagnostic benchmark.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ML" / "dataset"
PROCESSED = DATA / "processed"
V1 = PROCESSED / "pretrain_v1"
V2 = PROCESSED / "pretrain_v2"
OUT = PROCESSED / "experimental_v1"

# Explicitly curated. The source annotations remain source annotations, not our
# expert diagnoses. This set exactly covers the 1,299 target-class v2 candidates.
EXTERNAL_TRAIN = {
    ("rice_false_smut_2020", "Rice - False Smut"),
    ("rice_leaf_bacterial_fungal_2023", "Rice - Bacterial Leaf Blight"),
    ("rice_leaf_bacterial_fungal_2023", "Rice - Leaf Sheath Blight"),
    ("tari_zenodo_17085836", "Maize - Turcicum Leaf Blight"),
}
EXTERNAL_EVAL = {
    ("cotton_sar_cld_2024", "Cotton - Bacterial Blight"),
    ("cotton_sar_cld_2024", "Cotton - Curl Virus"),
    ("cotton_sar_cld_2024", "Cotton - Healthy"),
    ("corn_leaf_disease_collection_2025", "Maize - Maydis Leaf Blight"),
    ("riceleafbd_2025", "Rice - Bacterial Leaf Blight"),
}

# Pairs manually compared in the generated 50-pair contact sheet. Each family is
# an exact/near same-photograph family whose source labels conflict.
PHOTO_FAMILIES = {
    "cotton_curl_0035": ["augmented_Curl Virus0035.jpg", "augmented_Healthy Leaf0296.jpg", "augmented_Healthy Leaf0297.jpg", "augmented_Healthy Leaf0299.jpg", "augmented_Healthy Leaf0300.jpg"],
    "cotton_curl_0042": ["augmented_Curl Virus0042.jpg", "augmented_Healthy Leaf0366.jpg"],
    "cotton_curl_0043": ["augmented_Curl Virus0043.jpg", "augmented_Healthy Leaf0367.jpg", "augmented_Healthy Leaf0369.jpg"],
    "cotton_curl_0048": ["augmented_Curl Virus0048.jpg", "augmented_Healthy Leaf0374.jpg", "augmented_Healthy Leaf0375.jpg", "augmented_Healthy Leaf0376.jpg", "augmented_Healthy Leaf0377.jpg", "augmented_Healthy Leaf0383.jpg"],
    "tomato_1085_1890": ["1085tomato_valid_leaf blight.JPG", "1890tomato_valid_septoria leaf spot.JPG"],
    "tomato_574_1981": ["574tomato_valid_leaf blight.JPG", "1981tomato_valid_septoria leaf spot.JPG"],
    "tomato_248_1124": ["248tomato_valid_leaf blight.JPG", "1124tomato_valid_septoria leaf spot.JPG"],
}

DATASET_DOCS = {
    "cotton_sar_cld_2024": "CC BY 4.0; original field-survey images; source article describes agricultural supervision; five exact Curl/Healthy source-folder conflict groups excluded. Used only as one held-out source for provisional test. https://pmc.ncbi.nlm.nih.gov/articles/PMC11424787/ ; https://data.mendeley.com/datasets/b3jy2p6k8w/2",
    "corn_leaf_disease_collection_2025": "CC BY 4.0; Readme/Data.csv identify Bipolaris maydis and provide canton, block, variety and coordinates; no plant ID. Used only as held-out provisional test. https://data.mendeley.com/datasets/w56xxnykcc/1",
    "riceleafbd_2025": "CC BY 4.0; real-field Bangladesh source, official description reports agricultural-expert assistance and CSV labels; exact source-folder conflict groups excluded. Used only as held-out provisional test. https://data.mendeley.com/datasets/kx9rx8p2mz/1",
    "rice_leaf_bacterial_fungal_2023": "CC BY 4.0; source describes original, field-collected Bangladesh images over four months and disease/pathogen names. Selected target folders only for training; per-image labels are source claims, not independently adjudicated here. https://data.mendeley.com/datasets/hx6f852hw4/2",
    "rice_false_smut_2020": "CC BY 4.0; linked paper describes 50 on-field rice false-smut images and annotated regions. 42 screened file candidates are training-only; small set and missing specimen/session IDs preclude evaluation use. https://ijeecs.iaescore.com/index.php/IJEECS/article/view/21687",
    "tari_zenodo_17085836": "CC BY 4.0; TARI folders identify Exserohilum turcicum, taxonomically compatible with maize Turcicum/Northern Corn Leaf Blight. Training-only because per-image adjudication and specimen/session IDs are not supplied. https://zenodo.org/records/17085836",
}


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def union_fields(rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    return fields


def record_id(path: str, digest: str = ""):
    return (digest or hashlib.sha256(path.encode("utf-8")).hexdigest())[:16]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    original = read_csv(PROCESSED / "clean_manifest.csv")
    base = read_csv(V1 / "clean_manifest_v1.csv")
    old_quarantine = read_csv(V1 / "quarantine_manifest.csv")
    old_exclusions = read_csv(V1 / "exclusion_manifest.csv")
    inv = read_csv(V2 / "external_candidate_inventory_v2.csv")
    conflict_groups = read_csv(V2 / "external_exact_duplicate_label_conflicts_v2.csv")
    pair_reviews = read_csv(OUT / "cross_label_pair_review_v1.csv")
    mapping_path = V2 / "canonical_label_mapping_v2.json"
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    labels = mapping["labels"]
    if len(original) != 18953 or len(base) != 18950 or len(labels) != 25:
        raise ValueError("Source/version row counts or label mapping changed; stop and inspect.")

    # Source-image lookup. This path-name resolution is used only for the explicit
    # visually reviewed families; no model or disease classifier supplies labels.
    base_by_name = defaultdict(list)
    for row in base + old_quarantine:
        base_by_name[Path(row["image_path"]).name.casefold()].append(row)
    photo_group_by_path = {}
    family_by_path = {}
    confirmed_paths = set()
    for group, names in PHOTO_FAMILIES.items():
        group_paths = []
        for name in names:
            matches = base_by_name.get(name.casefold(), [])
            if len(matches) != 1:
                raise ValueError(f"Expected one base record named {name!r}, found {len(matches)}")
            path = matches[0]["image_path"]
            group_paths.append(path)
            photo_group_by_path[path.casefold()] = group
            family_by_path[path.casefold()] = group
            confirmed_paths.add(path.casefold())

    old_q_by_path = {r["image_path"].casefold(): r for r in old_quarantine}
    if not all(p in old_q_by_path or p in {r["image_path"].casefold() for r in base} for p in confirmed_paths):
        raise ValueError("A manually reviewed path is absent from both clean and old quarantine manifests")

    # Manual evidence log: high/probable Cotton and Tomato same-photo pairs were
    # visually confirmed; the Rice lookalikes are different leaves/compositions.
    for row in pair_reviews:
        family1 = family_by_path.get(row["image_1"].casefold())
        family2 = family_by_path.get(row["image_2"].casefold())
        same_photo = family1 is not None and family1 == family2
        row["manual_visual_identity_decision"] = "CONFIRMED_SAME_PHOTOGRAPH_FAMILY" if same_photo else "SIMILAR_COMPOSITION_NOT_CONFIRMED_DUPLICATE"
        row["label_decision"] = "UNRESOLVED_DO_NOT_GUESS" if same_photo else "NO_LABEL_CHANGE"
        row["split_action"] = "QUARANTINE_ALL_FAMILY_MEMBERS" if same_photo else "RETAIN; KNOWN_PHASH_CANDIDATES_REMAIN_TRAIN_LOCKED"
        row["manual_review_basis"] = f"Visual contact-sheet review; family={family1}" if same_photo else "Visual contact-sheet review; visually distinct subject/composition or insufficient identity evidence"
    pair_fields = list(pair_reviews[0]) if pair_reviews else []
    write_csv(OUT / "cross_label_pair_review_v1.csv", pair_fields, pair_reviews)

    # Start with v1's two explicit records, then add the new 20 visually confirmed
    # cross-label family members. Existing source files are not modified.
    quarantine = []
    for row in old_quarantine:
        quarantine.append({**row, "record_type": "BASE", "source_dataset": row.get("source", ""), "quarantine_decision": "PRESERVED_FROM_PRETRAIN_V1"})
    for row in base:
        if row["image_path"].casefold() not in confirmed_paths or row["image_path"].casefold() in old_q_by_path:
            continue
        fam = photo_group_by_path[row["image_path"].casefold()]
        quarantine.append({"image_path": row["image_path"], "crop": row["crop"], "disease": row["disease"], "label": row["label"], "source": row["source"],
                           "record_id": record_id(row["image_path"]), "reason_code": "VISUALLY_CONFIRMED_CROSS_LABEL_SAME_PHOTO_FAMILY",
                           "evidence": f"Side-by-side contact sheet: same captured leaf/scene in manually reviewed family {fam}; two or more source labels conflict; correct class unknown.",
                           "confidence": "PHOTO_IDENTITY_CONFIRMED_LABEL_UNRESOLVED", "action": "Quarantine from every split; obtain disease-label adjudication before reconsideration.",
                           "record_type": "BASE", "source_dataset": row["source"], "quarantine_decision": "NEW_EXPERIMENTAL_V1_QUARANTINE"})

    ext_by_path = {r["image_path"].casefold(): r for r in inv}
    conflict_paths = {}
    for group in conflict_groups:
        members = [p.strip() for p in group["member_paths"].split(" || ") if p.strip()]
        for path in members:
            conflict_paths[path.casefold()] = group
    for path, group in conflict_paths.items():
        r = ext_by_path.get(path)
        if not r:
            raise ValueError(f"Exact-conflict path is absent from the acquired inventory: {path}")
        crop, disease = r["label"].split(" - ", 1) if r.get("label") else ("", "")
        quarantine.append({"image_path": r["image_path"], "crop": crop, "disease": disease, "label": r.get("label", ""),
                           "source": "external:" + r["candidate_dataset"], "record_id": record_id(r["image_path"], r.get("sha256", "")),
                           "reason_code": "EXACT_PHOTO_SOURCE_LABEL_CONFLICT", "evidence": f"SHA-256 exact-byte identity group {group['exact_duplicate_group_id']}; source folders/categories conflict: {group['source_label_set']}.",
                           "confidence": "EXACT_IMAGE_IDENTITY_CONFIRMED_LABEL_UNRESOLVED", "action": "Quarantine all group members; do not select source folder majority or infer disease from pixels.",
                           "record_type": "EXTERNAL", "source_dataset": r["candidate_dataset"], "source_label_raw": r.get("source_label_raw", ""),
                           "quarantine_decision": "EXACT_BYTE_CONFLICT_QUARANTINE"})
    quarantine_paths = {r["image_path"].casefold() for r in quarantine}
    if len(quarantine_paths) != len(quarantine):
        raise ValueError("Duplicate path appears more than once in quarantine decisions")

    # Construct a source-by-source eligibility decision for every acquired file.
    ext_eligibility = []
    admitted_train, admitted_eval = [], []
    for r in inv:
        key = (r["candidate_dataset"], r.get("label", ""))
        action_class, role, reason = "WITHHELD_PENDING_EVIDENCE", "", ""
        pathkey = r["image_path"].casefold()
        if pathkey in conflict_paths:
            reason = "Exact same image has conflicting/missing source-folder categories; quarantined pending adjudication."
        elif r.get("decode_status") != "DECODES":
            reason = "File did not pass the existing image decode/minimum-size audit."
        elif r.get("augmented_or_derivative_path_flag", "False").casefold() == "true":
            reason = "Path indicates augmented/derivative data; not an independent original."
        elif not r.get("label"):
            reason = "No precise supported source-label mapping; generic/unmapped categories are not guessed into target labels."
        elif r.get("unique_byte_representative", "False").casefold() != "true":
            reason = "Exact-byte copy is not the selected representative; originals retained."
        elif r.get("exact_duplicate_group_label_consistent", "False").casefold() != "true":
            reason = "Exact-byte duplicate group has unresolved source-label consistency."
        elif r.get("candidate_after_exact_and_strong_relation_screen", "False").casefold() != "true":
            reason = "Failed conservative candidate gate because of duplicate, source-overlap, photo-relation, or unresolved screening evidence."
        elif key in EXTERNAL_TRAIN:
            action_class, role = "SUITABLE_FOR_EXPERIMENTAL_TRAINING", "train"
            reason = DATASET_DOCS[r["candidate_dataset"]]
            admitted_train.append(r)
        elif key in EXTERNAL_EVAL:
            action_class, role = "SUITABLE_FOR_PROVISIONAL_EVALUATION", "test"
            reason = DATASET_DOCS[r["candidate_dataset"]]
            admitted_eval.append(r)
        else:
            reason = "Not selected by the documented target-class/source-role policy; retained outside the experimental manifests."
        ext_eligibility.append({**r, "eligibility_category": action_class, "planned_partition": role,
                                "eligibility_reason": reason, "quarantined": str(pathkey in conflict_paths).lower(),
                                "independent_specimen_status": "UNKNOWN_NO_PLANT_OR_CAPTURE_SESSION_ID"})

    expected_counts = {
        "train": {"rice_false_smut_2020": 42, "rice_leaf_bacterial_fungal_2023": 375, "tari_zenodo_17085836": 85},
        "test": {"cotton_sar_cld_2024": 286, "corn_leaf_disease_collection_2025": 205, "riceleafbd_2025": 306},
    }
    actual = {part: dict(Counter(r["candidate_dataset"] for r in (admitted_train if part == "train" else admitted_eval))) for part in expected_counts}
    if actual != expected_counts:
        raise ValueError(f"External eligibility counts changed; expected {expected_counts}, got {actual}")
    if len(admitted_train) + len(admitted_eval) != 1299:
        raise ValueError("External admission count does not reconcile to the v2 target candidate inventory")

    eligibility_fields = list(ext_eligibility[0]) if ext_eligibility else []
    write_csv(OUT / "external_data_eligibility_manifest.csv", eligibility_fields, ext_eligibility)
    write_csv(OUT / "quarantine_manifest.csv", union_fields(quarantine), quarantine)

    # Reuse v1 partition assignment for base examples, then remove the newly
    # adjudicated photo-family conflicts. The previous v2 audit proved all known
    # base pHash candidate endpoints were train-only; assert that remains true.
    base_split = {}
    for part, file in (("train", "training_manifest_v2.csv"), ("validation", "validation_manifest_v2.csv"), ("test", "test_manifest_v2.csv")):
        for row in read_csv(V2 / file):
            base_split[row["image_path"].casefold()] = part
    train_relation_paths = set()
    for row in read_csv(V2 / "duplicate_evidence_v2.csv"):
        train_relation_paths.add(row["image_1"].casefold())
        train_relation_paths.add(row["image_2"].casefold())
        pa, pb = base_split.get(row["image_1"].casefold()), base_split.get(row["image_2"].casefold())
        if pa and pb and pa != pb:
            raise ValueError(f"Known pHash/strong relation crosses inherited base splits: {pa} <> {pb}")
        if pa and pa != "train" or pb and pb != "train":
            raise ValueError("Existing policy expected all known base perceptual candidates to remain train-only")

    active_base = [r for r in base if r["image_path"].casefold() not in quarantine_paths]
    if len(active_base) != 18930:
        raise ValueError(f"Expected 18,930 active base records after added quarantine, got {len(active_base)}")
    if set(base_split) != {r["image_path"].casefold() for r in base}:
        raise ValueError("Inherited base partitions do not exactly cover v1 clean rows")

    image_groups = []
    split_rows = {"train": [], "validation": [], "test": []}
    base_member_group = {}
    for row in read_csv(V2 / "high_confidence_relation_groups_v2.csv"):
        if row["image_path"].casefold() not in quarantine_paths:
            base_member_group[row["image_path"].casefold()] = row["relation_group_id"]
    for r in active_base:
        pathkey = r["image_path"].casefold()
        part = base_split[pathkey]
        if pathkey in base_member_group:
            gid, status, basis, lock = base_member_group[pathkey], "AUTOMATED_HIGH_CONFIDENCE_PHOTO_RELATION", "ORB_RANSAC_OVERLAP_SSIM_AND_EMBEDDING", "train"
        elif pathkey in train_relation_paths:
            gid, status, basis, lock = "base-photo-candidate:" + record_id(r["image_path"]), "P_HASH_CANDIDATE_NOT_VERIFIED_RELATION", "pHASH_LE6_TRAIN_LOCK_NO_PHOTO_IDENTITY_CLAIM", "train"
        elif Path(r["image_path"]).name.casefold().startswith("augmented_") and r["crop"] == "Cotton":
            gid, status, basis, lock = "base-file:" + record_id(r["image_path"]), "COTTON_AUGMENTATION_LINEAGE_UNVERIFIED_TRAIN_ONLY", "FILENAME_PREFIX_AUGMENTED_LINEAGE_NOT_ESTABLISHED", "train"
        else:
            gid, status, basis, lock = "base-file:" + record_id(r["image_path"]), "SPECIMEN_SESSION_UNKNOWN_SINGLE_RECORD", "NO_VERIFIED_PLANT_OR_SESSION_ID", ""
        if lock and part != lock:
            raise ValueError(f"Partition lock would be violated for {r['image_path']}")
        rr = {**r, "record_id": record_id(r["image_path"]), "source_dataset": r["source"], "split": part,
              "image_group_id": gid, "group_status": status, "grouping_basis": basis,
              "partition_lock": lock, "independent_specimen_id": "UNKNOWN"}
        split_rows[part].append(rr)
        image_groups.append({k: rr[k] for k in ("image_path", "crop", "disease", "label", "source", "source_dataset", "record_id", "split", "image_group_id", "group_status", "grouping_basis", "partition_lock", "independent_specimen_id")})

    def append_external(r, part, category):
        crop, disease = r["label"].split(" - ", 1)
        pathkey = r["image_path"].casefold()
        # CornLeaf has three field-level location blocks. Keep all candidate rows
        # in the test source; recording a block is useful metadata, not a plant ID.
        extra = {}
        if r["candidate_dataset"] == "corn_leaf_disease_collection_2025":
            meta = corn_metadata_by_path.get(pathkey, {})
            block = meta.get("plantation_block", "")
            canton = meta.get("location_canton", "")
            gid = "cornleaf-block:" + (canton + ":" + block if canton or block else record_id(r["image_path"]))
            group_status = "ACQUISITION_BLOCK_GROUP_PLANT_ID_UNKNOWN"
            basis = "SOURCE_DATA_CANTON_AND_PLANTATION_BLOCK"
            extra = {"canton": canton, "plantation_block": block, "variety": meta.get("corn_variety", ""),
                     "coordinates": ",".join(x for x in (meta.get("location_latitude", ""), meta.get("location_longitude", "")) if x)}
        else:
            gid = "external-file:" + r["candidate_dataset"] + ":" + record_id(r["image_path"], r.get("sha256", ""))
            group_status = "NO_PLANT_SESSION_GROUP_METADATA_FILE_LEVEL_ONLY"
            basis = "EXACT_DUPLICATES_AND_STRONG_PHOTO_RELATIONS_SCREENED; SPECIMEN_ID_UNKNOWN"
        rr = {"image_path": r["image_path"], "crop": crop, "disease": disease, "label": r["label"],
              "source": "external:" + r["candidate_dataset"], "source_dataset": r["candidate_dataset"],
              "source_label_raw": r.get("source_label_raw", ""), "record_id": record_id(r["image_path"], r.get("sha256", "")),
              "split": part, "eligibility_category": category, "image_group_id": gid, "group_status": group_status,
              "grouping_basis": basis, "partition_lock": part, "independent_specimen_id": "UNKNOWN", **extra}
        split_rows[part].append(rr)
        image_groups.append({k: rr.get(k, "") for k in ("image_path", "crop", "disease", "label", "source", "source_dataset", "record_id", "split", "image_group_id", "group_status", "grouping_basis", "partition_lock", "independent_specimen_id", "canton", "plantation_block", "variety", "coordinates")})

    corn_metadata = read_csv(V2 / "corn_leaf_source_metadata_v2.csv")
    corn_metadata_by_path = {r["image_path"].casefold(): r for r in corn_metadata}
    for r in admitted_train:
        append_external(r, "train", "SUITABLE_FOR_EXPERIMENTAL_TRAINING")
    for r in admitted_eval:
        append_external(r, "test", "SUITABLE_FOR_PROVISIONAL_EVALUATION")

    # Fixed, versioned model class mapping remains the six-crop/25-label mapping.
    (OUT / "label_mapping.json").write_text(json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest_fields = ["image_path", "crop", "disease", "label", "source", "source_dataset", "source_label_raw", "record_id", "split", "eligibility_category", "image_group_id", "group_status", "grouping_basis", "partition_lock", "independent_specimen_id", "canton", "plantation_block", "variety", "coordinates"]
    clean_rows = split_rows["train"] + split_rows["validation"] + split_rows["test"]
    write_csv(OUT / "clean_manifest.csv", manifest_fields, clean_rows)
    for part, name in (("train", "training_manifest.csv"), ("validation", "validation_manifest.csv"), ("test", "test_manifest.csv")):
        write_csv(OUT / name, manifest_fields, split_rows[part])
    write_csv(OUT / "image_group_manifest.csv", list(image_groups[0]), image_groups)

    # Complete, reversible exclusion register: the original unusable image plus
    # every external file not admitted or separately quarantined.
    excluded = []
    for r in old_exclusions:
        excluded.append({**r, "record_type": "BASE", "source_dataset": r.get("source", ""), "exclusion_decision": "PRESERVED_FROM_PRETRAIN_V1"})
    admitted_paths = {r["image_path"].casefold() for r in admitted_train + admitted_eval}
    for r in inv:
        pathkey = r["image_path"].casefold()
        if pathkey in quarantine_paths or pathkey in admitted_paths:
            continue
        reasons = []
        if r.get("decode_status") != "DECODES": reasons.append("DECODE_OR_MINIMUM_SIZE_FAILURE")
        if r.get("augmented_or_derivative_path_flag", "False").casefold() == "true": reasons.append("AUGMENTED_OR_DERIVATIVE_NOT_INDEPENDENT")
        if not r.get("label"): reasons.append("UNMAPPED_OR_UNSUPPORTED_SOURCE_CLASS")
        if r.get("unique_byte_representative", "False").casefold() != "true": reasons.append("EXACT_DUPLICATE_COPY_NOT_REPRESENTATIVE")
        if r.get("candidate_after_exact_and_strong_relation_screen", "False").casefold() != "true": reasons.append("FAILED_EXACT_OR_STRONG_RELATION_CANDIDATE_GATE")
        if not reasons: reasons.append("SOURCE_CLASS_NOT_SELECTED_BY_EXPERIMENTAL_V1_POLICY")
        crop, disease = r["label"].split(" - ", 1) if r.get("label") else ("", "")
        excluded.append({"image_path": r["image_path"], "crop": crop, "disease": disease, "label": r.get("label", ""),
                         "source": "external:" + r["candidate_dataset"], "source_dataset": r["candidate_dataset"],
                         "record_id": record_id(r["image_path"], r.get("sha256", "")), "reason_code": ";".join(reasons),
                         "evidence": r.get("label_mapping_note", "") + "; " + r.get("photometric_relation_status", ""),
                         "action": "Excluded from experimental_v1 manifests; source files retained; review policy/metadata before promotion.",
                         "record_type": "EXTERNAL", "exclusion_decision": "REVERSIBLE_NOT_ADMITTED"})
    write_csv(OUT / "exclusion_manifest.csv", union_fields(excluded), excluded)

    # Check v1 original data accounting: 18,953 = 18,930 clean + 22 quarantine + 1 exclusion.
    external_quarantined = sum(r["record_type"] == "EXTERNAL" for r in quarantine)
    if external_quarantined != 56 or len(quarantine) != 78:
        raise ValueError(f"Quarantine count mismatch: total={len(quarantine)} external={external_quarantined}")
    if len(clean_rows) != 20229 or sum(map(len, split_rows.values())) != len(clean_rows):
        raise ValueError(f"Experimental manifest accounting mismatch: {len(clean_rows)}")
    if len(clean_rows) + len(excluded) + len(quarantine) != len(original) + len(inv):
        raise ValueError("Clean/exclusion/quarantine manifests do not account for all original and acquired records")
    if {r["label"] for r in clean_rows} != set(labels):
        raise ValueError("Experimental dataset must preserve support for all 25 labels")
    for r in clean_rows:
        if r["crop"] not in {"Cotton", "Maize", "Potato", "Rice", "Tomato", "Wheat"}:
            raise ValueError(f"Unexpected crop in experimental clean manifest: {r['crop']}")

    def metrics_by_split(rows):
        counts = Counter(r["label"] for r in rows)
        groups = defaultdict(set)
        for r in rows:
            groups[r["label"]].add(r["image_group_id"])
        return {label: {"images": counts[label], "provisional_photo_or_file_groups": len(groups[label]), "independent_specimen_groups": "UNKNOWN"} for label in labels}

    split_stats = {part: {"images": len(rows), "label_count": len({r["label"] for r in rows}),
                          "class_counts": dict(Counter(r["label"] for r in rows)),
                          "source_counts": dict(Counter(r["source"] for r in rows)),
                          "class_image_and_group_counts": metrics_by_split(rows)} for part, rows in split_rows.items()}
    # Group disjointness is tested on relation group IDs, excluding per-file IDs.
    group_parts = defaultdict(set)
    for row in image_groups:
        if row["group_status"] in {"AUTOMATED_HIGH_CONFIDENCE_PHOTO_RELATION", "ACQUISITION_BLOCK_GROUP_PLANT_ID_UNKNOWN"}:
            group_parts[row["image_group_id"]].add(row["split"])
    cross_partition_groups = {g: sorted(parts) for g, parts in group_parts.items() if len(parts) > 1}
    if cross_partition_groups:
        raise ValueError(f"Known/grouped acquisition groups cross splits: {list(cross_partition_groups.items())[:5]}")
    # All pHash candidate pairs from the existing base stay train-only.
    for pair in read_csv(V2 / "duplicate_evidence_v2.csv"):
        for path in (pair["image_1"], pair["image_2"]):
            part = next((p for p, rows in split_rows.items() if any(x["image_path"].casefold() == path.casefold() for x in rows)), None)
            if part and part != "train":
                raise ValueError(f"Known base pHash candidate escaped train-only lock: {path} -> {part}")

    target_classes = ["Cotton - Healthy", "Cotton - Bacterial Blight", "Cotton - Curl Virus", "Maize - Curvularia Leaf Spot", "Maize - Maydis Leaf Blight", "Maize - Sorghum Downy Mildew", "Maize - Turcicum Leaf Blight", "Rice - Bacterial Leaf Blight", "Rice - False Smut", "Rice - Leaf Sheath Blight"]
    target_summary = {}
    for label in target_classes:
        target_summary[label] = {
            "train_images": split_stats["train"]["class_counts"].get(label, 0),
            "validation_images": split_stats["validation"]["class_counts"].get(label, 0),
            "test_images": split_stats["test"]["class_counts"].get(label, 0),
            "provisional_test_sources": sorted({r["source"] for r in split_rows["test"] if r["label"] == label and r["source"].startswith("external:")}),
            "independent_train_groups": "UNKNOWN",
            "independent_validation_groups": "UNKNOWN",
            "independent_test_groups": "UNKNOWN",
            "evaluation_evidence": ("PROVISIONAL_SOURCE_HELD_OUT_CANDIDATES_PRESENT; PLANT_GROUP_UNKNOWN" if any(r["label"] == label and r["source"].startswith("external:") for r in split_rows["test"]) else ("INSUFFICIENT_INDEPENDENT_EVALUATION_EVIDENCE" if split_stats["test"]["class_counts"].get(label, 0) else "NO_TEST_IMAGES")),
        }
    summary = {
        "dataset_version": "experimental_v1",
        "purpose": "internal experimental baseline; no production or reliable agricultural diagnosis claims",
        "source_records": len(original), "external_inventory_records": len(inv),
        "active_clean_images": len(clean_rows), "external_training_images": len(admitted_train), "external_provisional_evaluation_images": len(admitted_eval),
        "quarantined_images": len(quarantine), "quarantined_base_images": len(quarantine) - external_quarantined,
        "quarantined_external_images": external_quarantined, "excluded_images": len(excluded),
        "external_eligibility_counts": dict(Counter(r["eligibility_category"] for r in ext_eligibility)),
        "external_admitted_by_dataset": {"train": dict(Counter(r["candidate_dataset"] for r in admitted_train)), "provisional_test": dict(Counter(r["candidate_dataset"] for r in admitted_eval))},
        "base_clean_images_after_quarantine": len(active_base), "labels": len(labels), "crops": 6,
        "split_statistics": split_stats, "target_class_coverage": target_summary,
        "known_group_disjointness": {"cross_partition_groups": cross_partition_groups, "verified_independent_specimen_groups": 0, "independent_group_status": "UNKNOWN; plant/capture-session IDs mostly unavailable"},
        "evaluation_limitations": ["Cotton external test counts are candidate images from one held-out source, but plant/capture groups are unknown; Cotton validation support remains absent.", "Rice BLB, Maydis and Cotton external sources are source-held-out but no complete specimen-level grouping can be claimed.", "Base validation/test for other classes remains within the original source mix.", "The base retains source-supported labels that have not been independently reannotated; confirmed cross-label same-photo families were quarantined without choosing labels."],
        "status": "YELLOW_FOR_INTERNAL_EXPERIMENTAL_FEASIBILITY_ONLY; NOT_A_VALIDATED_BENCHMARK_OR_DIAGNOSTIC_DATASET",
    }
    (OUT / "dataset_statistics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "experiment_data_decisions.json").write_text(json.dumps({"training_sources": DATASET_DOCS, "training_rules": sorted([list(x) for x in EXTERNAL_TRAIN]), "provisional_evaluation_rules": sorted([list(x) for x in EXTERNAL_EVAL]), "conflict_quarantine_families": PHOTO_FAMILIES, "external_exact_label_conflict_groups": len(conflict_groups), "source_claims_are_not_expert_adjudication": True}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report = [
        "# AgriGuard experimental_v1 dataset decision",
        "",
        "## Purpose and status",
        "",
        "**YELLOW — suitable only for a controlled internal experimental baseline after the user explicitly authorizes training.** This dataset does not support production diagnosis, calibrated agricultural advice, or benchmark claims. Source labels are retained as source annotations and have not been independently expert-verified by this audit.",
        "",
        f"- Source manifest: {len(original):,} rows; acquired external inventory: {len(inv):,} files.",
        f"- Experimental clean manifest: **{len(clean_rows):,}** images across six crops and all 25 existing labels.",
        f"- External images admitted: **{len(admitted_train):,} training** and **{len(admitted_eval):,} provisional test**.",
        f"- Quarantined: **{len(quarantine):,} images** (base {len(quarantine)-external_quarantined}; external {external_quarantined}). Excluded but not quarantined: **{len(excluded):,}**.",
        "- Original images, `clean_manifest.csv`, pretrain_v1, pretrain_v2 and all acquired archives remain untouched.",
        "",
        "## Conflict adjudication",
        "",
        "The generated contact sheet visually confirms seven cross-label same-photograph families: four Cotton Curl Virus/Healthy families and three Tomato Leaf Blight/Septoria Leaf Spot families. All records in each family are quarantined; disease labels remain unresolved. The previous Cotton pair remains quarantined. The contact sheet also shows repeated Rice isolated-leaf framing with distinct leaves; those pairs are not quarantined as duplicate photographs and remain under the inherited train-only pHash candidate lock. See `cross_label_pair_review_v1.csv` and `cross_label_pair_review_v1.jpg`.",
        f"- New visually confirmed base records added to quarantine: {sum(r.get('record_type')=='BASE' and r.get('quarantine_decision')=='NEW_EXPERIMENTAL_V1_QUARANTINE' for r in quarantine)}; prior base quarantine records preserved: {sum(r.get('record_type')=='BASE' and r.get('quarantine_decision')=='PRESERVED_FROM_PRETRAIN_V1' for r in quarantine)}.",
        f"- External exact-byte source-category conflicts: {len(conflict_groups)} groups / {external_quarantined} image files quarantined. Exact photo identity is confirmed; the correct category is not.",
        "- The Rice Brown Spot/Healthy high-confidence automated pair was visually judged to be a distinct-leaf composition match (few local features; not a duplicate) and was not quarantined.",
        "",
        "## External eligibility decisions",
        "",
        "| Role | Dataset / class | Images | Rationale and limit |",
        "|---|---|---:|---|",
    ]
    for (ds, label), count in sorted(Counter((r["candidate_dataset"], r["label"]) for r in admitted_train).items()):
        report.append(f"| Experimental training | {ds} / {label} | {count} | {DATASET_DOCS[ds]} |")
    for (ds, label), count in sorted(Counter((r["candidate_dataset"], r["label"]) for r in admitted_eval).items()):
        report.append(f"| Provisional evaluation (test only) | {ds} / {label} | {count} | {DATASET_DOCS[ds]} |")
    report += [
        "",
        "Every acquired image not listed in the table is categorized `WITHHELD_PENDING_EVIDENCE` in `external_data_eligibility_manifest.csv`. This includes augmented derivatives, unmapped/source-incompatible categories, duplicate representatives, untriaged or related-photo records, and candidate classes not selected by policy. There are 28 exact source-category conflict groups in total: five Cotton SAR Curl/Healthy groups, one Rice 2023 BLB/Leaf Blast group and 22 RiceLeafBD groups. The source-level documentation links are recorded in `experiment_data_decisions.json` and this report.",
        "",
        "## Split and group policy",
        "",
        f"| Split | Images | Labels |",
        "|---|---:|---:|",
    ]
    for part in ("train", "validation", "test"):
        report.append(f"| {part} | {split_stats[part]['images']:,} | {split_stats[part]['label_count']}/25 |")
    report += [
        "",
        "Base partitions inherit the reproducible v1 assignment. All known base pHash candidate endpoints were verified to remain train-only; all known high-confidence relation edges are in train. Cotton `augmented_` lineage remains unresolved and all such records are train-only. The seven visually confirmed base photo-conflict families are removed from every split. New external training sources are train-only; each provisional evaluation source is held out of training and validation and placed only in test. A targeted cross-source pHash<=6 comparison among the admitted same-crop external candidates found no cross-source pairs. This reduces known leakage risk but does not prove specimen independence or rule out transformed/cropped lookalikes.",
        "",
        "Per-class image and provisional image-group counts are in `class_split_statistics.csv`; independent plant/capture groups are **unknown**. CornLeaf grouping preserves canton/plantation-block metadata and is kept entirely in test, but its blocks are not plant identifiers. Cotton validation coverage remains absent. Cotton, Maydis and Rice BLB gain provisional source-held-out test images only; labels and specimen independence remain source-level claims.",
        "",
        "## Source confounding and terminology",
        "",
        "Training provenance is strongly imbalanced: 18,459/18,953 (97.4%) rows in the original clean manifest came from 15_Crop_Dataset, and most classes remain dominated by that source. The external test sources are each class/subset specific (SAR-CLD Cotton, CornLeaf Maydis, RiceLeafBD Rice BLB), so source style and class can be confounded; their results cannot be interpreted as clean disease-only generalization. Source effects should be reported alongside each metric.",
        "",
        "The existing mapping preserves all 25 categories without merging. Terminology review found symptom-level overlaps: Tomato `Leaf Blight` is not pathogen-specific and may overlap visually or semantically with `Septoria Leaf Spot`; maize `Maydis Leaf Blight` is more specific to Bipolaris maydis than generic leaf-spot categories; Rice BLB/Leaf Blast/Brown Spot/Sheath Blight remain separate source-defined targets. Exact-photo conflicts demonstrate that some source folder labels disagree even when pixels are identical. None of these label names should be treated as proof of causal diagnosis.",
        "",
        "## Requested class coverage",
        "",
        "| Class | Train | Validation | Test | Independent specimen groups | Evaluation status |",
        "|---|---:|---:|---:|---|---|",
    ]
    for label in target_classes:
        m = target_summary[label]
        report.append(f"| {label} | {m['train_images']} | {m['validation_images']} | {m['test_images']} | UNKNOWN | {m['evaluation_evidence']} |")
    report += [
        "",
        "## Label, provenance and leakage limitations",
        "",
        "- Seven original minority classes still rely on the original 346 ICAR images except where the selected external sources add train or provisional-test examples. Curvularia and Sorghum Downy Mildew have no admitted external candidates.",
        "- Tomato Leaf Blight remains an underspecified source label. Maize symptom classes remain distinct; generic leaf-spot categories were not mapped to pathogen-specific targets.",
        "- SAR-CLD has source-supported field labels but no plant/session identifiers; five exact Curl/Healthy conflicts were removed. Its remaining candidates are a provisional source-held-out test only.",
        "- RiceLeafBD describes agricultural expert assistance. Its 22 exact-conflict groups include 18 BLB/Tungro, three BLB/Brown Spot and one unmapped/Brown Spot group; all are excluded. RiceLeafBD BLB evaluation remains provisional.",
        "- Rice 2023, rice false smut and TARI are used for training only. Their file-level source labels and published disease definitions are compatible, but no new per-image expert verification is claimed. Their specimen/session metadata is absent.",
        "- Image/file group counts are not independent biological-group counts. A new photo of the same plant/session may remain undetected. Source-held-out test use reduces source leakage from training but does not eliminate dependence within each test source.",
        "",
        "## Pipeline and hardware validation (no training executed)",
        "",
        "The project environment is Python 3.14.10, PyTorch 2.15.0+cpu and torchvision 0.29.2+cpu, with 8 logical CPUs and no CUDA device. MobileNetV3-Small and MobileNetV3-Large CPU forward passes produced finite `(1, 25)` logits from `(1, 3, 224, 224)` tensors. The existing plus experimental automated suite passed 15 tests, covering manifest accounting, all admitted image decode/path checks, label encoding, group and duplicate split checks, loader preprocessing, model forward shape, class/source/crop metrics and training config. The future trainer's approval gate was confirmed to stop before optimizer work when the explicit flag is absent. No optimizer updates, checkpoints or model training were run.",
        "",
        "The prepared profile uses MobileNetV3-Small, ImageNet weights where obtainable, 224-pixel input, batch size 16, up to 30 epochs, class weights, AdamW, ReduceLROnPlateau, macro-F1 early stopping and a fixed seed. The exact command and separate checkpoint output path are in `ML/dataset/training/EXPERIMENTAL_TRAINING_COMMAND.md`.",
        "",
        "## Additional genuine data needed",
        "",
        "Before making reliable class-level claims, collect new field photographs with verified crop, disease/healthy diagnosis, plant/specimen ID, capture session, location/season and source/licensing records. Highest priority is independent support for Maize Curvularia Leaf Spot and Sorghum Downy Mildew (no external candidates were admitted), plus Cotton disease/healthy validation groups independent of SAR-CLD and acquisition metadata for Rice False Smut, Rice Sheath Blight and Maize Turcicum. A pathologist or qualified agricultural expert should adjudicate ambiguous and conflicting labels; automated quality or similarity scores cannot establish disease truth.",
        "",
        "## Recommendation",
        "",
        "After review of this manifest/report, an explicitly approved internal training run can responsibly proceed as a **feasibility experiment**, with fixed external test sources used once and results labeled provisional. Do not publish benchmark or diagnostic performance claims. The project still needs plant-pathologist/extension review for disease-label validity, especially source conflicts and generic symptom categories, and must collect plant/session metadata before asserting independent group generalization.",
        "",
        "See `dataset_statistics.json`, `external_data_eligibility_manifest.csv`, `class_split_statistics.csv`, `quarantine_manifest.csv`, and `exclusion_manifest.csv` for machine-readable decisions.",
        "",
    ]
    (OUT / "EXPERIMENTAL_READINESS.md").write_text("\n".join(report), encoding="utf-8")
    class_rows = []
    for label in labels:
        for part in ("train", "validation", "test"):
            rows = [r for r in split_rows[part] if r["label"] == label]
            class_rows.append({"label": label, "split": part, "images": len(rows), "provisional_photo_or_file_groups": len({r["image_group_id"] for r in rows}),
                               "independent_specimen_groups": "UNKNOWN", "sources": ";".join(sorted({r["source"] for r in rows}))})
    write_csv(OUT / "class_split_statistics.csv", ["label", "split", "images", "provisional_photo_or_file_groups", "independent_specimen_groups", "sources"], class_rows)
    print(json.dumps({"clean": len(clean_rows), "train": len(split_rows["train"]), "validation": len(split_rows["validation"]), "test": len(split_rows["test"]),
                      "external_train": len(admitted_train), "external_test": len(admitted_eval), "quarantine": len(quarantine), "excluded": len(excluded),
                      "external_eligibility": dict(Counter(r["eligibility_category"] for r in ext_eligibility)), "status": summary["status"]}, indent=2))


if __name__ == "__main__":
    main()
