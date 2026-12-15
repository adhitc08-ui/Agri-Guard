"""Build reversible AgriGuard pretraining data assets (no training performed).

Creates deterministic v1 outputs. Existing output files are never silently replaced.
Run from the repository root: python ML/dataset/training/prepare_pretraining_pipeline.py
"""
from __future__ import annotations
import argparse, csv, hashlib, json, random, shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "ML" / "dataset"
PROCESSED = DATA / "processed"
AUDIT = PROCESSED / "audit"
OUT = PROCESSED / "pretrain_v1"
MANIFEST = PROCESSED / "clean_manifest.csv"
SEED = 20261212
SUPPORTED_CROPS = ["Cotton", "Maize", "Potato", "Rice", "Tomato", "Wheat"]
EXPECTED_FIELDS = ["image_path", "crop", "disease", "label", "source"]
CONFIRMED_PAIR_SUFFIXES = (
    r"\Cotton Curl Virus\augmented_Curl Virus0035.jpg",
    r"\Cotton Healthy Leaf\augmented_Healthy Leaf0296.jpg",
)
UNUSABLE_SUFFIX = r"\Wheat___Yellow_Rust\Yellow_rust516.jpg"

def rid(row):
    return hashlib.sha256(row["image_path"].casefold().encode("utf-8")).hexdigest()[:16]

def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

def safe_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def load_csv(path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        d = csv.DictReader(f)
        return d.fieldnames or [], list(d)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite-versioned-outputs", action="store_true",
                        help="Replace only files under processed/pretrain_v1; never touches source data/manifests")
    parser.add_argument("--audit-dir", type=Path, default=AUDIT, help="Directory containing image audit CSVs")
    args = parser.parse_args()
    audit_dir=args.audit_dir.resolve()
    if not MANIFEST.is_file(): raise FileNotFoundError(MANIFEST)
    if not (audit_dir / "suspicious_images.csv").is_file(): raise FileNotFoundError(audit_dir / "suspicious_images.csv")
    if OUT.exists() and any(OUT.iterdir()) and not args.overwrite_versioned_outputs:
        raise FileExistsError(f"{OUT} already has content. Inspect it or pass --overwrite-versioned-outputs.")
    OUT.mkdir(parents=True, exist_ok=True)
    fields, original = load_csv(MANIFEST)
    if fields != EXPECTED_FIELDS: raise ValueError(f"Unexpected manifest schema: {fields}")
    if len(original) != 18953: raise ValueError(f"Expected 18953 rows, found {len(original)}")
    if any(r["crop"] not in SUPPORTED_CROPS for r in original): raise ValueError("Unexpected crop in manifest")
    if any(not Path(r["image_path"]).is_file() for r in original): raise ValueError("Missing image path; stop and inspect")

    suspect_fields, suspect = load_csv(audit_dir / "suspicious_images.csv")
    near_reasons = {"perceptual_near_duplicate_same_label", "potential_cross_label_near_duplicate"}
    candidate_paths = {r["image_path"].casefold() for r in suspect if r["reason"] in near_reasons}
    confirmed_paths = set()
    for suffix in CONFIRMED_PAIR_SUFFIXES:
        matches = [r for r in original if r["image_path"].endswith(suffix)]
        if len(matches) != 1: raise ValueError(f"Expected exactly one confirmed-pair path for {suffix}, found {len(matches)}")
        confirmed_paths.add(matches[0]["image_path"].casefold())
    unusable = [r for r in original if r["image_path"].endswith(UNUSABLE_SUFFIX)]
    if len(unusable) != 1: raise ValueError(f"Expected the known 30x1 image exactly once; found {len(unusable)}")
    unusable_paths = {unusable[0]["image_path"].casefold()}

    exclusion_rows = [{**r, "record_id":rid(r), "reason_code":"TECHNICALLY_UNUSABLE_DIMENSIONS",
                       "evidence":"Verified JPEG decodes but dimensions are 30x1; not usable as plant photograph/model input",
                       "confidence":"CONFIRMED_TECHNICAL_DEFECT", "action":"Excluded from proposed v1 clean manifest; original retained"}
                      for r in unusable]
    quarantine_rows = [{**r, "record_id":rid(r), "reason_code":"CONFIRMED_CROSS_LABEL_PHOTOGRAPHIC_NEAR_DUPLICATE",
                        "evidence":"Manual visual spot-check: same leaf/scene; identical pHash; labels differ",
                        "confidence":"CONFIRMED_PHOTO_RELATION_LABEL_UNRESOLVED", "action":"Quarantined from all proposed splits pending expert label adjudication"}
                       for r in original if r["image_path"].casefold() in confirmed_paths]
    excluded_all = unusable_paths | confirmed_paths
    retained = [r.copy() for r in original if r["image_path"].casefold() not in excluded_all]
    # Conservative lock: Cotton lineage is unresolved, and all pHash candidates are
    # held in train rather than separated into val/test. They are not called groups.
    lock_reason = {}
    for r in retained:
        p = r["image_path"].casefold()
        if p in candidate_paths: lock_reason[p] = "UNRESOLVED_PHASH_CANDIDATE_TRAIN_ONLY"
        if r["crop"] == "Cotton": lock_reason[p] = "COTTON_AUGMENTATION_LINEAGE_UNRESOLVED_TRAIN_ONLY"
    eligible = [r for r in retained if r["image_path"].casefold() not in lock_reason]
    partitions = {"train":[], "validation":[], "test":[]}
    # Deterministic per-label stratification over only records not held train-only.
    by_label = defaultdict(list)
    for r in eligible: by_label[r["label"]].append(r)
    for label, group in sorted(by_label.items()):
        group.sort(key=lambda r: rid(r))
        rng = random.Random(f"{SEED}:{label}"); rng.shuffle(group)
        n = len(group)
        n_test = max(1, round(n * .10)) if n >= 10 else 0
        n_val = max(1, round(n * .10)) if n >= 10 else 0
        if n_test + n_val >= n: n_test = n_val = 0
        n_train = n - n_test - n_val
        partitions["train"].extend(group[:n_train])
        partitions["validation"].extend(group[n_train:n_train+n_val])
        partitions["test"].extend(group[n_train+n_val:])
    locked_train = [r for r in retained if r["image_path"].casefold() in lock_reason]
    partitions["train"].extend(locked_train)

    base_fields = fields + ["record_id", "image_group_id", "group_status", "partition_lock", "partition"]
    group_rows=[]; final_rows=[]
    partition_for = {r["image_path"].casefold():p for p, rs in partitions.items() for r in rs}
    for r in retained:
        p = r["image_path"].casefold(); image_id=rid(r); lock=lock_reason.get(p, "")
        # No unsupported parent/specimen links are fabricated. Unique image IDs
        # are identity keys, explicitly marked as unverified independence.
        group_id = "image:" + image_id
        status = "LINEAGE_UNVERIFIED" if (r["crop"] == "Cotton" or p in candidate_paths) else "NO_RELATED_IMAGE_METADATA"
        group_rows.append({**r, "record_id":image_id, "image_group_id":group_id, "group_status":status,
                           "partition_lock":"train" if lock else "", "partition":partition_for[p]})
        final_rows.append({**r, "record_id":image_id, "image_group_id":group_id, "group_status":status,
                           "partition_lock":"train" if lock else "", "partition":partition_for[p]})

    # Ensure confirmed/quarantined/excluded records cannot enter partitions.
    all_partition_paths=[r["image_path"].casefold() for rs in partitions.values() for r in rs]
    if len(all_partition_paths) != len(set(all_partition_paths)): raise AssertionError("Path occurs in multiple splits")
    if excluded_all.intersection(all_partition_paths): raise AssertionError("Excluded/quarantined path in a split")
    if any(partition_for[p] != "train" for p in candidate_paths if p in partition_for): raise AssertionError("pHash candidate leaked to holdout")
    if any(partition_for[r["image_path"].casefold()] != "train" for r in retained if r["crop"]=="Cotton"): raise AssertionError("Cotton lineage lock failed")

    write_csv(OUT/"exclusion_manifest.csv", fields+["record_id","reason_code","evidence","confidence","action"], exclusion_rows)
    write_csv(OUT/"quarantine_manifest.csv", fields+["record_id","reason_code","evidence","confidence","action"], quarantine_rows)
    write_csv(OUT/"clean_manifest_v1.csv", base_fields, final_rows)
    write_csv(OUT/"image_group_manifest.csv", base_fields, group_rows)
    for name, key in (("training_manifest.csv","train"),("validation_manifest.csv","validation"),("test_manifest.csv","test")):
        write_csv(OUT/name, base_fields, [r for r in final_rows if r["partition"] == key])

    # Pair investigations from earlier audit; preserve candidate status, mark only vetted pair confirmed.
    pair_seen=set(); pair_rows=[]
    for s in suspect:
        if s["reason"] not in near_reasons or not s.get("paired_image_path"): continue
        a,b=sorted((s["image_path"],s["paired_image_path"]),key=str.casefold)
        key=(a.casefold(),b.casefold())
        if key in pair_seen: continue
        pair_seen.add(key)
        conf="CONFIRMED_DUPLICATE" if key[0] in confirmed_paths and key[1] in confirmed_paths else "POSSIBLE_DUPLICATE"
        if conf=="CONFIRMED_DUPLICATE": category="same-photo, label unresolved"
        else: category="pHash candidate; visual verification pending"
        ra=next((x for x in original if x["image_path"].casefold()==a.casefold()),{})
        rb=next((x for x in original if x["image_path"].casefold()==b.casefold()),{})
        pair_rows.append({"image_1":a,"label_1":ra.get("label",""),"source_1":ra.get("source",""),
                          "image_2":b,"label_2":rb.get("label",""),"source_2":rb.get("source",""),
                          "confidence_category":conf,"reason":category,
                          "action":"Expert label adjudication and keep together/excluded from holdouts" if conf.startswith("CONFIRMED") else "Manual visual inspection before any exclusion or grouping"})
    pair_fields=list(pair_rows[0].keys()) if pair_rows else ["image_1","label_1","source_1","image_2","label_2","source_2","confidence_category","reason","action"]
    write_csv(OUT/"duplicate_candidate_investigation.csv", pair_fields, pair_rows)
    write_csv(OUT/"cross_label_conflicts.csv", pair_fields, [r for r in pair_rows if r["label_1"] != r["label_2"]])
    # A single confirmed group only; no weak transitive clusters are merged.
    confirmed_groups=[{"group_id":"confirmed-photo-pair-0001","member_1":quarantine_rows[0]["image_path"],
                       "label_1":quarantine_rows[0]["label"],"member_2":quarantine_rows[1]["image_path"],
                       "label_2":quarantine_rows[1]["label"],"status":"CONFIRMED_DUPLICATE_PHOTOGRAPH_LABELS_UNRESOLVED"}]
    write_csv(OUT/"confirmed_duplicate_groups.csv", list(confirmed_groups[0]), confirmed_groups)
    # Carry full image-quality inventory forward into the versioned directory.
    shutil.copyfile(audit_dir/"image_metrics.csv", OUT/"image_quality_metrics.csv")
    shutil.copyfile(audit_dir/"suspicious_images.csv", OUT/"suspicious_image_review_queue.csv")

    source_counts=Counter(r["source"] for r in original)
    class_counts=Counter(r["label"] for r in original)
    src_class=defaultdict(Counter)
    for r in original: src_class[r["label"]][r["source"]]+=1
    def stats(rs):
        c=Counter(r["label"] for r in rs); sc=defaultdict(Counter)
        for r in rs: sc[r["label"]][r["source"]]+=1
        return {"images":len(rs),"labels_present":len(c),"class_counts":dict(sorted(c.items())),
                "source_counts":dict(Counter(r["source"] for r in rs)),"class_source_counts":{k:dict(v) for k,v in sc.items()}}
    splitstats={k:stats(v) for k,v in partitions.items()}
    splitstats["clean_v1"] = stats(retained)
    splitstats["original"] = stats(original)
    safe_json(OUT/"split_statistics.json", splitstats)
    safe_json(OUT/"canonical_label_mapping.json", {
        "schema_version":"1.0","supported_crops":SUPPORTED_CROPS,
        "labels":sorted(class_counts),"mapping_source":"Existing clean_manifest.csv labels; no labels changed",
        "definitions_status":"Names preserved; disease definitions require source documentation/expert adjudication",
        "unresolved_terms":[{"term":"Maize - Leaf Spot","concern":"Generic label may overlap specific foliar disease categories; do not merge without evidence"},
            {"term":"Maize - Curvularia Leaf Spot / Maydis Leaf Blight / Turcicum Leaf Blight","concern":"Specific categories can share foliar symptom appearance; require expert/source criteria"},
            {"term":"Cotton - Curl Virus vs Cotton - Healthy","concern":"Confirmed same-photo near-duplicate across labels; labels unresolved"},
            {"term":"Tomato - Leaf Blight","concern":"Generic label; source mapping definition needs documentation"},
            {"term":"Brown Spot / Leaf Blight / Leaf Spot","concern":"Generic symptom terms recur across crop-specific labels; retain crop scope"}]})

    # Configs are architecture-independent and use letterboxing to avoid stretching.
    safe_json(OUT/"preprocessing_config.json", {"input_size":[224,224],"orientation":"EXIF transpose","color_mode":"RGB",
        "resize":"contain with centered neutral padding; preserve aspect ratio","normalization":"uint8 RGB [0,255] at loader boundary; model-specific mean/std must be configured after architecture choice",
        "validation_test":"deterministic; no augmentation","source_images_immutable":True})
    safe_json(OUT/"augmentation_config.json", {"enabled":False,"mode":"training-only on-the-fly (future)","preview_generated":False,
        "candidate_ops":{"horizontal_flip":True,"rotation_degrees":10,"brightness_contrast":"mild; validate previews","scale_crop":"conservative; preserve lesions"},
        "warning":"No augmentation has been applied. Cotton source files with augmented_ names are existing inputs, lineage unresolved."})
    safe_json(OUT/"class_imbalance_config.json", {"class_counts_original":dict(class_counts),"strategy":"compare class-weighted loss versus balanced sampler during future training; do not combine by default",
        "augmentation":"training-only and on-the-fly after split; do not count variants as independent samples","validation_test_balancing":False})
    safe_json(OUT/"model_architecture_recommendation.json", {"status":"proposal only; no framework installed and no training performed",
        "primary":"MobileNetV3-Small transfer learning","baseline":"ResNet18 transfer learning","alternative":"EfficientNet-B0",
        "reason":"CPU-friendly prototype and compact inference; benchmark latency/model size on target FastAPI/mobile hardware before committing",
        "input_size":[224,224],"output_classes":len(class_counts),"framework":"PyTorch/torchvision candidate, not installed"})
    safe_json(OUT/"environment.json", {"python":"3.14.10","installed":{"Pillow":"13.0.0","ImageHash":"4.3.2","numpy":"available","pandas":"available","FastAPI":"available"},
        "missing":["torch","torchvision","tensorflow","opencv-python","scikit-learn"],"ram_gib":15.77,"gpu":"nvidia-smi unavailable; no CUDA device confirmed",
        "disk_free_bytes":309839327232,"repository_git":"not a Git repository","note":"No dependencies installed or upgraded during this workflow."})

    print(json.dumps({"out":str(OUT),"original":len(original),"clean_v1":len(retained),"excluded":len(exclusion_rows),
        "quarantined":len(quarantine_rows),"locked_train_only":len(locked_train),"splits":{k:len(v) for k,v in partitions.items()},
        "candidate_pairs":len(pair_rows),"cross_label_candidates":sum(1 for r in pair_rows if r["label_1"] != r["label_2"])},indent=2))

if __name__ == "__main__": main()
