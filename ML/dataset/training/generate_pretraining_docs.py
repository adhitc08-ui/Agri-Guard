"""Generate versioned human-readable pipeline reports from generated artifacts."""
import csv, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; D=ROOT/"ML"/"dataset"; O=D/"processed"/"pretrain_v1"
def readj(name): return json.loads((O/name).read_text(encoding="utf-8"))
def write(name,text): (O/name).write_text(text.strip()+"\n",encoding="utf-8")
def main():
    stats=readj("split_statistics.json"); env=readj("environment.json"); meta=readj("image_metadata_summary.json")
    audit=json.loads((D/"processed"/"audit"/"audit_summary.json").read_text(encoding="utf-8-sig"))
    minority=list(csv.DictReader((D/"processed"/"minority_review"/"minority_review_index.csv").open(encoding="utf-8-sig",newline="")))
    labels=stats["original"]["class_counts"]; total=stats["original"]["images"]
    md="""# AgriGuard pretraining readiness — pretrain_v1

## Executive decision

**YELLOW — ready for experimental training only; not ready for benchmark or deployment claims.** No model was trained. The versioned dataset retains the six-crop/25-label scope and uses reversible manifests. Validation/test exclude every pHash candidate and every Cotton record because augmentation lineage remains unknown. The held-out partitions still lack verified specimen/session grouping, all minority labels have only a handful of held-out images, and Cotton has no holdout coverage.

## Original versus proposed v1 dataset

| Measure | Original | Proposed v1 |
|---|---:|---:|
| Images | 18,953 | 18,950 |
| Labels | 25 | 25 |
| Crops | 6 | 6 |
| Technical exclusions | — | 1 |
| Quarantined for confirmed cross-label near-duplicate | — | 2 |

The original `clean_manifest.csv` and all source images remain unchanged. The one excluded record is a decodable but unusable 30×1 JPEG. The two quarantined records are a visually confirmed same-photo pair labelled Cotton Curl Virus and Cotton Healthy; the disease label is unresolved.

## Proposed development partitions

| Partition | Images | Labels present | Sources |
|---|---:|---:|---|
"""
    for key,title in (("train","Training"),("validation","Validation"),("test","Test")):
        s=stats[key]; md+=f"| {title} | {s['images']:,} | {s['labels_present']}/25 | {s['source_counts']} |\n"
    md+="""
All 4,498 pHash-candidate pairs and all remaining Cotton images are locked to training. This avoids putting known candidate images into the provisional holdouts and avoids using Cotton with unknown augmented-image lineage as independent evaluation evidence. It does **not** establish that the training records are independent or correctly labelled. The remaining 22 classes have deterministic per-label 80/10/10 splits, but no capture-session or specimen metadata was available. These are development-only partitions.

## Environment and test status

- Python 3.14.10; 16 GiB RAM; C: had ~289 GiB free at inspection; `nvidia-smi` unavailable and no CUDA device confirmed.
- Pillow 13.0.0, ImageHash 4.3.2, NumPy, pandas and FastAPI available. PyTorch, torchvision, TensorFlow, OpenCV and scikit-learn were not installed. No packages were installed or upgraded.
- Project directory is not a Git repository, so Git status/change tracking is unavailable.
- Existing `ML/dataset/config/crop_classes.json` and `ML/dataset/requirements/requirements.txt` are zero-byte placeholders. The v1 canonical label map and pinned preprocessing requirements are provided under this versioned output/repository.
- The older `disease_manifest.csv` has 19,833 rows and historical reports target that earlier manifest. This audit was based on the current 18,953-row `clean_manifest.csv`; the old visual report has 4,498 pairs, while orientation-corrected pHash now has 4,504.
- Five CPU-only smoke tests passed: letterbox determinism/aspect preservation, manifest loading/label encoding, normalization/metrics, deterministic non-destructive augmentation, and split disjointness/count accounting.
- A PyTorch model forward-pass test was not run because PyTorch/torchvision are absent. No Flutter/backend behavior was changed.

## Confirmed findings and residual risks

1. All 18,953 manifest paths exist and decode; all are JPEG/RGB; there are no transparency or ICC profiles; no unsupported suffix/format mismatch was found.
2. EXIF orientation values: orientation 1 = 18,849; orientation 6 = 53; orientation 8 = 51. Preprocessing applies EXIF transpose. One `vivo 1901_19` camera string appears on 288 images; remaining photos do not provide camera metadata through EXIF.
3. There are zero exact byte-duplicate groups in the clean manifest. pHash produced 4,498 pairs at distance <=6; 1,682 are cross-label candidates. Only one pair has been visually confirmed as the same photo. Other pairs remain possible matches and are not automatically removed or merged.
4. Watermark-like source marks are visible in some ICAR contact-sheet images. Their prevalence has not been measured per-image. No automated system can reliably certify absence of screenshots, irrelevant content or watermarks from these metrics.
5. All 346 minority-class contact-sheet rows remain `NOT_REVIEWED` in the existing index; diseases were not expert-verified. The contact sheets were visually inspected for gross technical problems and style/duplication cues only.
6. 2,726 Cotton filenames use the `augmented_` prefix. Parent images, generation transforms and cross-label ancestry were not recoverable from current filenames. Every retained Cotton sample is training-only in v1.
7. 15_Crop_Dataset contributes 18,459/18,953 images (97.4%); ICAR contributes 494. Only three labels are represented in both sources. The source sheets show strong controlled-background versus field-photo differences. Source-independent validation is unavailable for 22 classes.
8. Generic names such as Maize Leaf Spot and Tomato Leaf Blight need source definitions. The Maize Curvularia/Maydis/Turcicum categories have visibly overlapping foliar presentations, but names and visual resemblance do not prove label confusion. Wheat rust terminology is crop-scoped; preserve the current class names.

## Dataset quality / automated review

The full image measurements are in `image_quality_metrics.csv`, with supplementary EXIF/mode/format facts in `image_metadata_inventory.csv`. The prior review queue remains in `suspicious_image_review_queue.csv`. Threshold flags (low resolution, aspect ratio, brightness, blur and border) are not rejection decisions. The contact sheet preview is `augmentation_preview.jpg`; it shows small deterministic, training-only online transform examples and does not modify source files.

## Label and disease evidence

The source mapping is preserved as-is in `canonical_label_mapping.json`. This is not a validated taxonomic ontology. The [CSAU agricultural practical manual](https://csauk.ac.in/wp-content/uploads/2025/03/PPA-311-Diseases-of-Field-and-Horticultural-Crops-and-Their-Management-I-1.pdf#page=25) describes Maydis and Turcicum lesions separately but also reports coalescing/blighting; the [Crop Protection Network](https://cropprotectionnetwork.s3.amazonaws.com/corn-foliar-disease-diagnostic-poster.pdf#page=1) notes Curvularia spots can initially resemble other leaf spots. A [New South Wales government cotton leaf curl fact sheet](https://www.dpird.nsw.gov.au/dpi/biosecurity/plant-biosecurity/insect-pests-plant-diseases/cotton-leaf-curl-disease) explains symptom/virus-complex distinctions. These references support qualified annotation criteria, not diagnosis of these images. Tomato “Leaf Blight” is especially underspecified in the current mapping. Do not infer labels from pHash, visual model predictions, or brightness/blur metrics.

## Data research and permissions

- The current 15 Crop / 45 Disease dataset record is CC BY 4.0 and says its dataset was assembled using existing public disease datasets plus field images. It is already the source represented locally; importing it again would risk duplicates and provenance ambiguity. Attribute it as required if redistributing.
- The current ICAR Rice/Maize source is listed under the ICAR Data Use License. Treat its terms as controlling; do not republish its images until the usage/redistribution terms are checked.
- A Zenodo TARI maize dataset (2025, CC BY 4.0) supplied 219 JPEGs in three matching folders. The archives were downloaded to a separate raw directory and MD5-verified; one exact same-label duplicate copy was excluded from the 218-row evaluation-candidate manifest. Combined pHash audit found no TARI-to-existing cross-source candidate at Hamming <=6. This does not establish annotation correctness or parent/session independence; keep it out of all provisional splits pending expert review. The archive also contains metadata and a PDF, not added as image records.
- The Wheat Fungi Diseases dataset reports 2,414 expert-labelled images including yellow rust and leaf rust, but asks users to review terms and submit affiliation/contact details to request access. It was not downloaded because access requires a request.
- A field-and-glasshouse wheat dataset reports 19,160 images across healthy, yellow rust, brown rust, powdery mildew and Septoria, but access/licensing for image reuse was not established here. It was not downloaded.
- Paddy Doctor is a possible rice source with field RGB/IR images and agricultural-officer labels, but the inspected repository describes many pest/disease classes and joint visual/infrared acquisition; its use license and compatibility with the current rice disease subset need confirmation before acquisition.

## Preprocessing and future training strategy

- Loader EXIF-corrects, converts RGB, and resizes with aspect-ratio preservation and centered padding (no square stretching). It returns uint8 RGB; architecture-specific normalization is configurable and intentionally not fixed.
- Online augmentation is disabled by default and is only available through the training loader. Current preview uses horizontal flip, <=10° rotation, and mild brightness/contrast variation. It must be reviewed by a plant pathologist for preserving symptoms before use. No val/test augmentation is enabled.
- Compare class-weighted loss versus balanced sampling in later controlled experiments, not both by default. Never balance validation/test; count source images/groups, not synthetic transforms.
- Primary architecture proposal: MobileNetV3-Small transfer learning; baseline: ResNet18; alternative: EfficientNet-B0. This is an engineering proposal only. Target-device latency, memory, accuracy, and FastAPI packaging remain unmeasured.

## Application contract and implementation limits

The current Flutter client posts multipart field `image` (JPEG/PNG/WebP) and form field `crop` to `POST /analyze`; it expects `is_mock`, `status`, `crop`, `disease`, `confidence`, `symptoms`, `advice`, and `disclaimer`. The backend is a FastAPI mock and returns a demo diagnosis. Future inference must preserve this JSON shape, accept only the six supported crop values, map class names exactly, and support `status="uncertain"` / abstention. Current backend functionality is unchanged.

## Reproduction

From the project root, with the inspected Python environment and existing source paths present:

```powershell
python ML/dataset/training/run_pretraining_pipeline.py --overwrite-versioned-outputs
```

The preparation entry point refuses to overwrite an existing nonempty `pretrain_v1`. To rebuild only that versioned output after reviewing it, pass `--overwrite-versioned-outputs`. It never writes to the original images or `clean_manifest.csv`.

## Files unavailable or intentionally not produced

No approved external evaluation manifest is produced: the 218-row TARI manifest is explicitly a **candidate** pending expert label and lineage review. No final benchmark split or claim of leakage elimination is produced. No automated disease relabeling, expert verification, model checkpoint, trained accuracy or class-wise evaluation result exists. `exclusion_manifest.csv` and `quarantine_manifest.csv` are populated, not placeholders.

## Priority human actions

1. Plant pathologist adjudicates the quarantined Cotton photo pair and defines annotation criteria for Cotton Curl Virus vs healthy.
2. Recover Cotton parent-image/augmentation lineage and original data terms; if impossible, obtain new independent Cotton photographs for evaluation.
3. Review 1,682 cross-label pHash candidates, starting with pairs that recur across many records, and review same-label clusters for parent photographs. Current pair list is not a verdict.
4. Expert-review all 346 minority images; document evidence and class definitions, not just visual confidence.
5. Collect independent, field-based data for minority classes and the 22 labels lacking cross-source support; secure source permissions and acquisition metadata.
6. Add plant/session/site/date/device identifiers and rebuild group-aware validation/test after adjudication. Only then promote a benchmark split.

## Readiness gate

**YELLOW — experimental training only.** The data loader, preprocessing and split accounting work, but source/parent provenance and labels remain insufficient for reliable benchmark evaluation. Do not make deployment claims from these provisional splits. No optimizer updates or training occurred.
"""
    md=md.replace("4,498",f"{audit['perceptual_candidate_pairs']:,}").replace("1,682",f"{audit['cross_label_perceptual_pairs']:,}")
    write("PRETRAINING_READINESS.md",md)

    write("provenance_report.md",f"""# Dataset provenance

- Manifest root: `ML/dataset/processed/clean_manifest.csv` (read-only during this work).
- Source counts: {stats['original']['source_counts']} (total {total:,}).
- `ML/dataset/raw`, `processed_backup`, and `splits` are zero-byte placeholder files, not populated data directories. Original image roots are absolute external `datasets\\...` paths; manifest reproducibility currently depends on that machine layout.
- Existing `crop_classes.json` and base `requirements.txt` are empty. The current canonical mapping is generated from the actual clean manifest and stored versioned; historical `disease_manifest.csv` (19,833 rows) and reports must not be confused with the current clean manifest (18,953 rows).
- 15_Crop source documentation describes use of multiple pre-existing datasets plus field capture, so filename/label metadata alone cannot recover all parentage. The local Cotton files have 2,726 `augmented_` prefixes; not proof of how generated.
- ICAR class records are from external ICAR dataset and carry an ICAR Data Use License. Permission/redistribution compatibility must be checked before bundling data.
- Current data lack stable specimen, field, session and location IDs. `image_group_manifest.csv` assigns stable path identity IDs only; all Cotton and pHash candidates are explicitly marked lineage-unverified. No unsupported parent groups were fabricated.
- Mendeley source record: [15 Crop and 45 Disease and Healthy dataset](https://data.mendeley.com/datasets/8fr7grr73p/1) (CC BY 4.0; attribution required). ICAR listing: [AIKosh ICAR rice and maize image dataset](https://aikosh.indiaai.gov.in/home/datasets/details/crop_disease_and_insect_pest_image_dataset_for_rice_and_maize.html) (ICAR Data Use License).
""")
    write("duplicate_investigation.md",f"""# Duplicate and related-image investigation

- SHA-256 exact byte duplicate groups in clean manifest: **0**.
- pHash candidates <=6: **{audit['perceptual_candidate_pairs']:,} pairs**, including **{audit['cross_label_perceptual_pairs']:,} cross-label** pairs. Investigation table is `duplicate_candidate_investigation.csv`; cross-label subset is `cross_label_conflicts.csv`.
- Only confirmed pair after visual spot-check: Cotton Curl Virus `augmented_Curl Virus0035.jpg` and Cotton Healthy `augmented_Healthy Leaf0296.jpg`. Both visually show the same leaf/scene and have identical pHash; quarantine manifest contains both. Disease label remains unresolved.
- Candidate pairs are possible/visually pending; no weak transitive components were merged. No feature embedding/SSIM/rotation-invariant matching was run because no CV framework or validated embedding was available. Cropped/resized/colour-transformed variants may remain undetected.
- Every pHash candidate image is training-only in the provisional splits; this avoids candidate holdout leakage but does not resolve noisy candidate labels within training. Remaining lineage risks are documented in `leakage_validation.md`.
""")
    write("cotton_augmentation_provenance.md","""# Cotton augmentation provenance

**Confirmed:** 2,726/2,726 Cotton manifest filenames begin with `augmented_`. Original image paths are within Cotton label folders. **Unresolved:** parent photographs, augmentation recipes, whether variants are independent/augmented, and relationships across the Cotton label folders were not recoverable from the available filenames/manifests. One cross-label same-photo pair was found and quarantined.

All retained Cotton images are assigned to training only. They must not be used as independent validation/test evidence until source documentation or parent-image lineage establishes their independence. Request the original provider's family mapping and source-level labels. If unavailable, collect new plant/session-level Cotton data for valid holdouts. No reconstruction was guessed.
""")
    write("minority_class_review.md","""# Minority class review

All seven existing contact sheets were visually inspected. This was a gross technical/composition review, **not disease verification**. The existing review index retains its IDs and every one of its 346 records remains `NOT_REVIEWED`; the user must not interpret contact-sheet viewing as per-image expert annotation.

| Class | Count | Source | Review-index state |
|---|---:|---|---|
"""+"".join(f"| {label} | {count} | ICAR | NEEDS_EXPERT_REVIEW |\n" for label,count in sorted(labels.items(),key=lambda x:x[1]) if count<=100)+"\nAll seven classes have only 36–40 images in training after the pHash holdback, and five each in validation and test. These counts do not represent verified independent plants; no specimen/session IDs exist. Expert review is required before trusting these labels or reported class metrics. No review status was promoted to disease-verified.")
    write("source_bias_report.md",f"""# Source bias and domain shift

- Overall sources: {stats['original']['source_counts']}; 97.4% 15_Crop_Dataset. Only 3/25 class labels are represented by both sources.
- Contact sheets show the 15_Crop source often presents isolated leaves, pale/controlled backgrounds, sometimes image artefacts; ICAR examples are field-context photos with soil, plants, hands and visible source marks/watermarks in some examples. This can create shortcuts in background, framing and source imprint.
- EXIF: {meta['exif_orientation_values']} orientations; camera make/model reported in `image_metadata_summary.json`; one vivo model string covers 288 images, remaining camera info absent. All images JPEG, RGB, no alpha/ICC profile.
- Validation/test source counts: {stats['validation']['source_counts']} and {stats['test']['source_counts']}. All Cotton and all pHash candidates are train-only; test has 22 labels. Source-held-out evaluation is meaningful only for labels genuinely shared (Maize Healthy, Rice Brown Spot, Rice Healthy), and sample counts are small.
- Color/brightness normalization cannot remove all content/background shortcuts and can alter disease color. Keep natural field contexts and diversify collection across all labels rather than assuming augmentation solves confounding.
""")
    write("additional_dataset_research.md","""# Additional dataset research (six-crop scope only)

No external dataset was downloaded or added. Public pages were inspected, but duplicate overlap, license terms or access conditions need review before adding files.

| Candidate | Potential value | Constraints / disposition |
|---|---|---|
| [ICAR/AIKosh Rice and Maize](https://aikosh.indiaai.gov.in/home/datasets/details/crop_disease_and_insect_pest_image_dataset_for_rice_and_maize.html) | Field image classes include current rice/maize minority labels | Current local ICAR subset likely overlaps; ICAR Data Use License applies. Do not duplicate; acquire only after license/provenance check. |
| [TARI maize, Zenodo DOI 10.5281/zenodo.17085836](https://zenodo.org/records/17085836) | Healthy, maize streak virus and Exserohilum turcicum; CC BY 4.0 | Downloaded three selected archives (all MD5-verified); indexed 219 JPEGs, removed one exact same-label duplicate copy from the **218-row candidate manifest**. Contact sheets are mostly close-up leaves against pale backgrounds. No cross-source pHash candidate at <=6. Not approved for evaluation until label and lineage review. |
| [Wheat Fungi Diseases](https://wfd.sysbio.ru/) | 2,414 expert-labelled wheat images; 457 yellow rust and 655 leaf rust listed | Access requires reading terms and submitting contact/affiliation; not downloaded. |
| [Field and glasshouse wheat paper/dataset](https://pmc.ncbi.nlm.nih.gov/articles/PMC10953319/) | 19,160 images: healthy, yellow rust, brown rust, powdery mildew, Septoria; multi-location field/glasshouse; supports three matching classes | Paper is CC BY 4.0, but image-dataset reuse/license and direct bulk access were not established from inspected page. Contact authors before acquiring. |
| [Paddy Doctor data collection description](https://github.com/paddydoc/paddy-doctor-dataset/blob/main/dataset.md) | 16,225 cleaned RGB/IR field rice images, agricultural-officer annotations | Mixed pests/diseases and visual/infrared modes; license not established here; inspect task, overlap, license and modalities before use. |
| [Mendeley 15 Crop / 45 Disease](https://data.mendeley.com/datasets/8fr7grr73p/1) | Exact current source family; CC BY 4.0 | Already represented locally; page says dataset combines prior public datasets and field images. Re-downloading risks severe source duplication and does not independently expand effective samples. |

Priority is independently captured, expert-verified photographs for the seven minority categories, Cotton, and shared labels, with specimen/session/device/location metadata and license/consent documentation. No fixed sample count is asserted; power/sample planning should use independent-group pilot variability and desired confidence intervals.
""")
    write("leakage_validation.md",f"""# Provisional split and leakage validation

| Partition | Images | Classes |
|---|---:|---:|
| Train | {stats['train']['images']:,} | {stats['train']['labels_present']}/25 |
| Validation | {stats['validation']['images']:,} | {stats['validation']['labels_present']}/25 |
| Test | {stats['test']['images']:,} | {stats['test']['labels_present']}/25 |

Path overlap checks: **0** across partitions. Excluded/quarantined records are absent. All known pHash candidates and Cotton are training-locked. The known cross-label photo pair is quarantined. Split seed is {20261212}; per-label deterministic shuffle; validation/test are about 10% each of eligible non-Cotton/non-candidate rows.

**Residual leakage is not eliminated:** no parent IDs or session/plant/site metadata; pHash may miss crops/rotations/colour changes; candidate pairs within train may still have cross-label supervision issues; `augmented_` lineage unresolved; only three classes span sources; non-Cotton residual images are split by per-image path order/shuffle, not verified acquisition groups. Therefore validation/test are provisional development only, not benchmark evidence. Cotton absent from validation and test.
""")
    write("application_inference_contract.md","""# AgriGuard inference contract (no app changes)

Current Flutter client: multipart `POST /analyze`, file field `image` (JPEG/PNG/WebP), form field `crop` (currently may default to `Unknown`). FastAPI backend accepts those formats, max 8 MiB, and currently returns a **mock** result.

Keep the current response keys/types for compatibility: `is_mock` (bool), `status` (`ok` or `uncertain`), `crop`, `disease`, `confidence` (0–1), `symptoms` (string list), `advice` (string list), `disclaimer` (string). Future model integration should map only the six supported crop names and exact canonical class labels, expose uncertainty/rejection instead of false certainty, and include model/version metadata only compatibly. Inference preprocessing should EXIF-transpose, RGB-convert, aspect-preserving resize/letterbox; normalization must match the chosen exported model exactly. No Flutter or FastAPI files were modified.
""")
    write("environment_and_reproduction.md","""# Environment and reproduction

## Inspected environment

- Python 3.14.10; 16 GiB RAM; C: 288.6 GiB free; NVIDIA tooling unavailable, GPU not confirmed.
- Pillow 13.0.0, ImageHash 4.3.2, NumPy, pandas, FastAPI are installed; torch/torchvision, TensorFlow, OpenCV and scikit-learn are absent.
- Flutter and Dart CLIs exist. Repository root is not a Git checkout; `git status` cannot report user changes.
- No dependency packages were installed/upgraded. Use a dedicated supported Python virtual environment before adding PyTorch/torchvision; pin versions only after choosing supported Python/toolchain.

## Commands

```powershell
python ML/dataset/training/audit_dataset_quality.py
python ML/dataset/training/deep_image_inventory.py
python ML/dataset/training/prepare_pretraining_pipeline.py
python ML/dataset/training/make_augmentation_preview.py
python ML/dataset/training/generate_pretraining_docs.py
python -m unittest ML.dataset.training.tests.test_pretraining_pipeline -v
```

`prepare_pretraining_pipeline.py` fails safely if `pretrain_v1` already has content. To intentionally rebuild that versioned directory only, inspect outputs then pass `--overwrite-versioned-outputs`. The external image roots must exist. The original clean manifest and images are read-only inputs.

No production training command is authorized by the readiness result. After a compatible pinned torch/torchvision environment is installed and the user explicitly chooses experimental use of the provisional data, the prepared entry point is `python ML/dataset/training/train.py --allow-provisional-development-data --epochs 30 --output ML/dataset/models/experimental_v1`. This command was **not run**. For later checkpoint evaluation, use `python ML/dataset/training/evaluate.py --checkpoint ML/dataset/models/experimental_v1/best.pt --manifest ML/dataset/processed/pretrain_v1/test_manifest.csv --output ML/dataset/processed/pretrain_v1/evaluation_test.json`. Do not treat provisional test results as benchmark evidence. `model_factory.py` supports MobileNetV3-Small, ResNet18 and EfficientNet-B0 when compatible torch/torchvision are present.
""")
    write("automated_test_results.md","""# Automated smoke test results

Command: `python -m unittest ML.dataset.training.tests.test_pretraining_pipeline -v`

Result: **5 passed, 0 failed**. Tests cover deterministic aspect-preserving letterbox, manifest loader/label encoding, batch normalization and classification metrics, deterministic non-destructive online augmentation, and disjoint provisional split accounting with exclusion/quarantine totals.

Not tested: torch model forward pass (torch/torchvision absent), optimizer/training, backend end-to-end model inference, human disease label accuracy, full duplicate adjudication, or generalization performance. No training ran.
""")
    print("Wrote pretraining reports under",O)
if __name__=="__main__": main()
