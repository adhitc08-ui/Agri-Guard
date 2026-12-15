import csv, json, tempfile, unittest
from pathlib import Path
import numpy as np
from PIL import Image
from ML.dataset.training.agri_data import preprocess_image, ManifestDataset, normalize_batch, augment_image
from ML.dataset.training.evaluation_metrics import classification_report, calibration_and_rejection, grouped_reports

class PipelineSmokeTests(unittest.TestCase):
    def test_letterbox_is_deterministic_and_preserves_aspect(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"wide.png"; Image.new("RGB",(100,20),(220,30,10)).save(p)
            a=preprocess_image(p,(64,64)); b=preprocess_image(p,(64,64))
            self.assertEqual(a.shape,(64,64,3)); self.assertTrue(np.array_equal(a,b))
            self.assertEqual(tuple(a[0,0]),(127,127,127)); self.assertEqual(tuple(a[32,32]),(220,30,10))
    def test_loader_and_label_encoding(self):
        with tempfile.TemporaryDirectory() as td:
            td=Path(td); img=td/"x.jpg"; Image.new("RGB",(40,32),(20,80,120)).save(img)
            manifest=td/"m.csv"
            with manifest.open("w",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=["image_path","crop","disease","label","source"]); w.writeheader(); w.writerow({"image_path":str(img),"crop":"Rice","disease":"Healthy","label":"Rice - Healthy","source":"unit"})
            ds=ManifestDataset(manifest,size=(32,32)); item=ds[0]
            self.assertEqual(len(ds),1); self.assertEqual(item["label_id"],0); self.assertEqual(item["image"].shape,(32,32,3))
            train=ManifestDataset(manifest,size=(32,32),training=True,seed=7); self.assertEqual(train[0]["image"].shape,(32,32,3))
    def test_normalization_and_metrics(self):
        x=normalize_batch(np.full((1,4,4,3),127,dtype=np.uint8)); self.assertEqual(x.shape,(1,4,4,3)); self.assertTrue(np.isfinite(x).all())
        r=classification_report([0,1,1],[0,0,1],["a","b"])
        self.assertEqual(r["confusion_matrix"],[[1,0],[1,1]]); self.assertAlmostEqual(r["accuracy"],2/3); self.assertEqual(len(r["per_class"]),2)
        cal=calibration_and_rejection([0,1],[[.8,.2],[.3,.7]],["a","b"])
        self.assertGreaterEqual(cal["expected_calibration_error"],0); self.assertEqual(cal["rejection_curve"][0]["accepted"],2)
        gr=grouped_reports([0,1],[0,1],[{"source":"A","crop":"Rice"},{"source":"B","crop":"Maize"}],["a","b"])
        self.assertEqual(set(gr["source"]),{"A","B"}); self.assertEqual(gr["crop"]["Rice"]["accuracy"],1.)
    def test_augmentation_is_non_destructive_and_seedable(self):
        im=Image.new("RGB",(48,48),(100,120,140)); a=augment_image(im,__import__('random').Random(3)); b=augment_image(im,__import__('random').Random(3))
        self.assertEqual(im.getpixel((0,0)),(100,120,140)); self.assertEqual(a.tobytes(),b.tobytes())
    def test_versioned_split_invariants(self):
        out=Path(__file__).resolve().parents[2]/"processed"/"pretrain_v1"
        if not (out/"split_statistics.json").exists(): self.skipTest("pipeline outputs not built")
        all_paths=set(); split_counts={}
        for name in ("training_manifest.csv","validation_manifest.csv","test_manifest.csv"):
            with (out/name).open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
            paths={r["image_path"].casefold() for r in rows}; self.assertFalse(all_paths & paths); all_paths |= paths; split_counts[name]=len(rows)
        with (out/"exclusion_manifest.csv").open(encoding="utf-8-sig",newline="") as f: excluded=list(csv.DictReader(f))
        with (out/"quarantine_manifest.csv").open(encoding="utf-8-sig",newline="") as f: quarantined=list(csv.DictReader(f))
        self.assertEqual((len(excluded),len(quarantined)),(1,2))
        self.assertEqual(sum(split_counts.values())+len(excluded)+len(quarantined),18953)
        holdout_paths=set()
        for name in ("validation_manifest.csv","test_manifest.csv"):
            with (out/name).open(encoding="utf-8-sig",newline="") as f: holdout_paths.update(r["image_path"].casefold() for r in csv.DictReader(f))
        with (Path(__file__).resolve().parents[2]/"processed"/"audit"/"suspicious_images.csv").open(encoding="utf-8-sig",newline="") as f:
            candidates={p.casefold() for r in csv.DictReader(f) if r["reason"].startswith("perceptual_") or r["reason"]=="potential_cross_label_near_duplicate" for p in (r["image_path"],r["paired_image_path"]) if p}
        self.assertFalse(holdout_paths & candidates)
        with (out/"image_group_manifest.csv").open(encoding="utf-8-sig",newline="") as f:
            groups=list(csv.DictReader(f))
        self.assertTrue(all(r["partition"]=="train" for r in groups if r["crop"]=="Cotton"))
        tari=out/"external_evaluation_candidate_manifest.csv"
        if tari.exists():
            with tari.open(encoding="utf-8-sig",newline="") as f: tari_rows=list(csv.DictReader(f))
            self.assertEqual(len(tari_rows),218)
            with (out/"tari_exact_duplicate_exclusions.csv").open(encoding="utf-8-sig",newline="") as f: self.assertEqual(len(list(csv.DictReader(f))),1)
            with (out/"cross_source_tari_duplicate_candidates.csv").open(encoding="utf-8-sig",newline="") as f: self.assertEqual(len(list(csv.DictReader(f))),0)

if __name__=="__main__": unittest.main()
