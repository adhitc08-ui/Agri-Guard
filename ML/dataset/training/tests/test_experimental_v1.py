"""Structural and loader checks for the non-training experimental_v1 pipeline."""
import csv
import json
import unittest
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "ML" / "dataset" / "processed" / "experimental_v1"
V2 = ROOT / "ML" / "dataset" / "processed" / "pretrain_v2"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class ExperimentalV1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (OUT / "dataset_statistics.json").exists():
            raise RuntimeError("Run prepare_experimental_v1.py before this suite")
        cls.stats = json.loads((OUT / "dataset_statistics.json").read_text(encoding="utf-8"))
        cls.clean = rows(OUT / "clean_manifest.csv")
        cls.splits = {name: rows(OUT / f"{name}_manifest.csv") for name in ("training", "validation", "test")}

    def test_accounting_and_label_mapping(self):
        original = rows(ROOT / "ML" / "dataset" / "processed" / "clean_manifest.csv")
        inventory = rows(V2 / "external_candidate_inventory_v2.csv")
        quarantine = rows(OUT / "quarantine_manifest.csv")
        exclusion = rows(OUT / "exclusion_manifest.csv")
        self.assertEqual(len(self.clean), 20229)
        self.assertEqual(len(original) + len(inventory), len(self.clean) + len(quarantine) + len(exclusion))
        mapping = json.loads((OUT / "label_mapping.json").read_text(encoding="utf-8"))
        self.assertEqual(len(mapping["labels"]), 25)
        self.assertEqual({r["label"] for r in self.clean}, set(mapping["labels"]))

    def test_paths_decode_and_splits_are_disjoint(self):
        split_paths = []
        for part, data in self.splits.items():
            paths = {r["image_path"].casefold() for r in data}
            split_paths.append(paths)
            for r in data:
                p = Path(r["image_path"])
                self.assertTrue(p.is_file(), f"Missing {part} image: {p}")
                with Image.open(p) as image:
                    image.verify()
        self.assertFalse(split_paths[0] & split_paths[1])
        self.assertFalse(split_paths[0] & split_paths[2])
        self.assertFalse(split_paths[1] & split_paths[2])
        self.assertEqual([len(self.splits[k]) for k in ("training", "validation", "test")], [16616, 1408, 2205])

    def test_relation_edges_and_acquisition_groups_do_not_cross_partitions(self):
        path_part = {r["image_path"].casefold(): r["split"] for r in self.clean}
        for r in rows(V2 / "duplicate_evidence_v2.csv"):
            parts = {path_part[p.casefold()] for p in (r["image_1"], r["image_2"]) if p.casefold() in path_part}
            self.assertLessEqual(len(parts), 1)
            if parts:
                self.assertEqual(parts, {"train"})
        group_parts = defaultdict(set)
        for r in rows(OUT / "image_group_manifest.csv"):
            if r["group_status"] in {"AUTOMATED_HIGH_CONFIDENCE_PHOTO_RELATION", "ACQUISITION_BLOCK_GROUP_PLANT_ID_UNKNOWN"}:
                group_parts[r["image_group_id"]].add(r["split"])
        self.assertTrue(all(len(parts) == 1 for parts in group_parts.values()))

    def test_external_evaluation_sources_are_held_out(self):
        train_sources = {r["source_dataset"] for r in self.splits["training"] if r["source"].startswith("external:")}
        test_sources = {r["source_dataset"] for r in self.splits["test"] if r["source"].startswith("external:")}
        self.assertTrue(train_sources.isdisjoint(test_sources))
        for label in ("Cotton - Healthy", "Cotton - Bacterial Blight", "Cotton - Curl Virus"):
            self.assertEqual(sum(r["label"] == label for r in self.splits["validation"]), 0)
        for source in ("cotton_sar_cld_2024", "corn_leaf_disease_collection_2025", "riceleafbd_2025"):
            self.assertTrue(any(r["source_dataset"] == source for r in self.splits["test"]))

    def test_corn_metadata_is_populated_and_group_counts_are_not_specimen_claims(self):
        corn = [r for r in self.splits["test"] if r["source_dataset"] == "corn_leaf_disease_collection_2025"]
        self.assertEqual(len(corn), 205)
        self.assertTrue(all(r["canton"] and r["plantation_block"] and r["variety"] for r in corn))
        self.assertTrue(all(r["independent_specimen_id"] == "UNKNOWN" for r in self.clean))
        self.assertEqual(self.stats["known_group_disjointness"]["verified_independent_specimen_groups"], 0)

    def test_external_eligibility_and_training_configuration(self):
        eligibility = rows(OUT / "external_data_eligibility_manifest.csv")
        counts = {}
        for r in eligibility:
            counts[r["eligibility_category"]] = counts.get(r["eligibility_category"], 0) + 1
        self.assertEqual(counts["SUITABLE_FOR_EXPERIMENTAL_TRAINING"], 502)
        self.assertEqual(counts["SUITABLE_FOR_PROVISIONAL_EVALUATION"], 797)
        self.assertEqual(counts["WITHHELD_PENDING_EVIDENCE"], 11204)
        config = json.loads((ROOT / "ML" / "dataset" / "training" / "experimental_training_config.json").read_text(encoding="utf-8"))
        self.assertIn(config["architecture"], {"mobilenet_v3_small", "mobilenet_v3_large"})
        self.assertEqual(config["output"], "ML/dataset/models/experimental_v1")
        self.assertTrue(config["pretrained"])

    def test_loader_label_encoding_and_epoch_seeded_augmentation(self):
        import sys
        sys.path.insert(0, str(ROOT / "ML" / "dataset" / "training"))
        from agri_data import ManifestDataset
        mapping = OUT / "label_mapping.json"
        ds = ManifestDataset(OUT / "training_manifest.csv", mapping, size=(96, 96), training=True, seed=23)
        self.assertEqual(set(ds.label_to_id.values()), set(range(25)))
        first = ds[0]["image"].copy()
        self.assertTrue((first == ds[0]["image"]).all())
        ds.set_epoch(1)
        self.assertEqual(ds[0]["image"].shape, (96, 96, 3))
        self.assertTrue(Path(ds[0]["image_path"]).is_file())

    def test_imagenet_preprocessing_and_pretrained_head_replacement(self):
        import sys
        import numpy as np
        import torch
        from PIL import Image
        sys.path.insert(0, str(ROOT / "ML" / "dataset" / "training"))
        from agri_data import normalize_batch, preprocess_image
        from model_factory import build_model
        from torchvision.models import MobileNet_V3_Small_Weights
        with __import__("tempfile").TemporaryDirectory() as td:
            path=Path(td)/"rectangular.jpg"
            Image.new("RGB",(420,280),(37,119,204)).save(path)
            actual=normalize_batch(preprocess_image(path,(224,224),mode="imagenet_resize_center_crop")).transpose(2,0,1)
            expected=MobileNet_V3_Small_Weights.DEFAULT.transforms()(Image.open(path)).numpy()
            self.assertTrue(np.allclose(actual,expected,atol=1e-5))
        model=build_model("mobilenet_v3_small",25,pretrained=True).eval()
        state=MobileNet_V3_Small_Weights.DEFAULT.get_state_dict(progress=False)
        self.assertEqual(model.classifier[3].out_features,25)
        self.assertTrue(torch.equal(model.features[0][0].weight.detach().cpu(),state["features.0.0.weight"]))

    def test_training_only_class_weights_are_capped(self):
        import sys
        sys.path.insert(0,str(ROOT/"ML"/"dataset"/"training"))
        from train_classifier import build_class_weights
        labels=["rare","common"]
        rows=[{"label":"rare"}]*40+[{"label":"common"}]*1923
        counts,weights=build_class_weights(labels,rows,cap=3.0)
        self.assertEqual(counts.tolist(),[40,1923])
        self.assertLessEqual(float(weights.max()),3.0)
        self.assertGreater(float(weights[0]),float(weights[1]))


if __name__ == "__main__":
    unittest.main()
