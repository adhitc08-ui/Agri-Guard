"""Non-training checks for the AgriGuard pretrain_v2 data/model contract."""
import csv, json, unittest
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from ML.dataset.training.agri_data import ManifestDataset, normalize_batch, preprocess_image
from ML.dataset.training.model_factory import build_model

ROOT=Path(__file__).resolve().parents[4]
V2=ROOT/"ML"/"dataset"/"processed"/"pretrain_v2"
class PretrainV2SmokeTests(unittest.TestCase):
    def test_model_cpu_forward_and_batch_shapes(self):
        with __import__('tempfile').TemporaryDirectory() as td:
            td=Path(td); paths=[]
            for i, size in enumerate(((72,48),(40,64))):
                p=td/f"{i}.jpg"; Image.new("RGB",size,(25+i*30,90,150)).save(p); paths.append(p)
            mf=td/"batch.csv"
            with mf.open("w",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=["image_path","crop","disease","label","source"]); w.writeheader()
                for p,label in zip(paths,("Cotton - Healthy","Maize - Healthy")):
                    w.writerow({"image_path":str(p),"crop":label.split(" - ")[0],"disease":label.split(" - ")[1],"label":label,"source":"test"})
            ds=ManifestDataset(mf,size=(224,224)); batch=next(iter(DataLoader(ds,batch_size=2,shuffle=False,num_workers=0)))
            self.assertEqual(tuple(batch["image"].shape),(2,224,224,3)); self.assertEqual(batch["image"].dtype,torch.uint8)
            x=normalize_batch(batch["image"].numpy()).transpose(0,3,1,2).copy()
            self.assertTrue(np.isfinite(x).all()); self.assertEqual(x.shape,(2,3,224,224))
            model=build_model("mobilenet_v3_small",25,pretrained=False).cpu().eval()
            with torch.inference_mode(): logits=model(torch.from_numpy(x).float())
            self.assertEqual(tuple(logits.shape),(2,25)); self.assertTrue(torch.isfinite(logits).all())
            self.assertFalse(torch.cuda.is_available() and next(model.parameters()).is_cuda)

    def test_inference_preprocessing_matches_manifest_loader(self):
        with __import__('tempfile').TemporaryDirectory() as td:
            td=Path(td); p=td/"x.jpg"; Image.new("RGB",(111,37),(25,100,210)).save(p)
            mf=td/"m.csv"
            with mf.open("w",newline="",encoding="utf-8") as f:
                w=csv.DictWriter(f,fieldnames=["image_path","crop","disease","label","source"]); w.writeheader(); w.writerow({"image_path":str(p),"crop":"Rice","disease":"Healthy","label":"Rice - Healthy","source":"unit"})
            loaded=ManifestDataset(mf,size=(224,224),training=False)[0]["image"]
            inferred=preprocess_image(p,(224,224))
            self.assertTrue(np.array_equal(loaded,inferred))

    def test_v2_group_holdouts_are_disjoint_when_built(self):
        files=[V2/"training_manifest_v2.csv",V2/"validation_manifest_v2.csv",V2/"test_manifest_v2.csv"]
        if not all(p.is_file() for p in files): self.skipTest("pretrain_v2 manifests not built yet")
        rows=[]
        for p in files:
            with p.open(encoding="utf-8-sig",newline="") as f: rows.append(list(csv.DictReader(f)))
        path_sets=[{r["image_path"].casefold() for r in part} for part in rows]
        self.assertFalse(path_sets[0]&path_sets[1]); self.assertFalse(path_sets[0]&path_sets[2]); self.assertFalse(path_sets[1]&path_sets[2])
        relation_file=V2/"high_confidence_relation_groups_v2.csv"
        if relation_file.is_file():
            with relation_file.open(encoding="utf-8-sig",newline="") as f: relation_rows=list(csv.DictReader(f))
            group_parts={}
            for r in relation_rows:
                gid=r["relation_group_id"]
                for i,paths in enumerate(path_sets):
                    if r["image_path"].casefold() in paths: group_parts.setdefault(gid,set()).add(i)
            self.assertTrue(all(len(parts)<=1 for parts in group_parts.values()))
        mapping=json.loads((V2/"canonical_label_mapping_v2.json").read_text(encoding="utf-8"))
        self.assertEqual(len(mapping["labels"]),25)
        self.assertEqual(len(mapping["labels"]),25)
        dataset=ManifestDataset(files[0],V2/"canonical_label_mapping_v2.json")
        self.assertEqual(len(dataset.label_to_id),25)
        self.assertEqual(set(dataset.label_to_id.values()),set(range(25)))

if __name__=="__main__": unittest.main()


