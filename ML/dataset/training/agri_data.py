"""Framework-independent deterministic preprocessing and CSV image loader."""
from __future__ import annotations
import csv, json, random
from pathlib import Path
from PIL import Image, ImageEnhance, ImageOps, ImageStat
import numpy as np

def preprocess_image(path, size=(224,224), fill=(127,127,127), mode="letterbox"):
    """EXIF-correct, RGB-convert and apply configured deterministic spatial transform."""
    with Image.open(path) as opened:
        im=ImageOps.exif_transpose(opened).convert("RGB")
    return preprocess_pil(im,size,fill=fill,mode=mode)

def preprocess_pil(im,size=(224,224),fill=(127,127,127),mode="letterbox",resize_size=256):
    im=im.convert("RGB")
    if mode=="imagenet_resize_center_crop":
        resize_size=max(int(resize_size),int(size[0]),int(size[1]))
        width,height=im.size
        if width<=height:
            new_width=resize_size; new_height=int(resize_size*height/width)
        else:
            new_height=resize_size; new_width=int(resize_size*width/height)
        im=im.resize((new_width,new_height),Image.Resampling.BILINEAR)
        left=int(round((new_width-size[1])/2.0)); top=int(round((new_height-size[0])/2.0))
        im=im.crop((left,top,left+size[1],top+size[0]))
        return np.array(im,dtype=np.uint8,copy=True)
    if mode!="letterbox": raise ValueError(f"Unknown preprocessing mode: {mode}")
    im.thumbnail((int(size[0]),int(size[1])), Image.Resampling.LANCZOS)
    canvas=Image.new("RGB", (int(size[0]),int(size[1])), fill)
    canvas.paste(im, ((canvas.width-im.width)//2,(canvas.height-im.height)//2))
    # Own writable memory so torch's default DataLoader collation can safely
    # convert arrays to tensors without undefined write-through semantics.
    return np.array(canvas, dtype=np.uint8, copy=True)

def augment_image(image, rng=None, config=None):
    """Conservative training-only online augmentation; input/output are PIL RGB images."""
    rng=rng or random.Random()
    config=config or {}
    out=image.convert("RGB")
    if rng.random()<float(config.get("horizontal_flip_probability",0.5)): out=ImageOps.mirror(out)
    fill=tuple(int(v) for v in ImageStat.Stat(out).mean[:3])
    degrees=float(config.get("rotation_degrees",10))
    out=out.rotate(rng.uniform(-degrees,degrees), resample=Image.Resampling.BILINEAR, expand=False, fillcolor=fill)
    brightness=config.get("brightness_range",[.92,1.08]); contrast=config.get("contrast_range",[.92,1.08])
    out=ImageEnhance.Brightness(out).enhance(rng.uniform(float(brightness[0]),float(brightness[1])))
    out=ImageEnhance.Contrast(out).enhance(rng.uniform(float(contrast[0]),float(contrast[1])))
    return out

class ManifestDataset:
    def __init__(self, manifest_path, label_mapping_path=None, size=(224,224), training=False, seed=0, augmentation=None, preprocessing="letterbox"):
        self.path=Path(manifest_path); self.size=tuple(size); self.training=training; self.seed=seed; self.epoch=0; self.augmentation=augmentation or {}; self.preprocessing=preprocessing
        with self.path.open(encoding="utf-8-sig", newline="") as f:
            reader=csv.DictReader(f); self.rows=list(reader)
        required={"image_path","crop","disease","label","source"}
        if not self.rows or not required.issubset(self.rows[0]): raise ValueError("Manifest is empty or missing required columns")
        if label_mapping_path:
            config=json.loads(Path(label_mapping_path).read_text(encoding="utf-8")); labels=config["labels"]
        else: labels=sorted({r["label"] for r in self.rows})
        self.labels=labels; self.label_to_id={label:i for i,label in enumerate(labels)}
        unknown={r["label"] for r in self.rows}-set(labels)
        if unknown: raise ValueError(f"Unknown labels: {sorted(unknown)}")
    def __len__(self): return len(self.rows)
    def set_epoch(self,epoch): self.epoch=int(epoch)
    def __getitem__(self,index):
        row=self.rows[index]
        if not Path(row["image_path"]).is_file(): raise FileNotFoundError(row["image_path"])
        if self.training:
            with Image.open(row["image_path"]) as im:
                image=ImageOps.exif_transpose(im).convert("RGB")
            image=augment_image(image, random.Random(f"{self.seed}:{self.epoch}:{index}"), self.augmentation)
            arr=preprocess_pil(image,self.size,mode=self.preprocessing)
        else:
            with Image.open(row["image_path"]) as opened: image=ImageOps.exif_transpose(opened).convert("RGB")
            arr=preprocess_pil(image,self.size,mode=self.preprocessing)
        return {"image":arr,"label_id":self.label_to_id[row["label"]],"label":row["label"],"crop":row["crop"],"source":row["source"],"image_path":row["image_path"]}

def normalize_batch(batch, mean=(.485,.456,.406), std=(.229,.224,.225)):
    """Optional ImageNet normalization, only when selected model requires it."""
    x=np.asarray(batch,dtype=np.float32)/255.0
    return (x-np.asarray(mean,dtype=np.float32))/np.asarray(std,dtype=np.float32)
