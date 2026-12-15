"""Write a small non-destructive preview of configured online augmentations."""
import csv, random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps
from agri_data import augment_image, preprocess_image

ROOT=Path(__file__).resolve().parents[3]
TRAIN=ROOT/"ML"/"dataset"/"processed"/"pretrain_v1"/"training_manifest.csv"
OUT=ROOT/"ML"/"dataset"/"processed"/"pretrain_v1"/"augmentation_preview.jpg"
def main():
    with TRAIN.open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    # Prefer non-Cotton samples from a mix of classes; previews do not alter source files.
    chosen=[]; seen=set()
    for r in rows:
        if r["crop"]=="Cotton" or r["label"] in seen: continue
        chosen.append(r); seen.add(r["label"])
        if len(chosen)==6: break
    if len(chosen)<6: chosen=rows[:6]
    tile=(150,160); card=(320,210); margin=16; cols=3; rows_n=2
    sheet=Image.new("RGB",(margin+cols*(card[0]+margin),margin+rows_n*(card[1]+margin)),"white")
    draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(chosen):
        with Image.open(r["image_path"]) as im: original=ImageOps.exif_transpose(im).convert("RGB")
        preview=augment_image(original,random.Random(9100+i))
        x=margin+(i%cols)*(card[0]+margin); y=margin+(i//cols)*(card[1]+margin)
        # Each pair is side by side and aspect-preserving.
        a=Image.fromarray(preprocess_image(r["image_path"],tile)); b=Image.new("RGB",tile,(127,127,127))
        preview.thumbnail(tile,Image.Resampling.LANCZOS); b.paste(preview,((tile[0]-preview.width)//2,(tile[1]-preview.height)//2))
        draw.text((x,y),r["label"],fill="black"); draw.text((x,y+18),"Original",fill="black"); draw.text((x+tile[0]+8,y+18),"Augmented",fill="black")
        sheet.paste(a,(x,y+38)); sheet.paste(b,(x+tile[0]+8,y+38))
    OUT.parent.mkdir(parents=True,exist_ok=True); sheet.save(OUT,quality=90)
    print(OUT)
if __name__=="__main__": main()
