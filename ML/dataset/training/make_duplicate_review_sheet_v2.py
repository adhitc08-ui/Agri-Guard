import csv, sys, textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

ROOT=Path(__file__).resolve().parents[3]; V2=ROOT/"ML"/"dataset"/"processed"/"pretrain_v2"
src=V2/"duplicate_evidence_v2.csv"; out=V2/"duplicate_cross_label_top_review_v2.jpg"
with src.open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
rows=[r for r in rows if r["cross_label"]=="True" and r["evidence_class"]!="PHASH_COLLISION_LIKELY_DISTINCT_PHOTOS"]
rows.sort(key=lambda r:(r["evidence_class"]!="VERIFIED_SAME_PHOTO",-int(r["homography_inliers"]),-float(r["aligned_ssim"])))
rows=rows[:24]; tw,th=250,180; rowh=236; im=Image.new("RGB",(tw*2+30,rowh*len(rows)+20),(245,245,245)); d=ImageDraw.Draw(im)
for i,r in enumerate(rows):
 y=10+i*rowh
 d.text((10,y),f"{i+1}. {r['evidence_class']} | {r['label_1']}",fill="black")
 for j,key in enumerate(("image_1","image_2")):
  x=10+j*(tw+10); path=Path(r[key]);
  try:
   with Image.open(path) as a: thumb=ImageOps.exif_transpose(a).convert("RGB"); thumb.thumbnail((tw,th))
   im.paste(thumb,(x,y+22)); d.text((x,y+204),textwrap.shorten(path.name,width=37),fill="black")
  except Exception as e: d.text((x,y+30),str(e),fill="red")
 d.text((10,y+220),f"labels: {r['label_1']} <> {r['label_2']} | ORB={r['homography_inliers']} SSIM={float(r['aligned_ssim']):.3f} cosine={float(r['embedding_cosine']):.3f}",fill="black")
im.save(out,quality=88); print(out)
