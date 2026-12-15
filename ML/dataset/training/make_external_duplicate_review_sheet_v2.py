import csv,textwrap
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/"ML"/"dataset"/"processed"/"pretrain_v2"
with (OUT/"external_duplicate_human_review_queue_v2.csv").open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
rows.sort(key=lambda r:(r["evidence_class"]!="HIGH_CONFIDENCE_GEOMETRIC_PHOTO_RELATION",-int(r["homography_inliers"]),-float(r["embedding_cosine"])))
rows=rows[:24];tw,th,rowh=240,170,222
im=Image.new("RGB",(tw*2+30,rowh*len(rows)+20),(245,245,245));d=ImageDraw.Draw(im)
for i,r in enumerate(rows):
 y=10+i*rowh;d.text((10,y),f"{i+1}. {r['scope']} | {r['evidence_class']}",fill="black")
 for j,k in enumerate(("image_1","image_2")):
  x=10+j*(tw+10)
  try:
   with Image.open(r[k]) as a:thumb=ImageOps.exif_transpose(a).convert("RGB");thumb.thumbnail((tw,th))
   im.paste(thumb,(x,y+20));d.text((x,y+193),textwrap.shorten(Path(r[k]).name,width=34),fill="black")
  except Exception as e:d.text((x,y+30),str(e)[:40],fill="red")
 d.text((10,y+208),textwrap.shorten(f"{r['label_1']} <> {r['label_2']} | ORB={r['homography_inliers']} SSIM={float(r['aligned_ssim']):.2f} cos={float(r['embedding_cosine']):.3f}",width=95),fill="black")
im.save(OUT/"external_cross_label_top_review_v2.jpg",quality=88);print(OUT/"external_cross_label_top_review_v2.jpg")
