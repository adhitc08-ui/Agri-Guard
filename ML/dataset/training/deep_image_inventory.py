"""Supplement the existing image audit with format/EXIF/mode/transparency checks."""
import argparse, csv, json
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps

ROOT=Path(__file__).resolve().parents[3]
MANIFEST=ROOT/"ML"/"dataset"/"processed"/"clean_manifest.csv"
OUT=ROOT/"ML"/"dataset"/"processed"/"pretrain_v1"
SUPPORTED={".jpg",".jpeg",".png",".webp",".bmp",".tif",".tiff"}
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-dir",type=Path,default=OUT)
    args=parser.parse_args()
    output_dir=args.output_dir.resolve()
    with MANIFEST.open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    output=[]; modes=Counter(); formats=Counter(); orientation=Counter(); camera=Counter(); alpha=0; icc=0; suffix_mismatch=0; decode_errors=0
    for i,r in enumerate(rows,1):
        p=Path(r["image_path"]); mode=fmt=""; ori=1; has_alpha=False; has_icc=False; err=""; w=h=ow=oh=0; make=model=""
        try:
            with Image.open(p) as im:
                mode=im.mode; fmt=(im.format or "").upper(); w,h=im.size; exif=im.getexif(); ori=int(exif.get(274,1) or 1)
                make=str(exif.get(271,"")).strip("\x00 "); model=str(exif.get(272,"")).strip("\x00 "); ow,oh=(h,w) if ori in (5,6,7,8) else (w,h)
                has_alpha=("A" in im.getbands()) or (im.mode=="P" and "transparency" in im.info)
                has_icc=bool(im.info.get("icc_profile")); im.verify()
        except Exception as e: err=f"{type(e).__name__}: {e}"; decode_errors+=1
        modes[mode]+=1; formats[fmt]+=1; orientation[str(ori)]+=1; camera[(make,model)]+=1; alpha+=int(has_alpha); icc+=int(has_icc)
        mismatch=bool(fmt and p.suffix.lower() not in SUPPORTED); suffix_mismatch+=int(mismatch)
        output.append({"image_path":r["image_path"],"label":r["label"],"source":r["source"],"extension":p.suffix.lower(),
                       "decoded_format":fmt,"mode":mode,"exif_orientation":ori,"has_transparency":has_alpha,
                       "width_raw":w,"height_raw":h,"width_oriented":ow,"height_oriented":oh,"exif_make":make,"exif_model":model,
                       "has_icc_profile":has_icc,"unsupported_extension":p.suffix.lower() not in SUPPORTED,
                       "extension_format_mismatch":mismatch,"decode_error":err})
        if i%5000==0: print(f"Metadata checked {i}/{len(rows)}",flush=True)
    output_dir.mkdir(parents=True,exist_ok=True)
    with (output_dir/"image_metadata_inventory.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(output[0])); w.writeheader(); w.writerows(output)
    summary={"records":len(rows),"decoded_formats":dict(formats),"color_modes":dict(modes),"exif_orientation_values":dict(orientation),
             "exif_camera_make_model":{f"{a} {b}".strip():n for (a,b),n in camera.items() if a or b},
             "images_with_transparency":alpha,"images_with_icc_profile":icc,"unsupported_or_mismatched_extensions":suffix_mismatch,"decode_errors":decode_errors,
             "orientation_handling":"Pillow ImageOps.exif_transpose in preprocessing","watermark_screenshot_irrelevant_content":"requires human visual review; not reliably classified by these metadata signals"}
    (output_dir/"image_metadata_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
