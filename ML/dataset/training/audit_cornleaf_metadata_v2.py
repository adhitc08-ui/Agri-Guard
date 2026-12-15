"""Join the Mendeley CornLeaf Data.csv to files and preserve source grouping metadata."""
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; RAW=ROOT/"ML"/"dataset"/"raw_additional"/"corn_leaf_disease_collection_2025"
OUT=ROOT/"ML"/"dataset"/"processed"/"pretrain_v2"
data=next(RAW.rglob("Data.csv")); images={p.name.casefold():p for p in RAW.rglob("*") if p.is_file() and p.suffix.casefold() in {".jpg",".jpeg",".png"}}
rows=[]
with data.open(encoding="utf-8-sig",newline="") as f:
    for r in csv.DictReader(f,delimiter=";"):
        name=r["filename"].strip(); p=images.get(name.casefold())
        if not r.get("image_number","").strip() and not name: continue
        group="|".join((r["location_canton"].strip(),r["plantation_block"].strip(),r["corn_variety"].strip(),r["location_utm_easting"].strip(),r["location_utm_northing"].strip()))
        rows.append({"image_path":str(p) if p else "","image_number":r["image_number"],"filename":name,"multiclass_label":r["multiclass_label"],"disease_scientific_name":r["disease_scientific_name"],"plantation_block":r["plantation_block"],"corn_variety":r["corn_variety"],"location_canton":r["location_canton"],"location_utm_easting":r["location_utm_easting"],"location_utm_northing":r["location_utm_northing"],"location_latitude":r["location_latitude"],"location_longitude":r["location_longitude"],"coordinate_capture_group_key_candidate":group,"group_key_limit":"Source location/group key, not a verified unique plant or specimen ID"})
fields=list(rows[0])
with (OUT/"corn_leaf_source_metadata_v2.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
missing=sum(not r["image_path"] for r in rows)
summary={"metadata_rows":len(rows),"image_file_matches":len(rows)-missing,"missing_image_matches":missing,"classes":{},"unique_cantons":sorted({r["location_canton"] for r in rows}),"unique_plantation_blocks":len({r["plantation_block"] for r in rows}),"unique_coordinates":len({(r["location_utm_easting"],r["location_utm_northing"]) for r in rows}),"grouping":"Retain canton, plantation block, variety and coordinate in a future grouped split. The published metadata does not explicitly identify plants/specimens.","field_collection":"Three experimental plantations in three cantons of Manabi, Ecuador; same phone and 15–20 cm image distance (source Readme)."}
for r in rows:summary["classes"][r["multiclass_label"]]=summary["classes"].get(r["multiclass_label"],0)+1
(OUT/"corn_leaf_source_metadata_summary_v2.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
if missing:raise RuntimeError(f"{missing} metadata filenames failed to match image files")
print(json.dumps(summary,indent=2))
