"""Index the separately downloaded v2 candidates; no files are changed or filtered.

Label mapping here is directory-name based and intentionally records uncertainty.
This is an audit/index step, not disease-label adjudication.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, re
from pathlib import Path
from collections import Counter
from PIL import Image, ImageOps, UnidentifiedImageError
import imagehash

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "ML" / "dataset" / "raw_additional"
OUT = ROOT / "ML" / "dataset" / "processed" / "pretrain_v2"
BASE = ROOT / "ML" / "dataset" / "processed" / "clean_manifest.csv"
META = {
 "cotton_sar_cld_2024": ("10.17632/b3jy2p6k8w.2", "CC BY 4.0", "external candidate; source-label claim"),
 "rice_leaf_bacterial_fungal_2023": ("10.17632/hx6f852hw4.2", "CC BY 4.0", "external candidate; source-label claim"),
 "riceleafbd_2025": ("10.17632/kx9rx8p2mz.1", "CC BY 4.0", "external candidate; source-label claim"),
 "rice_false_smut_2020": ("10.17632/gpsft4c2zy.1", "CC BY 4.0", "metadata sparse; label claim not adjudicated"),
 "corn_leaf_disease_collection_2025": ("10.17632/w56xxnykcc.1", "CC BY 4.0", "external candidate; source-label claim"),
 "maize_multiformat_2026": ("10.17632/sb4wwjs8bz.1", "CC BY 4.0", "candidate; annotation methodology requires verification"),
 "tari_zenodo_17085836": ("10.5281/zenodo.17085836", "CC BY 4.0", "candidate; annotation and specimen lineage require review"),
}
EXTENSIONS={".jpg",".jpeg",".png",".webp",".bmp",".tif",".tiff"}
ALIASES = {
 "cotton healthy": "Cotton - Healthy", "healthy leaf": "Cotton - Healthy", "healthy": "Cotton - Healthy",
 "bacterial blight": "Cotton - Bacterial Blight", "cotton bacterial blight": "Cotton - Bacterial Blight",
 "curl virus": "Cotton - Curl Virus", "cotton leaf curl virus": "Cotton - Curl Virus", "cotton curl virus": "Cotton - Curl Virus",
 "bacterial leaf blight": "Rice - Bacterial Leaf Blight", "bacterial leaf blight blb": "Rice - Bacterial Leaf Blight",
 "rice bacterial leaf blight": "Rice - Bacterial Leaf Blight", "blb": "Rice - Bacterial Leaf Blight",
 "sheath blight": "Rice - Leaf Sheath Blight", "rice sheath blight": "Rice - Leaf Sheath Blight", "leaf sheath blight": "Rice - Leaf Sheath Blight",
 "false smut": "Rice - False Smut", "rice false smut": "Rice - False Smut",
 "bipolaris maydis": "Maize - Maydis Leaf Blight", "maydis leaf blight": "Maize - Maydis Leaf Blight", "southern corn leaf blight": "Maize - Maydis Leaf Blight", "southern leaf blight": "Maize - Maydis Leaf Blight",
 "exserohilum turcicum": "Maize - Turcicum Leaf Blight", "northern corn leaf blight": "Maize - Turcicum Leaf Blight", "northern leaf blight": "Maize - Turcicum Leaf Blight", "turcicum leaf blight": "Maize - Turcicum Leaf Blight",
 "curvularia leaf spot": "Maize - Curvularia Leaf Spot", "curvularia": "Maize - Curvularia Leaf Spot",
 "sorghum downy mildew": "Maize - Sorghum Downy Mildew",
 "maize streak virus": "Maize - Streak Virus", "streak virus": "Maize - Streak Virus",
 "maize leaf spot": "Maize - Leaf Spot",
 "rice brown spot": "Rice - Brown Spot", "brown spot": "Rice - Brown Spot",
 "rice leaf blast": "Rice - Leaf Blast", "leaf blast": "Rice - Leaf Blast",
 "rice healthy": "Rice - Healthy",
}
def norm(s): return re.sub(r"[^a-z0-9]+"," ",s.casefold()).strip()
def get_label(p:Path, dataset:str):
    if dataset=="rice_false_smut_2020":
        return "Rice - False Smut", "dataset-title mapping only; source class definition and annotations require expert review"
    if dataset=="corn_leaf_disease_collection_2025" and "bipolaris" in norm(str(p.relative_to(RAW/dataset))):
        return "Maize - Maydis Leaf Blight", "CornLeaf Readme/Data.csv identify this folder as Bipolaris maydis; source-level label mapping, expert confirmation still advised"
    if dataset=="tari_zenodo_17085836":
        n=norm(str(p.relative_to(RAW/dataset)))
        if "turcicum" in n or "exserohilum" in n: return "Maize - Turcicum Leaf Blight", "pathogen-compatible taxonomy; source annotation provenance still unresolved"
        if "streak virus" in n or "msv" in n: return "Maize - Streak Virus", "folder-name mapping; source annotation provenance still unresolved"
        if "healthy" in n: return "Maize - Healthy", "folder-name mapping; source annotation provenance still unresolved"
    parts=[norm(x) for x in p.relative_to(RAW/dataset).parts[:-1]]
    joined=" / ".join(parts)
    family = "cotton" if dataset.startswith("cotton_") else "rice" if dataset.startswith("rice") else "maize" if dataset.startswith(("corn_", "maize_", "tari_")) else ""
    if "healthy" in joined and family in {"cotton","rice","maize"}:
        return f"{family.title()} - Healthy", "folder-name mapping; verify against dataset source documentation"
    for alias,label in sorted(ALIASES.items(),key=lambda kv:-len(kv[0])):
        if alias in joined:
            if label.split(" - ",1)[0].casefold() == family:
                return label, "folder-name mapping; verify against dataset source documentation"
    if dataset=="tari_zenodo_17085836":
        n=norm(p.parent.name)
        if "exserohilum turcicum" in n or "turcicum" in n: return "Maize - Turcicum Leaf Blight", "taxonomy compatible; source annotation provenance unresolved"
    return "", "unmapped; no class inferred"
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--raw-dir",type=Path,default=RAW); ap.add_argument("--output-dir",type=Path,default=OUT); args=ap.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for ds in sorted(META):
        root=args.raw_dir/ds
        if not root.exists(): continue
        doi,license_,status=META[ds]
        image_paths=sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.casefold() in EXTENSIONS)
        for index,p in enumerate(image_paths,1):
            path_lower=str(p).casefold()
            is_aug=any(x in path_lower for x in ("augmented","augmentation","synthetic","generated","_flip","_rotated"))
            label,map_note=get_label(p,ds)
            row={"image_path":str(p),"candidate_dataset":ds,"doi":doi,"license_claim":license_,"label":label,"label_mapping_note":map_note,"augmented_or_derivative_path_flag":is_aug,"decode_status":"","width":"","height":"","sha256":"","phash":"","source_documentation_status":status}
            try:
                with Image.open(p) as im:
                    im=ImageOps.exif_transpose(im); im.load(); row["width"],row["height"]=im.size
                    row["decode_status"]="DECODES" if min(im.size)>=32 else "DECODES_BUT_TINY"
                    row["phash"]=str(imagehash.phash(im.convert("RGB")))
                row["sha256"]=sha(p)
            except Exception as e: row["decode_status"]="CORRUPT:"+type(e).__name__+":"+str(e)[:180]
            rows.append(row)
            if index%1000==0 or index==len(image_paths): print(f"indexed {ds}: {index}/{len(image_paths)}",flush=True)
    exact_groups={}
    for r in rows:
        if r["sha256"]: exact_groups.setdefault((r["candidate_dataset"],r["sha256"]),[]).append(r)
    ext_exact={}
    for (ds,h),members in exact_groups.items():
        if len(members)>1:
            ext_exact[ds,h]=members
            for r in members: r["exact_duplicate_within_dataset"]="YES"
    # Strongest low-cost cross-source checks: exact bytes and pHash <= 6. This is a
    # candidate list only; it does not establish photograph identity or independence.
    base=[]
    with BASE.open(encoding="utf-8-sig",newline="") as f:
        base_source_rows=list(csv.DictReader(f))
        for index,r in enumerate(base_source_rows,1):
            try:
                p=Path(r["image_path"])
                with Image.open(p) as im: ph=str(imagehash.phash(ImageOps.exif_transpose(im).convert("RGB")))
                base.append((r,ph))
            except Exception: pass
            if index%2000==0 or index==len(base_source_rows): print(f"base pHash: {index}/{len(base_source_rows)}",flush=True)
    base_hashes=[(r,int(ph,16)) for r,ph in base]
    # Hashing an input path is done once per inventory row, never inside the
    # pairwise comparison loop.
    base_sha={}
    for r,_ in base:
        p=Path(r["image_path"])
        try: base_sha.setdefault(sha(p),[]).append(r)
        except OSError: pass
    pairs=[]
    near_existing=set()
    for index,r in enumerate(rows,1):
        if not r["phash"] or r["decode_status"].startswith("CORRUPT"): continue
        try: h2=int(r["phash"],16)
        except ValueError: continue
        exact=base_sha.get(r["sha256"],[])
        if exact: r["exact_duplicate_with_existing_manifest"]="YES"
        exact_paths={b["image_path"] for b in exact}
        for b,bh in base_hashes:
            dist=(h2^bh).bit_count()
            if dist<=6 or b["image_path"] in exact_paths:
                if dist<=6: near_existing.add(r["image_path"])
                pairs.append({"external_path":r["image_path"],"external_dataset":r["candidate_dataset"],"external_label":r["label"],"base_path":b["image_path"],"base_label":b["label"],"base_source":b["source"],"phash_distance":dist,"exact_sha256_match":b["image_path"] in exact_paths,"status":"CANDIDATE_REQUIRES_REVIEW"})
        if index%250==0 or index==len(rows): print(f"cross-source pHash: {index}/{len(rows)}",flush=True)
    for r in rows:
        r.setdefault("exact_duplicate_within_dataset","NO")
        r.setdefault("exact_duplicate_with_existing_manifest","NO")
        r["phash_candidate_with_existing_manifest"]="YES" if r["image_path"] in near_existing else "NO"
        r["preliminary_independent_candidate"]=(r["decode_status"]=="DECODES" and not r["augmented_or_derivative_path_flag"] and bool(r["label"]) and r["exact_duplicate_within_dataset"]=="NO" and r["exact_duplicate_with_existing_manifest"]=="NO" and r["phash_candidate_with_existing_manifest"]=="NO")
    fields=list(rows[0]) if rows else ["image_path","candidate_dataset","doi","license_claim","label","label_mapping_note","augmented_or_derivative_path_flag","decode_status","width","height","sha256","phash","source_documentation_status","exact_duplicate_within_dataset","exact_duplicate_with_existing_manifest","phash_candidate_with_existing_manifest","preliminary_independent_candidate"]
    with (args.output_dir/"external_candidate_inventory_v2.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    counts=Counter((r["candidate_dataset"],r["label"],r["decode_status"],r["augmented_or_derivative_path_flag"]) for r in rows)
    (args.output_dir/"external_candidate_inventory_summary_v2.json").write_text(json.dumps({"records":len(rows),"preliminary_independent_candidate_rows":sum(bool(r["preliminary_independent_candidate"]) for r in rows),"warning":"Image files are not verified independent specimens; paths/hashes/pHash and dataset provenance are screening evidence only.","counts":[{"dataset":k[0],"label":k[1],"decode_status":k[2],"derivative_path_flag":k[3],"count":n} for k,n in sorted(counts.items())]},indent=2)+"\n",encoding="utf-8")
    pf=["external_path","external_dataset","external_label","base_path","base_label","base_source","phash_distance","exact_sha256_match","status"]
    with (args.output_dir/"external_vs_existing_duplicate_candidates_v2.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=pf);w.writeheader();w.writerows(pairs)
    print(json.dumps({"external_records":len(rows),"valid_decodes":sum(r["decode_status"]=="DECODES" for r in rows),"exact_or_phash_candidates":len(pairs),"summary":str(args.output_dir/"external_candidate_inventory_summary_v2.json")},indent=2))
if __name__=="__main__": main()
