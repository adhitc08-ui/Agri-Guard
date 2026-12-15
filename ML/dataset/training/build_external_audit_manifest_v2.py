"""Create a quality-audit-only manifest for acquired candidates; no class is inferred from pixels."""
import csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/"ML"/"dataset"/"processed"/"pretrain_v2"
with (OUT/"external_candidate_inventory_v2.csv").open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
aliases={"cotton_sar_cld_2024":"Cotton","rice_leaf_bacterial_fungal_2023":"Rice","riceleafbd_2025":"Rice","rice_false_smut_2020":"Rice","corn_leaf_disease_collection_2025":"Maize","maize_multiformat_2026":"Maize","tari_zenodo_17085836":"Maize"}
output=[]
for r in rows:
    label=r.get("label","")
    if label:
        crop,disease=label.split(" - ",1)
    else:
        crop=aliases.get(r["candidate_dataset"],"Unknown");disease="UNMAPPED_SOURCE_LABEL"
        label=f"{crop} - UNMAPPED_SOURCE_LABEL"
    output.append({"image_path":r["image_path"],"crop":crop,"disease":disease,"label":label,"source":r["candidate_dataset"]})
fields=["image_path","crop","disease","label","source"]
with (OUT/"external_audit_manifest_v2.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(output)
print(f"wrote {len(output)} rows: {OUT/'external_audit_manifest_v2.csv'}")
