"""Run from project root with the ML virtual environment. Uses real loopback HTTP."""
import csv, io, json, sys, time, threading, statistics
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from unittest.mock import patch

import torch, uvicorn
from torchvision import models, transforms
from PIL import Image, ImageOps
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from backend import main
from ML.dataset.training.agri_data import preprocess_image, normalize_batch

def read(p):
    return json.loads((ROOT/p).read_text(encoding="utf-8"))

labels = dict(disease=read("ML/dataset/processed/experimental_v1/label_mapping.json")["labels"],
              pest=sorted((m := read("ML/pest/processed/class_mapping.json")), key=m.get))
paths = dict(disease="ML/dataset/models/experimental_v1/best.pt", pest="ML/pest/models/best.pt")
samples = {}
for mode, file in zip(paths, ["ML/dataset/processed/experimental_v1/test_manifest.csv","ML/pest/processed/test.csv"]):
    with (ROOT/file).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    samples[mode] = [next(r for r in rows if r["label"] == label) for label in labels[mode]]
    if mode == "disease":
        logits = torch.from_numpy(np.load(ROOT/"ML/dataset/models/deployment_diagnostics/v1_test_logits.npy"))
        low = rows[int(logits.softmax(1).amax(1).argmin())]

@contextmanager
def server():
    global url
    srv = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    try:
        for _ in range(600):
            if srv.started: break
            if not thread.is_alive(): raise RuntimeError("Startup failed")
            time.sleep(.1)
        url = "http://127.0.0.1:" + str(srv.servers[0].sockets[0].getsockname()[1])
        yield
    finally:
        srv.should_exit = True
        thread.join(15)
        assert not thread.is_alive()

results = []
def check(name, ok, reason="", **fields):
    results.append(dict(test_id=name,result="PASS" if ok else "FAIL",failure_reason="" if ok else reason,**fields))
    if not ok: print(name,reason,flush=True)

def reference(mode):
    ck = torch.load(ROOT/paths[mode],map_location="cpu",weights_only=False)
    model = models.mobilenet_v3_small(weights=None,num_classes=len(labels[mode]))
    model.load_state_dict(ck["state_dict" if mode=="disease" else "model_state_dict"])
    return model.eval()

torch.set_num_threads(2)
refs = {k:reference(k) for k in paths}
@torch.inference_mode()
def predict(mode,path):
    if mode=="disease":
        x=torch.from_numpy(normalize_batch(preprocess_image(path,mode="imagenet_resize_center_crop"))).permute(2,0,1)
    else:
        with Image.open(path) as im:
            x=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),
                transforms.Normalize([.485,.456,.406],[.229,.224,.225])])(ImageOps.exif_transpose(im).convert("RGB"))
    return refs[mode](x.unsqueeze(0)).softmax(1)[0].tolist()

def call(name,mode="disease",row=None,crop="auto",data=None,mime="image/jpeg",expected=200):
    row=row or samples["disease"][0]
    path=row["image_path"] if data is None else ""
    if data is None:
        data=Path(path).read_bytes()
        with Image.open(path) as im: mime=Image.MIME[im.format]
    if crop=="auto": crop=row["crop"]
    fields=dict(mode=mode,image_path=path,ground_truth=row["label"] if path else None,selected_crop=crop)
    boundary="AgriGuardBoundary93"
    body=b""
    for k,v in dict(mode=mode,crop=crop).items():
        if v is not None:
            body+=f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    if data is not False:
        body+=f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="scan.jpg"\r\nContent-Type: {mime}\r\n\r\n'.encode()+data+b"\r\n"
    body+=f"--{boundary}--\r\n".encode()
    req=Request(url+"/analyze",body,{"Content-Type":"multipart/form-data; boundary="+boundary})
    start=time.perf_counter()
    try:
        try: res=urlopen(req,timeout=45)
        except HTTPError as e: res=e
        with res: raw=res.read()
        fields.update(http_status=res.code,latency_ms=round(1000*(time.perf_counter()-start),2))
        assert res.code==expected,(res.code,raw[:120])
        d=json.loads(raw)
        if expected!=200:
            assert d["detail"]
        else:
            mode=mode or "disease"
            pred=d["crop"]+" - "+d["disease"]
            fields.update(predicted_label=pred,**{k:d[k] for k in ["confidence","global_prediction","global_confidence","status"]})
            assert d["is_mock"] is False and d["mode"]==mode and pred in labels[mode]
            assert d["status"] in ["ok","uncertain"] and isinstance(d["disclaimer"],str)
            for k in ["symptoms","advice"]:
                assert isinstance(d[k],list) and all(isinstance(x,str) for x in d[k])
            assert d["advice"] and all(type(d[k]) is float and 0<=d[k]<=1 for k in ["confidence","global_confidence"])
            assert d["global_prediction"] in labels[mode]
            if path:
                pr=predict(mode,path)
                g=np.argmax(pr)
                j=max((i for i,l in enumerate(labels[mode]) if not crop or l.split(" - ")[0].lower()==crop.lower()),key=pr.__getitem__)
                assert pred==labels[mode][j] and d["global_prediction"]==labels[mode][g],"label disagreement"
                assert abs(pr[j]-d["confidence"])<1e-4 and abs(pr[g]-d["global_confidence"])<1e-4,"score disagreement"
                if name=="low": assert max(pr)<.55
                if name.startswith("wrong"): assert g!=j
                if g!=j or pr[j]<.55: assert d["status"]=="uncertain"
                if name.startswith("sample"): fields["label_match"]=pred==row["label"]
            elif name in ("blank","non-agricultural"): assert d["status"]=="uncertain"
        check(name,True,**fields)
    except Exception as e: check(name,False,repr(e),**fields)

def picture(fmt,size=(256,256)):
    buf=io.BytesIO()
    Image.new("RGB",size,"gray").save(buf,fmt)
    return buf.getvalue()

def run():
    with patch.object(torch,"load",wraps=torch.load) as loads:
        for cycle in range(2):
            with server():
                with urlopen(url+"/health") as response:
                    h=json.load(response)
                check(f"health-{cycle}",h["status"]=="ok" and h["models_loaded"] and h["device"]==str(main.DEVICE),str(h),http_status=response.code)
                for mode,group in samples.items():
                    model=main.app.state.models[mode]
                    check(f"{mode}-startup-{cycle}",not model.training and main.app.state.labels[mode]==labels[mode] and
                          next(model.parameters()).device.type==main.DEVICE.type,"mapping/device/eval")
                    if cycle:
                        call("restart-"+mode,mode,group[0])
                        continue
                    for i,r in enumerate(group): call(f"sample-{mode}-{i}",mode,r)
                    r=group[0]
                    top=labels[mode][np.argmax(predict(mode,r["image_path"]))].split(" - ")[0]
                    call("wrong-"+mode,mode,r,"Maize" if top!="Maize" else "Rice")
                if not cycle:
                    call("low",row=low)
                    call("flutter-missing-mode",None)
                    call("missing-crop",crop=None)
                    call("case",crop="cOttOn")
                    call("unsupported",crop="Pear",expected=400)
                    call("unavailable","pest",crop="Wheat",expected=400)
                    call("invalid-mode","random",expected=400)
                    for name,data,status in [("empty",b"",400),("text",b"hello",400),("corrupt",b"\xff\xd8\xff",400),
                        ("bmp",picture("BMP"),415),("oversize",bytes(8388609),413),("missing",False,422),
                        ("dimensions",picture("PNG",(8200,128)),413),("blank",picture("JPEG"),200)]:
                        call(name,data=data,expected=status,mime="image/png" if name=="dimensions" else "image/jpeg")
                    icon=ROOT/"android/app/src/main/res/mipmap-xxxhdpi/ic_launcher.png"
                    call("non-agricultural",data=icon.read_bytes(),mime="image/png")
                    results[-1].update(image_path=str(icon),ground_truth="Android launcher icon")
                    for i in range(3): call(f"repeat-{i}")
                    with ThreadPoolExecutor(4) as pool:
                        jobs=[pool.submit(call,f"concurrent-{i}",k,samples[k][0]) for i,k in enumerate(list(paths)*3)]
                        for job in jobs: job.result()
                loaded=[Path(c.args[0]).resolve() for c in loads.call_args_list]
                check(f"loads-{cycle}",loaded==[ROOT/p for p in paths.values()]*(cycle+1),str(loaded))

if __name__=="__main__":
    run()
    (OUT/"results.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(len(results),sum(r["result"]=="FAIL" for r in results))
    failed=[r for r in results if r["result"]=="FAIL"]
    cases=[r for r in results if r["test_id"].startswith("sample-")]
    lines=["# AgriGuard backend inference verification", "",
        f"{len(results)} checks, {len(results)-len(failed)} passed, {len(failed)} failed. Device {main.DEVICE}.",
        "See results.json for paths, ground truth, raw scores, status codes, request timings and errors.",
        "Each sample is the first held-out manifest row for its label. Agreement measures this smoke sample only.",
        "The reference runs the checkpoints separately with the evaluation transforms. A label mismatch with the manifest is recorded independently of API correctness.",
        f"Mean loopback HTTP time for {len(cases)} sample requests including upload and decoding was {statistics.mean(r['latency_ms'] for r in cases):.2f} ms.",
        "", "## Coverage", "",
        "The suite checks Flutter multipart image and crop fields, omitted mode defaulting to disease, response types, crop case, missing crop, invalid mode and unsupported crop combinations.",
        "It exercises empty, missing, corrupt, disguised, unsupported and oversized files, low scores, a blank image and the Android launcher icon.",
        "Wrong crop tests compare the selected class probability with the original full softmax. A disagreement requires uncertain status.",
        "Two Uvicorn start/stop cycles check one real load per checkpoint per lifespan, evaluation mode, mapping order, health, repeated calls and six concurrent requests.",
        "Transparency and low detail are heuristics. Ordinary unrelated photos may still score highly. A wrong crop may coincide with a model error.",
        "Known weaknesses include external Maydis and rice bacterial blight, absent Cotton validation and very small pest classes. CUDA requires a separate run on compatible hardware.",
        "", "## Results", ""]
    for mode in paths:
        group=[r for r in cases if r["mode"]==mode]
        lines.append(f"- {mode.title()} label agreement {sum(bool(r.get('label_match')) for r in group)}/{len(group)}")
    lines+=["","|Check|Manifest label or input|Prediction|Status|HTTP|Result|","|---|---|---|---|---|---|"]
    for r in results:
        lines.append("|"+"|".join(str(r.get(k) or "-") for k in ["test_id","ground_truth","predicted_label","status","http_status","result"])+"|")
    lines.extend(r["test_id"]+" "+r["failure_reason"] for r in failed)
    (OUT/"BACKEND_INFERENCE_TEST_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    sys.exit(bool(failed))
