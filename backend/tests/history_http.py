"""Real loopback history tests with disposable SQLite storage."""
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from uuid import uuid4
from urllib.request import Request,urlopen
from urllib.error import HTTPError
import integration as api

a,b=str(uuid4()),str(uuid4())
def request(path="",owner=a,method="GET",status=200):
    req=Request(api.url+"/scans"+path,headers={"X-Installation-ID":owner},method=method)
    try:
        res=urlopen(req)
    except HTTPError as e:
        res=e
    with res:
        assert res.code==status,res.code
        return json.load(res) if status==200 else None

def submit(mode,key):
    row=api.samples[mode][2 if mode=="pest" else 20]
    body=b""
    for k,v in dict(mode=mode,crop=row["crop"],request_id=key).items():
        body+=f'--xyz123\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    body+=b'--xyz123\r\nContent-Disposition: form-data; name="image"; filename="photo.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'+Path(row["image_path"]).read_bytes()+b'\r\n--xyz123--\r\n'
    with urlopen(Request(api.url+"/analyze",body,{"X-Installation-ID":a,"Content-Type":"multipart/form-data; boundary=xyz123"})) as res:
        return json.load(res)["scan_id"]

with TemporaryDirectory() as folder:
    api.main.history.path=Path(folder)/"test.sqlite3"
    with api.server():
        key=str(uuid4())
        scan=submit("disease",key)
        assert submit("disease",key)==scan
        pest=submit("pest",str(uuid4()))
        assert request(owner=b)==[]
        request("/"+scan,b,status=404)
        request("/"+scan,b,"DELETE",404)
        assert request("/summary",b)["total"]==0
    with api.server():
        assert len(request())==2
        stats=request("/summary")
        assert stats["total"]==2 and stats["disease"]==stats["pest"]==1
        assert request("?crop=Rice&mode=pest")[0]["id"]==pest
        assert request("/summary?mode=disease&crop=Rice")["total"]==0
        assert request("/"+scan)["advice"]
        request("/"+scan,method="DELETE",status=204)
        request("/"+scan,status=404)
        assert request("/summary")["total"]==1
        print("History checks passed")
