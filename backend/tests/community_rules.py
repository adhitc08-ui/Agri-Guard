"""Exercise community rules in a disposable database."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from backend import history as h

def run():
    h.init()
    a,b,c,d=[uuid4() for _ in range(4)]
    def set_profile(owner,region="560",share=True):
        h.update(h.Profile(area=region,nickname="Private",sharing=share),owner)
    def scan(owner,key,mode="pest",label="Leaf Folder",status="ok"):
        return h.save(owner,uuid4(),dict(mode=mode,crop="Rice",disease=label,
            confidence=.94,status=status,advice=["Review"]),key)
    def feed():
        return h.alerts(a)["alerts"]
    set_profile(a,share=False)
    scan(a,"before")
    for owner in [a,b,c]:set_profile(owner)
    set_profile(d,"110")
    scan(b,"b")
    scan(c,"c")
    scan(c,"another")
    scan(a,"b")
    scan(a,"low",status="uncertain")
    scan(d,"d")
    assert not feed()
    for owner in (a,b,c):scan(owner,str(owner),"disease","Healthy")
    assert not feed()
    first=scan(a,"a")
    h.init()
    assert feed()==[dict(crop="Rice",label="Leaf Folder",mode="pest")]
    assert not h.alerts(d)["alerts"]
    h.delete(first,a)
    assert not feed()
    scan(a,"new")
    set_profile(a,share=False)
    assert not feed() and h.history(a,None,None)
    set_profile(a)
    assert not feed()
    scan(a,"again")
    assert feed()
    set_profile(a,"110")
    assert not h.alerts(b)["alerts"]
    with h.database() as db:
        db.execute("UPDATE scans SET created='2000-01-01'")
    scan(d,"new")
    assert not feed()
    print("Community rules passed")

if __name__=="__main__":
    with TemporaryDirectory() as folder:
        h.path=Path(folder)/"alerts.sqlite3"
        h.MIN_REPORTERS=3
        run()
