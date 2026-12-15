"""Installation IDs partition records. They are not authentication credentials."""
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from pydantic import BaseModel, Field, StrictBool
import json
import os
from pathlib import Path
import sqlite3
from uuid import UUID, uuid4
from fastapi import APIRouter, Header, HTTPException

router = APIRouter(prefix="/scans")
path = Path(os.getenv("AGRIGUARD_DB", Path(__file__).with_name("scans.sqlite3")))

@contextmanager
def database():
    db = sqlite3.connect(path, timeout=10)
    db.execute('PRAGMA foreign_keys=ON')
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()

def init():
    path.parent.mkdir(parents=True, exist_ok=True)
    with database() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS scans(
          id TEXT PRIMARY KEY, installation TEXT NOT NULL, request_id TEXT NOT NULL,
          created TEXT NOT NULL, crop TEXT NOT NULL, mode TEXT NOT NULL,
          label TEXT NOT NULL, confidence REAL NOT NULL, health TEXT, status TEXT NOT NULL,
          advice TEXT NOT NULL, UNIQUE(installation,request_id))""")
        db.execute("CREATE INDEX IF NOT EXISTS recent ON scans(installation,created DESC)")

        db.execute("""CREATE TABLE IF NOT EXISTS profiles(
          installation TEXT PRIMARY KEY, nickname TEXT NOT NULL,
          area TEXT NOT NULL, sharing INTEGER NOT NULL)""")
        db.execute("""CREATE TABLE IF NOT EXISTS contributions(
          scan TEXT PRIMARY KEY REFERENCES scans(id) ON DELETE CASCADE,
          area TEXT NOT NULL, fingerprint TEXT NOT NULL)""")
        db.execute("CREATE UNIQUE INDEX IF NOT EXISTS unique_upload ON contributions(area,fingerprint)")

def save(owner, request, result, fingerprint=None):
    health = None
    if result["mode"] == "disease":
        health = "Uncertain" if result["status"]=="uncertain" else (
            "Appears healthy" if result["disease"]=="Healthy" else "Possible disease")
    with database() as db:
        inserted = db.execute("""INSERT INTO scans
          (id,installation,request_id,created,crop,mode,label,confidence,health,status,advice)
          VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(installation,request_id) DO NOTHING""",
          (str(uuid4()),str(owner),str(request),datetime.now(timezone.utc).isoformat(),
           result["crop"],result["mode"],result["disease"],result["confidence"],health,
           result["status"],json.dumps(result["advice"])))
        row=db.execute("SELECT * FROM scans WHERE installation=? AND request_id=?",
                       (str(owner),str(request))).fetchone()
        if (row["crop"],row["mode"],row["label"],row["confidence"]) != (
            result["crop"],result["mode"],result["disease"],result["confidence"]):
            raise HTTPException(409,"Scan request ID already used.")
        if inserted.rowcount and fingerprint and row["status"] == "ok" and row["label"] != "Healthy":
            db.execute("DELETE FROM contributions WHERE scan IN (SELECT id FROM scans WHERE created<?)",
                       ((datetime.now(timezone.utc)-timedelta(days=DAYS)).isoformat(),))
            db.execute("""INSERT OR IGNORE INTO contributions(scan,area,fingerprint)
                SELECT ?,area,? FROM profiles WHERE installation=? AND sharing=1 AND area<>''""",
                (row["id"], fingerprint, str(owner)))
        return row["id"]

where = " WHERE installation=? AND (? IS NULL OR crop=?) AND (? IS NULL OR mode=?)"

@router.get("")
def history(x_installation_id: UUID=Header(), crop: str|None=None, mode: str|None=None):
    with database() as db:
        return [dict(r) for r in db.execute(
            "SELECT id,created,crop,mode,label,confidence,status FROM scans"+where+" ORDER BY created DESC,id",
            (str(x_installation_id),crop,crop,mode,mode))]

@router.get("/summary")
def summary(x_installation_id: UUID=Header(), crop: str|None=None, mode: str|None=None):
    with database() as db:
        return dict(db.execute("""SELECT count(*) total,
            count(CASE WHEN mode='disease' THEN 1 END) disease,
            count(CASE WHEN mode='pest' THEN 1 END) pest,
            count(CASE WHEN health='Appears healthy' THEN 1 END) healthy,
            count(CASE WHEN status='uncertain' THEN 1 END) uncertain FROM scans"""+where,
            (str(x_installation_id),crop,crop,mode,mode)).fetchone())

@router.get("/{scan_id}")
def detail(scan_id: UUID,x_installation_id: UUID=Header()):
    with database() as db:
        r=db.execute("""SELECT id,created,crop,mode,label,confidence,status,health,advice
          FROM scans WHERE installation=? AND id=?""",(str(x_installation_id),str(scan_id))).fetchone()
        if not r:
            raise HTTPException(404,"Scan unavailable")
        return dict(r) | {"advice":json.loads(r["advice"])}

@router.delete("/{scan_id}", status_code=204)
def delete(scan_id: UUID,x_installation_id: UUID=Header()):
    with database() as db:
        if not db.execute("DELETE FROM scans WHERE installation=? AND id=?",
                          (str(x_installation_id),str(scan_id))).rowcount:
            raise HTTPException(404,"Scan unavailable")


MIN_REPORTERS = max(3, int(os.getenv("AGRIGUARD_MIN_REPORTERS", "3")))
DAYS = max(1, min(30, int(os.getenv("AGRIGUARD_ALERT_DAYS", "7"))))

class Profile(BaseModel):
    nickname: str = Field(default="", max_length=30)
    area: str = Field(default="", pattern=r"^([1-9][0-9]{2})?$")
    sharing: StrictBool = False

community = APIRouter()

@community.get("/profile")
def profile(x_installation_id: UUID=Header()):
    with database() as db:
        row = db.execute("SELECT nickname,area,sharing FROM profiles WHERE installation=?",
                         (str(x_installation_id),)).fetchone()
        return dict(row) | {"sharing": bool(row["sharing"])} if row else Profile()

@community.put("/profile")
def update(profile: Profile, x_installation_id: UUID=Header()):
    if profile.sharing and not profile.area:
        raise HTTPException(400,"Choose a postal region before sharing.")
    owner = str(x_installation_id)
    with database() as db:
        db.execute("""INSERT INTO profiles VALUES(?,?,?,?)
          ON CONFLICT(installation) DO UPDATE SET nickname=excluded.nickname,
          area=excluded.area,sharing=excluded.sharing""",
          (owner,profile.nickname.strip(),profile.area,profile.sharing))
        db.execute("""DELETE FROM contributions WHERE scan IN
           (SELECT id FROM scans WHERE installation=?) AND (area<>? OR ?=0)""",
           (owner,profile.area,profile.sharing))
    return {"saved":True}

@community.get("/alerts")
def alerts(x_installation_id: UUID=Header()):
    cutoff=(datetime.now(timezone.utc)-timedelta(days=DAYS)).isoformat()
    with database() as db:
        db.execute("BEGIN")
        region=db.execute("SELECT area FROM profiles WHERE installation=?",
                          (str(x_installation_id),)).fetchone()
        area=region["area"] if region else ""
        rows=db.execute("""SELECT s.crop,s.mode,s.label FROM contributions c
            JOIN scans s ON c.scan=s.id
            WHERE c.area=? AND s.created>=?
            GROUP BY s.crop,s.mode,s.label
            HAVING COUNT(DISTINCT s.installation)>=? AND COUNT(DISTINCT c.fingerprint)>=?
            ORDER BY s.crop,s.mode,s.label""",(area,cutoff,MIN_REPORTERS,MIN_REPORTERS))
        return {"area":area,"days":DAYS,"minimum":MIN_REPORTERS,"alerts":[dict(r) for r in rows]}
