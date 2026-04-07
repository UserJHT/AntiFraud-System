from fastapi import FastAPI, UploadFile, File, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from .detect import detect_url_risk
from ..sms.detect import detect_sms_risk
from ..audio.detect import detect_audio_risk
from .history_store import init_history_db, save_history_record, list_history_records
from pathlib import Path
import shutil
import tempfile
import os

app = FastAPI()

static_dir = Path(__file__).parent / 'static'
static_dir.mkdir(exist_ok=True)
app.mount("/demo", StaticFiles(directory=str(static_dir), html=True), name="static")
history_db_path = Path(__file__).resolve().parents[2] / "data" / "app" / "history.db"
init_history_db(history_db_path)


@app.get("/favicon.ico")
def favicon():
    return RedirectResponse(url="/demo/icon.svg", status_code=307)

class UrlDetectRequest(BaseModel):
    url: str

class SmsDetectRequest(BaseModel):
    text: str


class FuseDetectRequest(BaseModel):
    url: str | None = None
    text: str | None = None


class HistorySaveRequest(BaseModel):
    mode: str
    input_text: str = ""
    probability: float
    risk_level: str
    evidences: list = []


@app.post('/detect')
def detect_legacy(req: UrlDetectRequest):
    return detect_url_risk(req.url)

@app.post('/detect/url')
def detect_url(req: UrlDetectRequest):
    return detect_url_risk(req.url)

@app.post('/detect/sms')
def detect_sms(req: SmsDetectRequest):
    return detect_sms_risk(req.text)


@app.post('/detect/audio')
async def detect_audio(file: UploadFile = File(...)):
    # Create a temporary file to save the uploaded audio
    suffix = os.path.splitext(file.filename)[1] if file.filename else ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    
    try:
        # Run detection
        result = detect_audio_risk(tmp_path)
    except Exception as e:
        result = {'error': str(e)}
    finally:
        # Clean up
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
            
    return result


@app.post('/detect/fuse')
def detect_fuse(req: FuseDetectRequest):
    probs = []
    evidences = []
    levels = []
    if req.url:
        u = detect_url_risk(req.url)
        probs.append(u['probability'])
        evidences.extend(u.get('evidences', []))
        levels.append(u.get('risk_level', 'Low'))
    if req.text:
        s = detect_sms_risk(req.text)
        probs.append(s['probability'])
        evidences.extend(s.get('evidences', []))
        levels.append(s.get('risk_level', 'Low'))

    prob = max(probs) if probs else 0.0
    _level_order = {'Low': 0, 'Medium': 1, 'High': 2}
    level = max(levels, key=lambda l: _level_order.get(l, 0)) if levels else 'Low'
    return {'probability': prob, 'risk_level': level, 'evidences': evidences[:10]}


@app.post('/history/save')
def save_history(req: HistorySaveRequest):
    record_id = save_history_record(
        db_path=history_db_path,
        mode=req.mode.lower(),
        input_text=req.input_text[:2000],
        probability=float(req.probability),
        risk_level=req.risk_level,
        evidences=req.evidences[:20] if isinstance(req.evidences, list) else [],
    )
    return {"ok": True, "id": record_id}


@app.get('/history')
def get_history(limit: int = Query(default=20, ge=1, le=100), mode: str | None = None):
    records = list_history_records(history_db_path, limit=limit, mode=mode.lower() if mode else None)
    return {"items": records}
