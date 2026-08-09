from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Dict, Any

app = FastAPI(title="VOD Recs Engine", version="4.0")
_pipeline = None
def set_pipeline(p): global _pipeline; _pipeline = p

class RecReq(BaseModel): user_id: str; context: Dict[str, Any] = {}
class ABRReq(BaseModel): throughput_mbps: float; buffer_sec: float

@app.get("/", response_class=HTMLResponse)
def home():
    return r"""<!DOCTYPE html><html><head><title>VOD AI Engine v4.0</title><style>body{font-family:sans-serif;background:#141414;color:#fff;padding:24px}.c{max-width:1200px;margin:auto}.ctl{background:#222;padding:16px;border-radius:6px;margin-bottom:16px;display:flex;gap:12px;align-items:center}input,button{padding:8px;border:none;border-radius:4px}input{background:#333;color:#fff;width:120px}button{background:#e50914;color:#fff;cursor:pointer;font-weight:bold}</style></head><body><div class="c"><h1 style="color:#e50914">🎬 VOD AI Engine v4.0</h1><p style="color:#aaa">Leakage-Free Point-in-Time Training · Evaluation Metrics · Faiss ANN</p><div class="ctl"><label>User:</label><input type="text" id="uid" value="usr_0000"><label>Device:</label><select id="dev" style="background:#333;color:#fff;padding:8px"><option>TV</option><option>MOBILE</option><option selected>WEB</option></select><button onclick="getRecs()">Get Recs</button></div><div id="status" style="color:#aaa;margin-bottom:20px"></div><div id="res"></div></div><script>async function getRecs(){const u=document.getElementById('uid').value,d=document.getElementById('dev').value;document.getElementById('status').innerText='Fetching...';const r=await fetch('/v1/recs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({user_id:u,context:{device:d,hour:20}})});const data=await r.json();let h='<div style="background:#222;padding:16px;border-radius:6px"><b>Top 10 Recommendations:</b><br>'+data.recs.map(i=>`<span style="display:inline-block;background:#444;padding:8px;margin:4px;border-radius:4px">${i}</span>`).join('')+'</div>';document.getElementById('res').innerHTML=h;document.getElementById('status').innerText='Done.'}</script></body></html>"""

@app.post("/v1/recs")
def recs(req: RecReq):
    items = _pipeline.get_recs(req.user_id, req.context, k=10)
    return {"user_id": req.user_id, "recs": items}

@app.post("/v1/abr")
def abr(req: ABRReq): return _pipeline.recommend_abr(req.throughput_mbps, req.buffer_sec)
