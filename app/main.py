
import os
from typing import Optional, Dict, Any
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from app.engine import SpendItRightEngine

app = FastAPI(title="Spend It Right — AI Creator Campaign Co-Pilot (MedMxLabs)")
engine = SpendItRightEngine()

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class PlanRequest(BaseModel):
    goal: str


class PushbackRequest(BaseModel):
    message: str
    spec: Dict[str, Any]
    plan: Dict[str, Any]


class SensitivityRequest(BaseModel):
    spec: Dict[str, Any]
    uncertainty_aversion: float = 0.35
    prediction_shock_id: Optional[str] = None
    prediction_shock_mult: float = 1.0


@app.get("/", response_class=HTMLResponse)
def root():
    with open(os.path.join(STATIC_DIR, "index.html"), "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/healthz")
def healthz():
    return {"status": "ok", "creators": len(engine.creators), "as_of": "2019-01-01"}


@app.post("/api/plan")
def create_plan(req: PlanRequest):
    spec = engine.infer_goal(req.goal)
    plan = engine.build_plan(spec)
    return JSONResponse(content=plan)


@app.post("/api/pushback")
def pushback(req: PushbackRequest):
    res = engine.handle_pushback(req.message, req.spec, req.plan)
    return JSONResponse(content=res)


@app.post("/api/sensitivity")
def sensitivity(req: SensitivityRequest):
    spec = dict(req.spec)
    spec["uncertainty_aversion"] = float(req.uncertainty_aversion)
    spec["prediction_shock_id"] = req.prediction_shock_id
    spec["prediction_shock_mult"] = float(req.prediction_shock_mult)
    plan = engine.build_plan(spec)
    return JSONResponse(content=plan)


@app.get("/api/evaluation")
def get_evaluation():
    return JSONResponse(content={"eval": engine.eval_metrics, "trends": engine.trends})
