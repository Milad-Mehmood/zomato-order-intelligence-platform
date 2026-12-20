"""Run from the project root with uvicorn app.main:app."""
from contextlib import asynccontextmanager
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from threading import Lock
from time import perf_counter
from starlette.concurrency import run_in_threadpool
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from mlops.monitoring import Metrics
from src.features import RAW_FEATURES, build_features


class Order(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    restaurant_id: int = Field(gt=0)
    order_ts: datetime
    city: Literal['Bengaluru', 'Mumbai', 'Hyderabad', 'Pune', 'Delhi']
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    rider_load: int = Field(ge=0)
    weather: Literal['clear', 'rain', 'heavy_rain']
    payment_mode: Literal['upi', 'cod', 'card', 'wallet']
    promo_used: Literal[0, 1]

    def frame(self):
        return pd.DataFrame([self.model_dump(mode='json')], columns=RAW_FEATURES)


class Question(BaseModel):
    require_confirmation: bool = False
    question: str = Field(min_length=1, max_length=1500)


@asynccontextmanager
async def lifespan(app):
    state = app.state
    state.metrics = Metrics()
    state.support_lock = Lock()
    state.eta_confidence = json.loads(Path("models/eta_confidence.json").read_text())["within_10_min"]
    state.models = {}
    state.info = {}
    config = Path('models/cancel_threshold.json')
    state.threshold = json.loads(config.read_text())['threshold']
    for name, path in [('eta', 'eta'), ('cancel-risk', 'cancel')]:
        file = Path(f'models/{path}_pipeline.joblib')
        pipeline = joblib.load(file)
        assert pipeline.steps[0][1].func is build_features
        state.models[name] = pipeline
        digest = sha256(file.read_bytes())
        if name == 'cancel-risk':
            digest.update(config.read_bytes())
        state.info[name] = dict(model=type(pipeline.steps[-1][1]).__name__,
                                version=digest.hexdigest()[:12], features=RAW_FEATURES,
                                model_features=pipeline[1].get_feature_names_out().tolist())
    yield


app = FastAPI(lifespan=lifespan)


@app.middleware('http')
async def measure(request: Request, call_next):
    path = request.url.path
    if path not in ('/predict/eta', '/predict/cancel-risk', '/support/ask'):
        return await call_next(request)
    start = perf_counter()
    failed = True
    try:
        response = await call_next(request)
        failed = response.status_code >= 400
        return response
    finally:
        version = app.state.info.get(path.split('/')[-1], {}).get('version', 'support-v2')
        # Keep disk I/O and the metrics lock off the event loop.
        elapsed = (perf_counter() - start) * 1000
        await run_in_threadpool(
            app.state.metrics.record, path, version,
            getattr(request.state, 'prediction', None),
            getattr(request.state, 'confidence', None), elapsed, failed,
        )


@app.get('/')
def welcome():
    return {'message': 'Welcome to Order Intelligence'}


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.get('/info')
def info():
    return app.state.info


@app.post('/predict/eta')
def eta(order: Order, request: Request):
    value = float(app.state.models['eta'].predict(order.frame())[0])
    request.state.prediction = value
    # Empirical probability of being within ten minutes, estimated on validation.
    request.state.confidence = app.state.eta_confidence
    return dict(eta_minutes=value, model_version=app.state.info['eta']['version'])


@app.post('/predict/cancel-risk')
def risk(order: Order, request: Request):
    p = float(app.state.models['cancel-risk'].predict_proba(order.frame())[0, 1])
    flag = int(p >= app.state.threshold)
    request.state.prediction = dict(probability=p, flag=flag)
    request.state.confidence = p if flag else 1-p
    return dict(cancel_probability=p, flag=flag, threshold=app.state.threshold,
                model_version=app.state.info['cancel-risk']['version'])


@app.post('/support/ask')
def ask(query: Question, request: Request):
    from app.support import answer
    # Bound CPU and memory use during local language model generation.
    with app.state.support_lock:
        response = answer(query.question)
    if query.require_confirmation and response['sources']:
        from app.support import REFUSAL, REVIEWER
        # Strict mode requires agreement with the original neural result.
        decision, _, reason = REVIEWER.assess(query.question, response['guardrails']['neural_top'])
        response['guardrails']['policy_review'] = reason
        if decision == 'review':
            response.update(answer=REFUSAL, refused=True, sources=[])
    request.state.prediction = 'refused'  if response['refused'] else 'answered'
    return response
