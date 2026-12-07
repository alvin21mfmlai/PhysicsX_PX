from contextlib import asynccontextmanager                  # start-up and shut-down hook
from datetime import datetime, timedelta                    # timestamps and steps
from typing import Literal                                  # fixed sets of allowed values
import math                                                 # sine for the toy daily profile
import uuid                                                 # run ids
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request  # FastAPI building blocks
from pydantic import BaseModel, Field, model_validator      # data contracts

# ---------- 1. Data contracts: what may come in and what goes out ----------
class Reading(BaseModel):                                   # one reading from one sensor
    timestamp: datetime                                     # when it was measured
    value: float = Field(allow_inf_nan=False)               # NaN or infinity is refused

class TelemetryBatch(BaseModel):                            # a batch from one sensor
    sensor_id: str                                          # must be mapped for this utility
    unit: Literal["m", "m3/h", "l/s"]                       # units are stated, never assumed
    readings: list[Reading] = Field(min_length=4)           # at least one hour of data

    @model_validator(mode="after")                          # a check across the whole batch
    def on_the_grid(self):                                  # readings must be 15 minutes apart
        times = [r.timestamp for r in self.readings]        # timestamps in order
        for earlier, later in zip(times, times[1:]):        # each neighbouring pair
            if later - earlier != timedelta(minutes=15):    # gap, duplicate or stray reading
                raise ValueError("off the 15-min grid")     # FastAPI answers 422
        return self                                         # the batch is valid

class ForecastRequest(BaseModel):                           # what the caller wants forecast
    start: datetime                                         # first timestamp of the forecast
    hours: int = Field(default=24, ge=1, le=48)             # horizon, 1 to 48 hours

class ForecastPoint(BaseModel):                             # one expected value
    timestamp: datetime                                     # when
    expected: float                                         # what the model expects

class ForecastResponse(BaseModel):                          # what we send back
    sensor_id: str                                          # which sensor
    model_version: str                                      # which model produced it
    points: list[ForecastPoint]                             # the forecast itself

class AnalysisRequest(BaseModel):                           # start an analysis run
    zone_id: str                                            # the supply zone
    window_start: datetime                                  # start of the analysis window
    window_hours: Literal[1, 3, 6, 12, 24]                  # the cadences ALF supports

class Outcome(BaseModel):                                   # what the crew found
    finding: Literal["leak", "operational", "sensor_issue", "unresolved"]  # the four outcomes
    note: str = ""                                          # free text from the crew

# ---------- 2. Stand-ins for the model registry and the run table ----------
class DailyProfile:                                         # stands in for a trained per-sensor model
    def __init__(self, mean, amplitude, version):           # its learned parameters
        self.mean, self.amplitude, self.version = mean, amplitude, version  # keep them

    def predict(self, start, steps):                        # expected values every 15 minutes
        out_lst = []                                        # results
        for i in range(steps):                              # one step at a time
            ts = start + timedelta(minutes=15 * i)          # this step's timestamp
            hour = ts.hour + ts.minute / 60                 # time of day
            out_lst.append((ts, self.mean + self.amplitude * math.sin(2 * math.pi * hour / 24)))  # profile
        return out_lst                                      # list of (time, value)

CATALOGUE = {                                               # registry index: (utility, sensor) -> model
    ("pub", "P01"): {"mean": 30.0, "amplitude": 3.0, "version": "ekfdbn-P01-v7"},  # PUB pressure logger
    ("pub", "F02"): {"mean": 410.0, "amplitude": 90.0, "version": "ekfdbn-F02-v3"},  # PUB flow meter
    ("nl", "P77"): {"mean": 25.0, "amplitude": 2.0, "version": "lstm-P77-v2"},  # another utility's sensor
}                                                           # end of the index

class ModelStore:                                           # loads models on first use and keeps them
    def __init__(self, catalogue):                          # built once, in the lifespan
        self.catalogue, self.cache = catalogue, {}          # registry index, and loaded models

    def get(self, tenant, sensor_id):                       # the model for one sensor of one utility
        key = (tenant, sensor_id)                           # models belong to a utility
        if key not in self.catalogue:                       # not mapped for this utility
            return None                                     # the caller turns this into 404
        if key not in self.cache:                           # first request for this sensor
            self.cache[key] = DailyProfile(**self.catalogue[key])  # "load" it
        return self.cache[key]                              # loaded model

class RunStore:                                             # stands in for the durable run table SAGA reads
    def __init__(self):                                     # empty at start
        self.runs, self.by_key = {}, {}                     # runs by id, and ids by idempotency key

    def admit(self, tenant, body, key):                     # create a run, once per key
        if (tenant, key) in self.by_key:                    # a retry of a request we already took
            return self.by_key[(tenant, key)]               # same run id, no second run
        run_id = "RUN-" + uuid.uuid4().hex[:8]              # new run id
        self.runs[run_id] = {"tenant": tenant, "zone": body.zone_id, "status": "admitted"}  # the record
        self.by_key[(tenant, key)] = run_id                 # remember the key
        return run_id                                       # hand back the ticket

# ---------- 3. Lifespan: build the shared objects once, before any request ----------
@asynccontextmanager                                        # makes the function a context manager
async def lifespan(app: FastAPI):                           # runs at start-up and shut-down
    app.state.models = ModelStore(CATALOGUE)                # the model store
    app.state.runs = RunStore()                             # the run table
    app.state.outcomes = {}                                 # field outcomes by event id
    yield                                                   # the app serves requests here
    app.state.models.cache.clear()                          # release models at shut-down

# ---------- 4. Dependencies: small functions FastAPI runs before an endpoint ----------
TOKENS = {"token-pub": "pub", "token-nl": "nl"}             # stand-in for real token checking

def get_tenant(authorization: str = Header()) -> str:       # the utility comes from the token
    token = authorization.removeprefix("Bearer ")           # strip the scheme
    if token not in TOKENS:                                 # unknown caller
        raise HTTPException(status_code=401, detail="unknown token")  # not authenticated
    return TOKENS[token]                                    # e.g. "pub"

def get_models(request: Request) -> ModelStore:             # hand the endpoint the model store
    return request.app.state.models                         # built in the lifespan

def get_runs(request: Request) -> RunStore:                 # hand the endpoint the run table
    return request.app.state.runs                           # built in the lifespan

# ---------- 5. Routers: one per part of the ML pipeline ----------
telemetry = APIRouter(prefix="/v1/zones", tags=["telemetry"])  # data in
forecasts = APIRouter(prefix="/v1/sensors", tags=["forecasts"])  # inference
analyses = APIRouter(prefix="/v1/analyses", tags=["analyses"])  # orchestration
events = APIRouter(prefix="/v1/events", tags=["events"])    # ground truth

@telemetry.post("/{zone_id}/telemetry", status_code=202)    # accepted for processing
def ingest(zone_id: str, batch: TelemetryBatch, tenant: str = Depends(get_tenant),  # path, body, tenant
           models: ModelStore = Depends(get_models)):       # body already validated here
    if models.get(tenant, batch.sensor_id) is None:         # sensor not mapped to the hydraulic model
        raise HTTPException(status_code=422, detail="sensor not mapped")  # refuse it: avoids a false alarm
    return {"zone_id": zone_id, "accepted": len(batch.readings)}  # how many readings we took

@forecasts.post("/{sensor_id}/forecast", response_model=ForecastResponse)  # response is checked too
def forecast(sensor_id: str, body: ForecastRequest, tenant: str = Depends(get_tenant),  # inputs
             models: ModelStore = Depends(get_models)):     # plain def: CPU work runs in the thread pool
    model = models.get(tenant, sensor_id)                   # this utility's model for this sensor
    if model is None:                                       # unknown here (or another utility's sensor)
        raise HTTPException(status_code=404, detail="sensor not found")  # same answer either way
    pts = model.predict(body.start, body.hours * 4)         # 4 points per hour
    return {"sensor_id": sensor_id, "model_version": model.version,  # version travels with every result
            "points": [{"timestamp": ts, "expected": round(v, 3)} for ts, v in pts]}  # the points

@analyses.post("", status_code=202)                         # 202: accepted, not finished
def start_analysis(body: AnalysisRequest, idempotency_key: str = Header(),  # body + retry key header
                   tenant: str = Depends(get_tenant), runs: RunStore = Depends(get_runs)):  # injected
    run_id = runs.admit(tenant, body, idempotency_key)      # same key, same run
    return {"run_id": run_id, "status": runs.runs[run_id]["status"]}  # the caller polls the run

@analyses.get("/{run_id}")                                  # read the run's state
def get_analysis(run_id: str, tenant: str = Depends(get_tenant),   # run id from the path, tenant injected
                 runs: RunStore = Depends(get_runs)):             # the run table, injected
    run = runs.runs.get(run_id)                             # look it up
    if run is None or run["tenant"] != tenant:              # missing, or another utility's run
        raise HTTPException(status_code=404, detail="run not found")  # never leak another tenant's data
    return {"run_id": run_id, "status": run["status"]}      # state from the record, not a guess

@events.post("/{event_id}/outcome", status_code=201)        # record what the crew found
def record_outcome(event_id: str, body: Outcome, request: Request,  # event id, outcome body, app access
                   tenant: str = Depends(get_tenant)):              # tenant from the token
    request.app.state.outcomes[(tenant, event_id)] = body.model_dump()  # keep it, unresolved ones too
    return {"event_id": event_id, "finding": body.finding}  # confirm

app = FastAPI(title="ALF-style API (runnable sketch)", lifespan=lifespan)  # the application
for r in (telemetry, forecasts, analyses, events):          # attach every router
    app.include_router(r)                                   # routes now live on the app

@app.get("/health")                                         # liveness: the process is alive
def health():                                               # no dependencies: always cheap
    return {"status": "ok"}                                 # cheap, no dependencies

@app.get("/ready")                                          # readiness: safe to send traffic
def ready(request: Request):                                # reads the app's state
    return {"ready": hasattr(request.app.state, "models")}  # true once the lifespan has run
