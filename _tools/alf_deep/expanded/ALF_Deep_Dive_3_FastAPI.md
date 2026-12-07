# ALF deep dive 3: FastAPI, the components and the engineering

*Part 3 of 4. Same tags: 📄 published, ✅ confirmed by me, 🛠️ my design or teaching example, ✏️ check before saying it.*

**One honesty point first.** Our papers say ALF's forecasting framework runs its statistical, ML and deep-learning
applications in separate containers reached through **REST APIs** 📄. They don't name the web framework.

✏️ If ALF's services are built with FastAPI, I say so plainly. If they're built with something else, I say: *"The
published design is containers behind REST APIs; here's how I'd build that interface in FastAPI."*

Everything below is a working FastAPI design for ALF's needs, tested end to end.

## 1. Where an API sits in ALF

ALF is batch-first. Runs are scheduled per zone every 1–3 hours, so most API calls do one of five things:

- move data in;
- start work;
- report the state of that work;
- serve results that already exist;
- record what the field crew found.

Only a few calls compute on demand, such as a forecast for one sensor.

```text
scheduler ───┐                                      ┌──► SAGA orchestrator ──► workers
operator UI ─┼──► FastAPI service ──► admit run ────┘          (clean · forecast · events · localise)
engineer ────┘        │
                      ├──► model services, one per family (REST containers) 📄
                      └──► results: forecasts · events · evidence · model health · field outcomes
```

**Analogy:** the API is a laboratory's reception desk. It checks your sample is labelled properly, gives you a
ticket, and tells you the status when you come back. It doesn't run the tests itself.

## 2. FastAPI's components, and the ALF problem each one solves

| FastAPI component | What it is, in plain words | The ALF need it serves |
|---|---|---|
| `FastAPI()` app and `APIRouter` | The application, split into groups of routes | One router per pipeline step: telemetry, forecasts, analyses, events |
| Pydantic models | Classes that describe valid data, checked automatically | Data contracts: units stated, readings on the 15-minute grid, no NaN, only the four outcome types |
| `Field(...)` and validators | Rules on single fields and across a whole object | `allow_inf_nan=False`, horizon 1–48 h, a cross-reading grid check |
| Path, query and header parameters | Inputs from the URL and the headers | `/sensors/{sensor_id}`, and an `Idempotency-Key` header for safe retries |
| `Depends()` | Small functions FastAPI runs before the endpoint, injecting what it needs | The utility (tenant) from the token; the model store; the run store |
| Lifespan | Code that runs once at start-up and once at shut-down | Build the model store and caches before any request arrives |
| `def` vs `async def` | Plain `def` endpoints run in a thread pool; `async def` runs on the event loop | Forecasting is CPU work → `def`. Calling model containers over HTTP is waiting → `async def` with an async client |
| `BackgroundTasks` | Small jobs run after the response, in the same process | Notifications only. Heavy work goes to a real queue: in ALF, the SAGA workers |
| `response_model` | Validates and filters what goes out | Every forecast carries its model version; internal fields never leak |
| `HTTPException`, status codes | Honest errors | 401 unknown caller, 404 unknown or other-tenant sensor, 422 bad data, 202 accepted |
| Middleware | Code wrapped around every request | Request IDs, timing, CORS, metrics |
| OpenAPI at `/docs` | Interactive documentation generated from the code | The contract the UI team and the utilities' integrators work from |
| Settings (`pydantic-settings`) | Typed configuration from environment variables | DEV, QA and PRODUCTION use the same image with different settings |
| `TestClient` | Calls the app in tests without a server | `with TestClient(app)` runs the lifespan, so tests see loaded models |
| Uvicorn (`fastapi run`) | The server process that runs the app | One process per container on Kubernetes; replicas handle scale |

Three of these deserve a sentence more, because interviewers like them:

- **Lifespan.** FastAPI's own documentation uses loading a shared machine-learning model as its example: load it once,
  before requests are handled, and release it at shut-down, rather than at import time or per request.
- **`def` versus `async def`.** FastAPI runs a plain `def` endpoint in an external thread pool, so it doesn't block the
  server. CPU-heavy inference in an `async def` endpoint would block every other request.
- **`BackgroundTasks` versus a queue.** FastAPI's docs say that heavy background computation that doesn't need to share
  the app's memory is better handled by a bigger tool like Celery, with a message queue, across processes and servers.
  `BackgroundTasks` is for small jobs. ALF's long work belongs to the SAGA workers, so the API answers `202` with a
  run id.

## 3. The endpoint map

| Endpoint | What it does | ML step | Status codes |
|---|---|---|---|
| `POST /v1/zones/{zone}/telemetry` | Validate and accept a batch from one mapped sensor | Data ingestion | 202, 401, 422 |
| `POST /v1/sensors/{sensor}/forecast` | Expected values from the sensor's current model, with its version | Inference | 200, 401, 404, 422 |
| `POST /v1/analyses` | Start an analysis for a zone and window, idempotently | Orchestration | 202, 401, 422 |
| `GET /v1/analyses/{run}` | The run's state, from the run record | Orchestration | 200, 401, 404 |
| `GET /v1/events`, `GET /v1/events/{event}/evidence` | Events; traces, pressure drops, candidate areas, hotspots | Events, localisation | 200, 401, 404 |
| `POST /v1/events/{event}/outcome` | The crew's finding: leak, operational, sensor issue, unresolved | Ground truth | 201, 401, 422 |
| `GET /v1/models/health` | Daily error per sensor, with model versions | Monitoring | 200, 401 |
| `GET /health`, `GET /ready` | The process is alive; it's ready for traffic | Operations | 200, 503 |

## 4. The whole service, runnable 🛠️

**Concept before the code.** It's built in five steps:

1. Data contracts.
2. Stand-ins for the model registry and the run table.
3. A lifespan that builds them once.
4. Dependencies that inject the tenant and the stores.
5. Routers, one per pipeline step.

The "models" are simple daily profiles so the file runs anywhere. In ALF they'd be the per-sensor EKF–DBN bundles.

```python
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
```

**Concept before the tests.** Each test checks one promise the API makes:

- versions travel with results;
- a utility can't see another utility's sensors;
- bad data gets a 422;
- an unmapped sensor is refused;
- a retry returns the same run;
- outcomes are one of four;
- a bad token gets a 401.

All seven pass.

```python
from fastapi.testclient import TestClient                   # calls the app without a real server
from alf_api import app                                     # the service under test

PUB = {"Authorization": "Bearer token-pub"}                 # a PUB caller
NL = {"Authorization": "Bearer token-nl"}                   # a caller from another utility
BAD = {"Authorization": "Bearer x"}                         # a token nobody issued
START = "2026-12-08T09:00:00"                               # a forecast start time
FC = "/v1/sensors/P01/forecast"                             # the forecast route for sensor P01

def test_forecast_carries_model_version():                  # promise: every result names its model
    with TestClient(app) as client:                         # "with" runs the lifespan
        r = client.post(FC, json={"start": START, "hours": 1}, headers=PUB)  # one hour ahead
        assert r.status_code == 200                         # it worked
        assert r.json()["model_version"] == "ekfdbn-P01-v7"  # version travels with the result
        assert len(r.json()["points"]) == 4                 # 1 hour = 4 points

def test_other_utility_cannot_see_the_sensor():             # promise: tenants are isolated
    with TestClient(app) as client:                         # start the app
        r = client.post(FC, json={"start": START}, headers=NL)  # NL asks for PUB's sensor
        assert r.status_code == 404                         # tenant comes from the token

def test_bad_inputs_are_refused_with_422():                 # promise: bad data never reaches a model
    with TestClient(app) as client:                         # start the app
        bad_window = {"zone_id": "Z3", "window_start": START, "window_hours": 2}  # 2 h isn't allowed
        h = {**PUB, "Idempotency-Key": "a"}                 # caller + retry key
        assert client.post("/v1/analyses", json=bad_window, headers=h).status_code == 422  # refused
        off_grid = {"sensor_id": "P01", "unit": "m", "readings": [   # a batch with one stray timestamp
            {"timestamp": "2026-12-08T09:00:00", "value": 30.1},   # on the grid
            {"timestamp": "2026-12-08T09:15:00", "value": 30.0},   # on the grid
            {"timestamp": "2026-12-08T09:31:00", "value": 29.9},   # 16 minutes later: off the grid
            {"timestamp": "2026-12-08T09:45:00", "value": 29.8}]}  # on the grid
        r = client.post("/v1/zones/Z3/telemetry", json=off_grid, headers=PUB)  # send it
        assert r.status_code == 422                         # refused before any model runs

def test_unmapped_sensor_is_refused():                      # promise: unmapped data is not accepted
    with TestClient(app) as client:                         # start the app
        rows = [{"timestamp": f"2026-12-08T09:{m:02d}:00", "value": 30.0} for m in (0, 15, 30, 45)]  # valid
        batch = {"sensor_id": "P99", "unit": "m", "readings": rows}  # but P99 isn't mapped
        r = client.post("/v1/zones/Z3/telemetry", json=batch, headers=PUB)  # send it
        assert r.status_code == 422                         # refused
        assert r.json()["detail"] == "sensor not mapped"    # with a reason the caller can act on

def test_retry_returns_the_same_run():                      # promise: retries don't start a second run
    with TestClient(app) as client:                         # start the app
        body = {"zone_id": "Z3", "window_start": START, "window_hours": 3}  # a 3-hour window
        h = {**PUB, "Idempotency-Key": "k-1"}               # the same key on both calls
        first = client.post("/v1/analyses", json=body, headers=h).json()["run_id"]   # first call
        second = client.post("/v1/analyses", json=body, headers=h).json()["run_id"]  # the retry
        assert first == second                              # no second expensive run
        other = client.get(f"/v1/analyses/{first}", headers=NL)  # another utility asks for our run
        assert other.status_code == 404                     # ...and can't see it

def test_outcome_must_be_one_of_four():                     # promise: ground truth is well formed
    with TestClient(app) as client:                         # start the app
        ok = client.post("/v1/events/E1/outcome", json={"finding": "leak"}, headers=PUB)    # valid
        bad = client.post("/v1/events/E1/outcome", json={"finding": "maybe"}, headers=PUB)  # not a category
        assert ok.status_code == 201 and bad.status_code == 422  # accepted, refused

def test_bad_token_and_ready():                             # promise: unknown callers are rejected
    with TestClient(app) as client:                         # start the app
        r = client.post(FC, json={"start": START}, headers=BAD)  # a token we never issued
        assert r.status_code == 401                         # not authenticated
        assert client.get("/ready").json() == {"ready": True}  # the lifespan has run
```

## 5. The design decisions behind it

- **Strict at the door, tolerant in the pipeline.** The API refuses a malformed batch outright: off the 15-minute
  grid, NaN, missing units, unmapped sensor. The caller gets a 422 that names the problem. The batch pipeline behind it
  is deliberately more forgiving: it fills short gaps and records each repair, because losing a whole run over one
  bad sensor would be worse.
- **Sensors must be mapped before they're accepted.** An unmapped reading can't be compared with the hydraulic model,
  and a mapping error looks exactly like an anomaly.
- **Many small models, loaded with care.** One utility can have hundreds of per-sensor models. Load per zone or per
  sensor on first use, cache them, report readiness, and limit memory per container.
- **Every result carries its versions.** The forecast response includes `model_version`. In production it would also
  carry the hydraulic baseline version.
- **The tenant comes from the token.** Never from the request body. Asking for another utility's sensor returns 404,
  the same as a sensor that doesn't exist, so the API doesn't reveal what other tenants have.
- **Long work gets a ticket.** Localisation takes minutes (4 with six workers, 16 on one core, in the published
  Singapore case 📄). The endpoint answers 202 with a run id, and the idempotency key means a client retrying after a
  timeout gets the same run, not a second expensive one.
- **Name results for what they are.** Use `candidate_area`, `hotspot` and `priority_score`, never `leak_location` or
  `probability`. A hotspot is a place to inspect, and an uncalibrated score is not a probability ✅ (manuscript).
- **Close the loop.** The outcome endpoint records the crew's finding, including unresolved cases. It's the only
  ground truth the system will ever get.

## 6. Deploying it on Kubernetes

**Container image.** FastAPI's Docker guide gives three rules:

- Copy the requirements file first, so the dependency layer is cached between builds.
- Always use the exec form of `CMD`, so the app shuts down gracefully and lifespan events run.
- On Kubernetes, run a single Uvicorn process per container and let the cluster handle replication.

```dockerfile
FROM python:3.13-slim                                   # small, pinned base image
WORKDIR /code                                           # working folder inside the image
COPY ./requirements.txt /code/requirements.txt          # requirements first: this layer is cached
RUN pip install --no-cache-dir -r /code/requirements.txt  # install pinned dependencies
COPY ./app /code/app                                    # application code last: changes most often
CMD ["fastapi", "run", "app/alf_api.py", "--port", "80", "--proxy-headers"]  # exec form; one process
```

`--proxy-headers` is for running behind a TLS-terminating load balancer, as the FastAPI docs advise.

**Probes.** Kubernetes has three kinds, and each FastAPI endpoint maps to one:

- **Startup probe.** Holds off the other probes until the app has started. Use it when loading models takes time.
- **Readiness probe.** When it fails, Kubernetes stops sending the pod traffic, without restarting it.
- **Liveness probe.** When it fails, Kubernetes restarts the container. Keep it cheap, and use it only for failures a
  restart would fix.

```yaml
startupProbe:                     # wait for model loading before the other probes start
  httpGet: {path: /ready, port: 80}   # ready = lifespan finished and models are available
  periodSeconds: 5                # check every 5 seconds
  failureThreshold: 60            # allow up to 5 minutes to start
readinessProbe:                   # take the pod out of the Service while it can't serve
  httpGet: {path: /ready, port: 80}   # same check as start-up
  periodSeconds: 10               # keep checking for the pod's whole life
livenessProbe:                    # restart only if the process itself is stuck
  httpGet: {path: /health, port: 80}  # cheap; no calls to databases or models
  periodSeconds: 20               # less often than readiness
  failureThreshold: 3             # three misses before a restart
```

**Scaling.** API replicas scale on request load. The SAGA workers scale on queue depth (for example with KEDA),
because waiting work doesn't show up as CPU. Each model-family service scales on its own. Because there's one
process per container, memory per pod is predictable, which matters when each process holds models in memory.

## 7. Say it in about a minute

> "In ALF the predictions run in scheduled batches, so the API is mostly a front door: it validates data in, starts
> runs, reports their state and serves results with their versions. ✏️ (Our services are built with FastAPI / the
> published design is REST containers, and in FastAPI I'd build it like this.) Pydantic models are the data contracts:
> a batch off the 15-minute grid, with NaNs or without units, gets a 422 before any model runs, and an unmapped sensor
> is refused. Dependencies inject the utility from the token, so one utility can never see another's sensors. The
> lifespan builds the model store once, and plain `def` endpoints keep CPU-bound inference off the event loop.
> Starting an analysis returns 202 with a run id and an idempotency key, because localisation takes minutes and
> belongs to the SAGA workers. On Kubernetes it runs one Uvicorn process per container, with startup, readiness and
> liveness probes, and tests run through TestClient so the lifespan really executes."

## 8. Likely follow-ups

- **"Why 202 and polling instead of waiting?"** A connection held open for minutes will be cut by a proxy, and the
  client can't tell "still working" from "lost". With a run id, the work survives a dropped connection.
- **"Why not BackgroundTasks for the analysis?"** It runs inside the same process. If the pod restarts, the work is
  lost, and you can't spread it across machines. A durable queue with workers can do both.
- **"How do you handle hundreds of models?"** Lazy loading per zone, a cache, readiness that reports what's loaded,
  memory limits per container, and the version in every response.
- **"How do you test it?"** `TestClient` inside a `with` block so the lifespan runs, dependency overrides to swap in
  fake stores, one test per promise the API makes, and contract tests between the API and each model container.
- **"`async def` everywhere?"** No. CPU-bound inference in `async def` blocks the event loop. Use `def` for CPU work
  and `async def` for I/O-bound calls such as HTTP to the model containers.

## Sources

- 📄 FastAPI documentation: Lifespan events. <https://fastapi.tiangolo.com/advanced/events/>
- 📄 FastAPI documentation: Concurrency and async / await. <https://fastapi.tiangolo.com/async/>
- 📄 FastAPI documentation: Background tasks. <https://fastapi.tiangolo.com/tutorial/background-tasks/>
- 📄 FastAPI documentation: Testing events. <https://fastapi.tiangolo.com/advanced/testing-events/>
- 📄 FastAPI documentation: FastAPI in containers (Docker). <https://fastapi.tiangolo.com/deployment/docker/>
- 📄 Kubernetes documentation: Liveness, readiness and startup probes.
  <https://kubernetes.io/docs/concepts/workloads/pods/probes/>
- 📄 Kalfarisi, R. *et al.* (2022) *Adv. Eng. Softw.* 173, 103287; Zhang, A. H. *et al.* (2025) *J. Water Resour. Plann.
  Manage.* 151 (via my manuscript).
- ✅ My revised ALF manuscript (5 December 2026, unpublished) and confirmed implementation facts.
