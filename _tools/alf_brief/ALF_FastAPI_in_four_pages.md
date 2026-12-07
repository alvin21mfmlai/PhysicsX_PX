# ALF in four pages: the FastAPI story

*How to use this: read the one-minute answer near the end first. What I state as ALF's comes from my manuscript
(revised 5 December 2026) or from implementation facts I have confirmed. The manuscript says ALF's model
services are reached through REST APIs; it doesn't name the web framework. So the endpoints and the code below
are how I would build that interface in FastAPI, and I say so when I present them.*

## 1. Where the API sits in a system like ALF

I start any API design with two questions: who calls it, and how quickly do they need an answer?

In ALF, nobody types a request and waits for a forecast to appear. Analysis runs are scheduled for each zone,
typically every one to three hours. Forecasts are produced in batches, and operators look at the results (events,
sensor traces, candidate pipes) in a web interface. So most of the API moves data in, starts work, and serves
results that already exist. Only a few calls do real computation on demand.

ALF's forecasting framework already has this shape. Preprocessing, training and inference are separate modules,
and the statistical, machine-learning and deep-learning applications run in separate containers, each reached
through a REST API. On top of that, a SAGA orchestrator and its workers coordinate the runs, on Kubernetes on
Microsoft Azure. The public API is the front door to all of it. It checks who is calling and what they sent,
admits the work, and reports the state of that work from the run record. It never reports progress it hasn't read
from that record.

```text
scheduler ───┐
operator UI ─┼──► API (FastAPI) ──► admit run ──► SAGA orchestrator ──► workers
engineer ────┘        │                                                  │
                      ├──► forecast services, one per model family (REST) ◄┘
                      └──► results: events, evidence, model health, field outcomes
```

Think of the API as the reception desk of a laboratory. It checks your sample is labelled properly, gives you a
ticket number, and tells you the status when you come back. It doesn't run the tests itself.

## 2. The interface, mapped to the ML steps

Each endpoint lines up with one step of the ML pipeline, which makes the design easy to explain.

| Endpoint | What it does | ML step it serves |
|---|---|---|
| `POST /v1/zones/{zone}/telemetry` | accepts a batch of readings, checks it, stores it | data ingestion and quality |
| `POST /v1/sensors/{sensor}/forecast` | expected values for a period, from the current model | inference |
| `POST /v1/analyses` | starts an analysis for a zone and window; answers `202` with a run id | orchestration |
| `GET /v1/analyses/{run}` | the run's state, read from the durable record | orchestration |
| `GET /v1/events?zone=&from=&to=` | the events found, and their status | event construction |
| `GET /v1/events/{event}/evidence` | traces against forecast, pressure drops, candidate areas, hotspots | localisation |
| `POST /v1/events/{event}/outcome` | the crew's finding: leak, operational, sensor issue, unresolved | ground truth |
| `GET /v1/models/health?zone=` | daily error per sensor, with model versions | monitoring |
| `GET /health`, `GET /ready` | the process is alive; the models are loaded | operations |

Here is the heart of it in code: the data contract for telemetry, and the endpoint that starts an analysis.

```python
from datetime import datetime, timedelta                 # time stamps and the 15-min step
from typing import Literal                               # a fixed set of allowed values
from fastapi import FastAPI, Header                      # web framework, request headers
from pydantic import BaseModel, Field, model_validator   # the data contract

app = FastAPI(title="ALF-style API (sketch)")            # one application object

class Reading(BaseModel):                                # one reading from one sensor
    timestamp: datetime                                  # when it was measured
    value: float = Field(allow_inf_nan=False)            # NaN or infinity is refused

class TelemetryBatch(BaseModel):                         # a batch from one sensor
    sensor_id: str                                       # must be mapped to the model
    unit: Literal["m", "m3/h", "l/s"]                    # units stated, never assumed
    readings: list[Reading] = Field(min_length=4)        # at least one hour of data

    @model_validator(mode="after")                       # a check across the batch
    def on_the_grid(self):                               # readings 15 minutes apart
        times = [r.timestamp for r in self.readings]     # the timestamps, in order
        for earlier, later in zip(times, times[1:]):     # every neighbouring pair
            if later - earlier != timedelta(minutes=15): # gap, duplicate or stray
                raise ValueError("off the 15-min grid")  # FastAPI answers 422
        return self                                      # the batch is valid

class AnalysisRequest(BaseModel):                        # what to analyse
    zone_id: str                                         # the supply zone
    window_start: datetime                               # start of the window
    window_hours: Literal[1, 3, 6, 12, 24]               # the cadences ALF supports

@app.post("/v1/analyses", status_code=202)               # 202: accepted, not finished
def start_analysis(body: AnalysisRequest,                # validated before this runs
                   idempotency_key: str = Header()):     # reused by the caller on retry
    run_id = runs.admit(body, idempotency_key)           # same key, same run
    return {"run_id": run_id, "status": "admitted"}      # the caller polls the run
```

`runs` stands for the durable run store that the SAGA orchestrator reads. The API writes a run into it; the
orchestrator picks it up. That separation is the whole point of the design.

## 3. The design decisions that matter

**Strict at the door, tolerant in the pipeline.** The API refuses a malformed batch outright: readings off the
15-minute grid, NaN values, an unknown sensor, missing units. The caller gets a `422` that names the problem and
can fix it. The batch pipeline behind it is deliberately more forgiving. It fills short gaps, merges duplicates
and records what it did, because losing a whole day of analysis over one bad sensor would be worse. Both are
right, at their own layer.

**Sensors must be mapped before they are accepted.** A pressure reading only means something once it's attached
to the right junction and elevation in the hydraulic model. A mapping mistake looks exactly like an anomaly. So
the API refuses data from a sensor that isn't mapped, rather than letting it through to become a false alarm.

**Many small models, loaded with care.** ALF has a model per sensor, so one utility can have hundreds. I wouldn't
load all of them into every API process at start-up. I'd load a zone's models when it's first needed, keep them
in a cache, and have the readiness probe report what is loaded. Every response carries the model version and the
hydraulic-baseline version that produced it, so any result can be traced back.

**`def` or `async def`.** Running a forecast is CPU work, so in-process inference goes in a plain `def` endpoint,
which FastAPI runs in a thread pool. Calling the separate model containers over HTTP is waiting, not computing, so
that is where `async def` and an async HTTP client earn their place. Putting heavy computation inside an `async`
endpoint would block every other request.

**Long work gets a ticket, not a long wait.** A localisation run can take minutes: in the published Singapore
case, 4 minutes with six workers and 16 on a single core. No HTTP request should be held open that long. The
endpoint answers `202` with a run id, and the caller polls the run, whose state comes from the SAGA record. The
idempotency key means a client that retries after a timeout gets the same run back, not a second expensive one.

**Name results for what they are.** A hotspot from the hydraulic search is a place to inspect, not a confirmed
leak. A priority score built from outlier counts is a decision aid, not a probability, unless it has been
calibrated. So the response fields say `candidate_area`, `hotspot` and `priority_score`, never `leak_location` or
`probability`. Field names shape how operators read the result.

**Close the loop.** The outcome endpoint records what the crew found: a leak, an operational event, a sensor
issue, or unresolved. It keeps the unresolved cases too. This is the only source of ground truth the system ever
gets, and it is what makes evaluation possible later.

**Tenancy and environments.** Each utility is a tenant. The tenant comes from the caller's token, never from the
request body, so nobody can ask for another utility's data by changing a field. DEV, QA and PRODUCTION are
separate sites, and the per-utility settings (cadence, windows, thresholds) are configuration, not code.

## 4. Deployment, and the answer in a minute

**Deployment.** Every service is a container. The API is stateless, so on Kubernetes it runs as several replicas
behind a load balancer, with `/health` wired to the liveness probe and `/ready` to the readiness probe. The
forecasting containers for each model family scale on their own. The SAGA workers scale with the amount of work
waiting, not with CPU. The same image moves from DEV to QA to PRODUCTION; only configuration and secrets change,
and secrets come from the platform's secret store. Tests run through FastAPI's `TestClient`, covering the happy
path and every way of breaking the contract: `422` for bad data, `401` without a token, `404` for an unknown zone,
`503` when models aren't loaded.

## Say it in about a minute

> "In ALF the predictions are made in scheduled batches, so the API is mostly a front door, not a calculator. The
> forecasting framework already splits preprocessing, training and inference, and serves each model family from
> its own container through REST. If I build the front door in FastAPI, telemetry arrives as Pydantic models: a
> batch off the 15-minute grid, with NaNs or without units, is refused with a 422 before any model runs, and a
> sensor that isn't mapped to the hydraulic model is refused too. Starting an analysis returns 202 with a run id
> and an idempotency key, because localisation can take minutes. The run itself belongs to the SAGA orchestrator
> and workers on Kubernetes, and the status endpoint reads that record rather than guessing. Every result carries
> its model and baseline versions, the fields say hotspot rather than leak location, and there is an outcome
> endpoint where the crew's finding comes back, because that is our ground truth."

## Likely follow-ups

- **Why `202` and polling rather than waiting?** A connection held open for minutes will be cut by a proxy, and
  the client can't tell "still working" from "lost". With a run id, the work survives a dropped connection.
- **How do you handle hundreds of models?** Load per zone on demand, cache them, report them in readiness, and put
  the model version in every response.
- **How do you stop bad data becoming a false alarm?** Strict validation at the API, mapping checks for every
  sensor, and a pipeline that records every repair it makes.
- **How do you test it?** `TestClient` inside a `with` block so start-up runs, dependency overrides for the model
  store, and contract tests between the API and each model container.

## The bridge to PhysicsX

> "A surrogate that engineers query directly is the opposite pattern: an online endpoint with a latency budget.
> But the habits carry over. Validate the geometry at the door, load the model once and version it, return an
> out-of-range flag with every prediction, and give anything slow, like a batch of designs or a real CFD run, a
> ticket and a status endpoint instead of a long request."

*Sources: the batch cadence, the separate modules and containers behind REST APIs, the localisation timings, the
outcome categories and the cautions about hotspots and scores come from my manuscript. Kubernetes on Azure, the
SAGA orchestrator and workers, and the DEV, QA and PRODUCTION sites are confirmed implementation facts. The
endpoint names, the FastAPI code and the loading strategy are my design.*
