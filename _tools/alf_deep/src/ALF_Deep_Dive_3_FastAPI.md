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

<!-- code: alf_api.py -->

**Concept before the tests.** Each test checks one promise the API makes:

- versions travel with results;
- a utility can't see another utility's sensors;
- bad data gets a 422;
- an unmapped sensor is refused;
- a retry returns the same run;
- outcomes are one of four;
- a bad token gets a 401.

All seven pass.

<!-- code: test_alf_api.py -->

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
