# ALF deep dive 4: MLOps and FastAPI for ML engineering, and how they combine

*Part 4 of 4. This part is general rather than ALF-specific: what MLOps is made of, what FastAPI brings to machine
learning, and how the two fit together. The code is tested. ALF examples come in where they make a point concrete.*

## 1. The big picture in three lines

**MLOps** is the discipline of getting models into production and keeping them right there: data, training,
release, serving, monitoring and retraining, automated and versioned.

**FastAPI** is a Python web framework that is very good at one part of that: putting a model behind a validated,
documented, testable HTTP interface.

So yes, they combine naturally. **FastAPI is the serving and interface layer inside an MLOps system.** It's not an
alternative to MLOps, and MLOps without a good interface layer is incomplete.

```text
data ─► validation ─► features ─► training pipeline ─► evaluation gate ─► model registry (version + alias)
                                                                               │
monitoring ◄── logs & metrics ◄── FastAPI service (loads model@alias in lifespan) ◄── CI/CD builds the image
    │                                       ▲
    └──── drift / degradation ──► retrain ──┘    (continuous training)
```

## 2. What MLOps is made of

### 2.1 Why it exists

Google's MLOps guide, drawing on the "Hidden Technical Debt in Machine Learning Systems" paper, makes the point that
only a small part of a real ML system is ML code. Around it sit configuration, automation, data collection, data
verification, testing and debugging, resource management, model analysis, process and metadata management, serving
infrastructure and monitoring. The same guide frames MLOps as three automated loops:

- **CI:** continuous integration;
- **CD:** continuous delivery;
- **CT:** continuous training.

The third one, CT, is what makes ML different from ordinary software.

A memorable framing comes from Google's "ML Test Score" paper, which lists 28 specific tests and monitoring needs for
production ML. Treat training like compiling: the "source" is both the code and the training data. So data needs
tests like code does, and a trained model needs release practices like a binary does.

### 2.2 The components, stage by stage

| Stage | What it does, in plain words | Common tools | In ALF |
|---|---|---|---|
| Data versioning | Lets you say exactly which data trained a model | DVC, lakeFS, Delta tables, dated snapshots | Recorded training windows ✏️ |
| Data validation | Checks schema, ranges, freshness and drift before use | Great Expectations, Pandera, Pydantic | Sensor mapping and cleaning rules 📄 |
| Feature pipeline | The same feature code in training and serving | Feature stores (Feast), shared modules | Lags, scaling, Fourier terms 📄 |
| Experiment tracking | Records parameters, metrics and artefacts of every run | MLflow Tracking, Weights & Biases | ✏️ |
| Pipeline orchestration | Runs the steps in order, retries, schedules | Kubeflow Pipelines, Airflow, Argo, Prefect | SAGA orchestrator and workers ✅ |
| Model registry | Versions models and marks the one in production | MLflow Model Registry, Azure ML registry | Per-event versions (future work) ✅ |
| Packaging | A reproducible, runnable unit | Docker images, MLflow model format | Containers per model family 📄 |
| Serving | Makes predictions available: batch, online or streaming | FastAPI, Ray Serve, KServe, MLServer, BentoML | Scheduled batch runs ✅, REST model services 📄 |
| Platform | Runs containers reliably and scales them | Kubernetes (AKS, EKS, GKE), KEDA | Kubernetes on Azure ✅ |
| Monitoring | Watches service health, data, model quality and outcomes | Prometheus, Grafana, Evidently | Daily MAE / MAPE per zone 📄 |
| Feedback | Brings real outcomes back for evaluation and retraining | Labelling tools, outcome APIs | Four field outcomes ✅ |

### 2.3 Maturity: how automated is automated?

**Google's three levels:**

| Level | Name | What it looks like |
|---|---|---|
| 0 | Manual process | Notebooks, a hand-built model, handed over to engineers |
| 1 | ML pipeline automation | The training pipeline itself is automated, giving continuous training on new data |
| 2 | CI/CD pipeline automation | New pipeline code is built, tested and deployed automatically too |

**Microsoft's five levels**, from Azure's MLOps maturity model:

| Level | Name | The step up |
|---|---|---|
| 0 | No MLOps | Manual data gathering and releases; experiments not tracked |
| 1 | DevOps but no MLOps | Application releases automated, model releases still manual |
| 2 | Automated training | Managed compute, tracked experiments, versioned training code and models |
| 3 | Automated model deployment | CI/CD manages model releases; each release has unit and integration tests |
| 4 | Full MLOps automated operations | Production metrics automatically trigger retraining |

The interview point: higher isn't automatically better. Level 4 needs trustworthy, timely labels. ALF's field labels
arrive late and are biased towards easy leaks, which is a good reason to keep a human in the retraining loop.

### 2.4 Testing ML systems

| Test type | Example |
|---|---|
| Data tests | Schema and units; ranges; no future information in features; training and serving features match |
| Model tests | Beats a simple baseline on a later period; no regression on a fixed replay set; per-segment errors |
| Infrastructure tests | The model loads in the serving image; the API contract holds; the pipeline is reproducible from a seed |
| Monitoring tests | Alerts fire on injected drift; dashboards show stale data |

### 2.5 Serving patterns

| Pattern | When | Example |
|---|---|---|
| **Batch** | Predictions can be computed ahead, on a schedule | ALF's runs every 1–3 hours; nightly scoring |
| **Online (real-time)** | A user or system waits for each answer | A surrogate model answering a designer's query |
| **Streaming** | Each event must be scored as it arrives | Fraud scoring on a payment stream |
| **Edge / embedded** | Inference on the device | A model running inside a sensor gateway |

Azure Machine Learning makes the same split. Online endpoints are for real-time inference. Batch endpoints are for
long-running batch inference, where each call creates a batch job. Models logged with MLflow can be deployed with no
scoring script.

### 2.6 Monitoring and drift

- **Data drift:** the inputs change, for example a new pump schedule. Tools like Evidently compare a reference dataset
  with current production data.
- **Concept drift:** the relationship changes. The same inputs now lead to different outcomes.
- **Label delay:** you often can't measure accuracy until long after the prediction. In ALF, a field outcome can take
  weeks, so forecast error is the fast signal and field outcomes the slow one.
- **Service health:** latency, error rates and saturation, usually exported to Prometheus and watched in Grafana.

## 3. FastAPI for ML engineering

### 3.1 Why ML teams pick it

| Strength | Why it matters for models |
|---|---|
| Pydantic validation | Bad inputs are refused with a clear 422 before they reach the model |
| Automatic OpenAPI docs | The interface is documented from the code, so it can't drift away from it |
| `def` / `async def` | CPU-bound inference runs in a thread pool; I/O-bound calls don't block the server |
| Lifespan | Models load once, before traffic arrives |
| Dependency injection | Auth, model stores and settings are injected, and easy to swap in tests |
| `TestClient` | Fast, realistic tests without starting a server |

### 3.2 The usual mistakes

- **Loading the model per request.** Slow, and wasteful of memory. Load it in the lifespan.
- **CPU-heavy work in `async def`.** It blocks the event loop for every other request.
- **Many Uvicorn workers, each holding a copy of a large model.** Memory multiplies. On Kubernetes, run one process
  per container and scale with replicas.
- **No version in the response.** You can't trace a bad prediction back to a model.
- **Long jobs in a request.** Use 202, a job id and a queue, not a five-minute HTTP call.
- **`BackgroundTasks` for heavy work.** It runs in the same process; heavy jobs belong in a real queue.

## 4. Combining them: three ways to put FastAPI inside MLOps

### 4.1 Your own FastAPI service, loading from the registry (the most common)

The training pipeline (CT) registers a new model version and moves an alias such as `champion` only if the new
version beats the current one. The FastAPI service resolves the alias **once at start-up**, pins that version, and
reports it with every prediction. Releasing a model then means moving the alias and restarting pods. Rolling back
means moving it back.

**Concept before the code, step 1: the training job.** Train, evaluate on a later slice, log everything to MLflow,
register the version, and promote it only if it beats the champion.

```python
import mlflow                                               # experiment tracking and model registry
from mlflow import MlflowClient                             # registry operations (aliases)
import numpy as np                                          # arrays
from sklearn.ensemble import RandomForestRegressor          # the candidate model
from sklearn.metrics import mean_absolute_error             # the metric that decides promotion

NAME = "flow-F02"                                           # one registered model per sensor
rng = np.random.default_rng(0)                              # fixed seed
X = rng.uniform(0, 1, (2000, 6))                            # stand-in features (lags + Fourier terms)
y = 400 + 80 * np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 5, 2000)  # stand-in flow target
X_tr, X_te, y_tr, y_te = X[:1500], X[1500:], y[:1500], y[1500:]  # earlier rows train, later rows test

mlflow.set_experiment("alf-forecasting")                    # group runs by project
with mlflow.start_run(run_name="rf-F02") as run:            # one tracked training run
    model = RandomForestRegressor(n_estimators=100, random_state=0).fit(X_tr, y_tr)  # train
    mae = mean_absolute_error(y_te, model.predict(X_te))    # evaluate on the later period
    mlflow.log_params({"n_estimators": 100, "train_rows": 1500})  # what we trained with
    mlflow.log_metric("mae", mae)                           # how well it did
    info = mlflow.sklearn.log_model(model, name="model", registered_model_name=NAME,  # save + register
                                    input_example=X_te[:2],  # records the input signature
                                    skops_trusted_types=["sklearn.tree._tree.Tree"])  # our own file: trusted

client = MlflowClient()                                     # talk to the registry
new_version = info.registered_model_version                 # the version just created
try:                                                        # is there a champion already?
    champ = client.get_model_version_by_alias(NAME, "champion")  # current production version
    champ_mae = client.get_run(champ.run_id).data.metrics["mae"]  # its recorded error
except mlflow.exceptions.MlflowException:                   # no champion yet
    champ_mae = float("inf")                                # anything beats nothing
if mae < champ_mae:                                         # promotion gate: must beat the champion
    client.set_registered_model_alias(NAME, "champion", new_version)  # move the alias = release
champ_now = client.get_model_version_by_alias(NAME, "champion").version  # who serves now
print(f"version {new_version}: MAE {mae:.2f}; champion is now v{champ_now}")  # summary
```

When I ran it twice, version 1 became `champion` (MAE 4.38). Version 2 had the same error, so it **wasn't** promoted:
the gate requires the new version to be strictly better.

One real-world lesson from running it: MLflow 3 saves scikit-learn models with skops and refuses to load types you
haven't declared as trusted. The forest's tree structure had to be listed explicitly. Model files are code, and the
registry treats them that way.

**Concept before the code, step 2: the service.** Resolve the alias to a concrete version in the lifespan, load
exactly that version, and put the version in every response and in the readiness check.

```python
from contextlib import asynccontextmanager                  # start-up / shut-down hook
import mlflow                                               # to load the model from the registry
from mlflow import MlflowClient                             # to resolve the alias to a version
import numpy as np                                          # arrays for the model input
from fastapi import FastAPI, HTTPException                  # the web framework
from pydantic import BaseModel, Field                       # the data contract

NAME, ALIAS = "flow-F02", "champion"                        # which model, which alias

class Features(BaseModel):                                  # one row of model inputs
    values: list[float] = Field(min_length=6, max_length=6)  # exactly 6 features, as trained

@asynccontextmanager                                        # makes the function a context manager
async def lifespan(app: FastAPI):                           # load once, before any request
    mv = MlflowClient().get_model_version_by_alias(NAME, ALIAS)  # alias -> concrete version
    app.state.version = mv.version                          # pin the version for this process
    app.state.model = mlflow.pyfunc.load_model(f"models:/{NAME}/{mv.version}")  # load that exact version
    yield                                                   # serve requests
    app.state.model = None                                  # release at shut-down

app = FastAPI(title="Forecast service backed by the MLflow registry", lifespan=lifespan)  # app + lifespan

@app.post("/v1/predict")                                    # plain def: CPU work goes to the thread pool
def predict(body: Features):                                # body validated before this runs
    if app.state.model is None:                             # not loaded (shouldn't happen after start-up)
        raise HTTPException(status_code=503, detail="model not loaded")  # not ready
    y = app.state.model.predict(np.array([body.values]))    # run the model
    return {"expected_flow": float(y[0]), "model": NAME, "version": app.state.version}  # version included

@app.get("/ready")                                          # for the Kubernetes readiness probe
def ready():                                                # no inputs needed
    return {"ready": app.state.model is not None, "version": app.state.version}  # flag + version
```

When tested, the service loaded version 1, answered with `"version": 1` in the response, and refused an input with
the wrong number of features with a 422.

### 4.2 Let MLflow build the FastAPI server for you

`mlflow models serve -m models:/flow-F02@champion` starts a ready-made server. In MLflow 3 it's a FastAPI server with
standard endpoints, while older versions used Flask. MLflow's own docs say it simply runs it with Uvicorn and doesn't
support horizontal scaling out of the box. For high-scale production they point to MLServer on Kubernetes. It's great
for a quick check, not a replacement for a designed service.

### 4.3 Scale a FastAPI app with Ray Serve

Ray Serve's `@serve.ingress` decorator wraps a FastAPI app inside a Ray Serve deployment. Its docs say existing
middleware and automatic OpenAPI docs keep working, and Ray Serve adds replica autoscaling and model composition.
It's useful when one request fans out to several models.

### 4.4 Which one, when

| Situation | My choice |
|---|---|
| A product API with business rules, auth, tenancy, several endpoints | Own FastAPI service + registry (4.1) |
| A quick check that a registered model serves correctly | `mlflow models serve` (4.2) |
| Heavy GPU models, request fan-out, autoscaling replicas | Ray Serve with FastAPI ingress (4.3), or KServe |
| Long-running jobs (a CFD batch, a localisation run) | FastAPI front door with 202 + a job queue and workers |

## 5. A combined checklist I can recite

1. **Contracts:** Pydantic models for every input and output; units stated; ranges and grids checked.
2. **Reproducibility:** pinned dependencies, seeds, recorded data window, the same feature code in training and
   serving.
3. **Registry:** every model versioned; production marked by an alias; promotion only through a gate.
4. **Serving:** model loaded in the lifespan; version in every response; `def` for CPU work; 202 for long jobs.
5. **Packaging:** one immutable image per release, promoted from DEV to QA to PRODUCTION; config via settings.
6. **Platform:** one process per container; startup, readiness and liveness probes; scale on the right signal.
7. **Testing:** data tests, model tests against a baseline and a replay set, API tests with `TestClient`.
8. **Monitoring:** service health, data drift, model quality, outcomes, each with an owner and an alert.
9. **Feedback:** outcomes recorded, including unresolved ones; retraining reviewed before promotion.
10. **Safety:** tenant from identity; secrets from a store; model files treated as code.

## 6. How this maps to PhysicsX

PhysicsX's public job adverts give a useful picture of the stack:

- One machine-learning role lists Python, PyTorch, Pandas, FastAPI, SciPy and Kubeflow.
- A forward-deployed engineering role describes building REST APIs with FastAPI and Python microservices to serve
  Large Physics Models, deployed with Helm, Kubernetes, Terraform and AWS or Azure.

So the same pattern applies, with a different serving style:

> "A wing surrogate that engineers query directly is an **online** endpoint, unlike ALF's batch runs. But the
> habits carry over. I'd validate the mesh at the door: format, cell types, units, coordinate ranges. I'd load the
> model once in the lifespan from the registry by alias, and return the prediction with the model version and an
> out-of-range flag when the geometry is outside the training envelope. Anything slow, like a batch of designs or a
> confirming CFD run, gets a job id and a queue. Kubeflow or a similar pipeline retrains and evaluates the surrogate,
> the registry promotes it only if it beats the current one on held-out designs, and monitoring watches the input
> geometry for drift away from the training set."

## 7. Quick-fire questions

- **"What's the difference between MLOps and DevOps?"** DevOps versions and tests code. MLOps also versions and tests
  data and models, and adds continuous training, because a model can degrade while its code stays the same.
- **"What is continuous training?"** An automated pipeline that retrains and evaluates models on new data, gated
  before release.
- **"Champion/challenger?"** The champion serves production. A challenger runs alongside (in shadow or on a slice of
  traffic) and replaces it only if it wins on the agreed metric.
- **"How do you roll back a model?"** Move the registry alias back to the previous version and restart or redeploy.
  The image doesn't change.
- **"Batch or online?"** Batch if predictions can be computed ahead and latency doesn't matter. Online if someone is
  waiting.
- **"Where does FastAPI fit in MLOps?"** It's the serving and interface layer: validated inputs, a versioned model,
  documented endpoints, health checks for the platform.
- **"Why one Uvicorn process per container on Kubernetes?"** The cluster already handles replication, and one process
  gives predictable memory per pod, which matters for models.
- **"How do you detect drift?"** Compare current inputs with a reference window, per feature, on a schedule. Act on
  persistent drift that comes with degraded quality, not on every statistical blip.
- **"What would you put in a model's release gate?"** Beat the baseline and the current champion on a later period,
  no regression on a replay set, a passing contract test, and the version recorded.
- **"How do MLflow aliases help?"** Code refers to `models:/name@champion`, so promoting or rolling back a model is a
  registry change, not a code change.

## Sources

- 📄 Google Cloud Architecture Center: MLOps: continuous delivery and automation pipelines in machine learning.
  <https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning>
- 📄 Microsoft Azure Architecture Center: Machine learning operations maturity model.
  <https://learn.microsoft.com/azure/architecture/ai-ml/guide/mlops-maturity-model>
- 📄 Breck, E. *et al.* (2017) The ML Test Score: a rubric for ML production readiness and technical debt reduction.
  <https://research.google/pubs/pub46555/>
- 📄 MLflow documentation: Model Registry (aliases). <https://mlflow.org/docs/latest/ml/model-registry>
- 📄 MLflow documentation: Model serving <https://mlflow.org/docs/latest/genai/serving/>; local inference server
  <https://mlflow.org/docs/3.3.2/ml/deployment/deploy-model-locally>
- 📄 Ray Serve documentation: Set up FastAPI and HTTP. <https://docs.ray.io/en/latest/serve/http-guide.html>
- 📄 Azure Machine Learning: Endpoints for inference. <https://learn.microsoft.com/azure/machine-learning/concept-endpoints>
- 📄 Evidently <https://github.com/evidentlyai/evidently>; FastAPI documentation <https://fastapi.tiangolo.com/>
- 📄 PhysicsX job adverts: <https://job-boards.greenhouse.io/physicsx/jobs/4678291101> and
  <https://simplify.jobs/p/124e2abb-68e6-427c-a182-372241113238/Forward-Deployed-Software-Engineer>
