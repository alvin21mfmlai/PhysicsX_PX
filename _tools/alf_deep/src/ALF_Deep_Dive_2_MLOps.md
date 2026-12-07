# ALF deep dive 2: MLOps, the components and the engineering

*Part 2 of 4. Part 1 explained the models. This part explains the machinery that trains them, updates them, runs
them on a schedule for several utilities, and keeps them honest. Same tags as before: 📄 published, ✅ confirmed by me,
🛠️ my design or proposal, ✏️ check before saying it.*

## 1. The big picture

MLOps in ALF is not about one big model. It's about **hundreds of small per-sensor models, for several utilities at
once**, each one forecasting what normal looks like, updated as data arrives and run every few hours. The hard
problems are less about training and more about four things:

- keeping the data mapped and clean;
- keeping a running leak out of what the models learn;
- making every result traceable to the exact models that produced it;
- proving to an operator that an alert is worth a crew's time.

```text
 sensors ──► data contracts & cleaning ──► feature pipeline ──► training pipeline ──► model catalogue
                                                                (GA config search,    (versions, metrics,
                                                                 RBM pretrain,         covariance state)
                                                                 EKF fine-tune)              │
   field outcomes ◄── operator review ◄── events & hotspots ◄── scheduled runs ◄─────────────┘
         │                                                     (SAGA orchestrator + workers,
         └──────────► monitoring: data · model · service · outcome     Kubernetes on Azure)
```

> **Say this:** "In ALF most of the MLOps effort goes into keeping the baseline honest. That means clean, correctly
> mapped data, models that update without learning the leak, every result tied to the model versions that made it,
> and evaluation that separates forecast accuracy from detection and localisation."

## 2. The components, one by one

Each component below answers the same four questions: what it represents, what ALF does, how it's engineered, and
what can go wrong.

### 2.1 Data contracts: getting the right number into the right place

**What it represents:** the agreement on what a valid reading is: which sensor, which unit, which timestamp grid, and
which element of the hydraulic model it belongs to. **Analogy:** a customs form. Goods without the right paperwork
don't enter the country.

- **ALF:** every sensor is mapped to a model element: a pressure logger to the right junction and elevation, a flow
  meter to the right pipe and direction 📄. A wrong mapping produces a discrepancy that looks exactly like a leak.
- **Engineering:** the mapping is configuration with its own version, checked before a sensor's data is accepted.
  A new or moved sensor is a change that goes through QA, like code 🛠️.
- **What goes wrong:** a logger re-installed at a different elevation gives a constant pressure offset. That's why
  the Singapore rules screen a constant deviation of 0.5 m or more as a "data offset", not a leak 📄.

### 2.2 Cleaning and quality flags

**What it represents:** a fixed, documented set of repairs and flags applied before any model sees the data.

| Rule (from the manuscript 📄) | Why |
|---|---|
| Fill short gaps from the same time in the previous operating cycle, within limits | Keeps the run going without inventing long stretches |
| Reduce identical duplicates to one record; average differing duplicates | Logger retransmissions |
| Interpolate irregular timestamps onto the fixed time grid | Models expect a regular grid |
| Flag values outside plausible limits, or stuck at one value too long | Possible sensor failure |
| Alternative: fill with the average of the same weekday and time over the previous 4 weeks | A configurable choice |

The engineering point I always add: **a filled-in value keeps the computation running, but it is not evidence**. Every
repair is recorded, so an alert built on repaired data can be recognised as such. Our 2023 digital-twin paper also
describes automated model training that includes data cleansing, outlier detection and event classification 📄.

### 2.3 The feature pipeline

**What it represents:** the code that turns clean readings into model inputs, identically in training and in
production. In the ML pipeline the manuscript describes 📄, that means lagged windows, standardisation, Fourier terms
for the daily and weekly cycles, and reversing the scaling after prediction.

Two engineering rules make or break it:

1. **Fit on the training period only.** The scaler's mean and standard deviation come from training data and are saved
   with the model. Refitting them on new data silently changes the model.
2. **Causal features only.** A 24-hour forecast may only use what is known 24 hours ahead. My toy EKF in Part 1 showed
   why: a forecast built from the last hour follows the leak down and hides it.

### 2.4 The training pipeline

**What it represents:** the repeatable job that produces a model for one sensor, from data to a validated artefact.

| Step | In ALF | Source |
|---|---|---|
| Choose the configuration | Fast messy GA (Darwin) over learning rate, number of hidden layers, neurons per layer | 📄 patent |
| Pretrain | Stacked RBMs, greedy and layer by layer | 📄 patent |
| Fine-tune | EKF over the weights (or backpropagation) | 📄 patent |
| Compare families | Statistical, ML and DL options per sensor; chronological train/evaluate | 📄 framework paper, manuscript |
| Accelerate | GPU computing | 📄 framework paper |
| Study what matters | Effect of training-data size, update frequency and input size on accuracy | 📄 framework paper |

The engineering: one parameterised pipeline, run per sensor. It is reproducible (fixed seeds, pinned library
versions, a recorded training window) and it outputs a **bundle**, not just weights. The bundle holds the scaler, the
network, the EKF covariance state, the thresholds and the metadata 🛠️. With hundreds of sensors you can't hand-craft
each one, which is exactly why the GA search and the chronological comparison are automated.

### 2.5 Three speeds of model updating

This is the most ALF-specific MLOps idea, and the one I'd lead with in an interview.

| Speed | What changes | When | Guard rail |
|---|---|---|---|
| **Assimilation** | The EKF nudges the weights and their uncertainty with new readings | Continuously, as data arrives 📄 | Score before learning; readings outside the band are flagged, not learned 📄 / 🛠️ |
| **Refit** | The chosen model is retrained on a recent window | On a schedule ✏️ (my cadence) | Leave out unresolved event periods 🛠️ |
| **Reselection** | The model family or hyperparameters are searched again | Occasionally: when the fit degrades or the network changes 🛠️ (the refit/reselection split itself is 📄) | Same validation as the first time; compare against the current model |

Why three: each protects against a different failure. Assimilation tracks slow seasonal drift without downtime.
Refits recover from accumulated approximation error. Reselection handles real change, such as a new pump station or a
re-zoned network. The trap all three share is **learning the leak**. When I removed the learning gate from the toy
EKF in Part 1, it flagged only 6 of 30 leak readings instead of 30, and produced 3 false flags the next day.

### 2.6 The model catalogue: versions and lineage

**What it represents:** the place that answers "which model, trained on what, produced this result?"

- **ALF:** ✏️ how our catalogue or registry is implemented. The manuscript's own future-work section asks that the
  versions of both the predictive baseline and the hydraulic baseline be preserved for each event ✅.
- **Engineering 🛠️:** each per-sensor bundle gets an immutable version; each analysis run pins the versions it used
  (forecasters, hydraulic model, thresholds, sensor mapping). A record like this is written with every run:

```json
{
  "run_id": "RUN-7f3a91c2",
  "utility": "pub", "zone": "Z3",
  "window": {"start": "2026-12-08T06:00:00+08:00", "hours": 3},
  "forecasters": {"P01": "ekfdbn-P01-v7", "F02": "ekfdbn-F02-v3"},
  "hydraulic_baseline": "z3-calibrated-2026-12-08",
  "rules": "sg-rules-v12", "sensor_map": "z3-map-v5",
  "image": "alf-worker:2026.12.1"
}
```

In general MLOps this is what a model registry does: for example, MLflow keeps versions and lets you point an alias
such as `champion` at the version in production (Part 4 has a tested example).

### 2.7 Orchestration: the SAGA orchestrator and its workers

**What it represents:** the component that turns "analyse zone Z3 for the last three hours" into an ordered set of
tasks, tracks their state, and decides what happens when one fails.

- **ALF:** the backend follows a SAGA design with an orchestrator and workers ✅.
- **What a saga is:** Microsoft's architecture guide describes a saga as coordinating a sequence of local
  transactions across services, with compensating transactions to undo earlier steps if a later step fails.
  Orchestration means a central coordinator directs the steps; choreography means services react to each other's
  events.
- **How it maps onto ALF 🛠️:** the orchestrator creates the run and pins its versions. Workers take bounded tasks:
  clean, forecast, build events, localise, assemble evidence. The "compensation" in ALF is mostly about
  *publication*: a run that fails half-way must not publish a partial result to operators. Tasks are idempotent, so a
  retried worker doesn't create a second event or a second report.
- **Two layers of orchestration:** Kubernetes keeps containers alive and restarts failed pods, but it doesn't know
  whether a forecast was already committed or whether a late result is still useful. SAGA owns those
  application-level decisions.

### 2.8 How models are served: scheduled near-real-time batch

- **ALF:** a 24/7 cloud application ✅. Analysis runs at configurable cadences of 1, 3, 6, 12 or 24 hours ✅, and
  typical operation is every 1–3 hours ✅ (manuscript). In Singapore the hydraulic model takes in pump status, tank
  levels and boundary flows daily 📄.
- **Model services:** the forecasting framework separates preprocessing, training and inference modules, and runs its
  statistical, ML and deep-learning applications in separate containers reached through REST APIs 📄. Each family can
  then be updated and scaled on its own.
- **Why batch rather than per-reading inference:** a run waits for a complete window, applies the same quality rules to
  every sensor, and then runs the expensive localisation as one bounded job. The 4–16 minutes of GA computation fit
  easily inside a 3-hour cycle 📄.

### 2.9 The platform: Kubernetes on Azure

- **ALF:** deployed on Kubernetes on Microsoft Azure ✅. The public PUB case study describes the Singapore deployment
  as running on Singapore's Government Commercial Cloud 📄 (the government's platform on commercial cloud providers).
  ✏️ Check how I describe the relationship between the two before saying it.
- **How I'd map the workloads 🛠️ (✏️ confirm against the real cluster):**

| ALF component | Kubernetes object | Why |
|---|---|---|
| API / web backend | Deployment + Service, with probes | Long-running; scaled for availability |
| SAGA orchestrator | Deployment | Long-running; its state lives in a database, not in the pod |
| Workers (per task type) | Deployment, scaled on queue length (e.g. KEDA) | CPU doesn't show waiting work; queue depth does |
| Training, backfill, replay | Job | Runs to completion, with its own resources |
| Scheduled trigger | CronJob or the SAGA scheduler | Starts runs at the configured cadence |
| Model services per family | Deployment per family | Independent scaling and releases |

KEDA (Kubernetes Event-driven Autoscaling) scales a workload on the number of events waiting, such as queue depth,
and can scale it down to zero when there's nothing to do. CPU-based autoscaling misses this because idle workers
use little CPU while a queue grows.

### 2.10 Environments and releases

- **ALF:** separate DEV, QA and PRODUCTION sites ✅.
- **What moves between them 🛠️:** the same container image (built once), model bundles, configuration (cadences,
  windows, thresholds, sensor maps) and rules. Each is versioned separately, because a threshold change can alter
  alerts as much as a new model.
- **CI, CD and CT:**
  - CI runs unit tests, data-contract tests and API contract tests on every change.
  - CD promotes the same image from DEV to QA to PRODUCTION.
  - CT (continuous training) is the per-sensor training pipeline.
- **Release gate I'd add 🛠️:** replay a fixed library of historical events (confirmed leaks, known sensor faults,
  operational changes) through any new model, rule or code version. Promote only if detection and localisation on
  that library don't get worse. Shadow mode, running the new version alongside without publishing, is the natural
  next step.

### 2.11 Monitoring: four layers

| Layer | What we watch | In ALF |
|---|---|---|
| Service | Run duration, failures, retries, queue depth, API latency and errors | 🛠️ |
| Data | Freshness, completeness, flat-lines, out-of-range values, clock problems | 📄 cleaning rules; 🛠️ dashboards |
| Model | Daily MAE / MAPE per zone; Singapore groups MAPE as good (<5%), fair (5–10%) and bad (>10%) | 📄 |
| Outcome | Field results per alert: leak, operational event, sensor issue, unresolved | ✅ manuscript |

Two monitoring habits I'd defend:

- **Absolute errors are safer near zero.** Percentage errors blow up when a reading is close to zero, so I prefer MAE
  for low flows.
- **Model fit and alert quality are different questions.** A drifting sensor can corrupt both the learned forecast and
  the hydraulic calibration. Agreement between the two models is useful, but it isn't independent confirmation.

### 2.12 Feedback and honest evaluation

- **ALF:** a crew's investigation comes back as one of four outcomes ✅ (manuscript). Today, reconciling them is led
  by operators, and the system doesn't learn from them automatically.
- **Evidence:** across 43 event records from three utilities, 25 placed ALF's result within 500 m ✅ (manuscript).
  There's no false-alert rate yet, because the records don't include every alert.
- **What fixes it 🛠️:** prospective registration. Decide the monitored periods, model versions and alert-grouping
  rules up front, keep every alert, including unresolved ones, and record onset, notification, investigation and
  repair times. Then precision and response time become measurable.

### 2.13 Security and tenancy

- Each utility is a tenant. Data, models and results are partitioned by utility, and the tenant comes from the
  caller's identity, never from a request field 🛠️.
- Secrets come from the platform's secret store, not from images or config files 🛠️.
- **Model files are code.** A pickled model can run code when it's loaded. MLflow 3 now saves scikit-learn models
  with skops and refuses to load types you haven't declared as trusted. I hit this while testing the example in
  Part 4, and it's a good point to raise about supply-chain safety.

## 3. Where ALF sits on the MLOps maturity models

Two models are widely cited. **Google** describes level 0 (manual process), level 1 (ML pipeline automation, with
continuous training) and level 2 (CI/CD pipeline automation). **Microsoft** has five levels, from 0 (no MLOps) to 4
(full MLOps automated operations), where production metrics trigger retraining automatically.

A defensible placement 🛠️ (✏️ adjust it to what I know of our release automation):

- **Clearly automated:** data ingestion, daily hydraulic recalibration, automated model training with cleansing and
  outlier detection, continuous EKF assimilation and scheduled runs. That matches Google level 1 and Microsoft level
  2 ("automated training").
- **Release automation across DEV, QA and PRODUCTION** decides whether it counts as Microsoft level 3 ("automated model
  deployment").
- **Deliberately not level 4.** Retraining isn't triggered automatically by field outcomes, and I'd argue that's right
  for now. Labels arrive late, they're biased towards leaks that were easy to find, and an automatic loop could teach
  the system to stop alerting on the hard cases.

## 4. What I would harden next

1. **A replay release gate** built from a curated library of historical events.
2. **A per-event lineage record** that pins every model, baseline, threshold and mapping version.
3. **Prospective alert registration**, so precision and time-to-notification can be measured.
4. **Interval-coverage monitoring:** check per sensor that a nominal 95% EKF band really covers about 95% of normal
   readings.
5. **Champion and challenger:** run a modern sequence model in shadow against the EKF–DBN, judged on detection, not
   forecast error alone.

## 5. Say it in about 90 seconds

> "ALF runs hundreds of per-sensor forecasting models for several utilities. The pipeline starts with data contracts:
> every sensor mapped to the right element of the hydraulic model, then documented cleaning rules, where every repair
> is flagged. Training is a parameterised per-sensor pipeline: a genetic algorithm picks the network configuration, the
> deep belief network is pretrained and then fine-tuned with an extended Kalman filter, and model families are
> compared on a chronological split. Models update at three speeds: the EKF assimilates new readings continuously,
> with a gate so it never learns from flagged readings; scheduled refits leave out event periods; and reselection
> happens only when the network or the fit changes. Runs are orchestrated by a SAGA orchestrator and workers on
> Kubernetes on Azure, every one to three hours per zone, with DEV, QA and PRODUCTION sites. We monitor data quality,
> daily model error per zone and field outcomes separately, and the next step I'd push is a replay release gate and a
> lineage record per event, so we can measure precision honestly."

## 6. Likely follow-ups

- **"How do you retrain without learning a leak?"** Score before updating, gate flagged readings, leave unresolved
  event periods out of refit windows, and compare any new model on a replay library before promotion.
- **"How do you know a model is degrading?"** Daily MAE per sensor and zone, the EKF's innovation statistics, and
  band coverage. A sustained rise triggers investigation first, then a refit or reselection.
- **"What's the difference between Kubernetes and your SAGA orchestrator?"** Kubernetes keeps containers healthy.
  SAGA keeps runs correct: ordering, idempotency, version pinning, and never publishing a partial result.
- **"How would you scale to more utilities?"** Tenant isolation, per-utility configuration, workers scaled on queue
  depth, and model loading per zone rather than everything everywhere.

## Sources

- 📄 Google Cloud Architecture Center: MLOps: continuous delivery and automation pipelines in machine learning.
  <https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning>
- 📄 Microsoft Azure Architecture Center: Machine learning operations maturity model.
  <https://learn.microsoft.com/azure/architecture/ai-ml/guide/mlops-maturity-model>
- 📄 Microsoft Azure Architecture Center: Saga distributed transactions pattern.
  <https://learn.microsoft.com/azure/architecture/patterns/saga>
- 📄 KEDA: Kubernetes Event-driven Autoscaling. <https://keda.sh/docs/concepts/>
- 📄 Chew, A. *et al.* (2024) *Eng. Proc.* 69, 147. <https://www.mdpi.com/2673-4591/69/1/147>
- 📄 Wu, Z. Y. *et al.* (2023) *Sustain. Cities Soc.* <https://doi.org/10.1016/j.scs.2023.104446>
- 📄 Kalfarisi, R. *et al.* (2022) *Adv. Eng. Softw.* 173, 103287.
- 📄 US Patent 11,783,194 (Bentley Systems). <https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11783194>
- 📄 Bentley Systems: PUB Singapore case study. <https://de.bentley.com/cs-pub-digital-anomaly-ltr-en-lr>
- ✅ My revised ALF manuscript (5 December 2026, unpublished) and confirmed implementation facts.
