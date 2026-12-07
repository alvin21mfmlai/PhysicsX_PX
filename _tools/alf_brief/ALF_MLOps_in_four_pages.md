# ALF in four pages: the MLOps story

*How to use this: read the one-minute answer near the end first, then the four sections behind it. What I state
as ALF's comes from my manuscript (revised 5 December 2026) or from implementation facts I have confirmed.
Where I describe how I would build or improve something, I say so.*

## 1. The problem, and the machine learning that answers it

Water utilities lose treated water through leaks nobody can see. A burst shows up on the street. A slow leak
under a road can run for weeks, and its signal is buried under normal demand, pump switching and the odd
unrecorded valve operation. A utility has a few dozen flow and pressure sensors spread over tens to hundreds of
kilometres of pipe, plus a hydraulic model of the network. ALF (AI Leak Finder) answers one question, several
times a day: *is something abnormal happening in this zone, and where should a crew go and look?*

This is not an ordinary supervised problem. Labelled leaks are rare, and the ones we know about are the ones
somebody happened to find. Plenty of things look like a leak and aren't: a drifting sensor, a new pump schedule,
a hydrant being flushed. So instead of training a classifier to recognise leaks, ALF learns what *normal* looks
like, and treats a lasting departure from normal as evidence.

It does that with two models that play different roles.

- **The data-driven model** forecasts, for every sensor, what it should read over the coming period, from its
  own history: time of day, day of week, recent values. The gap between what we measured and what we expected is
  the residual. A leak shows up as flow running higher and pressure running lower than expected, for a while, at
  sensors that are connected to each other through the pipes.
- **The physics-based model** is a calibrated hydraulic model of the network. The forecast tells us *when*
  behaviour departed from normal. The hydraulic model tells us *where* an extra withdrawal would have to be to
  produce the pattern of pressure drops we saw.

```text
sensor data ─► clean and align ─► forecast per sensor ─► residuals ─► event rules ─► event
                                                                                      │
              calibrated hydraulic model ◄──── pressure drops of the event ◄──────────┘
                         │
              candidate pipes and hotspots ─► operator review ─► field outcome
```

In everyday terms: the forecast is like knowing a friend's commute well enough to notice when they're late. The
hydraulic model is the road map that tells you which routes could explain the delay.

## 2. The ML pipeline in production

**Data in.** Everything starts with matching each sensor to the right element of the hydraulic model: the right
junction and elevation for a pressure sensor, the right pipe and direction for a flow meter. Get that wrong and
the model reports a discrepancy that is really a mapping mistake. Incoming records are then cleaned:

- short gaps are filled from the same time in the previous operating cycle;
- identical duplicates are reduced to one record, and conflicting ones are averaged;
- irregular timestamps are interpolated onto a fixed time grid;
- values outside plausible limits, or stuck at one value for too long, are flagged as a possible sensor failure.

A documented alternative fills gaps with the average of the same weekday and time over the previous four weeks.
Which one a deployment uses is a configuration choice. One point I always make: a filled-in value keeps the
computation running, but it is not evidence of anything physical.

**Features and models.** Each sensor gets its own model. Our forecasting library compares statistical,
machine-learning and deep-learning options on that sensor's data. The machine-learning pipeline builds windows of
past values, standardises them, adds Fourier terms so the model can represent daily and weekly cycles, and undoes
the scaling after prediction. Model selection is chronological: train on the past, evaluate on a later period,
because a random split would let the model peek at the future. In the Singapore deployment the main predictor is
an EKF–DBN, a deep belief network paired with an extended Kalman filter, which produces 24-hour forecasts of flow
and pressure. A statistical-process-control branch (seasonal decomposition, then X-bar, CUSUM or EWMA charts) is
an alternative way to flag outliers.

**From residuals to events.** The model doesn't decide what counts as a leak; explicit rules do. Residuals become
outliers against configured limits, and outliers become an event when they persist within an event window, for
example high flow and low pressure at the same time. One sensor on its own is evidence, not a conclusion.
Constant offsets, changes in the shape of a pressure profile, and shifts across the whole network are screened
separately, because they usually point to a sensor or an operational change. Because the rules live outside the
model, an engineer can read them, and we can change a threshold without retraining anything.

**Localisation.** For each event we take every pressure sensor's average drop against its baseline, interpolate
those drops to the junctions that have no sensor using distance *along the pipes* rather than straight-line
distance, and trace connected junctions outwards from the peaks to form candidate areas. If an area is still too
large, a genetic algorithm places candidate leaks in the hydraulic model and keeps the combinations that best
reproduce the measured heads and flows. This step is expensive, so it runs in parallel. In the published
Singapore case it needed about 60,000 trials: 16 minutes on one core, and 4 minutes with six workers.

## 3. Keeping it right: monitoring, retraining and honest evaluation

**Two feedback loops.** The fast loop is model fit. Every day we compare predictions and simulations with what
the sensors measured, and report the error per zone. It needs no labels, so it tells us quickly whether the
models still describe the network. We prefer absolute errors here, because percentage errors blow up when a
reading is close to zero. The slow loop is the field. A crew investigates, and the result comes back as one of
four outcomes: a confirmed leak, an operational event, a sensor problem, or unresolved. Only that loop tells us
whether the alerts are useful. Today, reconciling it is led by operators; the system doesn't learn from it
automatically.

**A low error isn't the goal.** This is one of the points I most like to make: a lower forecasting error does not,
on its own, mean leaks are detected more reliably. The forecaster's job is to describe normal behaviour well
enough that departures stand out. So the training window, the update schedule and the event rules each need a
decision of their own.

**The trap in retraining.** The most recent data may contain an anomaly nobody has resolved yet. If a leak has
been running for a week and we refit the forecaster on that week, the leak becomes "normal" and the residual
quietly disappears. So routine refitting has to be kept apart from the event periods it is meant to judge. We
also distinguish *refitting* a chosen model on new data, which is routine, from *reselecting* the model family or
its hyperparameters, which is a bigger decision.

**Shared inputs are not independent evidence.** A drifting pressure sensor can distort both the learned forecast
and the hydraulic calibration. When the two models agree, that is useful, but it isn't independent confirmation
if both were fed the same faulty measurement. That's why model-health reports keep the affected sensors and
periods visible instead of averaging them away.

**Evaluating it honestly.** ALF has been deployed at five utilities in North America, Europe and Asia. Across 43
event records from three of them:

- 25 placed ALF's result within 500 m of the reported event;
- 10 gave wider bounds or intervals;
- 5 were described as "on spot";
- 3 fell inside the reported candidate area.

What we can't report yet is sensitivity or a false-alert rate, because the records don't include every alert and
every confirmed event. Being clear about that difference, localisation evidence against detection performance,
matters more to me than any headline number. The fix is MLOps discipline:

- register monitored periods, model versions and alert-grouping rules up front;
- keep every alert, including the unresolved ones;
- store, with each event, the versions of both the forecaster and the hydraulic baseline that produced it, so we
  can later tell whether a change in the models changed the conclusion.

## 4. Deployment and release

**How it runs.** ALF is a 24/7 commercial cloud application, deployed on Kubernetes on Microsoft Azure. The
backend follows a SAGA pattern with an orchestrator and workers. The orchestrator creates a run for a zone and
time window, then hands bounded tasks (cleaning, forecasting, event construction, localisation) to workers. The
forecasting framework keeps preprocessing, training and inference as separate modules. Its statistical,
machine-learning and deep-learning applications run in separate containers behind REST APIs, so each family can
be updated and scaled on its own. We keep separate DEV, QA and PRODUCTION sites.

**Configuration belongs to each utility.** Sampling resolution, forecast horizon, analysis window, execution
interval and model-update frequency are set per deployment, and they mean different things. The analysis window
is how much data one run looks at; the execution interval is how often a run starts. Utilities have moved from one
24-hour run a day to repeated 3-hour runs, and typical operation is every one to three hours. In Singapore the
hydraulic model takes in pump status, tank levels and boundary flows every day, and model error is reported daily.

**Timeliness has several clocks.** Sampling interval, window length, run cadence, computation time and field
response are all different intervals. Four minutes of computation shows that localisation fits comfortably inside
a three-hour cycle. It is not the time from a leak starting to an operator being told, and I'd always report the
two separately.

**What I would harden next.**

- A release gate that replays a fixed set of historical events against any new model, rule or code version
  before it reaches production.
- A registry entry that ties every event to the exact forecaster, hydraulic baseline and thresholds that
  produced it.
- Prospective registration of alerts and outcomes, so that precision and response time become measurable.

## Say it in about a minute

> "ALF finds hidden leaks in water networks. We rarely have labelled leaks, so instead of training a leak
> classifier we train a forecasting model for every sensor to learn normal behaviour, and we treat lasting
> departures, like high flow and low pressure at connected sensors, as evidence. Explicit rules turn those
> residuals into events, and a calibrated hydraulic model, searched with a parallel genetic algorithm, turns an
> event into candidate pipes for a crew. In production it runs on Kubernetes on Azure with a SAGA orchestrator and
> workers, typically every one to three hours per zone, with separate DEV, QA and PRODUCTION sites. Most of the
> MLOps work is about keeping the baseline honest: clean, well-mapped data, daily monitoring of model fit, making
> sure a running leak never ends up in the training data, and evaluating localisation and detection separately.
> Across 43 records from three utilities, 25 put the result within 500 metres of the reported event."

## Likely follow-ups

- **Why not a classifier?** Too few confirmed leaks, and they're biased towards the ones that were easy to find.
  Forecasting normal behaviour needs no leak labels: every day of data is a training example.
- **How do you know the model is still good?** Daily absolute error per sensor and zone tells me about the model;
  field outcomes tell me about the alerts. A good fit with poor alerts points at the rules or the data, not the
  forecaster.
- **What triggers retraining?** A schedule for refitting, with event periods left out. Reselecting the model
  family happens only when the fit degrades or the network changes, and it goes through the same validation as
  the first time.
- **What would you change?** Version every baseline per event and register alerts up front, so that precision
  becomes measurable.

## The bridge to PhysicsX

> "A wing surrogate has the same shape: a learned model next to a physics model, ground truth that is expensive to
> get, and engineers who need to know how far to trust each answer. The habits carry straight over: validate
> inputs at the boundary, keep decision rules apart from the model, version everything that produced a result,
> and be precise about what your evaluation does and doesn't show."

*Sources: the pipeline, cleaning, forecasting, rules, localisation timings, schedules, monitoring and evaluation
come from my manuscript. Kubernetes on Azure, the SAGA orchestrator and workers, and the DEV, QA and PRODUCTION
sites are confirmed implementation facts. The release gate and the per-event registry are my proposals, in line
with the manuscript's own future-work section.*
