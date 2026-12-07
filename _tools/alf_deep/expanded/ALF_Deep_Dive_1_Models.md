# ALF deep dive 1: the machine-learning models

*Part 1 of 4. ALF (AI Leak Finder) is my leak detection and localisation work at Bentley Systems. This part
explains every model in it: what each one is, what job it does, how it works inside, and how I'd talk about it.
The tags say where each fact comes from, so I never claim more than I can back up.*

| Tag | Meaning |
|---|---|
| 📄 | Published: in one of our papers, a Bentley patent or the public PUB case study |
| ✅ | Confirmed implementation fact that I can state from my own work |
| 🛠️ | My design, my proposal or a teaching example: I say "I would" or "a toy version" |
| ✏️ | Check against my own records before I say it out loud |

## 1. The big picture: which model does which job

ALF answers one question for a water utility several times a day: *is something abnormal happening in this zone,
and where should a crew look?* Labelled leaks are rare and biased towards the ones that were easy to find, so ALF
doesn't train a leak classifier. It learns what **normal** looks like for every sensor, treats a lasting departure
from normal as evidence, and then uses a calibrated hydraulic model to work out *where* the departure could come
from.

```text
sensor data ─► clean & align ─► forecast "normal" per sensor ─► residuals ─► event rules ─► event
                                 (EKF–DBN, library models)        │
                                  or STL + SPC charts ────────────┘
event ─► pressure drops ─► spread along the pipes (IDW) ─► clusters ─► GA search in the hydraulic model ─► hotspots
```

| Model | Its job in ALF | Stage | Source |
|---|---|---|---|
| **EKF–DBN** (deep belief network trained and updated by an extended Kalman filter) | Forecasts 24 h of flow and pressure for each sensor: the "normal" baseline | Prediction | 📄 |
| **Genetic algorithm** (fast messy GA from Bentley's Darwin optimiser) | Chooses the DBN's configuration: learning rate, number of hidden layers, neurons per layer | Training | 📄 |
| **Forecasting library** (statistical, machine-learning and deep-learning families) | Per-sensor alternatives, compared on a chronological split | Prediction | 📄 families, ✏️ exact members |
| **Modified STL + X-bar / CUSUM / EWMA** | An alternative way to flag outliers, with no model training | Detection | 📄 |
| **Event rules** | Turn residuals and outliers into events, and screen out sensor and operational causes | Detection | 📄 |
| **Calibrated hydraulic model** | The physics: recalibrated daily against the sensors | Physics | 📄 |
| **Pressure-drop interpolation (IDW along pipes) + clustering** | Turns an event into candidate areas | Localisation | 📄 |
| **Genetic algorithm + pressure-dependent emitters, run in parallel** | Narrows a candidate area to hotspot pipes | Localisation | 📄 |

> **Say this:** "ALF is a hybrid. A learned model says *when* behaviour stopped being normal, and the physics model says
> *where* an extra withdrawal would have to be to explain it. The main learned model is an EKF–DBN that forecasts
> 24 hours of flow and pressure for every sensor."

## 2. EKF–DBN, piece by piece

EKF–DBN combines two old but solid ideas. A **deep belief network** learns the shape of normal behaviour. An
**extended Kalman filter** keeps adjusting the network's weights as each new reading arrives, and says how
confident the forecast is. One terminology trap: in our work DBN means *deep belief network*, not *dynamic Bayesian
network*.

### 2.1 What does a deep belief network represent?

**In one line:** a stack of small two-layer networks (restricted Boltzmann machines, RBMs), trained one layer at a
time to describe the data, then topped with an output layer and tuned to forecast.

**Everyday analogy:** learning to read. You learn letters first, then words built from letters, then sentences
built from words. Each layer learns from what the layer below has already learned.

| Part | What it means in plain words |
|---|---|
| Visible units | The inputs: recent pressure or flow values. Our patent uses Gaussian visible units, because pressure and flow are continuous 📄 |
| Hidden units | Learned features: patterns such as "morning peak starting" that the next layer can use |
| RBM | One visible layer plus one hidden layer, trained to reproduce its own input without labels |
| Greedy layer-wise pretraining | Train RBM 1 on the data, then use its hidden outputs as the data for RBM 2, and so on 📄 |
| Output layer | Added on top after pretraining; it produces the forecast |
| Fine-tuning | Adjusts all the weights to forecast well: by backpropagation, or in our method by the EKF 📄 |

Pretraining gives the deep network a sensible starting point, which was historically the way to train deep
networks of sigmoid units at all. Today most new networks skip it because modern activations and optimisers train
deep networks directly. I don't pretend otherwise. What matters for ALF is that this model has been validated on
real networks and adapts online, so any replacement has to beat it on our data, not on reputation.

### 2.2 What does the extended Kalman filter represent here?

**In one line:** it treats every weight and bias of the network as a hidden quantity to estimate, and nudges them
each time a new reading arrives, by an amount set by how unsure we are about the weights compared with how noisy
the reading is.

**Everyday analogy:** a ship's navigator. The navigator keeps a best guess of the position and an idea of how
unsure it is. When a new GPS fix arrives, the guess moves towards the fix: a lot if the guess was shaky and the fix
is precise, only a little if it's the other way round.

The model in our patent is short enough to say out loud 📄:

```text
weights stay roughly the same:   W(t) = W(t−1) + small random drift
the reading is the network:      Y(t) = network(W(t), inputs(t)) + measurement noise
```

| Symbol | Plain meaning in ALF |
|---|---|
| **W** | All the DBN's weights and biases, as one long vector. Biases are treated as weights on a constant input of 1 📄 |
| **P** | How unsure we are about each weight, and how the weights' errors move together |
| **Q** | How fast the weights are allowed to drift: the network's flexibility |
| **R** | How noisy one reading is. The patent bases it on sensor precision, or estimates it from a moving window of data 📄 |
| **H** | How much the forecast moves when each weight moves: the network's Jacobian, built layer by layer with the chain rule 📄 |
| **innovation** | Observed reading minus forecast: the surprise |
| **S = H·P·Hᵀ + R** | How big a surprise we should expect |
| **K = P·Hᵀ·S⁻¹** | The Kalman gain: how far to move the weights for this surprise |

Each new reading then runs four steps: grow P a little by Q; forecast; compute S and K; move the weights by K times
the innovation and shrink P. One small detail: the patent writes the update with a minus sign in its own notation.
The usual textbook form *adds* K times (observed − forecast), and I always state my sign convention before I discuss
residuals.

### 2.3 Why use an EKF instead of ordinary backpropagation?

- **It learns online.** New data is folded in as it arrives, without a full retraining pass and without pausing
  prediction 📄. For a 24/7 service with hundreds of sensors that is the whole point.
- **It gives uncertainty for free.** The covariance gives each forecast an upper and a lower bound. Values outside
  the bounds are treated as outliers and ignored, and the bounds are updated as data is assimilated 📄. That is
  exactly what a leak detector needs: a band of normal behaviour, and a rule that what falls outside it is evidence,
  not something to learn from.
- **The cost.** P is the number of weights squared. That's fine for small per-sensor networks, but a large network
  needs a block-diagonal or decoupled approximation, and you lose some correlations between weights.

### 2.4 The genetic algorithm on top

Nobody wants to hand-tune the number of layers for every sensor. Our method uses a **fast messy genetic algorithm**
from Bentley's Darwin Optimization Framework 📄. Each candidate is a binary string that decodes to hyperparameters:
the learning rate, the number of hidden layers and the neurons per layer. Each candidate is pretrained, its training
error becomes its fitness, and the search continues until the error meets a threshold or another stopping rule
applies 📄. In engineering terms it is automated hyperparameter search. The one rule I'd add 🛠️: the search must only
ever see training and validation data, never the period you later report results on.

### 2.5 Where EKF–DBN sits in ALF, and its history

In the Singapore deployment the data-driven predictor is the EKF–DBN, producing a 24-hour forecast of flow and
pressure dynamics 📄. In the published field application, its prediction was also the pressure baseline from which
the pressure drops were measured for localisation 📄.

| Year | Step | Source |
|---|---|---|
| 2017 | DBN + genetic algorithm + EKF for water distribution data (CCWI conference) | 📄 Wu, Rahman, Li |
| 2019 | Evolutionary deep learning with EKF for prediction and data assimilation (*J. Comput. Civ. Eng.*) | 📄 Li, Wu, Rahman |
| Patent | Evolutionary deep learning with EKF for modelling and data assimilation (US 11,783,194) | 📄 Bentley |
| 2022 | GPU-accelerated predictive modelling framework with statistical, ML and DL families | 📄 Kalfarisi et al. |
| 2023 | High-fidelity digital twin for anomaly detection and localisation in Singapore | 📄 Wu et al. |
| 2024 | 24/7 cloud-hosted evaluation in Singapore: EKF–DBN 24 h forecasts | 📄 Chew et al. |

### 2.6 A toy version you can run, and what it taught me 🛠️

This is not ALF's code. It's a small network of 4 inputs and 6 hidden units, so the EKF mechanics fit on one
screen. It skips the RBM pretraining and starts from random weights. The data is a synthetic pressure signal with a
daily cycle, plus a 1.5 m drop on day 13 for 30 readings: our "leak".

**Concept before the code.** For each new reading: forecast first, measure the surprise, compare it with the
expected spread, and only learn from the reading if it looks normal. If it doesn't, flag it, and feed tomorrow the
expected value instead of the anomaly.

```python
import numpy as np                                          # arrays and linear algebra

rng = np.random.default_rng(0)                              # fixed seed, so every run gives the same numbers
n_in, n_hid = 4, 6                                          # 4 inputs (same time, 1-4 days ago); 6 hidden
n_par = n_hid * (n_in + 1) + (n_hid + 1)                    # every weight and bias, counted once

def unpack(theta):                                          # flat vector -> the two layers
    W1 = theta[:n_hid * (n_in + 1)].reshape(n_hid, n_in + 1)  # hidden layer; last column is the bias
    w2 = theta[n_hid * (n_in + 1):]                         # output layer; last entry is the bias
    return W1, w2                                           # hand both back

def forward(theta, u):                                      # the network's forecast for one input window
    W1, w2 = unpack(theta)                                  # get the layers
    h = 1.0 / (1.0 + np.exp(-(W1 @ np.append(u, 1.0))))     # sigmoid hidden units (bias = input of 1)
    return w2 @ np.append(h, 1.0), h                        # linear output, plus hidden values

def jacobian(theta, u):                                     # H = d(forecast) / d(each weight)
    W1, w2 = unpack(theta)                                  # get the layers
    y, h = forward(theta, u)                                # run the network once
    slope = h * (1.0 - h)                                   # sigmoid slope of each hidden unit
    d_W1 = np.outer(w2[:n_hid] * slope, np.append(u, 1.0))  # chain rule into the hidden weights
    d_w2 = np.append(h, 1.0)                                # output weights act directly
    return np.concatenate([d_W1.ravel(), d_w2])             # same order as theta

# --- a synthetic pressure signal: 15-minute readings, a daily cycle, and noise ---
t = np.arange(14 * 96)                                      # 14 days x 96 readings per day
p = 30 + 3 * np.sin(2 * np.pi * t / 96) + rng.normal(0, 0.2, t.size)  # pressure in metres
p[12 * 96 + 40: 12 * 96 + 70] -= 1.5                        # a 1.5 m drop on day 13: our "leak"
z = (p - p[:7 * 96].mean()) / p[:7 * 96].std()              # standardise with week-1 statistics only

theta = rng.normal(0, 0.3, n_par)                           # start weights (EKF-DBN: from RBM pretraining)
P = np.eye(n_par) * 1.0                                     # how unsure we are about each weight
Q = np.eye(n_par) * 1e-6                                    # how fast the weights may drift
R = 0.02                                                    # how noisy one reading is (standardised units)

z_feed = z.copy()                                           # the history the model is allowed to see
errors_lst, flags_lst = [], []                              # results to look at afterwards
for k in range(4 * 96, t.size):                             # walk through time, one reading at a time
    u = z_feed[[k - 384, k - 288, k - 192, k - 96]]         # same time 4, 3, 2, 1 days ago: day-ahead
    y_obs = z[k]                                            # the reading we are about to receive
    P = P + Q                                               # predict step: weights stay, doubt grows a little
    y_hat, _ = forward(theta, u)                            # forecast BEFORE seeing the reading
    H = jacobian(theta, u)                                  # sensitivity of the forecast to each weight
    S = H @ P @ H + R                                       # expected spread of the forecast error
    e = y_obs - y_hat                                       # innovation: observed minus expected
    errors_lst.append(abs(e))                               # keep the error for the summary
    if k > 7 * 96 and abs(e) > 3 * np.sqrt(S):              # outside the 3-sigma band, after week 1
        flags_lst.append(k)                                 # flag it as anomaly evidence...
        z_feed[k] = y_hat                                   # ...feed forward the expected value...
        continue                                            # ...and do NOT learn from it
    K = P @ H / S                                           # Kalman gain: how much to trust this reading
    theta = theta + K * e                                   # move the weights toward the reading
    P = P - np.outer(K, H @ P)                              # we are now a bit more certain

day_err = [np.mean(errors_lst[d * 96:(d + 1) * 96]) for d in range(10)]  # mean error per day (from day 5)
print("mean |error|, day 5 vs day 12:", round(day_err[0], 3), round(day_err[7], 3))  # learning lowers it
leak_flags = [k for k in flags_lst if 12 * 96 + 40 <= k < 12 * 96 + 70]  # flags inside the leak window
n_else = len(flags_lst) - len(leak_flags)                   # flags outside the leak window
print("flags in leak window:", len(leak_flags), "of 30 | elsewhere:", n_else)  # the result
```

What I got when I ran it, and why it matters:

| Version | Leak readings flagged (of 30) | False flags elsewhere |
|---|---|---|
| Inputs = the **last hour** of readings | 2 | 1 |
| Inputs = **same time, 1–4 days ago**, with the learning gate | **30** | **0** |
| Same day-ahead inputs, **no** learning gate | 6 | 3 |

Two lessons, both real ALF design points:

1. **A forecast built from the last hour follows the leak down.** Once the drop starts, the inputs already contain
   the drop, so the forecast "agrees" with it and the residual vanishes. A day-ahead baseline, like ALF's 24-hour
   forecast, was formed before the leak, so the leak stands out.
2. **If the model learns from the leak, it partly forgets it.** Without the gate, the weights move towards the
   anomaly, most of the leak is no longer flagged, and the anomaly echoes into the next day as false flags. Scoring
   the reading *before* updating, and not learning from flagged readings, is what keeps the baseline honest.

> **Say this (30 seconds):** "EKF–DBN is a deep belief network: stacked RBMs pretrained layer by layer, then an output
> layer that forecasts flow or pressure. Instead of retraining it, an extended Kalman filter treats the weights as a
> state and updates them with every new reading, weighting each update by how unsure the weights are and how noisy
> the sensor is. Its covariance gives each forecast an upper and lower bound, so readings outside the band are
> flagged, and not learned from. In Singapore it produces the 24-hour flow and pressure baseline."

## 3. The forecasting library, and where random forests fit

### 3.1 What does the library represent?

**In one line:** a toolbox that, for each sensor, builds the same features, tries several model families and keeps
the one that forecasts best on a later period.

Our 2022 framework paper describes exactly this 📄. It integrates data preprocessing with statistical,
machine-learning and deep-learning algorithms, is accelerated with GPU computing, and studies how training data
size, model update frequency and input data size affect performance. On real monitoring data it reported 91%
accuracy for flows and 98% for pressures. ✏️ I check how "accuracy" is defined in the paper before quoting it
(it's commonly 100% minus MAPE).

The machine-learning pipeline in the manuscript 📄 has four steps:

1. Build lagged windows: past values as inputs.
2. Standardise the inputs, fitting the scaler on the training period only.
3. Add Fourier terms (sines and cosines of the time of day and the day of week), so the model can represent cycles.
4. Reverse the scaling after prediction, so forecasts come back in metres or m³/h.

Selection is **chronological**: train on the past, evaluate on a later period. A routine refit of the chosen model is
kept separate from re-running the family or hyperparameter search 📄.

### 3.2 Typical members of each family

Use this table to explain the families. ✏️ Before naming any of them as ALF's, tick the ones that were actually in
the paper's library.

| Family | Typical members | Good at | Weak at |
|---|---|---|---|
| Statistical | Seasonal naive, ARIMA/SARIMA, Holt–Winters exponential smoothing | Clear cycles, small data, explainable | Non-linear effects, many inputs |
| Machine learning | Random forest, gradient boosting (e.g. XGBoost), support vector regression, k-nearest neighbours | Non-linear patterns from engineered lags and calendar features | Extrapolating beyond what it has seen; no online update |
| Deep learning | MLP, LSTM/GRU, DBN, EKF–DBN | Complex non-linear dynamics; EKF–DBN adds online updates and uncertainty | Data and compute; tuning |

### 3.3 What does a random forest represent?

**In one line:** many decision trees, each grown on a random resample of the training rows and considering a random
subset of features at each split. The forest's forecast is the average of the trees' forecasts.

**Everyday analogy:** ask 200 experienced operators "what will the flow be tomorrow at 9 am?", each of whom has seen
a slightly different slice of history, and take the average. Individual guesses are noisy; the average is steady.

| Setting | Plain meaning |
|---|---|
| `n_estimators` | How many trees (operators) vote |
| `min_samples_leaf` | The smallest group of past examples a tree may base one answer on; larger means smoother |
| `max_features` | How many features each split may consider; this randomness decorrelates the trees |
| Bootstrap | Each tree trains on a resample of the rows drawn with replacement |

Why it suits sensor forecasting: once you give it lags and Fourier terms, it handles non-linear, interacting effects
(weekday × hour) without tuning, and it's fast and robust. Where it is weak, and the points I'd raise unprompted:

- **It can't extrapolate.** A tree predicts an average of training targets, so after a network change pushes flows
  higher than anything in training, the forecast hits a ceiling.
- **It doesn't learn online.** New behaviour means a refit, unlike the EKF update.
- **No native uncertainty.** The spread of the trees is a rough indicator; quantile forests or conformal intervals
  are the principled options.

### 3.4 A day-ahead random-forest forecaster you can run 🛠️

**Concept before the code.** For a 24-hour forecast, every feature must be known 24 hours ahead: lags of at least one
day, plus calendar and Fourier terms. Then split by time, beat a simple baseline first, and only then claim the model
is useful.

```python
import numpy as np                                          # arrays
import pandas as pd                                         # tables with a time index
from sklearn.ensemble import RandomForestRegressor          # the random forest
from sklearn.metrics import mean_absolute_error             # MAE, the error we report daily

rng = np.random.default_rng(1)                              # fixed seed
idx = pd.date_range("2026-01-05", periods=8 * 7 * 96, freq="15min")  # 8 weeks of 15-minute timestamps
hour = idx.hour + idx.minute / 60                           # time of day in hours
daily = 40 + 25 * np.sin(2 * np.pi * (hour - 6) / 24)       # a daily demand cycle
weekend = np.where(idx.dayofweek >= 5, -8, 0)               # lower flow at weekends
flow_df = pd.DataFrame({"flow": daily + weekend + rng.normal(0, 3, len(idx))}, index=idx)  # flow in m3/h

# 1. Features that are known 24 h ahead: only lags of 96 steps (one day) or more
flow_df["lag_1d"] = flow_df["flow"].shift(96)               # same time yesterday
flow_df["lag_2d"] = flow_df["flow"].shift(192)              # same time two days ago
flow_df["lag_7d"] = flow_df["flow"].shift(672)              # same time last week
day_frac = (hour / 24).to_numpy()                           # position in the day, 0..1
for k in [1, 2, 3]:                                         # three daily harmonics
    flow_df[f"sin_d{k}"] = np.sin(2 * np.pi * k * day_frac)  # Fourier sine term
    flow_df[f"cos_d{k}"] = np.cos(2 * np.pi * k * day_frac)  # Fourier cosine term
flow_df["weekend"] = (idx.dayofweek >= 5).astype(int)       # calendar flag
flow_df = flow_df.dropna()                                  # first week has no 7-day lag

# 2. Chronological split: train on the past, test on the later period
split = flow_df.index[0] + pd.Timedelta(weeks=5)            # 5 weeks to train
train_df = flow_df[flow_df.index < split]                   # earlier rows
test_df = flow_df[flow_df.index >= split]                   # later rows, never seen in training
feature_lst = [c for c in flow_df.columns if c != "flow"]   # everything except the target

# 3. Baseline first: same time last week
mae_naive = mean_absolute_error(test_df["flow"], test_df["lag_7d"])  # the number to beat

# 4. Random forest
rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=0, n_jobs=-1)  # 200 trees
rf.fit(train_df[feature_lst], train_df["flow"])             # learn from the past only
mae_rf = mean_absolute_error(test_df["flow"], rf.predict(test_df[feature_lst]))  # error on the future

print(f"MAE seasonal naive: {mae_naive:.2f} m3/h")                # the baseline
print(f"MAE random forest:  {mae_rf:.2f} m3/h")                   # must be lower to be useful
```

On this synthetic flow the seasonal-naive baseline (same time last week) scored an MAE of 3.39 m³/h, and the random
forest 2.54 m³/h. The habit to show in an interview is the order: **causal features → chronological split → baseline →
model**.

### 3.5 How the forecasters compare

| | EKF–DBN | Random forest | LSTM / GRU | SARIMA |
|---|---|---|---|---|
| Learns online | Yes, with each reading | No, refit | Only with explicit fine-tuning | Refit or state update |
| Uncertainty | From the EKF covariance | Rough (spread of trees) | Needs an extra head or an ensemble | Built in, under assumptions |
| Extrapolation | Limited, like most networks | Poor (ceiling at training range) | Limited | Follows the trend |
| Data and compute | Moderate; covariance grows as weights² | Low | High | Low |
| Explainability | Low | Medium (feature importance) | Low | High |

> **Say this:** "The library compares families per sensor on a chronological split. A random forest on day-ahead lags
> and Fourier terms is a strong, cheap benchmark, but it can't extrapolate or update online. That's why the
> production baseline in Singapore is the EKF–DBN, which updates with every reading and gives a confidence band."

## 4. The statistical branch: decompose, then control charts

Not every deployment needs a trained forecaster. A published alternative 📄 first removes the daily and weekly
seasonal pattern with a **modified STL decomposition**, keeping departures from a median reference. Then classic
**statistical process control** charts flag outliers. A Bentley patent describes the same chain 📄: decompose the
time series to remove seasonality, detect outliers with SPC, then classify sensor events with flow and pressure
thresholds.

| Chart | What it watches, in plain words | Best at |
|---|---|---|
| **X-bar** | The average of a small group of readings, against limits around the normal mean | Sudden, sizeable shifts |
| **CUSUM** | A running total of deviations beyond a small allowance; alarms when the total grows too large | Small shifts that persist, like a slow leak |
| **EWMA** | An exponentially weighted average, so recent readings count most | Small shifts in noisy data |

Why keep it alongside the learned models: it needs no training, it's transparent, and it's cheap. It's also a useful
check, because a leak that both branches see is more convincing than one only the neural network sees.

## 5. From residuals to events: the rules

The model never decides on its own what counts as a leak. Explicit rules do, and they are configured per utility. In
the Singapore evaluation the anomaly categories were 📄:

| Category | Rule (Singapore evaluation) | Usually means |
|---|---|---|
| Data offset | A constant deviation of at least 0.5 m between the 24 h prediction and the data | Sensor offset or recalibration, not a leak |
| Anomalous pressure | Correlation between prediction and data below 70% | A change in the profile's shape: operations or sensor |
| Network operational change | Sudden flow variations across the whole network | A pump or valve change |
| Hydraulic outlier | Low-pressure or high-flow outliers from at least one sensor | Possible leak: goes forward as evidence |

Outliers are then clustered into system events 📄. The manuscript adds the principles I always state: one sensor on
its own is evidence, not a conclusion; coincident high flow and low pressure is stronger evidence; and a priority
score built from outlier counts is a decision aid, not a probability, unless it has been calibrated.

## 6. The physics that finishes the job

- **Daily recalibration.** In Singapore the hydraulic model is updated every day with pump status, tank levels and
  boundary flows 📄. Our calibration papers adjust demand multipliers until simulated pressures and flows match the
  sensors 📄.
- **Pressure-drop interpolation.** Each sensor's average drop during the event is spread to unsensed junctions,
  weighted by *pipe-path* distance rather than straight-line distance, because water follows the pipes 📄.
- **Clusters.** Connected junctions are traced outwards from the peaks to form candidate areas 📄.
- **Genetic-algorithm search.** Candidate leaks are modelled as pressure-dependent emitters (flow = K × pressure^η).
  The GA keeps the combinations that best reproduce the measured heads and flows, run in parallel. The published
  Singapore case needed about 60,000 trials: 16 minutes on one core, 4 minutes with six workers 📄.

## 7. Results I can quote, and how to say them carefully

| Result | Source |
|---|---|
| Singapore: a true leak detected on 30–31 January 2024, almost two weeks before field confirmation in mid-February; the confirmed leak was about 220 m from the pressure station that flagged it, and the hotspots were within 500 m of that station | 📄 Chew et al. 2024 |
| Digital twin paper: event detection accuracy above 80%, with a lead time of 1–3 days, on three supply zones with more than 1,000 km of pipe | 📄 Wu et al. 2023 |
| PUB case study (benchmark): 45 events detected, 38 confirmed true; field teams search 1 km of pipe or less per event | 📄 Bentley case study |
| Forecasting framework: 91% accuracy for flows, 98% for pressures | 📄 Kalfarisi et al. 2022 (✏️ check the metric's definition) |
| Daily model error, Singapore: per-zone MAPE grouped as good (<5%), fair (5–10%), bad (>10%) | 📄 Chew et al. 2024 |
| Five utilities; 43 event records from three of them, 25 within 500 m; no false-alert rate yet | ✅ manuscript (unpublished) |

The careful phrasing: forecast accuracy, localisation distance and detection rate are three different things. I
never let a 98% forecast accuracy sound like 98% of leaks found.

## 8. Questions I should expect

**"Why a deep belief network in 2026? Why not an LSTM or a transformer?"**
🎯 Because of what it does in production, not its age. ⚡ "It adapts online through the EKF and gives a confidence
band with every forecast, which is exactly what a leak detector needs. An LSTM or transformer would need online
fine-tuning and an uncertainty method added on. I'd happily run one as a challenger, and it would have to beat the
EKF–DBN on detection, not just on forecast error."

**"Did you use random forests?"**
🎯 Answer from the record. ⚡ "Our forecasting framework compares statistical, machine-learning and deep-learning
families per sensor ✏️ (and the random forest was / wasn't one of them). In production the main predictor in
Singapore is the EKF–DBN. Random forests are a strong benchmark on lag and Fourier features, but they can't
extrapolate or update online."

**"How do you stop the model learning the leak?"**
⚡ "Score each reading before learning from it. Readings outside the EKF's band are flagged and not assimilated, and
flagged values aren't fed forward as inputs. Routine refits leave out unresolved event periods."

**"Where does your uncertainty come from?"**
⚡ "From the EKF's parameter covariance, projected through the network: that gives the upper and lower bounds. I'd
still check the band's real coverage per sensor, because a nominal 95% band isn't guaranteed to cover 95%."

**"How do you pick a model for each sensor?"**
⚡ "Chronologically: train on the past, test on a later period, against a seasonal-naive baseline. A routine refit
is separate from re-running the family search, which only happens when the fit degrades or the network changes."

## Sources

- 📄 Chew, A. *et al.* (2024) A 24/7 cloud-hosted solution evaluation for anomaly detection and localization of
  large-scale water distribution networks in Singapore. *Eng. Proc.* 69, 147. <https://www.mdpi.com/2673-4591/69/1/147>
- 📄 US Patent 11,783,194: Evolutionary deep learning with extended Kalman filter for modeling and data assimilation
  (Bentley Systems). <https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11783194>
- 📄 Wu, Z. Y., Rahman, A., Li, Q. (2017) Applying deep learning with extended Kalman filter and genetic algorithm
  optimization for water distribution data-driven modeling. CCWI 2017.
  <https://orda.shef.ac.uk/articles/view/5363875>
- 📄 Li, Q., Wu, Z. Y., Rahman, A. (2019) Evolutionary deep learning with extended Kalman filter for effective
  prediction modeling and efficient data assimilation. *J. Comput. Civ. Eng.* 33(3), 04019014.
- 📄 Kalfarisi, R. *et al.* (2022) Predictive modeling framework accelerated by GPU computing for smart water grid
  data-driven analysis in near real-time. *Adv. Eng. Softw.* 173, 103287.
- 📄 Wu, Z. Y. *et al.* (2023) High fidelity digital twin-based anomaly detection and localization for smart water grid
  operation management. *Sustain. Cities Soc.* <https://doi.org/10.1016/j.scs.2023.104446>
- 📄 Wu, Z. Y. & He, Y. (2021) Time series data decomposition-based anomaly detection and evaluation framework.
  *J. Water Resour. Plann. Manage.* 147, 04021059. Related patent: US 11,960,254.
- 📄 Zhang, A. H. *et al.* (2025) Near real-time anomaly event localization by pressure drop interpolation,
  clustering, and parallel optimization of hydraulic model calibration. *J. Water Resour. Plann. Manage.* 151.
- 📄 Bentley Systems: PUB Singapore case study. <https://de.bentley.com/cs-pub-digital-anomaly-ltr-en-lr>
- ✅ My revised ALF manuscript (5 December 2026, unpublished).
