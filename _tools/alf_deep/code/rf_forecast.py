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
