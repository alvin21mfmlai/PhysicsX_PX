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
