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
