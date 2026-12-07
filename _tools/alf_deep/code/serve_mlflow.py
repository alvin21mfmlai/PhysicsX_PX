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
