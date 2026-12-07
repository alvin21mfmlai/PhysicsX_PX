from fastapi.testclient import TestClient                   # calls the app without a real server
from alf_api import app                                     # the service under test

PUB = {"Authorization": "Bearer token-pub"}                 # a PUB caller
NL = {"Authorization": "Bearer token-nl"}                   # a caller from another utility
BAD = {"Authorization": "Bearer x"}                         # a token nobody issued
START = "2026-12-08T09:00:00"                               # a forecast start time
FC = "/v1/sensors/P01/forecast"                             # the forecast route for sensor P01

def test_forecast_carries_model_version():                  # promise: every result names its model
    with TestClient(app) as client:                         # "with" runs the lifespan
        r = client.post(FC, json={"start": START, "hours": 1}, headers=PUB)  # one hour ahead
        assert r.status_code == 200                         # it worked
        assert r.json()["model_version"] == "ekfdbn-P01-v7"  # version travels with the result
        assert len(r.json()["points"]) == 4                 # 1 hour = 4 points

def test_other_utility_cannot_see_the_sensor():             # promise: tenants are isolated
    with TestClient(app) as client:                         # start the app
        r = client.post(FC, json={"start": START}, headers=NL)  # NL asks for PUB's sensor
        assert r.status_code == 404                         # tenant comes from the token

def test_bad_inputs_are_refused_with_422():                 # promise: bad data never reaches a model
    with TestClient(app) as client:                         # start the app
        bad_window = {"zone_id": "Z3", "window_start": START, "window_hours": 2}  # 2 h isn't allowed
        h = {**PUB, "Idempotency-Key": "a"}                 # caller + retry key
        assert client.post("/v1/analyses", json=bad_window, headers=h).status_code == 422  # refused
        off_grid = {"sensor_id": "P01", "unit": "m", "readings": [   # a batch with one stray timestamp
            {"timestamp": "2026-12-08T09:00:00", "value": 30.1},   # on the grid
            {"timestamp": "2026-12-08T09:15:00", "value": 30.0},   # on the grid
            {"timestamp": "2026-12-08T09:31:00", "value": 29.9},   # 16 minutes later: off the grid
            {"timestamp": "2026-12-08T09:45:00", "value": 29.8}]}  # on the grid
        r = client.post("/v1/zones/Z3/telemetry", json=off_grid, headers=PUB)  # send it
        assert r.status_code == 422                         # refused before any model runs

def test_unmapped_sensor_is_refused():                      # promise: unmapped data is not accepted
    with TestClient(app) as client:                         # start the app
        rows = [{"timestamp": f"2026-12-08T09:{m:02d}:00", "value": 30.0} for m in (0, 15, 30, 45)]  # valid
        batch = {"sensor_id": "P99", "unit": "m", "readings": rows}  # but P99 isn't mapped
        r = client.post("/v1/zones/Z3/telemetry", json=batch, headers=PUB)  # send it
        assert r.status_code == 422                         # refused
        assert r.json()["detail"] == "sensor not mapped"    # with a reason the caller can act on

def test_retry_returns_the_same_run():                      # promise: retries don't start a second run
    with TestClient(app) as client:                         # start the app
        body = {"zone_id": "Z3", "window_start": START, "window_hours": 3}  # a 3-hour window
        h = {**PUB, "Idempotency-Key": "k-1"}               # the same key on both calls
        first = client.post("/v1/analyses", json=body, headers=h).json()["run_id"]   # first call
        second = client.post("/v1/analyses", json=body, headers=h).json()["run_id"]  # the retry
        assert first == second                              # no second expensive run
        other = client.get(f"/v1/analyses/{first}", headers=NL)  # another utility asks for our run
        assert other.status_code == 404                     # ...and can't see it

def test_outcome_must_be_one_of_four():                     # promise: ground truth is well formed
    with TestClient(app) as client:                         # start the app
        ok = client.post("/v1/events/E1/outcome", json={"finding": "leak"}, headers=PUB)    # valid
        bad = client.post("/v1/events/E1/outcome", json={"finding": "maybe"}, headers=PUB)  # not a category
        assert ok.status_code == 201 and bad.status_code == 422  # accepted, refused

def test_bad_token_and_ready():                             # promise: unknown callers are rejected
    with TestClient(app) as client:                         # start the app
        r = client.post(FC, json={"start": START}, headers=BAD)  # a token we never issued
        assert r.status_code == 401                         # not authenticated
        assert client.get("/ready").json() == {"ready": True}  # the lifespan has run
