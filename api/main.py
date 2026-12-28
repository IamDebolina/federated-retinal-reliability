"""FastAPI backend:  uvicorn api.main:app

It has no login, so keep it on your own computer (the default address, 127.0.0.1).
"""

from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from api.service import GradingService, json_ready
from common.config import DISCLAIMER, load_config
from preprocessing.image_cleaning import ImageRejected

MAX_BYTES = 20 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = GradingService(load_config())
    app.state.lock = Lock()
    yield


app = FastAPI(title="Federated Retinal Reliability", description=DISCLAIMER, lifespan=lifespan)


class PolicyDecision(BaseModel):
    approve: bool
    person: str = Field(min_length=1, max_length=100)


class HoldRelease(BaseModel):
    person: str = Field(min_length=1, max_length=100)


def call(request: Request, method: str, *arguments):
    """Run one service method at a time and turn its errors into clear HTTP errors."""
    try:
        with request.app.state.lock:
            return json_ready(getattr(request.app.state.service, method)(*arguments))
    except ImageRejected as error:
        raise HTTPException(422, str(error)) from error
    except KeyError as error:
        raise HTTPException(404, str(error.args[0])) from error
    except ValueError as error:
        raise HTTPException(409, str(error)) from error


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "model": request.app.state.service.model_info["details"]}


@app.post("/examine")
def examine(request: Request, file: UploadFile = File(), site: str = Form("A")) -> dict:
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The image is larger than 20 MB")
    return call(request, "examine", data, site)


@app.get("/referrals")
def referrals(request: Request) -> list[dict]:
    return call(request, "referrals")


@app.get("/training")
def training(request: Request) -> dict:
    return call(request, "training")


@app.get("/monitoring")
def monitoring(request: Request) -> dict:
    return call(request, "monitoring")


@app.post("/sites/{site}/drift-check")
def drift_check(request: Request, site: str) -> dict:
    return call(request, "check_drift", site)


@app.post("/sites/{site}/release-hold")
def release_hold(request: Request, site: str, body: HoldRelease) -> dict:
    return call(request, "release_hold", site, body.person)


@app.get("/policies")
def policies(request: Request) -> list[dict]:
    return call(request, "policies")


@app.post("/policies/{version}/decision")
def decide_policy(request: Request, version: int, body: PolicyDecision) -> dict:
    return call(request, "decide_policy", version, body.approve, body.person)


@app.get("/events")
def events(request: Request, limit: int = 200) -> list[dict]:
    return call(request, "events", max(1, min(limit, 1000)))
