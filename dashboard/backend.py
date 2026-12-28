"""Where the dashboard gets its data: the API when FRR_API_URL is set, else this computer."""

import os

import requests

from api.service import GradingService, json_ready
from common.config import load_config


class ApiBackend:
    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def _call(self, method: str, path: str, **options):
        response = requests.request(method, self.url + path, timeout=120, **options)
        if not response.ok:
            try:
                message = response.json()["detail"]
            except (ValueError, KeyError):
                message = response.text
            raise RuntimeError(message)
        return response.json()

    def examine(self, data, site):
        return self._call("POST", "/examine", files={"file": data}, data={"site": site})

    def referrals(self):
        return self._call("GET", "/referrals")

    def training(self):
        return self._call("GET", "/training")

    def monitoring(self):
        return self._call("GET", "/monitoring")

    def check_drift(self, site):
        return self._call("POST", f"/sites/{site}/drift-check")

    def release_hold(self, site, person):
        return self._call("POST", f"/sites/{site}/release-hold", json={"person": person})

    def policies(self):
        return self._call("GET", "/policies")

    def decide_policy(self, version, approve, person):
        body = {"approve": approve, "person": person}
        return self._call("POST", f"/policies/{version}/decision", json=body)

    def events(self, limit=200):
        return self._call("GET", "/events", params={"limit": limit})


class LocalBackend:
    """The same methods, run directly in this process."""

    def __init__(self):
        self.service = GradingService(load_config())

    def __getattr__(self, name):
        method = getattr(self.service, name)
        return lambda *arguments: json_ready(method(*arguments))


def make_backend():
    url = os.environ.get("FRR_API_URL")
    return ApiBackend(url) if url else LocalBackend()
