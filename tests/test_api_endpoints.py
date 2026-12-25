"""Regression tests for the CDN-safe internal-API contract.

The project's hard-won rule: internal API routes must always return HTTP 200 with the
error carried in the JSON body, because a non-200 response from an internal endpoint gets
intercepted by the Vercel CDN and rewritten to HTML — which makes every caller's
`r.json()` throw (the frontend status panel and the agent's neat_status/run_neat tools).

These tests exercise /api/status and /api/evolve directly (async, no server, no Redis).
"""
import asyncio
import json
import types

import pytest


def _call(coro):
    return asyncio.run(coro)


def _body(resp):
    return json.loads(resp.body)


def _fake_request():
    # evolve_endpoint only touches request.headers when CRON_SECRET is set (we unset it).
    return types.SimpleNamespace(headers={})


# ── /api/status ──────────────────────────────────────────────────────────────

def test_status_no_data_returns_200(dot, monkeypatch):
    monkeypatch.setattr(dot, "load_state", lambda: None)
    resp = _call(dot.status_endpoint())
    assert resp.status_code == 200
    assert _body(resp)["status"] == "no_data"


def test_status_error_path_returns_200_not_500(dot, monkeypatch):
    # A legacy/partial state in Redis that makes reconstruction raise must NOT 500.
    monkeypatch.setattr(dot, "load_state",
                        lambda: {"generation": 1, "task_idx": 0, "history": []})

    def boom(_state):
        raise KeyError("population")

    monkeypatch.setattr(dot, "pop_from_dict", boom)
    resp = _call(dot.status_endpoint())
    assert resp.status_code == 200
    body = _body(resp)
    assert body["status"] == "error"
    assert "population" in body["error"]


def test_status_success_returns_200_with_stats(dot, monkeypatch):
    pop = dot.NEATPopulation(pop_size=8, seed=1)
    pop.step(dot.TASKS["a"])
    state = {"generation": 10, "task_idx": 0, "history": [],
             "population": dot.pop_to_dict(pop)}
    monkeypatch.setattr(dot, "load_state", lambda: state)
    resp = _call(dot.status_endpoint())
    assert resp.status_code == 200
    body = _body(resp)
    assert body["total_generations"] == 10
    assert body["current_task"] == "a"
    assert 0.0 <= body["best_fitness"] <= 1.0


# ── /api/evolve ──────────────────────────────────────────────────────────────

def test_evolve_success_offline_returns_200(dot, monkeypatch):
    monkeypatch.delenv("CRON_SECRET", raising=False)
    monkeypatch.setattr(dot, "REDIS_URL", None)
    monkeypatch.setattr(dot, "REDIS_TOKEN", None)
    resp = _call(dot.evolve_endpoint(_fake_request(), generations=3))
    assert resp.status_code == 200
    body = _body(resp)
    assert body["total_generations"] == 3
    assert body["redis_connected"] is False


def test_evolve_exception_returns_200_not_500(dot, monkeypatch):
    monkeypatch.delenv("CRON_SECRET", raising=False)

    def boom(_generations):
        raise RuntimeError("evolution blew up")

    monkeypatch.setattr(dot, "run_batch", boom)
    resp = _call(dot.evolve_endpoint(_fake_request(), generations=3))
    assert resp.status_code == 200
    body = _body(resp)
    assert body["status"] == "error"
    assert "evolution blew up" in body["error"]
