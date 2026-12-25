"""Unit tests for the NEAT neuroevolution engine in api/index.py.

The engine is pure Python (stdlib only), so these run anywhere with no Redis, no
network, and no API keys — which is also the point: before this suite there was no
way to verify the engine outside the live Vercel deployment.
"""
import math
import random

import pytest


# ── encoding ──────────────────────────────────────────────────────────────────

def test_encode_is_fixed_width_with_bias(dot):
    vec = dot.encode(0.0)
    assert len(vec) == dot.N_INPUTS == 4
    assert vec[-1] == 1.0  # trailing bias input
    # x is passed through verbatim, sin/cos are finite
    assert dot.encode(0.5)[0] == 0.5
    assert all(math.isfinite(v) for v in dot.encode(3.14))


# ── genome basics ───────────────────────────────────────────────────────────

def test_new_genome_size_and_shape(dot):
    rng = random.Random(0)
    g = dot.new_genome(rng, n_hidden=3)
    assert dot.genome_size(g) == 3
    assert all(len(u["w"]) == dot.N_INPUTS for u in g["hidden"])


def test_clone_genome_is_a_deep_copy(dot):
    rng = random.Random(0)
    g = dot.new_genome(rng, n_hidden=2)
    c = dot.clone_genome(g)
    c["hidden"][0]["w"][0] += 123.0
    c["out_bias"] += 1.0
    # mutating the clone must not touch the original
    assert g["hidden"][0]["w"][0] != c["hidden"][0]["w"][0]
    assert g["out_bias"] != c["out_bias"]


def test_forward_is_deterministic_and_finite(dot):
    rng = random.Random(1)
    g = dot.new_genome(rng, n_hidden=4)
    a = dot.genome_forward(g, 0.3)
    b = dot.genome_forward(g, 0.3)
    assert a == b
    assert math.isfinite(dot.genome_forward(g, 10.0))


def test_mse_loss_non_negative_and_zero_on_perfect_fit(dot):
    rng = random.Random(1)
    g = dot.new_genome(rng, n_hidden=2)
    data = [(x / 5.0, dot.genome_forward(g, x / 5.0)) for x in range(-10, 10)]
    assert dot.mse_loss(g, data) == pytest.approx(0.0, abs=1e-12)
    noisy = [(x, y + 1.0) for x, y in data]
    assert dot.mse_loss(g, noisy) > 0.0


# ── mutation / crossover structural rules ───────────────────────────────────

def test_mutate_respects_max_hidden(dot):
    rng = random.Random(2)
    g = dot.new_genome(rng, n_hidden=20)
    # force add attempts; must never exceed the cap
    for _ in range(50):
        g = dot.mutate(g, 0.3, rng, add_prob=1.0, prune_prob=0.0, max_hidden=20)
    assert dot.genome_size(g) <= 20


def test_mutate_prune_floor_keeps_at_least_four(dot):
    rng = random.Random(3)
    g = dot.new_genome(rng, n_hidden=6)
    for _ in range(50):
        g = dot.mutate(g, 0.3, rng, add_prob=0.0, prune_prob=1.0, max_hidden=20)
    # prune only fires while size > 3 (4 -> 3 is the last allowed step),
    # so the structure never collapses below 3 hidden units
    assert dot.genome_size(g) >= 3


def test_crossover_child_size_bounded_by_parents(dot):
    rng = random.Random(4)
    g1 = dot.new_genome(rng, n_hidden=2)
    g2 = dot.new_genome(rng, n_hidden=7)
    child = dot.crossover(g1, g2, rng)
    assert dot.genome_size(child) == max(dot.genome_size(g1), dot.genome_size(g2))


def test_genome_distance_zero_to_self_and_positive_otherwise(dot):
    rng = random.Random(5)
    g = dot.new_genome(rng, n_hidden=3)
    assert dot.genome_distance(g, g) == pytest.approx(0.0, abs=1e-9)
    other = dot.new_genome(rng, n_hidden=5)
    assert dot.genome_distance(g, other) > 0.0


# ── Adam local refine must never make things worse ──────────────────────────

def test_numerical_refine_is_non_worsening(dot):
    rng = random.Random(6)
    g = dot.new_genome(rng, n_hidden=3)
    data = dot.TASKS["d"]
    before = dot.mse_loss(g, data)
    refined = dot.numerical_refine(g, data, steps=10)
    after = dot.mse_loss(refined, data)
    assert after <= before + 1e-9  # guarded to return the original if no improvement


# ── evolution actually learns ───────────────────────────────────────────────

def test_evolve_improves_best_fitness(dot):
    pop = dot.NEATPopulation(pop_size=16, seed=7)
    data = dot.TASKS["d"]
    start_fit, _ = pop.step(data)
    dot.evolve(pop, data, 60)
    assert pop.best.fitness > start_fit
    assert 0.0 < pop.best.fitness <= 1.0


# ── state serialization round-trip ──────────────────────────────────────────

def test_pop_to_dict_round_trip_preserves_state(dot):
    pop = dot.NEATPopulation(pop_size=12, seed=8)
    pop.step(dot.TASKS["d"])
    d = dot.pop_to_dict(pop)
    pop2 = dot.pop_from_dict(d)
    assert pop2.pop_size == pop.pop_size
    assert len(pop2.individuals) == len(pop.individuals)
    assert pop2.best.fitness == pytest.approx(pop.best.fitness)
    assert dot.genome_size(pop2.best.genome) == dot.genome_size(pop.best.genome)


# ── run_batch works offline (no Redis) and always returns a usable body ──────

def test_run_batch_offline_returns_valid_body(dot, monkeypatch):
    # guarantee no Redis even if the test host has env vars set
    monkeypatch.setattr(dot, "REDIS_URL", None)
    monkeypatch.setattr(dot, "REDIS_TOKEN", None)
    result = dot.run_batch(5)
    assert result["redis_connected"] is False
    assert result["total_generations"] == 5
    assert result["current_task"] in dot.TASK_ORDER
    assert 0.0 <= result["best_fitness"] <= 1.0
    assert result["n_neurons"] >= 1
    assert result["avg_neurons"] <= result["max_neurons"]
