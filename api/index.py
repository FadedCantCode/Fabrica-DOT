"""
/api/index.py —— DOT: 會長出神經元的可演化網路(NEAT 式拓樸演化)

跟之前最大的差別:神經元數量不再固定。genome 是一組「隱藏單元」的集合,
演化過程可以:
  - add_neuron:長出一個新的隱藏單元(隨機初始化權重)
  - prune_neuron:刪掉貢獻最低的隱藏單元
  - perturb:擾動現有權重(self-adaptive sigma)
所以網路結構會從最小(0~1 個隱藏單元)隨演化長大或精簡,這是真正的拓樸演化,
不是固定結構調權重。

終點誠實聲明:它長成的是一個小型函數逼近器,不是語言模型。
"""

from fastapi import FastAPI, Request, Query
from fastapi.responses import JSONResponse, HTMLResponse
import ast as _ast
import base64
import json
import math
import os
import random
import re
import time


# ============================================================
# 輸入編碼:把純量 x 編成固定輸入向量(這層不演化,演化的是隱藏層)
# ============================================================

def encode(x: float) -> list:
    return [x, math.sin(x), math.cos(x), 1.0]  # 最後一項是 bias 輸入

N_INPUTS = len(encode(0.0))


# ============================================================
# genome:一個可變大小的隱藏單元集合 + 一組輸出權重
# 每個 hidden unit = {"w": [N_INPUTS 個輸入權重], "out": 對輸出的權重}
# ============================================================

def new_hidden_unit(rng):
    return {"w": [rng.uniform(-1, 1) for _ in range(N_INPUTS)], "out": rng.uniform(-1, 1)}


def new_genome(rng, n_hidden=1):
    return {
        "hidden": [new_hidden_unit(rng) for _ in range(n_hidden)],
        "out_bias": rng.uniform(-0.5, 0.5),
    }


def genome_forward(genome, x):
    feats = encode(x)
    total = genome["out_bias"]
    for unit in genome["hidden"]:
        z = sum(w * f for w, f in zip(unit["w"], feats))
        total += math.tanh(z) * unit["out"]
    return total


def genome_size(genome):
    return len(genome["hidden"])


def clone_genome(genome):
    return {
        "hidden": [{"w": list(u["w"]), "out": u["out"]} for u in genome["hidden"]],
        "out_bias": genome["out_bias"],
    }


def mse_loss(genome, data):
    n = len(data)
    return sum((genome_forward(genome, x) - y) ** 2 for x, y in data) / n


# ============================================================
# 結構距離:兩個 genome 差多少(單元數差 + 最近單元權重差)
# 給 version history / confidence 用,也是 speciation 的基礎
# ============================================================

def genome_distance(g1, g2):
    size_diff = abs(genome_size(g1) - genome_size(g2))
    h1, h2 = g1["hidden"], g2["hidden"]
    if not h1 or not h2:
        return size_diff + 1.0
    wdiff = 0.0
    for u in h1:
        best = min(
            sum((a - b) ** 2 for a, b in zip(u["w"], v["w"])) + (u["out"] - v["out"]) ** 2
            for v in h2
        )
        wdiff += math.sqrt(best)
    return size_diff + wdiff / len(h1)


# ============================================================
# 突變:結構(長/刪神經元)+ 權重擾動
# ============================================================

def mutate(genome, sigma, rng, add_prob=0.18, prune_prob=0.04, max_hidden=20):
    g = clone_genome(genome)

    # 長出新神經元
    if rng.random() < add_prob and len(g["hidden"]) < max_hidden:
        g["hidden"].append(new_hidden_unit(rng))

    # 刪掉貢獻最低的神經元(只在單元偏多時才考慮,避免結構塌回 1)
    if rng.random() < prune_prob and len(g["hidden"]) > 3:
        idx = min(range(len(g["hidden"])), key=lambda i: abs(g["hidden"][i]["out"]))
        g["hidden"].pop(idx)

    # 權重擾動
    for unit in g["hidden"]:
        for i in range(len(unit["w"])):
            if rng.random() < 0.7:
                unit["w"][i] += rng.gauss(0, sigma)
        if rng.random() < 0.7:
            unit["out"] += rng.gauss(0, sigma)
    if rng.random() < 0.7:
        g["out_bias"] += rng.gauss(0, sigma)
    return g


def crossover(g1, g2, rng):
    # 對齊較短的那個,逐單元隨機取;多出來的單元從較長的那個繼承
    short, long = (g1, g2) if genome_size(g1) <= genome_size(g2) else (g2, g1)
    child_hidden = []
    for i, u_long in enumerate(long["hidden"]):
        if i < len(short["hidden"]) and rng.random() < 0.5:
            src = short["hidden"][i]
        else:
            src = u_long
        child_hidden.append({"w": list(src["w"]), "out": src["out"]})
    return {
        "hidden": child_hidden,
        "out_bias": g1["out_bias"] if rng.random() < 0.5 else g2["out_bias"],
    }


# ============================================================
# Adam 局部精修(對可變 genome 的扁平化權重做梯度下降)
# ============================================================

def genome_to_flat(genome):
    flat = []
    for u in genome["hidden"]:
        flat.extend(u["w"])
        flat.append(u["out"])
    flat.append(genome["out_bias"])
    return flat


def flat_to_genome(flat, template):
    g = clone_genome(template)
    idx = 0
    for u in g["hidden"]:
        for i in range(len(u["w"])):
            u["w"][i] = flat[idx]; idx += 1
        u["out"] = flat[idx]; idx += 1
    g["out_bias"] = flat[idx]
    return g


def numerical_refine(genome, data, steps=20, lr=0.05):
    # 用有限差分梯度 + Adam 對 genome 做局部精修(結構不變,只調權重)
    flat = genome_to_flat(genome)
    n = len(flat)
    m = [0.0] * n
    v = [0.0] * n
    eps_fd = 1e-4
    pre = mse_loss(genome, data)
    for t in range(1, steps + 1):
        grad = [0.0] * n
        base = mse_loss(flat_to_genome(flat, genome), data)
        for i in range(n):
            flat[i] += eps_fd
            grad[i] = (mse_loss(flat_to_genome(flat, genome), data) - base) / eps_fd
            flat[i] -= eps_fd
        norm = math.sqrt(sum(g * g for g in grad))
        if norm > 5.0:
            grad = [g * 5.0 / norm for g in grad]
        for i in range(n):
            m[i] = 0.9 * m[i] + 0.1 * grad[i]
            v[i] = 0.999 * v[i] + 0.001 * grad[i] * grad[i]
            m_hat = m[i] / (1 - 0.9 ** t)
            v_hat = v[i] / (1 - 0.999 ** t)
            flat[i] -= lr * m_hat / (math.sqrt(v_hat) + 1e-8)
    refined = flat_to_genome(flat, genome)
    return refined if mse_loss(refined, data) < pre else genome


# ============================================================
# 演化族群(帶 self-adaptive sigma + 停滯偵測 + 結構多樣性保護)
# ============================================================

class Individual:
    __slots__ = ("genome", "sigma", "fitness")

    def __init__(self, genome, sigma):
        self.genome = genome
        self.sigma = sigma
        self.fitness = None


class NEATPopulation:
    def __init__(self, pop_size=24, sigma_init=0.4, stagnation_patience=15, seed=None):
        self.rng = random.Random(seed)
        self.pop_size = pop_size
        self.stagnation_patience = stagnation_patience
        self.individuals = [Individual(new_genome(self.rng, 1), sigma_init) for _ in range(pop_size)]
        self.gens_since_improvement = 0
        self._last_best = None
        self.best = None

    def _shared_fitness(self):
        genomes = [ind.genome for ind in self.individuals]
        out = []
        for i, ind in enumerate(self.individuals):
            niche = sum(1 for g in genomes if genome_distance(genomes[i], g) < 1.5)
            out.append(ind.fitness / max(niche, 1))
        return out

    def _tournament(self, shared, k=3):
        idxs = self.rng.sample(range(len(self.individuals)), min(k, len(self.individuals)))
        return self.individuals[max(idxs, key=lambda i: shared[i])]

    def step(self, data, elitism=2):
        for ind in self.individuals:
            ind.fitness = 1.0 / (1.0 + mse_loss(ind.genome, data))
        order = sorted(range(len(self.individuals)), key=lambda i: self.individuals[i].fitness, reverse=True)
        self.best = self.individuals[order[0]]
        best_fit = self.best.fitness

        if self._last_best is not None and best_fit <= self._last_best + 1e-6:
            self.gens_since_improvement += 1
        else:
            self.gens_since_improvement = 0
        self._last_best = max(best_fit, self._last_best or 0.0)

        stagnation = self.gens_since_improvement >= self.stagnation_patience
        if stagnation:
            self.gens_since_improvement = 0
            for ind in self.individuals:
                ind.sigma = min(ind.sigma * 1.8, 1.5)

        shared = self._shared_fitness()
        nxt = [self.individuals[i] for i in order[:elitism]]  # elites by RAW fitness, structure preserved
        n_imm = 3 if stagnation else 0
        while len(nxt) < self.pop_size - n_imm:
            p1, p2 = self._tournament(shared), self._tournament(shared)
            child = crossover(p1.genome, p2.genome, self.rng)
            sigma = max(0.02, min(math.sqrt(p1.sigma * p2.sigma) * math.exp(0.2 * self.rng.gauss(0, 1)), 1.5))
            child = mutate(child, sigma, self.rng)
            nxt.append(Individual(child, sigma))
        while len(nxt) < self.pop_size:
            nxt.append(Individual(new_genome(self.rng, 1), 0.4))
        self.individuals = nxt
        return best_fit, stagnation


def evolve(pop, data, generations, refine_every=10):
    for gen in range(generations):
        pop.step(data)
        if refine_every and gen % refine_every == 0 and pop.best is not None:
            refined = numerical_refine(pop.best.genome, data, steps=15)
            pop.best.genome = refined
            pop.best.fitness = 1.0 / (1.0 + mse_loss(refined, data))


# ============================================================
# 任務池(輪換,避免過擬合單一任務)
# ============================================================

_XS = [-math.pi + i * (2 * math.pi / 39) for i in range(40)]
TASKS = {
    "a": [(x, math.sin(11 * x) * math.cos(5 * x) + 0.4 * x**3 + 0.3 * abs(x) + 0.2 * x**5) for x in _XS],
    "b": [(x, math.sin(7 * x) * math.cos(4 * x) + 0.2 * x**3 + 0.1 * abs(x) + 0.05 * x**4) for x in _XS],
    "c": [(x, math.sin(9 * x) * math.cos(3 * x) + 0.3 * x**4 + 0.2 * abs(x**2)) for x in _XS],
    "d": [(x, math.sin(3 * x) * math.cos(2 * x) + 0.3 * x**2 + 0.2 * abs(x)) for x in _XS],
}
TASK_ORDER = ["a", "b", "c", "d"]


# ============================================================
# Redis 持久化
# ============================================================

REDIS_URL = os.environ.get("UPSTASH_REDIS_REST_URL") or os.environ.get("KV_REST_API_URL")
REDIS_TOKEN = os.environ.get("UPSTASH_REDIS_REST_TOKEN") or os.environ.get("KV_REST_API_TOKEN")
STATE_KEY = "dot_neat_state"
CHAT_KEY  = "dot_chat_history"
SYS_KEY   = "dot_system_prompt"
MEMORY_KEY = "dot_agent_memory"

GROQ_MODEL        = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")  # 僅作為 Worker 查不到時的顯示用預設值
CHAT_WORKER_URL   = os.environ.get("CHAT_WORKER_URL", "")
GITHUB_TOKEN      = os.environ.get("GITHUB_TOKEN", "")
GITHUB_REPO       = os.environ.get("GITHUB_REPO", "")  # "username/repo"
IMPROVE_SECRET    = os.environ.get("IMPROVE_SECRET", "")

DEFAULT_SYSTEM = (
    "You are DOT, a concise and thoughtful AI assistant. "
    "You are honest about what you know and don't know. "
    "Keep replies short and direct unless asked to elaborate."
)

import urllib.request


def redis_command(*args):
    if not REDIS_URL or not REDIS_TOKEN:
        return None
    req = urllib.request.Request(
        REDIS_URL,
        data=json.dumps(list(args)).encode(),
        headers={"Authorization": f"Bearer {REDIS_TOKEN}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())


def load_state():
    result = redis_command("GET", STATE_KEY)
    if not result or result.get("result") is None:
        return None
    return json.loads(result["result"])


def save_state(state):
    redis_command("SET", STATE_KEY, json.dumps(state))


def get_system_prompt() -> str:
    result = redis_command("GET", SYS_KEY)
    if result and result.get("result"):
        return result["result"]
    return DEFAULT_SYSTEM


def save_system_prompt(prompt: str):
    redis_command("SET", SYS_KEY, prompt)


def get_chat_history() -> list:
    result = redis_command("GET", CHAT_KEY)
    if result and result.get("result"):
        return json.loads(result["result"])
    return []


def append_turns(turns: list):
    history = get_chat_history()
    history.extend(turns)
    redis_command("SET", CHAT_KEY, json.dumps(history[-200:]))


def get_agent_memory() -> list:
    result = redis_command("GET", MEMORY_KEY)
    if result and result.get("result"):
        return json.loads(result["result"])
    return []


def save_agent_memory(memory: list):
    # 跟 Worker 的 remember 工具裡的上限一致(50 筆),避免無限長
    redis_command("SET", MEMORY_KEY, json.dumps(memory[-50:]))


PENDING_IMPROVE_KEY = "dot_pending_improve"
TASK_SCHEMA_KEY    = "dot_task_schema"


def get_pending_improve():
    result = redis_command("GET", PENDING_IMPROVE_KEY)
    if result and result.get("result"):
        return json.loads(result["result"])
    return None


def save_pending_improve(proposal: dict):
    redis_command("SET", PENDING_IMPROVE_KEY, json.dumps(proposal))


def clear_pending_improve():
    redis_command("DEL", PENDING_IMPROVE_KEY)


# ── Autonomous loop: task schema helpers ──────────────────────────────────────

def get_task_schema():
    result = redis_command("GET", TASK_SCHEMA_KEY)
    if result and result.get("result"):
        return json.loads(result["result"])
    return None


def save_task_schema(schema: dict):
    redis_command("SET", TASK_SCHEMA_KEY, json.dumps(schema))


def clear_task_schema():
    redis_command("DEL", TASK_SCHEMA_KEY)


def call_worker_evaluate(subtask_id: str, criteria: str, result: str) -> dict:
    """Ask the Worker's /evaluate endpoint (Critic LLM) whether a result satisfies criteria."""
    if not CHAT_WORKER_URL:
        return {"error": "CHAT_WORKER_URL not set"}
    payload = {"subtask_id": subtask_id, "acceptance_criteria": criteria, "result": result}
    req = urllib.request.Request(
        CHAT_WORKER_URL.rstrip("/") + "/evaluate",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            # 沒有 User-Agent 的話 Cloudflare Bot Protection 會回 403 1010
            # call_worker_meta 早就用這組 UA,這裡補上保持一致
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return {"error": f"Worker /evaluate HTTP {e.code}: {e.read().decode()[:200]}"}
    except Exception as e:
        return {"error": str(e)}


DECISION_LOG_KEY = "dot_improve_decisions"


def get_decision_log() -> list:
    result = redis_command("GET", DECISION_LOG_KEY)
    if result and result.get("result"):
        return json.loads(result["result"])
    return []


def append_decision(record: dict):
    log = get_decision_log()
    log.append(record)
    redis_command("SET", DECISION_LOG_KEY, json.dumps(log[-200:]))


def check_staleness(hint: str, analysis: str, current_generation: int):
    """粗略的證據新鮮度檢查:從 hint/analysis 文字裡抓世代數字,
    跟現在的世代比,如果差距超過一整輪 SWITCH_EVERY,代表引用的可能是
    已經被取代的舊資料(今晚實際撞過:提案引用的是被取代前的任務狀態)。
    這是一個盡力而為的啟發式檢查,不是精確的證據追蹤,沒抓到不代表沒問題。"""
    try:
        text = hint + " " + analysis
        cited = []
        for m in re.finditer(r"gen\s*(\d{3,6}(?:\s*,\s*\d{3,6})*)", text, re.I):
            cited.extend(int(n) for n in re.findall(r"\d{3,6}", m.group(1)))
        if not cited:
            return None
        max_cited = max(cited)
        gap = current_generation - max_cited
        if gap >= SWITCH_EVERY:
            return (
                f"⚠️ 提案引用的世代數字最新只到 gen{max_cited}，但現在已經是 gen{current_generation}"
                f"（差距 {gap} 代，超過一整輪任務輪替）。引用的證據可能已經過時，"
                f"建議先確認被提到的任務內容最近有沒有被手動改過。"
            )
        return None
    except Exception:
        return None


def pop_to_dict(pop):
    return {
        "pop_size": pop.pop_size,
        "stagnation_patience": pop.stagnation_patience,
        "gens_since_improvement": pop.gens_since_improvement,
        "last_best": pop._last_best,
        "individuals": [{"genome": ind.genome, "sigma": ind.sigma, "fitness": ind.fitness}
                        for ind in pop.individuals],
    }


def pop_from_dict(d):
    pop = NEATPopulation(pop_size=d["pop_size"], stagnation_patience=d["stagnation_patience"])
    pop.individuals = [Individual(r["genome"], r["sigma"]) for r in d["individuals"]]
    for ind, r in zip(pop.individuals, d["individuals"]):
        ind.fitness = r["fitness"]
    pop.gens_since_improvement = d["gens_since_improvement"]
    pop._last_best = d["last_best"]
    pop.best = max(pop.individuals, key=lambda i: i.fitness or -1)
    return pop


GENERATIONS_PER_RUN_DEFAULT = 40
GENERATIONS_PER_RUN_MAX = 300
SWITCH_EVERY = 500


def run_batch(generations: int) -> dict:
    state = load_state()
    redis_connected = bool(REDIS_URL and REDIS_TOKEN)

    if state is None:
        pop = NEATPopulation(pop_size=24)
        state = {"generation": 0, "task_idx": 0, "history": []}
    else:
        pop = pop_from_dict(state["population"])

    task_key = TASK_ORDER[state["task_idx"] % len(TASK_ORDER)]
    data = TASKS[task_key]

    evolve(pop, data, generations)

    prev = state["generation"]
    state["generation"] = prev + generations
    switched = False
    if prev // SWITCH_EVERY != state["generation"] // SWITCH_EVERY:
        state["task_idx"] += 1
        switched = True

    best_genome = pop.best.genome
    snapshot = {
        "gen": state["generation"],
        "task": task_key,
        "n_neurons": genome_size(best_genome),
        "fitness": round(pop.best.fitness, 4),
        "mse": round(mse_loss(best_genome, data), 4),
    }
    state["history"] = (state.get("history", []) + [snapshot])[-50:]
    state["population"] = pop_to_dict(pop)

    if redis_connected:
        save_state(state)

    return {
        "redis_connected": redis_connected,
        "total_generations": state["generation"],
        "ran_this_call": generations,
        "current_task": task_key,
        "switched_task_this_call": switched,
        "best_fitness": round(pop.best.fitness, 4),
        "n_neurons": genome_size(best_genome),
        "mse_current_task": round(mse_loss(best_genome, data), 4),
        "avg_neurons": round(sum(genome_size(i.genome) for i in pop.individuals) / len(pop.individuals), 2),
        "max_neurons": max(genome_size(i.genome) for i in pop.individuals),
    }


# ============================================================
# FastAPI app
# ============================================================

app = FastAPI()
_HTML = r"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DOT · Fabrica</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Pixelify+Sans:wght@400;500;600;700&family=Geist:wght@400;500;600;700&family=Geist+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
*{margin:0;padding:0;box-sizing:border-box}
:root{
  /* ── Fabrica Design System — DOT dark mapping ──────────────────
     Fonts: official Fabrica stack (Pixelify Sans display, Geist Mono terminal)
     Colors: aligned with colors.css + pop.css tokens, inverted for dark terminal
     Motion: --ease-out-expressive + --ease-ios from motion.css
  ─────────────────────────────────────────────────────────────── */

  /* Surfaces — warm near-black (Fabrica --ink #18140f family) */
  --bg:#18140f;--bg1:#1f1a13;--bg2:#2a2218;
  --line:rgba(245,241,230,.10);--line-soft:rgba(245,241,230,.06);
  --line-strong:rgba(245,241,230,.18);

  /* Accents — official Fabrica tokens */
  --rust:#e8552f;          /* --measured from colors.css, the rust accent */
  --rust-deep:#c43a1a;     /* pressed/hover state */
  --gold:#ffe23d;          /* --pop-yellow from pop.css (sparkle/action) */
  --spark:#f5e08a;         /* --pill-yellow from colors.css (subtler warm glow) */
  --sage:#1fa85b;          /* --pop-green from pop.css */
  --rose:#f84ba0;          /* --pop-pink from pop.css */
  --pill-lavender:#ddd6f5; /* from colors.css — OBS border accent */

  /* Ink — warm paper hierarchy (Fabrica --bg family, inverted) */
  --ink:#f5f1e6;           /* --bg from colors.css (warm cream as light text) */
  --ink-soft:#c4bbaf;
  --ink-mute:#6b6055;
  --ink-faint:#3a3028;

  /* Semantic aliases — matches Fabrica token names used in DOT_Terminal_dc.html */
  --text-strong:var(--ink);
  --text-body:var(--ink-soft);
  --text-caption:var(--ink-mute);
  --surface-card:var(--bg1);
  --surface-sunken:var(--bg2);

  /* Typography — official Fabrica font stack */
  --mono:'Geist Mono','Geist',ui-monospace,'SF Mono',monospace;
  --pixel:'Pixelify Sans','Geist',ui-sans-serif,monospace;
  --sans:'Geist',ui-sans-serif,system-ui,sans-serif;

  /* Motion — from motion.css */
  --bounce:cubic-bezier(0.16,1,0.3,1);  /* --ease-out-expressive */
  --spring:cubic-bezier(0.2,0.8,0.2,1); /* --ease-ios */
  --dur-fast:0.18s;
  --dur-base:0.3s;

  /* Radius — from spacing.css */
  --r-sm:8px;--r-base:12px;--r-pill:999px;
}
html,body{height:100%;overflow:hidden}
body{background:var(--bg);color:var(--ink);font-family:var(--mono);font-size:13px;
  display:flex;flex-direction:column;height:100vh;-webkit-font-smoothing:antialiased}

/* ── BRAND: 暴力字級跳躍,單一字體用到底但尺度誇張 ── */
.brand{flex-shrink:0;padding:18px 24px 10px;display:flex;align-items:baseline;gap:12px;position:relative}
.brand-name{font-family:var(--pixel);font-size:2rem;font-weight:700;color:var(--rust);letter-spacing:0.01em;position:relative}
.brand-spark{position:absolute;top:-8px;right:-16px;color:var(--spark);font-size:12px;animation:dotSpark 2.4s ease-in-out infinite;display:inline-block;user-select:none}
.brand-tag{font-family:var(--mono);font-size:10px;color:var(--ink-mute);letter-spacing:.16em;text-transform:uppercase;
  background:var(--bg2);border:1px solid var(--line);border-radius:999px;padding:3px 10px}

/* ── TERMINAL OUTPUT ── */
.term{flex:1;overflow-y:auto;padding:8px 24px 6px;display:flex;flex-direction:column;gap:3px}
.term::-webkit-scrollbar{width:3px}.term::-webkit-scrollbar-thumb{background:var(--line)}
.msg{display:flex;gap:8px;align-items:flex-start;padding:3px 0;line-height:1.65;font-size:13px}
.mtag{flex-shrink:0;font-size:9px;font-weight:700;letter-spacing:.04em;padding:2px 7px;border-radius:999px;
  text-transform:uppercase;line-height:1.5;margin-top:1px;white-space:nowrap}
.mc{word-break:break-word;white-space:pre-wrap;flex:1;padding-top:1px}
.ts{font-size:10px;color:var(--ink-faint);flex-shrink:0;margin-top:3px;width:34px}

.msg-user .mtag{background:var(--bg2);color:var(--ink-soft);border:1px solid var(--line)}
.msg-user .mc{color:var(--ink-soft)}
.msg-dot .mtag{background:var(--rust);color:var(--bg)}
.msg-dot .mc{color:var(--ink)}
.msg-sys .mtag{background:transparent;color:var(--ink-faint)}
.msg-sys .mc{color:var(--ink-mute);font-size:11px}
.msg-err .mtag{background:var(--rose);color:var(--bg)}
.msg-err .mc{color:var(--rose)}

/* ── AGENT STEPS — ported from DOT_Terminal_dc.html metaFor() ── */

/* USER */
.msg-user .mtag{background:var(--surface-sunken);color:var(--text-body);border:1px solid var(--line)}
.msg-user .mc{color:var(--text-body)}

/* DOT (chat) */
.msg-dot .mtag{background:var(--rust);color:#fff;border:none}
.msg-dot .mc{color:var(--text-strong)}

/* SYS */
.msg-sys .mtag{background:transparent;color:var(--text-caption);border:none}
.msg-sys .mc{color:var(--text-caption);font-size:11.5px}

/* ERR */
.msg-err .mtag{background:transparent;color:var(--rust);border:1px solid var(--rust)}
.msg-err .mc{color:var(--rust)}

/* THINK — italic, caption color, transparent pill w/ yellow border */
.msg-thought .mtag{background:transparent;color:var(--text-body);border:1px solid var(--spark);font-size:8px;letter-spacing:.06em}
.msg-thought .mc{color:var(--text-caption);font-size:11.5px;font-style:italic}

/* RUN — accent pill, tool-name bold accent, tool-input body color */
.msg-action .mtag{background:var(--rust);color:#fff;border:none;font-size:9px;letter-spacing:.04em}
.msg-action .mc{color:var(--text-strong);font-size:13px}
.msg-action .mc .tool-name{color:var(--rust);font-weight:700}
.msg-action .mc .tool-arrow{color:var(--text-caption)}
.msg-action .mc .tool-input{color:var(--text-body)}

/* OBS — lavender pill, left border on row (applied via .msg-obs class on outer div) */
.msg-obs .mtag{background:var(--surface-sunken);color:var(--text-body);border:1px solid var(--pill-lavender);font-size:8px}
.msg-obs .mc{color:var(--text-body);font-size:12px}
/* OBS rows: left lavender border + indent past timestamp (42px) */
div.msg.msg-obs{border-left:2px solid var(--pill-lavender);padding-left:8px;margin-left:42px}

/* FINAL — accent pill, heavier text, more vertical padding */
.msg-final .mtag{background:var(--rust);color:#fff;border:none}
.msg-final .mc{color:var(--text-strong);font-size:13.5px;font-weight:600;line-height:1.7}
div.msg.msg-final{padding:10px 0}

/* Step spacing — collapse THINK+RUN+OBS into one visual unit */
.msg-thought+.msg-action,.msg-action+.msg-obs{margin-top:-1px}
.msg-obs+.msg-thought,.msg-obs+.msg-final,.msg-obs+.msg-sys{margin-top:6px}

/* ── STATUS BAR — surface-sunken background per reference ── */
.statusbar{flex-shrink:0;padding:8px 24px;display:flex;gap:7px;align-items:center;flex-wrap:wrap;
  border-top:1px solid var(--line);background:var(--surface-sunken)}
.sb-pill{font-size:10px;padding:3px 10px;border-radius:999px;border:1px solid var(--line);
  color:var(--text-caption);background:var(--surface-card);font-weight:600;letter-spacing:.02em}
.sb-pill.on{background:var(--rust);color:#fff;border-color:var(--rust)}
.sb-pill.live{background:var(--rust);color:#fff;border-color:var(--rust)}
.sb-pill.idle{background:var(--surface-card);color:var(--ink-faint)}

/* ── COMMAND PALETTE — Surface card + hard shadow per Fabrica spacing.css ── */
.cmdpal{position:absolute;bottom:100%;left:24px;right:24px;
  background:var(--surface-card);border:1px solid var(--line-strong);
  border-radius:12px;z-index:100;display:none;
  max-height:320px;overflow-y:auto;margin-bottom:6px;
  box-shadow:0 4px 0 0 var(--ink-faint)}
.cmdpal.vis{display:block}
/* 分類標題 */
.cpcat{
  padding:5px 14px 3px;font-size:9px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;
  color:var(--ink-faint);border-bottom:1px solid var(--line-soft);margin-top:2px;
  position:sticky;top:0;background:var(--bg1);
}
.cpi{display:flex;gap:10px;align-items:center;padding:6px 14px;cursor:pointer;transition:background .1s}
.cpi:hover,.cpi.sel{background:var(--bg2)}
.cpk{
  flex-shrink:0;font-size:10px;font-weight:700;color:var(--bg);background:var(--rust);
  padding:2px 9px;border-radius:999px;letter-spacing:.02em;min-width:72px;text-align:center;
}
.cpk.cpk-dim{background:var(--bg2);color:var(--ink-mute);border:1px solid var(--line)}
.cpd{color:var(--ink-mute);font-size:11.5px;flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}


/* ── INPUT ── */
.input-section{flex-shrink:0;position:relative}
.input-border{margin:0 24px;padding:11px 16px;border-radius:var(--r-base,12px);
  border:2px solid var(--line-strong);background:var(--surface-card);
  display:flex;align-items:flex-start;gap:10px;
  transition:border-color .25s var(--bounce),background .25s}
.input-border.agent{border-color:var(--rust);background:rgba(255,107,61,.06)}
.input-border.busy{animation:pulse 1s var(--bounce) infinite}
@keyframes dotSpark{0%,100%{transform:rotate(8deg) scale(1)}50%{transform:rotate(16deg) scale(1.12)}}
@keyframes pulse{0%,100%{border-color:var(--rust)}50%{border-color:var(--gold)}}
.mode-chr{font-family:var(--pixel);color:var(--rust);font-size:14px;flex-shrink:0;margin-top:3px;
  transition:transform .3s var(--bounce)}
#inp{flex:1;background:none;border:none;outline:none;color:var(--ink);font-family:var(--mono);
  font-size:13px;resize:none;max-height:120px;caret-color:var(--rust);line-height:1.55}
#inp::placeholder{color:var(--ink-faint)}
.model-line{padding:7px 16px 0 calc(24px + 4px);font-size:10px;color:var(--ink-mute);display:flex;gap:8px;align-items:center}
.ml-pill{background:var(--bg2);border:1px solid var(--line);border-radius:999px;padding:2px 9px;color:var(--ink-soft)}

/* ── HINTS ── */
.hints{flex-shrink:0;padding:10px 24px 14px;display:flex;gap:8px;flex-wrap:wrap}
.hint-chip{font-size:10px;color:var(--text-caption);background:var(--surface-card);border:1px solid var(--line);
  border-radius:999px;padding:3px 10px}
.hint-chip b{color:var(--rust);font-weight:700}

/* ── FILE CARD: 可下載的文件卡片,長 FINAL_ANSWER 自動生成 ── */
.file-card{
  display:flex;align-items:center;gap:12px;
  background:var(--bg2);border:1.5px solid var(--line);border-radius:12px;
  padding:11px 14px;margin-top:8px;max-width:360px;
}
.fc-icon{
  width:36px;height:36px;border-radius:8px;background:var(--bg1);
  border:1px solid var(--line);display:flex;align-items:center;justify-content:center;
  font-size:15px;flex-shrink:0;color:var(--rust);font-family:var(--pixel);
}
.fc-meta{flex:1;min-width:0}
.fc-name{font-size:13px;font-weight:600;color:var(--ink);
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.fc-sub{font-size:10px;color:var(--ink-mute);margin-top:2px;font-family:var(--mono)}
.fc-btn{
  padding:6px 12px;background:var(--bg1);border:1px solid var(--line);
  border-radius:8px;color:var(--ink-soft);font-family:var(--mono);font-size:11px;
  cursor:pointer;text-decoration:none;display:inline-block;flex-shrink:0;
  transition:background .15s,border-color .15s;white-space:nowrap;
}
.fc-btn:hover{background:var(--bg2);border-color:var(--rust);color:var(--rust)}

/* ── MEMORY PANEL: 對話泡泡風格,呼應 comic speech-bubble 但保持機能性 ── */
.mem-panel{position:fixed;inset:0;z-index:200;background:rgba(24,20,15,.6);display:none;
  align-items:center;justify-content:center}
.mem-panel.vis{display:flex}
.mem-box{background:var(--bg1);border:2px solid var(--line);border-radius:18px;
  width:min(500px,94vw);max-height:70vh;display:flex;flex-direction:column;overflow:hidden}
.mem-head{padding:14px 16px;border-bottom:1.5px solid var(--line);display:flex;justify-content:space-between;
  align-items:center}
.mh-t{font-size:11px;font-weight:700;color:var(--bg);background:var(--rust);padding:3px 11px;
  border-radius:999px;letter-spacing:.03em;text-transform:uppercase}
.mem-close{cursor:pointer;color:var(--ink-mute);font-size:18px;line-height:1;
  width:26px;height:26px;display:flex;align-items:center;justify-content:center;border-radius:999px;
  transition:background .15s}
.mem-close:hover{background:var(--bg2);color:var(--ink)}
.mem-list{overflow-y:auto;padding:10px;flex:1;display:flex;flex-direction:column;gap:7px}
.mem-item{display:flex;gap:9px;align-items:flex-start;padding:9px 12px;background:var(--bg2);
  border-radius:12px 12px 12px 3px;font-size:11.5px;border:1px solid var(--line-soft)}
.mem-idx{color:var(--bg);background:var(--gold);flex-shrink:0;width:18px;height:18px;border-radius:999px;
  font-size:9px;font-weight:700;display:flex;align-items:center;justify-content:center}
.mem-text{color:var(--ink-soft);flex:1;word-break:break-word}
.mem-del{color:var(--ink-faint);cursor:pointer;flex-shrink:0;transition:color .15s}
.mem-del:hover{color:var(--rose)}
.mem-empty{color:var(--ink-mute);font-size:11px;padding:20px;text-align:center;line-height:1.7}
.mem-footer{padding:10px;border-top:1.5px solid var(--line);display:flex;gap:8px}
.mem-add-inp{flex:1;background:var(--bg);border:1.5px solid var(--line);border-radius:999px;padding:8px 14px;
  color:var(--ink);font-family:var(--mono);font-size:11px;outline:none;transition:border-color .15s}
.mem-add-inp:focus{border-color:var(--rust)}
.mem-add-btn{padding:8px 16px;background:var(--rust);color:var(--bg);font-family:var(--mono);font-size:11px;
  font-weight:700;border:none;border-radius:999px;cursor:pointer;transition:transform .15s var(--bounce)}
.mem-add-btn:active{transform:scale(.92)}
</style>
</head>
<body>
<div class="brand">
  <span class="brand-name">DOT<span class="brand-spark">✦</span></span>
  <span class="brand-tag">Fabrica · Autonomous Agent</span>
</div>
<div class="term" id="term"></div>
<div class="statusbar">
  <span class="sb-pill on" id="sb-mode">CHAT</span>
  <span class="sb-pill idle" id="sb-model">loading…</span>
  <span class="sb-pill idle" id="sb-gen">NEAT —</span>
  <span class="sb-pill idle" id="sb-mem">0 memories</span>
  <span class="sb-pill idle" id="sb-live">connecting…</span>
</div>
<div class="input-section">
  <div class="cmdpal" id="cmdpal"></div>
  <div class="input-border" id="input-border">
    <span class="mode-chr" id="mode-chr">›</span>
    <textarea id="inp" rows="1" placeholder="Type your message… (/ commands · tab switch mode)"></textarea>
  </div>
  <div class="model-line"><span class="ml-pill" id="ml-mode">CHAT</span><span id="ml-model">—</span></div>
</div>
<div class="hints">
  <span class="hint-chip"><b>tab</b> switch mode</span>
  <span class="hint-chip"><b>ctrl+p</b> memory</span>
  <span class="hint-chip"><b>/</b> commands</span>
  <span class="hint-chip"><b>$goal</b> agent</span>
  <span class="hint-chip"><b>↑↓</b> history</span>
</div>
<div class="mem-panel" id="mem-panel">
  <div class="mem-box">
    <div class="mem-head"><span class="mh-t">Agent Memory</span><span class="mem-close" onclick="closeMemory()">✕</span></div>
    <div class="mem-list" id="mem-list"></div>
    <div class="mem-footer">
      <input class="mem-add-inp" id="mem-add-inp" placeholder="Add a memory fact…" autocomplete="off">
      <button class="mem-add-btn" onclick="addMemoryItem()">Add</button>
    </div>
  </div>
</div>
<script>
var mode='chat',busy=false,workerUrl='',sysPrompt='',model='';
var chatHistory=[],agentMemory=[],inputHist=[],histIdx=-1,cmdSelIdx=-1;
try{agentMemory=JSON.parse(sessionStorage.getItem('dot_memory')||'[]');}catch(e){}
updateMemCount();

var CMD_GROUPS=[
  {label:'模式',cmds:[
    {k:'/agent',  d:'切換到 Agent 自主模式'},
    {k:'/chat',   d:'切換到對話模式'},
  ]},
  {label:'NEAT 演化',cmds:[
    {k:'/evolve', d:'/evolve [N]  跑 N 代演化'},
    {k:'/status', d:'顯示目前演化狀態'},
  ]},
  {label:'自我改進',cmds:[
    {k:'/improve',d:'產生改進提案（不直接 commit）'},
    {k:'/pending',d:'查看待審查提案'},
    {k:'/approve',d:'/approve [備註]  核准並 commit'},
    {k:'/reject', d:'/reject [原因]  拒絕提案'},
    {k:'/stats',  d:'審查統計（核准率 / 拒絕原因）'},
  ]},
  {label:'任務',cmds:[
    {k:'/cleartask',d:'清除 Redis 任務計畫（舊 plan 卡住時用）'},
  ]},
  {label:'系統',cmds:[
    {k:'/memory', d:'顯示 / 編輯 agent 記憶'},
    {k:'/clear',  d:'清空終端'},
    {k:'/help',   d:'列出所有指令'},
  ]},
];
// 扁平化給鍵盤導航用
var CMDS=CMD_GROUPS.reduce(function(acc,g){return acc.concat(g.cmds);},[]);

function ts(){return new Date().toTimeString().slice(0,5)}
function addMsg(type,tag,content){
  var $t=document.getElementById('term');
  var d=document.createElement('div');d.className='msg msg-'+type;
  var s=(content||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/\n/g,'<br>');
  // RUN 訊息：把「tool → input」拆成兩種顏色
  if(type==='action'){
    var parts=s.split('→');
    if(parts.length>=2){
      s='<span class="tool-name">'+parts[0].trim()+'</span>'
        +' <span class="tool-arrow">→</span> '
        +'<span class="tool-input">'+parts.slice(1).join('→').trim()+'</span>';
    }
  }
  d.innerHTML='<span class="ts">'+ts()+'</span><span class="mtag">'+tag+'</span><span class="mc">'+s+'</span>';
  $t.appendChild(d);$t.scrollTop=$t.scrollHeight;
  return d.querySelector('.mc');
}
function sys(m){addMsg('sys','·',m)}
function err(m){addMsg('err','ERR',m)}
function clearTerm(){document.getElementById('term').innerHTML='';sys('Terminal cleared')}

function toggleMode(m){
  mode=m||(mode==='chat'?'agent':'chat');
  var ib=document.getElementById('input-border');
  var chr=document.getElementById('mode-chr');
  var inp=document.getElementById('inp');
  var sbm=document.getElementById('sb-mode');
  if(mode==='agent'){
    ib.classList.add('agent');chr.textContent='$';
    inp.placeholder='Enter goal… (DOT will plan, search, spawn agents, iterate)';
    sbm.textContent='AGENT';
  }else{
    ib.classList.remove('agent');chr.textContent='›';
    inp.placeholder='Type your message… (/ commands · tab switch mode)';
    sbm.textContent='CHAT';
  }
  document.getElementById('ml-mode').textContent=mode.toUpperCase();
  sys('Mode → '+mode.toUpperCase());
}

function showCmdPal(filter){
  var pal=document.getElementById('cmdpal');
  var allItems=[];
  pal.innerHTML='';cmdSelIdx=-1;

  CMD_GROUPS.forEach(function(group){
    var matched=group.cmds.filter(function(c){return !filter||c.k.startsWith(filter)});
    if(!matched.length)return;
    // 分類標題
    var cat=document.createElement('div');cat.className='cpcat';cat.textContent=group.label;
    pal.appendChild(cat);
    matched.forEach(function(c){
      var d=document.createElement('div');d.className='cpi';
      var isDim=c.k==='/clear'||c.k==='/help';
      d.innerHTML='<span class="cpk'+(isDim?' cpk-dim':'')+'">'+c.k+'</span><span class="cpd">'+c.d+'</span>';
      d.onclick=function(){runCmd(c.k,'');hideCmdPal()};
      pal.appendChild(d);
      allItems.push({el:d,cmd:c});
    });
  });

  if(!allItems.length){pal.classList.remove('vis');return}
  pal.classList.add('vis');
}
function hideCmdPal(){document.getElementById('cmdpal').classList.remove('vis');cmdSelIdx=-1}


function runCmd(key,args){
  if(key==='/agent')toggleMode('agent');
  else if(key==='/chat')toggleMode('chat');
  else if(key==='/clear')clearTerm();
  else if(key==='/memory')openMemory();
  else if(key==='/help'){sys('Commands:');CMDS.forEach(function(c){addMsg('sys','·',c.k+'  —  '+c.d)})}
  else if(key==='/status')cmdStatus();
  else if(key==='/improve')cmdImprove();
  else if(key==='/pending')cmdPending();
  else if(key==='/approve')cmdApprove(args);
  else if(key==='/reject')cmdReject(args);
  else if(key==='/stats')cmdStats();
  else if(key==='/cleartask')cmdClearTask();
  else if(key==='/evolve')cmdEvolve(parseInt(args)||100);
  else err('Unknown command: '+key+'. /help');
}

async function cmdEvolve(n){
  sys('Running '+n+' NEAT generations…');
  try{var r=await fetch('/api/evolve?generations='+n);var d=await r.json();
    if(d.error){err('evolve: '+d.error);return}
    sys('NEAT gen='+d.total_generations+' fit='+d.best_fitness+' neurons='+d.n_neurons);updateStatus(d);}
  catch(e){err('evolve: '+e)}
}
async function cmdStatus(){
  try{var r=await fetch('/api/status');var d=await r.json();
    if(d.status==='no_data'){sys('No NEAT data');return}
    if(d.error){err('status: '+d.error);return}
    sys('NEAT: gen='+d.total_generations+' fit='+d.best_fitness+' n='+d.n_neurons+' mse='+d.mse_current_task);updateStatus(d);}
  catch(e){err('status: '+e)}
}
async function cmdImprove(){
  sys('DOT analyzing and proposing a change… (won\'t commit yet, needs approval)');
  try{var r=await fetch('/api/self-improve',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
    var d=await r.json();
    if(d.status==='pending_approval'&&d.ok){
      sys('提案已產生,等待審查:');
      addMsg('sys','·','預期效果: '+d.expected_effect);
      if(d.analysis)addMsg('sys','·','分析: '+d.analysis);
      if(d.integrity_warning)addMsg('err','⚠','參照完整性: '+d.integrity_warning);
      if(d.staleness_warning)addMsg('err','⚠','證據新鮮度: '+d.staleness_warning);
      addMsg('sys','·','用 /approve [備註]、/reject [原因]、或 /pending 再看一次');
    }else if(d.status==='pending_approval'&&!d.ok){
      sys(d.message||'已經有提案在等審查了');
    }else{err(d.error||'failed');if(d.analysis)addMsg('sys','·',d.analysis)}}
  catch(e){err('improve: '+e)}
}
async function cmdPending(){
  try{var r=await fetch('/api/self-improve/pending');var d=await r.json();
    if(!d.pending){sys('目前沒有待審查的提案');return}
    var p=d.pending;
    sys('待審查提案 (gen='+p.generation+'):');
    addMsg('sys','·','預期效果: '+p.expected_effect);
    if(p.analysis)addMsg('sys','·','分析: '+p.analysis);
    if(p.hint)addMsg('sys','·','agent 診斷: '+p.hint);
    if(p.integrity_warning)addMsg('err','⚠',p.integrity_warning);
    if(p.staleness_warning)addMsg('err','⚠',p.staleness_warning);
    addMsg('sys','·','OLD: '+String(p.old_code).slice(0,200));
    addMsg('sys','·','NEW: '+String(p.new_code).slice(0,200));
  }catch(e){err('pending: '+e)}
}
async function cmdApprove(note){
  sys('核准中,真的要 commit 到 GitHub 了…');
  try{var r=await fetch('/api/self-improve/approve',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({note:note||''})});
    var d=await r.json();
    if(d.ok){sys('✓ 已 commit: '+d.expected_effect);if(d.commit_url)addMsg('sys','·',d.commit_url)}
    else{err(d.error||'approve failed')}}
  catch(e){err('approve: '+e)}
}
async function cmdReject(reason){
  try{var r=await fetch('/api/self-improve/reject',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({reason:reason||''})});
    var d=await r.json();
    if(d.ok){sys('提案已拒絕,沒有 commit'+(reason?'（原因: '+reason+'）':''))}
    else{err(d.error||'reject failed')}}
  catch(e){err('reject: '+e)}
}
async function cmdStats(){
  try{var r=await fetch('/api/self-improve/stats');var d=await r.json();
    if(!d.total_decisions){sys('還沒有任何審查紀錄');return}
    sys('審查統計: 共 '+d.total_decisions+' 筆 · 核准 '+d.approved+' · 拒絕 '+d.rejected+' · 核准率 '+(d.approval_rate!=null?(d.approval_rate*100).toFixed(1)+'%':'—'));
    if(d.recent_rejections&&d.recent_rejections.length){
      addMsg('sys','·','最近拒絕原因:');
      d.recent_rejections.forEach(function(r){addMsg('sys','·','  gen'+r.generation+': '+(r.reason||'(無))'))});
    }
  }catch(e){err('stats: '+e)}
}
async function cmdClearTask(){
  try{var r=await fetch('/api/task',{method:'DELETE'});var d=await r.json();
    if(d.ok){sys('Task plan cleared — 舊的計畫已清除,下次跑 loop 時會從全新的 plan 開始')}
    else{err(d.error||'clear failed')}}
  catch(e){err('cleartask: '+e)}
}

async function sendChat(text){
  if(!workerUrl){err('CHAT_WORKER_URL not set');return}
  chatHistory.push({role:'user',content:text});
  var bub=addMsg('dot','DOT','…');
  try{
    var memCtx=agentMemory.length?'\n\n[Context Memory]\n'+agentMemory.map(function(m,i){return (i+1)+'. '+m}).join('\n'):'';
    var r=await fetch(workerUrl,{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({messages:chatHistory.slice(-12),system:sysPrompt+memCtx})});
    var d=await r.json();var reply=d.reply||d.error||'no response';
    bub.innerHTML=reply.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/\n/g,'<br>');
    if(d.provider)sys('via '+d.provider);
    chatHistory.push({role:'assistant',content:reply});
    fetch('/api/chat/store',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({turns:[{role:'user',content:text},{role:'assistant',content:reply}]})}).catch(function(){});
  }catch(e){bub.textContent='⚠️ '+e}
}

async function sendAgent(goal){
  if(!workerUrl){err('CHAT_WORKER_URL not set');return}
  sys('Agent activated → planning…');
  document.getElementById('input-border').classList.add('busy');
  try{
    var r=await fetch(workerUrl.replace(/\/$/,'')+'/agent',{
      method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({goal:goal,context:sysPrompt,memory:agentMemory,history:chatHistory.slice(-8)})});
    var d=await r.json();
    document.getElementById('input-border').classList.remove('busy');
    if(d.steps)d.steps.forEach(function(s){
      if(s.type==='step'){
        if(s.thought)addMsg('thought','THINK',s.thought);
        if(s.action)addMsg('action','RUN',s.action+(s.input?' → '+String(s.input).slice(0,80):''));
      }else if(s.type==='observation'){
        addMsg('obs','OBS · '+s.tool,String(s.result||'').slice(0,200));
      }else if(s.type==='error'){
        addMsg('err','ERR',String(s.content||'').slice(0,200));
      }else if(s.type==='loop_break'){
        sys(s.content||'迴圈中斷');
      }else if(s.type==='format_retry'){
        sys('格式不符，要求重新輸出 → '+String(s.content||'').slice(0,100));
      }
    });
    if(d.memory&&d.memory.length){agentMemory=d.memory;saveMemory();}
    if(d.provider){sys('via '+d.provider)}
    if(d.final_answer){
      addFinalWithCard(d.final_answer);
      chatHistory.push({role:'user',content:'[AGENT] '+goal});
      chatHistory.push({role:'assistant',content:d.final_answer});
      fetch('/api/chat/store',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({turns:[{role:'user',content:'[AGENT] '+goal},{role:'assistant',content:d.final_answer}]})}).catch(function(){});
    }
  }catch(e){document.getElementById('input-border').classList.remove('busy');err('Agent: '+e)}
}

function updateMemCount(){var el=document.getElementById('sb-mem');if(el)el.textContent=agentMemory.length+' memor'+(agentMemory.length===1?'y':'ies')}

function createFileCard(content, suggestedName){
  // 從內容猜副檔名
  var ext = '.txt';
  var typeLabel = 'Text · TXT';
  var icon = '📄';
  if(content.trimStart().startsWith('#') || content.includes('\n## ') || content.includes('\n### ')){
    ext = '.md'; typeLabel = 'Document · MD'; icon = '📝';
  } else if(content.includes('```python') || content.includes('def ') || content.includes('import ')){
    ext = '.py'; typeLabel = 'Code · PY'; icon = '</>';
  } else if(content.includes('```javascript') || content.includes('function ') || content.includes('const ')){
    ext = '.js'; typeLabel = 'Code · JS'; icon = '</>';
  } else if(content.trimStart().startsWith('{')){
    ext = '.json'; typeLabel = 'Data · JSON'; icon = '{}';
  }
  var filename = (suggestedName || 'dot-output') + ext;
  var blob = new Blob([content], {type: 'text/plain'});
  var url = URL.createObjectURL(blob);

  var card = document.createElement('div');
  card.className = 'file-card';
  card.innerHTML =
    '<div class="fc-icon">'+icon+'</div>' +
    '<div class="fc-meta"><div class="fc-name">'+filename+'</div><div class="fc-sub">'+typeLabel+' · '+(content.length/1024).toFixed(1)+'KB</div></div>' +
    '<a class="fc-btn" href="'+url+'" download="'+filename+'">Download</a>';
  return card;
}

function addFinalWithCard(content){
  var mc = addMsg('final','DOT',content);
  // 超過 300 字就生成可下載的卡片
  if(content && content.length > 300){
    var plain = content.replace(/<br>/g,'\n').replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/&amp;/g,'&');
    var card = createFileCard(plain, 'dot-output-'+Date.now());
    var parent = mc && mc.closest ? mc.closest('.msg') : null;
    if(parent) parent.appendChild(card);
    else{var $t=document.getElementById('term');if($t)$t.appendChild(card)}
  }
}

function saveMemory(){
  try{sessionStorage.setItem('dot_memory',JSON.stringify(agentMemory))}catch(e){}
  updateMemCount();
  fetch('/api/memory',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({memory:agentMemory})}).catch(function(){});
}
function openMemory(){document.getElementById('mem-panel').classList.add('vis');renderMemList()}
function closeMemory(){document.getElementById('mem-panel').classList.remove('vis')}
function renderMemList(){
  var list=document.getElementById('mem-list');list.innerHTML='';
  if(!agentMemory.length){list.innerHTML='<div class="mem-empty">No memories yet.<br>Agent adds facts automatically, or add below.</div>';return}
  agentMemory.forEach(function(m,i){
    var d=document.createElement('div');d.className='mem-item';
    d.innerHTML='<span class="mem-idx">'+(i+1)+'</span><span class="mem-text">'+m.replace(/</g,'&lt;')+'</span><span class="mem-del" onclick="deleteMemory('+i+')">✕</span>';
    list.appendChild(d);
  });
}
function deleteMemory(i){agentMemory.splice(i,1);saveMemory();renderMemList()}
function addMemoryItem(){var inp=document.getElementById('mem-add-inp');var v=inp.value.trim();if(!v)return;agentMemory.push(v);inp.value='';saveMemory();renderMemList()}
document.getElementById('mem-add-inp').addEventListener('keydown',function(e){if(e.key==='Enter')addMemoryItem()});
document.getElementById('mem-panel').addEventListener('click',function(e){if(e.target===this)closeMemory()});

function updateStatus(d){
  if(d.total_generations!==undefined){
    var g=document.getElementById('sb-gen');
    g.textContent='gen '+d.total_generations+' · '+d.best_fitness;
    g.className='sb-pill on';
    var l=document.getElementById('sb-live');
    l.textContent='NEAT ✓';l.className='sb-pill live';
  }
}

(async function boot(){
  sys('DOT v4.0 · Fabrica OS · type /help');
  try{var rm=await fetch('/api/memory');var dm=await rm.json();
    if(Array.isArray(dm.memory)){
      agentMemory=dm.memory;
      try{sessionStorage.setItem('dot_memory',JSON.stringify(agentMemory))}catch(e){}
      updateMemCount();
    }
  }catch(e){}
  try{var r=await fetch('/api/system');var d=await r.json();
    sysPrompt=d.prompt||'';workerUrl=d.chat_worker_url||'';model=d.model||'—';
    document.getElementById('ml-model').textContent=model;
    document.getElementById('sb-model').textContent=model;
    var l=document.getElementById('sb-live');
    l.textContent=workerUrl?'worker ✓':'no worker';
    l.className=workerUrl?'sb-pill live':'sb-pill idle';
    sys('Ready · '+model);
  }catch(e){err('boot: '+e)}
  try{var r2=await fetch('/api/status');var d2=await r2.json();if(d2.total_generations)updateStatus(d2);}catch(e){}
})();

var $inp=document.getElementById('inp');
$inp.addEventListener('input',function(){
  this.style.height='auto';this.style.height=Math.min(this.scrollHeight,120)+'px';
  if(this.value.startsWith('/'))showCmdPal(this.value);else hideCmdPal();
});
$inp.addEventListener('keydown',function(e){
  var pal=document.getElementById('cmdpal');
  if(pal.classList.contains('vis')){
    var items=pal.querySelectorAll('.cpi');
    if(e.key==='ArrowDown'){e.preventDefault();cmdSelIdx=Math.min(cmdSelIdx+1,items.length-1);items.forEach(function(el,n){el.classList.toggle('sel',n===cmdSelIdx)});return}
    if(e.key==='ArrowUp'){e.preventDefault();cmdSelIdx=Math.max(cmdSelIdx-1,0);items.forEach(function(el,n){el.classList.toggle('sel',n===cmdSelIdx)});return}
    if(e.key==='Tab'||e.key==='Enter'){e.preventDefault();if(cmdSelIdx>=0&&items[cmdSelIdx])items[cmdSelIdx].click();else if(e.key==='Enter'){hideCmdPal();var v=$inp.value.trim();if(v.startsWith('/')){runCmd(v.split(' ')[0],v.split(' ').slice(1).join(' '));$inp.value='';$inp.style.height='auto';}}return}
    if(e.key==='Escape'){hideCmdPal();return}
  }
  if(e.key==='Tab'&&!$inp.value.startsWith('/')){e.preventDefault();toggleMode();return}
  if(e.key==='p'&&(e.ctrlKey||e.metaKey)){e.preventDefault();openMemory();return}
  if(e.key==='ArrowUp'&&$inp.value===''&&inputHist.length){e.preventDefault();histIdx=Math.min(histIdx+1,inputHist.length-1);$inp.value=inputHist[histIdx];$inp.style.height='auto';$inp.style.height=Math.min($inp.scrollHeight,120)+'px';return}
  if(e.key==='ArrowDown'&&histIdx>=0){e.preventDefault();histIdx=Math.max(histIdx-1,-1);$inp.value=histIdx<0?'':inputHist[histIdx];$inp.style.height='auto';$inp.style.height=Math.min($inp.scrollHeight,120)+'px';return}
  if(e.key==='Enter'&&!e.shiftKey){
    e.preventDefault();var text=$inp.value.trim();if(!text||busy)return;
    $inp.value='';$inp.style.height='auto';hideCmdPal();histIdx=-1;inputHist.unshift(text);
    if(text.startsWith('/')){runCmd(text.split(' ')[0],text.split(' ').slice(1).join(' '));return}
    if(text.startsWith('@')){openMemory();return}
    if(text.indexOf('$')!==-1){
      var goals=text.split(/\$+/).map(function(s){return s.trim()}).filter(Boolean);
      if(goals.length>1){busy=true;runGoalQueue(goals).finally(function(){busy=false});return}
      var single=goals[0]||text.replace(/^\$+/,'').trim();
      if(single){busy=true;addMsg('user','YOU',single);sendAgent(single).finally(function(){busy=false});}
      return;
    }
    busy=true;
    if(mode==='agent'){addMsg('user','YOU',text);sendAgent(text).finally(function(){busy=false});}
    else{addMsg('user','YOU',text);sendChat(text).finally(function(){busy=false});}
  }
});

async function runGoalQueue(goals){
  sys('偵測到 '+goals.length+' 個目標，將依序執行（每個間隔 3 秒避免額度超限）');
  for(var i=0;i<goals.length;i++){
    addMsg('user','YOU','['+(i+1)+'/'+goals.length+'] '+goals[i]);
    await sendAgent(goals[i]);
    if(i<goals.length-1){sys('等待 3 秒…');await new Promise(function(r){setTimeout(r,3000)});}
  }
  sys('全部 '+goals.length+' 個目標已完成');
}
</script>
</body>
</html>"""

@app.get("/", response_class=HTMLResponse)
async def terminal():
    return HTMLResponse(_HTML)
@app.get("/api/status")
async def status_endpoint():
    redis_connected = bool(REDIS_URL and REDIS_TOKEN)
    state = load_state()
    if state is None:
        return JSONResponse({"redis_connected": redis_connected, "status": "no_data"})
    try:
        pop = pop_from_dict(state["population"])
        task_key = TASK_ORDER[state["task_idx"] % len(TASK_ORDER)]
        data = TASKS[task_key]
        best = pop.best.genome
        return JSONResponse({
            "redis_connected": redis_connected,
            "total_generations": state["generation"],
            "current_task": task_key,
            "best_fitness": round(pop.best.fitness or 0, 4),
            "n_neurons": genome_size(best),
            "mse_current_task": round(mse_loss(best, data), 4),
            "avg_neurons": round(sum(genome_size(i.genome) for i in pop.individuals) / len(pop.individuals), 2),
            "max_neurons": max(genome_size(i.genome) for i in pop.individuals),
            "history": state.get("history", [])[-12:],
        })
    except Exception as exc:
        # 內部 API 一律回 200 + body 帶錯誤狀態。非 200 會被 Vercel CDN 攔截、
        # 換成 HTML 錯誤頁,呼叫端(前端 cmdStatus、Worker 的 neat_status 工具)
        # 的 r.json() 會直接炸掉——這是本專案踩過好幾小時的坑。例如 Redis 裡是
        # 舊/半成品 schema 的 state(缺 population / task_idx)時,原本會 500。
        return JSONResponse({"redis_connected": redis_connected, "status": "error", "error": str(exc)})


@app.get("/api/evolve")
async def evolve_endpoint(request: Request, generations: int = Query(default=GENERATIONS_PER_RUN_DEFAULT)):
    cron_secret = os.environ.get("CRON_SECRET")
    if cron_secret:
        if request.headers.get("authorization", "") != f"Bearer {cron_secret}":
            return JSONResponse({"error": "unauthorized"}, status_code=401)
    generations = max(1, min(generations, GENERATIONS_PER_RUN_MAX))
    try:
        return JSONResponse(run_batch(generations))
    except Exception as exc:
        # 回 200 + body 帶錯誤,而不是 500:非 200 會被 Vercel CDN 攔成 HTML,
        # 讓呼叫端(前端 cmdEvolve、Worker 的 run_neat 工具)的 r.json() 炸掉。
        return JSONResponse({"status": "error", "error": str(exc)})


def get_worker_info() -> dict:
    """跟 Worker 要真正在用的 model 名稱,而不是在 Python 這邊用獨立、可能對不上的環境變數猜測。
    Worker 不可達時優雅降級成靜態預設值,不會讓整個 /api/system 端點掛掉。"""
    if not CHAT_WORKER_URL:
        return {}
    try:
        req = urllib.request.Request(CHAT_WORKER_URL.rstrip("/"), method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read())
    except Exception:
        return {}


@app.get("/api/system")
async def get_system_endpoint():
    worker_info = get_worker_info()
    model = worker_info.get("chat_model") or GROQ_MODEL
    if worker_info.get("groq_key"):
        provider = "Groq"
    elif worker_info.get("workers_ai"):
        provider = "Cloudflare Workers AI"
    else:
        provider = "unknown"
    return JSONResponse({
        "prompt": get_system_prompt(),
        "model": model,
        "provider": provider,
        "chat_worker_url": CHAT_WORKER_URL,
    })


@app.post("/api/system")
async def set_system_endpoint(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid JSON"}, status_code=400)
    prompt = (body.get("prompt") or "").strip()
    if not prompt:
        return JSONResponse({"error": "prompt cannot be empty"}, status_code=400)
    save_system_prompt(prompt)
    return JSONResponse({"ok": True})


@app.post("/api/system/reset")
async def reset_system_endpoint():
    save_system_prompt(DEFAULT_SYSTEM)
    return JSONResponse({"ok": True, "prompt": DEFAULT_SYSTEM})


@app.post("/api/chat/store")
async def chat_store_endpoint(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid JSON"}, status_code=400)
    turns = body.get("turns", [])
    if turns:
        try:
            append_turns(turns)
        except Exception:
            pass
    return JSONResponse({"ok": True})


@app.get("/api/chat/history")
async def chat_history_endpoint():
    return JSONResponse({"history": get_chat_history(), "model": GROQ_MODEL})


@app.get("/api/memory")
async def get_memory_endpoint():
    return JSONResponse({"memory": get_agent_memory()})


@app.post("/api/memory")
async def set_memory_endpoint(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid JSON"}, status_code=400)
    memory = body.get("memory")
    if not isinstance(memory, list):
        return JSONResponse({"error": "memory must be a list"}, status_code=400)
    save_agent_memory(memory)
    return JSONResponse({"ok": True})


# ============================================================
# Autonomous loop: Task Schema + Critic endpoints
# ============================================================

@app.get("/api/task")
async def get_task_endpoint():
    return JSONResponse({"task": get_task_schema()})


@app.post("/api/task")
async def create_task_endpoint(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid JSON"})
    if "goal" not in body or "subtasks" not in body:
        return JSONResponse({"error": "task schema must have goal and subtasks"})
    save_task_schema(body)
    return JSONResponse({"ok": True})


@app.delete("/api/task")
async def delete_task_endpoint():
    clear_task_schema()
    return JSONResponse({"ok": True, "message": "task schema cleared"})


@app.post("/api/task/result")
async def submit_result_endpoint(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "invalid JSON"})

    subtask_id = str(body.get("subtask_id", "")).strip()
    result     = str(body.get("result", "")).strip()
    if not subtask_id or not result:
        return JSONResponse({"error": "subtask_id and result are required"})

    schema = get_task_schema()
    if not schema:
        return JSONResponse({"error": "no active task plan — call plan_task first"})

    subtask = next((s for s in schema["subtasks"] if str(s["id"]) == subtask_id), None)
    if not subtask:
        return JSONResponse({"error": f"subtask '{subtask_id}' not found in current plan"})

    subtask["result"] = result
    subtask["status"] = "in_progress"
    save_task_schema(schema)
    return JSONResponse({"ok": True, "subtask_id": subtask_id})


@app.post("/api/task/evaluate")
async def evaluate_result_endpoint(request: Request):
    try:
        body = await request.json()
    except Exception:
        # 一律回 200,錯誤放在 JSON body 裡——
        # Vercel CDN 會攔截 4xx/5xx 並換成自己的純文字頁面,
        # 導致 Worker 那邊的 r.json() 拿到 "error code: 502\n" 而非我們的 JSON
        return JSONResponse({"error": "invalid JSON"})

    subtask_id = str(body.get("subtask_id", "")).strip()
    schema = get_task_schema()
    if not schema:
        return JSONResponse({"error": "no active task plan"})

    subtask = next((s for s in schema["subtasks"] if str(s["id"]) == subtask_id), None)
    if not subtask:
        return JSONResponse({"error": f"subtask '{subtask_id}' not found"})

    if not subtask.get("result"):
        return JSONResponse({"error": "no result submitted for this subtask yet — call submit_result first"})

    # 呼叫 Worker 的 /evaluate 端點讓 Critic LLM 判斷
    verdict = call_worker_evaluate(
        subtask_id=subtask_id,
        criteria=subtask.get("acceptance_criteria", ""),
        result=subtask["result"],
    )
    if "error" in verdict:
        # 同樣回 200 而非 502,原因如上
        return JSONResponse({"error": f"Critic call failed: {verdict['error']}"})

    passed = bool(verdict.get("passed"))
    score  = float(verdict.get("score", 0))
    reason = str(verdict.get("reason", ""))

    if passed:
        subtask["status"] = "passed"
        subtask["score"]  = score
    else:
        subtask["retries"] = subtask.get("retries", 0) + 1
        subtask["failure_reasons"] = (subtask.get("failure_reasons") or []) + [reason]
        if subtask["retries"] >= subtask.get("max_retries", 3):
            subtask["status"] = "failed"
        else:
            subtask["status"] = "pending"  # 允許重試

    save_task_schema(schema)

    all_passed   = all(s["status"] == "passed" for s in schema["subtasks"])
    any_failed   = any(s["status"] == "failed" for s in schema["subtasks"])
    retries_left = max(0, subtask.get("max_retries", 3) - subtask.get("retries", 0))

    return JSONResponse({
        "subtask_id":       subtask_id,
        "passed":           passed,
        "score":            score,
        "reason":           reason,
        "retries_remaining": retries_left,
        "overall_status":   "complete" if all_passed else ("blocked" if any_failed else "in_progress"),
    })


# ============================================================
# 自我改進:DOT 分析演化結果 → 寫程式 → commit GitHub
# ============================================================


def _gh_headers():
    return {
        "Authorization": f"token {GITHUB_TOKEN}",
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "DOT-Self-Improve",
        "Content-Type": "application/json",
    }


def github_get_file(path: str) -> dict:
    req = urllib.request.Request(
        f"https://api.github.com/repos/{GITHUB_REPO}/contents/{path}",
        headers=_gh_headers(), method="GET"
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read())
        content = base64.b64decode(data["content"]).decode("utf-8")
        return {"content": content, "sha": data["sha"]}
    except urllib.error.HTTPError as e:
        return {"error": f"GitHub GET HTTP {e.code}: {e.read().decode()[:200]}"}
    except Exception as e:
        return {"error": str(e)}


def github_commit_file(path: str, content: str, sha: str, message: str) -> dict:
    payload = {
        "message": message,
        "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
        "sha": sha,
        "branch": "main",
    }
    req = urllib.request.Request(
        f"https://api.github.com/repos/{GITHUB_REPO}/contents/{path}",
        data=json.dumps(payload).encode(),
        headers=_gh_headers(), method="PUT"
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read())
        return {"sha": data["commit"]["sha"], "url": data["content"]["html_url"]}
    except urllib.error.HTTPError as e:
        return {"error": f"GitHub PUT HTTP {e.code}: {e.read().decode()[:200]}"}
    except Exception as e:
        return {"error": str(e)}


def extract_tasks_code(content: str) -> str:
    lines = content.split("\n")
    start = next((i for i, l in enumerate(lines) if l.startswith("TASKS = {")), None)
    if start is None:
        return ""
    depth = 0
    for i, line in enumerate(lines[start:], start):
        depth += line.count("{") - line.count("}")
        if i > start and depth <= 0:
            return "\n".join(lines[start:i + 1])
    return ""


def check_task_integrity(content: str):
    """參照完整性檢查: TASKS 的 key 集合要跟 TASK_ORDER 對得上。

    回傳 None 代表一致(或無法判定,盡力而為),回傳字串代表偵測到不一致的警告。
    這是補今天真實撞過的 production bug: "d" 被悄悄改成 "e",語法完全合法、
    ast.parse 也會通過,但執行到那個 task 時直接 KeyError、整個 /api/status 500。
    抽成獨立純函式讓 endpoint 與單元測試共用同一份邏輯。
    """
    try:
        tasks_block = extract_tasks_code(content)
        task_keys = set(re.findall(r'"(\w+)":\s*\[', tasks_block))
        order_match = re.search(r'TASK_ORDER\s*=\s*\[(.*?)\]', content)
        order_keys = set(re.findall(r'"(\w+)"', order_match.group(1))) if order_match else set()
        if order_keys and task_keys and order_keys != task_keys:
            return (
                f"⚠️ 參照不一致: 新的 TASKS key 是 {sorted(task_keys)}，"
                f"但 TASK_ORDER 還是 {sorted(order_keys)}。這會在執行到對不上的那個任務時直接 "
                f"KeyError、整個 /api/status 500 — 今天才真的撞過一次。"
            )
    except Exception:
        return None  # 這個檢查本身失敗不該擋住正常流程,只是少一道防線
    return None


def call_worker_meta(state: dict, tasks_code: str, history_str: str, hint: str = "") -> dict:
    if not CHAT_WORKER_URL:
        return {"error": "CHAT_WORKER_URL not set"}
    payload = {"state": state, "tasks_code": tasks_code, "history": history_str, "hint": hint}
    req = urllib.request.Request(
        CHAT_WORKER_URL.rstrip("/") + "/meta",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Accept": "application/json",
        },
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=40) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return {"error": f"Worker HTTP {e.code}: {e.read().decode()[:200]}"}
    except Exception as e:
        return {"error": str(e)}


@app.post("/api/self-improve")
async def self_improve_endpoint(request: Request):
    # 可選認證
    if IMPROVE_SECRET:
        if request.headers.get("x-improve-secret", "") != IMPROVE_SECRET:
            return JSONResponse({"error": "unauthorized"}, status_code=401)

    if not GITHUB_TOKEN or not GITHUB_REPO:
        return JSONResponse({"error": "GITHUB_TOKEN 或 GITHUB_REPO 未設定"})

    try:
        body = await request.json()
    except Exception:
        body = {}
    hint = str(body.get("hint") or "")[:400]  # agent 呼叫 write_code 時的診斷

    # 已經有提案在等審查的話,不要再生一個新的蓋過去
    existing_pending = get_pending_improve()
    if existing_pending:
        return JSONResponse({
            "ok": False,
            "status": "pending_approval",
            "message": "已經有一個提案在等你審查,先處理那個(/api/self-improve/approve 或 /reject)",
            "pending": existing_pending,
        })

    # 1. 讀演化狀態
    state = load_state()
    if not state:
        return JSONResponse({"error": "還沒有演化資料，先跑幾輪演化再試"})

    context = {
        "generation": state["generation"],
        "current_task": TASK_ORDER[state["task_idx"] % len(TASK_ORDER)],
        "history_tail": state.get("history", [])[-10:],
    }

    # 2. 從 GitHub 取現有程式碼
    file_data = github_get_file("api/index.py")
    if "error" in file_data:
        return JSONResponse({"error": f"無法讀取 GitHub 檔案: {file_data['error']}"})

    file_content = file_data["content"]
    file_sha = file_data["sha"]
    tasks_code = extract_tasks_code(file_content)
    if not tasks_code:
        return JSONResponse({"error": "找不到 TASKS 程式碼區塊"})

    # 3. 呼叫 Cloudflare Worker 讓 DOT 分析並提案
    meta_result = call_worker_meta(context, tasks_code, json.dumps(context["history_tail"], indent=2), hint)
    if "error" in meta_result:
        return JSONResponse({"error": f"DOT meta 分析失敗: {meta_result['error']}"})

    change = meta_result.get("change")
    if not change:
        return JSONResponse({"error": "DOT 沒有回傳有效的改進提案", "raw": meta_result})

    old_code = change.get("old_code", "")
    new_code = change.get("new_code", "")

    if not old_code or old_code not in file_content:
        return JSONResponse({
            "error": "DOT 提案的 old_code 在檔案裡找不到（可能是 LLM 幻覺）",
            "analysis": change.get("analysis"),
            "old_code_preview": old_code[:120],
        })

    # 4. 套用修改並驗證語法
    new_content = file_content.replace(old_code, new_code, 1)
    try:
        _ast.parse(new_content)
    except SyntaxError as e:
        return JSONResponse({
            "error": f"語法驗證失敗，已放棄: {e}",
            "analysis": change.get("analysis"),
        })

    # 4.5 參照完整性檢查: TASKS 的 key 集合要跟 TASK_ORDER 對得上
    # (這個檢查是補今天真實撞過的 production bug: "d" 被悄悄改成 "e",
    #  語法完全合法、ast.parse 也會通過,但執行到那個 task 時直接 KeyError、整個 /api/status 500)
    integrity_warning = check_task_integrity(new_content)

    staleness_warning = check_staleness(hint, change.get("analysis", ""), state["generation"])

    # 5. 不直接 commit —— 存成待審查狀態,等人核准才真的寫進 GitHub
    proposal = {
        "generation": state["generation"],
        "hint": hint,
        "analysis": change.get("analysis", ""),
        "change_type": change.get("change_type", ""),
        "expected_effect": change.get("expected_effect", ""),
        "old_code": old_code,
        "new_code": new_code,
        "file_sha": file_sha,
        "integrity_warning": integrity_warning,
        "staleness_warning": staleness_warning,
        "created_at": time.time(),
    }
    save_pending_improve(proposal)

    return JSONResponse({
        "ok": True,
        "status": "pending_approval",
        "message": "提案已產生,等待人工核准才會真的 commit 到 GitHub",
        "analysis": change.get("analysis"),
        "expected_effect": change.get("expected_effect"),
        "old_code": old_code,
        "new_code": new_code,
        "integrity_warning": integrity_warning,
        "staleness_warning": staleness_warning,
    })


@app.get("/api/self-improve/pending")
async def get_pending_improve_endpoint():
    pending = get_pending_improve()
    return JSONResponse({"pending": pending})


@app.post("/api/self-improve/approve")
async def approve_improve_endpoint(request: Request):
    if IMPROVE_SECRET:
        if request.headers.get("x-improve-secret", "") != IMPROVE_SECRET:
            return JSONResponse({"error": "unauthorized"}, status_code=401)

    try:
        body = await request.json()
    except Exception:
        body = {}
    approve_note = str(body.get("note") or "")[:300]

    pending = get_pending_improve()
    if not pending:
        return JSONResponse({"error": "目前沒有待審查的提案"})

    # 重新抓最新檔案內容,避免拿舊 sha 去 commit(審查期間檔案可能又被改過)
    file_data = github_get_file("api/index.py")
    if "error" in file_data:
        return JSONResponse({"error": f"無法讀取 GitHub 檔案: {file_data['error']}"})

    file_content = file_data["content"]
    file_sha = file_data["sha"]

    if pending["old_code"] not in file_content:
        clear_pending_improve()
        append_decision({
            "generation": pending["generation"], "hint": pending.get("hint", ""),
            "analysis": pending.get("analysis", ""), "decision": "rejected",
            "reason": "(自動作廢) 核准時 old_code 已對不上現在的檔案內容", "decided_at": time.time(),
        })
        return JSONResponse({"error": "檔案內容已經變了,提案裡的 old_code 對不上現在的內容,提案已作廢,請重新產生"})

    new_content = file_content.replace(pending["old_code"], pending["new_code"], 1)
    try:
        _ast.parse(new_content)
    except SyntaxError as e:
        clear_pending_improve()
        append_decision({
            "generation": pending["generation"], "hint": pending.get("hint", ""),
            "analysis": pending.get("analysis", ""), "decision": "rejected",
            "reason": f"(自動作廢) 核准時語法驗證失敗: {e}", "decided_at": time.time(),
        })
        return JSONResponse({"error": f"核准時語法驗證失敗,提案已作廢: {e}"})

    commit_msg = f"[DOT self-improve, human-approved] gen={pending['generation']}: {pending.get('expected_effect', 'task update')[:80]}"
    commit_result = github_commit_file("api/index.py", new_content, file_sha, commit_msg)
    if "error" in commit_result:
        return JSONResponse({"error": f"Commit 失敗: {commit_result['error']}"})

    record = {
        "generation": pending["generation"],
        "analysis": pending.get("analysis", ""),
        "change_type": pending.get("change_type", ""),
        "expected_effect": pending.get("expected_effect", ""),
        "commit_url": commit_result.get("url", ""),
        "human_approved": True,
    }
    try:
        old = redis_command("GET", "dot_improve_history")
        hist = json.loads(old["result"]) if old and old.get("result") else []
        hist.append(record)
        redis_command("SET", "dot_improve_history", json.dumps(hist[-20:]))
    except Exception:
        pass

    append_decision({
        "generation": pending["generation"],
        "hint": pending.get("hint", ""),
        "analysis": pending.get("analysis", ""),
        "expected_effect": pending.get("expected_effect", ""),
        "integrity_warning": pending.get("integrity_warning"),
        "staleness_warning": pending.get("staleness_warning"),
        "decision": "approved",
        "reason": approve_note,
        "commit_url": commit_result.get("url", ""),
        "decided_at": time.time(),
    })

    clear_pending_improve()
    return JSONResponse({"ok": True, "commit_url": commit_result.get("url"), "expected_effect": pending.get("expected_effect")})


@app.post("/api/self-improve/reject")
async def reject_improve_endpoint(request: Request):
    if IMPROVE_SECRET:
        if request.headers.get("x-improve-secret", "") != IMPROVE_SECRET:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
    try:
        body = await request.json()
    except Exception:
        body = {}
    reason = str(body.get("reason") or "(未填寫原因)")[:300]

    pending = get_pending_improve()
    if not pending:
        return JSONResponse({"error": "目前沒有待審查的提案"})

    append_decision({
        "generation": pending["generation"],
        "hint": pending.get("hint", ""),
        "analysis": pending.get("analysis", ""),
        "expected_effect": pending.get("expected_effect", ""),
        "integrity_warning": pending.get("integrity_warning"),
        "staleness_warning": pending.get("staleness_warning"),
        "decision": "rejected",
        "reason": reason,
        "decided_at": time.time(),
    })

    clear_pending_improve()
    return JSONResponse({"ok": True, "message": "提案已拒絕,沒有 commit"})


@app.get("/api/self-improve/stats")
async def self_improve_stats_endpoint():
    log = get_decision_log()
    approved = [d for d in log if d.get("decision") == "approved"]
    rejected = [d for d in log if d.get("decision") == "rejected"]
    total = len(log)
    return JSONResponse({
        "total_decisions": total,
        "approved": len(approved),
        "rejected": len(rejected),
        "approval_rate": round(len(approved) / total, 3) if total else None,
        "recent_rejections": [
            {"generation": d.get("generation"), "reason": d.get("reason"), "expected_effect": d.get("expected_effect")}
            for d in rejected[-10:]
        ],
        "recent_decisions": log[-20:],
    })


@app.get("/api/improve-history")
async def improve_history_endpoint():
    try:
        result = redis_command("GET", "dot_improve_history")
        hist = json.loads(result["result"]) if result and result.get("result") else []
    except Exception:
        hist = []
    return JSONResponse({"history": hist})
