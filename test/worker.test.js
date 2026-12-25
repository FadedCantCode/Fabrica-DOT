// Unit tests for the pure helpers in worker.js (the Cloudflare Worker).
// Run with: node --test
//
// These cover the ReAct response parser — the part of the agent loop that most
// often broke in practice (models drifting from the THOUGHT/ACTION/INPUT format,
// appending "(Note: ...)" tails to INPUT, or trailing junk after a JSON input).
import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  parseAgentResponse,
  friendlyError,
  getModel,
  getAgentModel,
  getWorkersAIModel,
  hasWorkersAI,
  runTool,
} from '../worker.js';

// ── parseAgentResponse: happy path ──────────────────────────────────────────

test('extracts thought/action/input from a well-formed step', () => {
  const r = parseAgentResponse(
    'THOUGHT: I should check status first.\nACTION: neat_status\nINPUT: status'
  );
  assert.equal(r.thought, 'I should check status first.');
  assert.equal(r.action, 'neat_status');
  assert.equal(r.input, 'status');
});

test('action is lowercased and case-insensitively matched', () => {
  const r = parseAgentResponse('THOUGHT: go\nACTION: Neat_Status\nINPUT: x');
  assert.equal(r.action, 'neat_status');
});

test('missing ACTION yields empty action (caller treats as format error)', () => {
  const r = parseAgentResponse('THOUGHT: just thinking out loud, no tool');
  assert.equal(r.action, '');
  assert.equal(r.thought, 'just thinking out loud, no tool');
});

// ── parseAgentResponse: INPUT tail cleanup for non-JSON input ───────────────

test('strips a trailing "(Note: ...)" comment from plain-text input', () => {
  const r = parseAgentResponse(
    'THOUGHT: search it\nACTION: web_search\nINPUT: TSMC stock price (Note: latest figure please)'
  );
  assert.equal(r.action, 'web_search');
  assert.equal(r.input, 'TSMC stock price');
});

// ── parseAgentResponse: JSON input is balanced and protected ────────────────

test('trims trailing junk after a JSON object input to the balanced braces', () => {
  const r = parseAgentResponse(
    'THOUGHT: spawn\nACTION: spawn_agent\nINPUT: {"role":"researcher","task":"find X"} now go do it'
  );
  assert.equal(r.action, 'spawn_agent');
  assert.deepEqual(JSON.parse(r.input), { role: 'researcher', task: 'find X' });
});

test('preserves nested braces in a JSON input', () => {
  const r = parseAgentResponse(
    'ACTION: spawn_agent\nINPUT: {"role":"a","meta":{"depth":1}} trailing'
  );
  assert.deepEqual(JSON.parse(r.input), { role: 'a', meta: { depth: 1 } });
});

test('does NOT apply note-stripping to JSON input (so "(Note:" inside survives)', () => {
  const r = parseAgentResponse(
    'ACTION: spawn_agent\nINPUT: {"task":"do X (Note: keep this)"}'
  );
  assert.deepEqual(JSON.parse(r.input), { task: 'do X (Note: keep this)' });
});

test('trims trailing junk after a JSON array input', () => {
  const r = parseAgentResponse('ACTION: remember\nINPUT: [1,2,3] and some noise');
  assert.deepEqual(JSON.parse(r.input), [1, 2, 3]);
});

// ── parseAgentResponse: defensive against non-string input ──────────────────

test('non-string input does not throw and returns empty fields', () => {
  for (const bad of [null, undefined, 42, { a: 1 }]) {
    const r = parseAgentResponse(bad);
    assert.equal(typeof r.thought, 'string');
    assert.equal(typeof r.action, 'string');
    assert.equal(typeof r.input, 'string');
  }
});

// ── friendlyError ───────────────────────────────────────────────────────────

test('friendlyError maps rate-limit errors to the quota message', () => {
  assert.match(friendlyError(new Error('Groq: rate_limit exceeded')), /額度/);
  assert.match(friendlyError(new Error('tokens per minute reached')), /60 秒/);
});

test('friendlyError falls back to a generic message and truncates', () => {
  const msg = friendlyError(new Error('x'.repeat(400)));
  assert.match(msg, /所有 provider 都失敗了/);
  assert.ok(msg.length < 320); // 250-char slice + prefix
});

// ── config helpers ──────────────────────────────────────────────────────────

test('model helpers fall back to documented defaults', () => {
  assert.equal(getModel({}), 'llama-3.3-70b-versatile');
  assert.equal(getAgentModel({}), 'llama-3.3-70b-versatile');
  assert.equal(getWorkersAIModel({}), '@cf/meta/llama-3.3-70b-instruct-fp8-fast');
  assert.equal(getModel({ GROQ_MODEL_NAME: 'custom' }), 'custom');
});

test('hasWorkersAI reflects the presence of the AI binding', () => {
  assert.equal(hasWorkersAI({ AI: {} }), true);
  assert.equal(hasWorkersAI({}), false);
  assert.equal(hasWorkersAI(null), false);
});

// ── runTool: run_neat authorization against /api/evolve ─────────────────────

test('run_neat sends a Bearer header when CRON_SECRET is set on the Worker', async () => {
  let captured;
  const orig = globalThis.fetch;
  globalThis.fetch = async (url, opts) => {
    captured = { url, opts };
    return { json: async () => ({ total_generations: 10, best_fitness: 0.5, n_neurons: 3, mse_current_task: 0.1 }) };
  };
  try {
    const out = await runTool('run_neat', '10', [], { DOT_VERCEL_URL: 'https://x.vercel.app', CRON_SECRET: 'sek' });
    assert.match(out, /total_gen=10/);
    assert.equal(captured.opts.headers.Authorization, 'Bearer sek');
  } finally {
    globalThis.fetch = orig;
  }
});

test('run_neat omits the Authorization header when CRON_SECRET is absent', async () => {
  let captured;
  const orig = globalThis.fetch;
  globalThis.fetch = async (url, opts) => {
    captured = { url, opts };
    return { json: async () => ({ total_generations: 5, best_fitness: 0.4, n_neurons: 2, mse_current_task: 0.2 }) };
  };
  try {
    await runTool('run_neat', '5', [], { DOT_VERCEL_URL: 'https://x.vercel.app' });
    assert.ok(!captured.opts.headers.Authorization);
  } finally {
    globalThis.fetch = orig;
  }
});
