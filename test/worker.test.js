// Unit tests for the pure helpers in worker.js (the Cloudflare Worker).
// Run with: node --test
//
// These cover the ReAct response parser — the part of the agent loop that most
// often broke in practice (models drifting from the THOUGHT/ACTION/INPUT format,
// appending "(Note: ...)" tails to INPUT, or trailing junk after a JSON input).
import { test } from 'node:test';
import assert from 'node:assert/strict';

import worker, {
  parseAgentResponse,
  keepFirstAction,
  friendlyError,
  getModel,
  getAgentModel,
  getWorkersAIModel,
  hasWorkersAI,
  runTool,
  parsePlan,
  parseCriticVerdict,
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
  assert.equal(getModel({}), 'openai/gpt-oss-120b');
  assert.equal(getAgentModel({}), 'openai/gpt-oss-120b');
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

// ── parsePlan (planner output → normalized subtasks) ────────────────────────

test('parsePlan normalizes a valid JSON array of subtasks', () => {
  const plan = parsePlan('here you go: [{"id":"1","acceptance_criteria":"a numeric price"},{"id":"2","acceptance_criteria":"a 100-word comparison"}] done');
  assert.equal(plan.length, 2);
  assert.deepEqual(plan[0], {
    id: '1', description: 'a numeric price', depends_on: [], acceptance_criteria: 'a numeric price',
    max_retries: 3, status: 'pending', retries: 0, result: null, failure_reasons: [],
  });
  assert.equal(plan[1].id, '2');
});

test('parsePlan accepts criteria/description aliases and defaults ids', () => {
  const plan = parsePlan('[{"description":"find X"},{"criteria":"summarize X"}]');
  assert.equal(plan.length, 2);
  assert.equal(plan[0].id, '1');
  assert.equal(plan[0].acceptance_criteria, 'find X');
  assert.equal(plan[1].id, '2');
});

test('parsePlan reads the {goal, subtasks} object the planner prompt asks for', () => {
  const plan = parsePlan('Sure:\n```json\n{"goal":"g","subtasks":[{"id":"1","description":"find X","depends_on":[],"acceptance_criteria":"contains X","max_retries":2}]}\n```');
  assert.equal(plan.length, 1);
  assert.equal(plan[0].description, 'find X');
  assert.equal(plan[0].acceptance_criteria, 'contains X');
  assert.equal(plan[0].max_retries, 2);
});

test('parsePlan returns [] on non-JSON, non-array, or items without criteria', () => {
  assert.deepEqual(parsePlan('no json here'), []);
  assert.deepEqual(parsePlan('{"id":"1"}'), []);        // object, not array
  assert.deepEqual(parsePlan('[{"id":"1"}]'), []);      // item has no criteria -> skipped
  assert.deepEqual(parsePlan(null), []);
});

// ── parseCriticVerdict (critic output → verdict) ────────────────────────────

test('parseCriticVerdict reads a clean verdict', () => {
  const v = parseCriticVerdict('{"passed":true,"score":0.9,"reason":"meets it"}');
  assert.deepEqual(v, { passed: true, score: 0.9, reason: 'meets it' });
});

test('parseCriticVerdict clamps score to [0,1] and coerces types', () => {
  assert.equal(parseCriticVerdict('{"passed":true,"score":5}').score, 1);
  assert.equal(parseCriticVerdict('{"passed":false,"score":-3}').score, 0);
  // non-finite score falls back to passed?1:0
  assert.equal(parseCriticVerdict('{"passed":true,"reason":"x"}').score, 1);
  assert.equal(parseCriticVerdict('{"passed":false,"reason":"x"}').score, 0);
});

test('parseCriticVerdict fails safe on missing/invalid JSON', () => {
  assert.equal(parseCriticVerdict('the result looks fine').passed, false);
  assert.equal(parseCriticVerdict('{not valid json}').passed, false);
});

// ── submit_result / evaluate_result tool dispatch (mocked fetch) ────────────

test('submit_result posts subtask_id+result and reports stored', async () => {
  let captured;
  const orig = globalThis.fetch;
  globalThis.fetch = async (url, opts) => { captured = { url, opts }; return { json: async () => ({ ok: true, subtask_id: '1' }) }; };
  try {
    const out = await runTool('submit_result', '{"subtask_id":"1","result":"2410"}', [], { DOT_VERCEL_URL: 'https://x.vercel.app' });
    assert.match(captured.url, /\/api\/task\/result$/);
    assert.deepEqual(JSON.parse(captured.opts.body), { subtask_id: '1', result: '2410' });
    assert.match(out, /Result stored for subtask 1/);
  } finally { globalThis.fetch = orig; }
});

test('submit_result rejects input missing required fields without calling fetch', async () => {
  let called = false;
  const orig = globalThis.fetch;
  globalThis.fetch = async () => { called = true; return { json: async () => ({}) }; };
  try {
    const out = await runTool('submit_result', '{"subtask_id":"1"}', [], { DOT_VERCEL_URL: 'https://x.vercel.app' });
    assert.match(out, /must be JSON with "subtask_id" and "result"/);
    assert.equal(called, false);
  } finally { globalThis.fetch = orig; }
});

test('evaluate_result formats a PASSED verdict from /api/task/evaluate', async () => {
  const orig = globalThis.fetch;
  globalThis.fetch = async () => ({ json: async () => ({ passed: true, score: 1, reason: 'numeric price returned' }) });
  try {
    const out = await runTool('evaluate_result', '{"subtask_id":"1"}', [], { DOT_VERCEL_URL: 'https://x.vercel.app' });
    assert.match(out, /✓ PASSED \(score: 1\) — numeric price returned/);
  } finally { globalThis.fetch = orig; }
});

test('evaluate_result surfaces an error body from the endpoint', async () => {
  const orig = globalThis.fetch;
  globalThis.fetch = async () => ({ json: async () => ({ error: 'no active task plan' }) });
  try {
    const out = await runTool('evaluate_result', '{"subtask_id":"9"}', [], { DOT_VERCEL_URL: 'https://x.vercel.app' });
    assert.match(out, /evaluate_result error: no active task plan/);
  } finally { globalThis.fetch = orig; }
});

// ── features that only existed in the live dashboard copy ───────────────────

function withFetch(handler, fn) {
  const orig = globalThis.fetch;
  globalThis.fetch = handler;
  return Promise.resolve().then(fn).finally(() => { globalThis.fetch = orig; });
}

const ENV = { DOT_VERCEL_URL: 'https://x.vercel.app' };

test('plan_task stores a plan that get_task_status can render', async () => {
  let stored;
  await withFetch(async (url, opts) => {
    if (opts && opts.method === 'POST') { stored = JSON.parse(opts.body); return { json: async () => ({ ok: true }) }; }
    return { json: async () => ({ task: stored }) };
  }, async () => {
    const env = { ...ENV, AI: { run: async () => ({ response: '{"goal":"g","subtasks":[{"id":"1","description":"find X","acceptance_criteria":"contains X"}]}' }) } };
    assert.match(await runTool('plan_task', 'my goal', [], env), /Plan created with 1 subtasks/);
    assert.equal(stored.goal, 'my goal');
    assert.match(await runTool('get_task_status', '', [], env), /\[1\] PENDING \(retries:0\/3\) — find X/);
  });
});

test('write_code passes its hint and reports a proposal, not a commit', async () => {
  let body;
  await withFetch(async (url, opts) => {
    body = JSON.parse(opts.body);
    return { json: async () => ({ ok: true, status: 'pending_approval', expected_effect: 'harder task' }) };
  }, async () => {
    const out = await runTool('write_code', 'task b plateaued', [], ENV);
    assert.equal(body.hint, 'task b plateaued');
    assert.match(out, /NOT yet committed, awaiting human approval/);
  });
});

test('spawn_agent runs a tool, then returns the sub-agent final answer', async () => {
  const replies = ['THOUGHT: look\nACTION: fetch_url\nINPUT: https://example.com', 'FINAL_ANSWER: it says hello'];
  let sawObservation = false;
  const env = { ...ENV, AI: { run: async (_m, req) => {
    if (req.messages.some((m) => /OBSERVATION: hello/.test(m.content))) sawObservation = true;
    return { response: replies.shift() };
  } } };
  await withFetch(async () => ({ text: async () => '<p>hello</p>' }), async () => {
    const out = await runTool('spawn_agent', '{"role":"researcher","task":"read it"}', [], env);
    assert.equal(out, '[Sub-agent researcher]: it says hello');
    assert.equal(sawObservation, true);
  });
});

test('/evaluate returns a verdict, and 200 with an error body when the LLM fails', async () => {
  const call = (run) => worker.fetch(new Request('https://w/evaluate', {
    method: 'POST', body: JSON.stringify({ subtask_id: '1', acceptance_criteria: 'a number', result: '42' }),
  }), { AI: { run } });
  const ok = await call(async () => ({ response: 'Verdict: {"passed":true,"score":0.9,"reason":"numeric"}' }));
  assert.deepEqual(await ok.json(), { subtask_id: '1', passed: true, score: 0.9, reason: 'numeric', provider: 'workers-ai' });
  const bad = await call(async () => { throw new Error('boom'); });
  assert.equal(bad.status, 200);
  assert.match((await bad.json()).error, /boom/);
});

test('/evaluate accepts a Workers AI reply that is already a parsed object', async () => {
  const res = await worker.fetch(new Request('https://w/evaluate', {
    method: 'POST', body: JSON.stringify({ subtask_id: '1', acceptance_criteria: 'a number', result: '42' }),
  }), { AI: { run: async () => ({ response: { passed: true, score: 1, reason: 'numeric' } }) } });
  const v = await res.json();
  assert.equal(v.passed, true);
  assert.equal(v.reason, 'numeric');
});

test('keepFirstAction drops steps and answers the model imagined after its first action', () => {
  const r = keepFirstAction('THOUGHT: plan\nACTION: plan_task\nINPUT: my goal\n\nTHOUGHT: done\nACTION: get_task_status\nINPUT:\n\nFINAL_ANSWER: made up');
  assert.equal(r, 'THOUGHT: plan\nACTION: plan_task\nINPUT: my goal');
  const final = 'THOUGHT: I know\nFINAL_ANSWER: 42';
  assert.equal(keepFirstAction(final), final);
  const mention = 'FINAL_ANSWER: use this format\nACTION: x';
  assert.equal(keepFirstAction(mention), mention);
});

test('agent runs the tool even when the reply also contains a FINAL_ANSWER', async () => {
  const replies = ['THOUGHT: x\nACTION: remember\nINPUT: likes tea\nFINAL_ANSWER: imagined', 'FINAL_ANSWER: real'];
  const res = await worker.fetch(new Request('https://w/agent', { method: 'POST', body: JSON.stringify({ goal: 'g' }) }),
    { AI: { run: async () => ({ response: replies.shift() }) } });
  const d = await res.json();
  assert.equal(d.final_answer, 'real');
  assert.deepEqual(d.memory, ['likes tea']);
});

test('gpt-oss calls leave room for reasoning tokens; other models are untouched', async () => {
  const bodies = [];
  await withFetch(async (_url, opts) => {
    bodies.push(JSON.parse(opts.body));
    return { json: async () => ({ choices: [{ message: { content: 'hi' } }] }) };
  }, async () => {
    const chat = (env) => worker.fetch(new Request('https://w/', { method: 'POST', body: '{"messages":[]}' }), { GROQ_API_KEY: 'k', ...env });
    await chat({});
    await chat({ GROQ_MODEL_NAME: 'other' });
  });
  assert.equal(bodies[0].reasoning_effort, 'low');
  assert.equal(bodies[0].max_tokens, 1300);
  assert.equal(bodies[1].reasoning_effort, undefined);
  assert.equal(bodies[1].max_tokens, 300);
});

// ── planned tasks: code runs every subtask and requires the Critic to pass it ─

// Drives /agent with a fake task API. `subagent` answers sub-agent calls and
// `critic` returns verdicts; both get the subtask and its attempt number (from 1).
async function runPlanned({ subtasks, subagent, critic, assemble }) {
  const tries = {};
  const critics = {};
  let current;
  const log = [];
  const env = { ...ENV, AI: { run: async (_m, { messages }) => {
    const sys = messages[0].content;
    if (/task planner/.test(sys)) return { response: { goal: 'g', subtasks } };
    if (/You assemble/.test(sys)) { log.push('assemble'); return { response: assemble || 'ASSEMBLED' }; }
    if (/^You are a specialist sub-agent/.test(sys)) {
      current = subtasks.find((s) => messages[1].content.startsWith('Task: ' + s.description));
      tries[current.id] = (tries[current.id] || 0) + 1;
      return { response: 'FINAL_ANSWER: ' + subagent(current, tries[current.id], messages[1].content) };
    }
    return { response: 'THOUGHT: plan\nACTION: plan_task\nINPUT: g\nFINAL_ANSWER: skipped everything' };
  } } };
  let data;
  await withFetch(async (url, opts) => {
    const body = JSON.parse(opts.body);
    if (url.endsWith('/evaluate')) {
      const id = body.subtask_id;
      critics[id] = (critics[id] || 0) + 1;
      return { json: async () => critic(id, critics[id]) };
    }
    return { json: async () => ({ ok: true }) };
  }, async () => {
    const res = await worker.fetch(new Request('https://w/agent', { method: 'POST', body: JSON.stringify({ goal: 'write a report' }) }), env);
    data = await res.json();
  });
  return { data, tries, critics, log };
}

const PASS = { passed: true, score: 1, reason: 'ok' };
const FAIL = { passed: false, score: 0.2, reason: 'too vague' };
const two = [
  { id: '1', description: 'part one', acceptance_criteria: 'c1' },
  { id: '2', description: 'part two', acceptance_criteria: 'c2' },
];

test('a planned task runs and checks every subtask before answering', async () => {
  const { data, tries, critics } = await runPlanned({ subtasks: two, subagent: (s) => 'text ' + s.id, critic: () => PASS });
  assert.deepEqual(tries, { 1: 1, 2: 1 });
  assert.deepEqual(critics, { 1: 1, 2: 1 });
  assert.equal(data.final_answer, 'ASSEMBLED');
  assert.deepEqual(data.task, { complete: true, passed: 2, total: 2 });
  assert.equal(data.model_calls, 7); // agent, planner, 2 sub-agents, 2 Critic, assemble
});

test('a failed subtask is retried with the Critic reason', async () => {
  let brief;
  const { data, tries } = await runPlanned({
    subtasks: two,
    subagent: (s, n, prompt) => { if (s.id === '1' && n === 2) brief = prompt; return 'x'; },
    critic: (id, n) => (id === '1' && n === 1 ? FAIL : PASS),
  });
  assert.equal(tries[1], 2);
  assert.match(brief, /Failed because: too vague/);
  assert.equal(data.task.complete, true);
});

test('out of retries: independent work continues, dependents are skipped, answer says so', async () => {
  const { data, tries } = await runPlanned({
    subtasks: [two[0], { ...two[1], depends_on: [1] }, { id: '3', description: 'part three', acceptance_criteria: 'c3' }],
    subagent: (s) => 'text ' + s.id,
    critic: (id) => (id === '1' ? FAIL : PASS),
  });
  assert.deepEqual(tries, { 1: 3, 3: 1 });
  assert.deepEqual(data.task, { complete: false, passed: 1, total: 3 });
  assert.match(data.final_answer, /沒有全部完成/);
  assert.match(data.final_answer, /part one（試了 3 次仍未通過檢驗：too vague/);
  assert.match(data.final_answer, /part two（需要先完成子任務 1/);
  assert.match(data.final_answer, /text 3/);
  assert.doesNotMatch(data.final_answer, /text 1/);
});

test('a Critic that keeps erroring stops the run without claiming success', async () => {
  const { data, tries, critics } = await runPlanned({ subtasks: two, subagent: () => 'x', critic: () => ({ error: 'down' }) });
  assert.deepEqual(tries, { 1: 1 });
  assert.deepEqual(critics, { 1: 2 });
  assert.equal(data.task.complete, false);
  assert.match(data.final_answer, /Critic）持續出錯/);
  assert.match(data.final_answer, /part two（尚未開始）/);
});

test('the usage limit ends a long run with a partial result', async () => {
  const many = [1, 2, 3, 4, 5].map((n) => ({ id: String(n), description: 'part ' + 'abcde'[n - 1], acceptance_criteria: 'c' }));
  const { data } = await runPlanned({ subtasks: many, subagent: (s) => 'text ' + s.id, critic: () => FAIL });
  assert.ok(data.model_calls <= 25, String(data.model_calls));
  assert.equal(data.task.complete, false);
  assert.match(data.final_answer, /用量上限/);
});

test('an answer that never plans is returned as before', async () => {
  const res = await worker.fetch(new Request('https://w/agent', { method: 'POST', body: JSON.stringify({ goal: 'hi' }) }),
    { AI: { run: async () => ({ response: 'FINAL_ANSWER: hello' }) } });
  const d = await res.json();
  assert.equal(d.final_answer, 'hello');
  assert.equal(d.task, null);
  assert.equal(d.model_calls, 1);
});
