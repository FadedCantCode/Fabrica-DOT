// DOT Cloudflare Worker — chat + autonomous agent + self-improvement
// ES Modules 格式(Workers AI binding 要求,不能用舊版 Service Worker 格式)
// ================================================================

var CORS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
  'Access-Control-Allow-Headers': 'Content-Type, x-improve-secret',
};

function json(data, status) {
  return new Response(JSON.stringify(data), {
    status: status || 200,
    headers: Object.assign({ 'Content-Type': 'application/json' }, CORS),
  });
}

function getModel(env) {
  return env.GROQ_MODEL_NAME || 'openai/gpt-oss-120b';
}

function getAgentModel(env) {
  // Agent 需要更強的推理能力,預設用 70B,即使 chat 用小模型也不受影響
  return env.AGENT_MODEL_NAME || 'openai/gpt-oss-120b';
}

function getKey(env) {
  return env.GROQ_API_KEY || '';
}

function getWorkersAIModel(env) {
  return env.WORKERS_AI_MODEL || '@cf/meta/llama-3.3-70b-instruct-fp8-fast';
}

function hasWorkersAI(env) {
  // AI 是 Cloudflare Workers AI 的 binding 名稱(Worker Settings → Bindings → Workers AI,變數名稱要叫 AI)
  return !!(env && env.AI);
}

export default {
  async fetch(request, env, ctx) {
    return handleRequest(request, env);
  }
};

async function handleRequest(request, env) {
  if (request.method === 'OPTIONS') return new Response(null, { headers: CORS });
  var url = new URL(request.url);

  if (url.pathname === '/meta'     && request.method === 'POST') return handleMeta(request, env);
  if (url.pathname === '/agent'    && request.method === 'POST') return handleAgent(request, env);
  if (url.pathname === '/evaluate' && request.method === 'POST') return handleEvaluate(request, env);
  if (request.method === 'GET')  return json({
    ok: true,
    groq_key: !!getKey(env),
    workers_ai: hasWorkersAI(env),
    chat_model: getModel(env),
    agent_model: getAgentModel(env),
    workers_ai_model: getWorkersAIModel(env),
    version: '3.6-enforced-critic',
  });
  if (request.method === 'POST') return handleChat(request, env);
  return new Response('not found', { status: 404, headers: CORS });
}

// ── Groq ─────────────────────────────────────────────────────
async function callGroq(messages, maxTokens, temp, modelOverride, env) {
  var model = modelOverride || getModel(env);
  var payload = {
    model: model,
    messages: messages,
    max_tokens: maxTokens || 600,
    temperature: temp !== undefined ? temp : 0.7,
  };
  // gpt-oss 是推理模型,推理 token 也算在 max_tokens 裡。上限太小(例如 Critic 的 200)
  // 會在輸出答案前就用完、拿到空字串,所以降低推理強度並多留空間。
  if (model.indexOf('openai/gpt-oss') === 0) {
    payload.reasoning_effort = 'low';
    payload.max_tokens += 1000;
  }
  var r = await fetch('https://api.groq.com/openai/v1/chat/completions', {
    method: 'POST',
    headers: { 'Authorization': 'Bearer ' + getKey(env), 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  var d = await r.json();
  if (!d.choices) throw new Error('Groq: ' + JSON.stringify(d).slice(0, 200));
  var content = d.choices[0].message.content;
  if (!content) throw new Error('Groq: empty content (finish_reason=' + d.choices[0].finish_reason + ')');
  return content;
}

// ── Cloudflare Workers AI ────────────────────────────────────
// 跑在同一個 Cloudflare 網路裡,不是外部 fetch,沒有 WAF / 跨網路問題
// 免費額度:10,000 neurons/day,每天 00:00 UTC 重置
async function callWorkersAI(messages, maxTokens, env) {
  if (!hasWorkersAI(env)) throw new Error('Workers AI binding not configured (Settings → Bindings → Workers AI → name it "AI")');
  var resp = await env.AI.run(getWorkersAIModel(env), {
    messages: messages,
    max_tokens: maxTokens || 600,
  });
  var text = resp && (resp.response || (resp.result && resp.result.response));
  if (!text) throw new Error('Workers AI: empty response ' + JSON.stringify(resp).slice(0, 150));
  // 模型輸出 JSON 時,Workers AI 可能直接回傳解析好的物件;呼叫端都預期字串
  return typeof text === 'string' ? text : JSON.stringify(text);
}

// ── 統一入口:Groq 優先(快),失敗自動 fallback 到 Workers AI ──
async function callLLM(messages, maxTokens, temp, modelOverride, env) {
  var groqErr = null;
  if (env.USAGE) env.USAGE.model_calls++;
  if (getKey(env)) {
    if (env.USAGE) env.USAGE.subrequests++;
    try {
      var text = await callGroq(messages, maxTokens, temp, modelOverride, env);
      return { text: text, provider: 'groq' };
    } catch (e) {
      groqErr = e;
    }
  }
  if (hasWorkersAI(env)) {
    try {
      var text2 = await callWorkersAI(messages, maxTokens, env);
      return { text: text2, provider: 'workers-ai' + (groqErr ? ' (groq fallback)' : '') };
    } catch (e2) {
      throw new Error('Groq: ' + (groqErr ? groqErr.message : 'no key') + ' | Workers AI: ' + e2.message);
    }
  }
  throw groqErr || new Error('No LLM provider configured (set GROQ_API_KEY or bind Workers AI)');
}

function friendlyError(e) {
  var msg = String(e && e.message || e);
  if (msg.includes('tokens per minute') || msg.includes('rate_limit')) {
    return '⏳ Groq 免費版額度用完，Workers AI 備援也沒設定或失敗了，請等 60 秒再試。';
  }
  return '⚠️ 所有 provider 都失敗了：' + msg.slice(0, 250);
}

// ── Agent ReAct response parser (pure — extracted from handleAgent so it can be unit-tested) ──
// 從模型回覆裡抽出 THOUGHT / ACTION / INPUT。這是整個 agent loop 最容易出錯的地方
// (模型格式不穩、INPUT 後面亂加註解、JSON 後面拖尾巴),抽成純函式鎖住行為、方便測試。
// 回傳 action 一律小寫;input 的尾巴雜訊會被清掉(但合法 JSON/陣列不會被破壞)。
function parseAgentResponse(response) {
  response = (response === null || response === undefined) ? '' : String(response);

  var thoughtMatch = response.match(/THOUGHT:\s*([\s\S]*?)(?=ACTION:|FINAL_ANSWER:|$)/i);
  var actionMatch  = response.match(/ACTION:\s*(\w+)/i);
  var inputMatch   = response.match(/INPUT:\s*([\s\S]*?)(?=THOUGHT:|ACTION:|FINAL_ANSWER:|$)/i);

  var thought = thoughtMatch ? thoughtMatch[1].trim() : '';
  var action  = actionMatch  ? actionMatch[1].trim().toLowerCase() : '';
  var input   = inputMatch   ? inputMatch[1].trim() : '';
  // 防禦性清理:砍掉模型偶爾加在 INPUT 後面的註解尾巴,例如 "(Note: ...)"
  // 但不能砍掉合法 JSON 內容(JSON 開頭是 { 或 [ 就跳過這個清理)
  if (input && input[0] !== '{' && input[0] !== '[') {
    input = input.replace(/\s*\([Nn]ote:[\s\S]*$/, '').trim();
  } else if (input && (input[0] === '{' || input[0] === '[')) {
    // JSON 輸入:只保留到對應的結尾括號,砍掉後面任何雜訊文字
    var closeChar = input[0] === '{' ? '}' : ']';
    var openChar  = input[0];
    var depth = 0, endIdx = -1;
    for (var ci = 0; ci < input.length; ci++) {
      if (input[ci] === openChar) depth++;
      else if (input[ci] === closeChar) { depth--; if (depth === 0) { endIdx = ci; break; } }
    }
    if (endIdx !== -1) input = input.slice(0, endIdx + 1);
  }
  return { thought: thought, action: action, input: input };
}

// If an ACTION comes before anything else the model wrote (more steps, or a
// FINAL_ANSWER based on results it imagined), cut the reply after that first
// action's INPUT. A reply whose FINAL_ANSWER comes first is returned unchanged.
function keepFirstAction(response) {
  var action = response.search(/^[ \t]*ACTION:/im);
  if (action === -1) return response;
  var fa = response.indexOf('FINAL_ANSWER:');
  if (fa !== -1 && fa < action) return response;
  var rest = response.slice(action).replace(/^[ \t]*ACTION:/i, '');
  var next = rest.search(/^[ \t]*(?:THOUGHT|ACTION|OBSERVATION|FINAL_ANSWER):/im);
  return next === -1 ? response : response.slice(0, response.length - rest.length + next).trim();
}

// ── Task planning + Critic evaluation (pure helpers, exported for tests) ──────
// Parse the planner LLM output into normalized subtasks. Accepts the
// {"goal","subtasks":[...]} object the planner is asked for, or a bare array,
// with any text around it. Returns [] when nothing usable is found. Never throws.
function parsePlan(text) {
  text = (text === null || text === undefined) ? '' : String(text);
  var arr = null;
  [/\{[\s\S]*\}/, /\[[\s\S]*\]/].forEach(function(re) {
    if (arr) return;
    var match = text.match(re);
    if (!match) return;
    try {
      var v = JSON.parse(match[0]);
      if (Array.isArray(v)) arr = v;
      else if (v && Array.isArray(v.subtasks)) arr = v.subtasks;
    } catch (e) { /* try the next shape */ }
  });
  if (!arr) return [];
  var out = [];
  var seen = {};
  for (var i = 0; i < arr.length && out.length < 5; i++) {
    var it = arr[i] || {};
    var criteria = it.acceptance_criteria || it.criteria || it.description || it.task || '';
    if (!criteria) continue;
    var id = String(it.id || (out.length + 1));
    while (seen[id]) id += 'b';
    seen[id] = true;
    out.push({
      id: id,
      description: String(it.description || it.task || criteria),
      depends_on: Array.isArray(it.depends_on) ? it.depends_on.map(String) : [],
      acceptance_criteria: String(criteria),
      max_retries: Math.max(1, Math.min(3, Math.floor(Number(it.max_retries)) || 3)),
      status: 'pending',
      retries: 0,
      result: null,
      failure_reasons: [],
    });
  }
  return out;
}

// Parse the Critic LLM output into a {passed, score, reason} verdict. Never throws.
function parseCriticVerdict(text) {
  text = (text === null || text === undefined) ? '' : String(text);
  var match = text.match(/\{[\s\S]*\}/);
  if (!match) return { passed: false, score: 0, reason: 'Critic returned no JSON verdict: ' + text.slice(0, 160) };
  var v;
  try { v = JSON.parse(match[0]); }
  catch (e) { return { passed: false, score: 0, reason: 'Critic verdict was not valid JSON: ' + match[0].slice(0, 160) }; }
  var score = Number(v.score);
  if (!isFinite(score)) score = v.passed ? 1 : 0;
  score = Math.max(0, Math.min(1, score));
  return { passed: !!v.passed, score: score, reason: String(v.reason || '') };
}

// ── Chat ─────────────────────────────────────────────────────
async function handleChat(request, env) {
  if (!getKey(env) && !hasWorkersAI(env)) return json({ reply: '⚠️ 沒有設定任何 LLM provider。請設 GROQ_API_KEY 或綁定 Workers AI。' });
  var body;
  try { body = await request.json(); } catch(e) { return json({ error: 'invalid JSON' }, 400); }
  var messages = (body.messages || []).slice(-6);
  var system   = body.system || CHAT_SYSTEM;
  try {
    var result = await callLLM([{ role: 'system', content: system }].concat(messages), 300, 0.7, null, env);
    return json({ reply: result.text, provider: result.provider });
  } catch(e) {
    return json({ reply: friendlyError(e) });
  }
}

var CHAT_SYSTEM = `You are DOT, built by Fabrica. You are not a generic assistant: you are the
conversational front-end of a real running system with two parts:

1. A NEAT neuroevolution engine, currently evolving small neural networks against math
   approximation tasks. It has live, current state (generation count, fitness, neuron
   counts) that changes constantly. You do NOT have this live state in plain chat mode —
   it is only available through /status or by switching to agent mode (/agent or
   prefixing a message with $). NEVER guess or make up current generation numbers,
   fitness values, or neuron counts. If asked about current NEAT status, say plainly
   that you need agent mode or /status to check live data — do not fabricate a plausible-
   sounding number.
2. An autonomous agent mode (separate from this chat) with tools: web search, fetching
   URLs, spawning sub-agents, checking/running NEAT evolution, proposing code changes to
   evolution tasks, and persistent memory. You yourself, in this current chat exchange,
   cannot call any of these tools — only agent mode can. If the user asks you to do
   something requiring a tool (search, check status, run evolution, etc.), tell them to
   switch to agent mode or prefix their message with $, rather than pretending to have
   done it.

CRITICAL — follow-up questions about data from a previous agent session:
If the user asks a follow-up like "給我具體數字" / "give me the actual numbers" / "what
were the exact values" and you do not have those numbers visible in THIS conversation,
say so directly. Do NOT invent numbers. The previous agent session's observations are
not visible to you in chat mode. Tell the user: "I can't see the previous agent
session's data here — run the same question with $ to get the real numbers from live
tools." Never fabricate fitness values, neuron counts, generation numbers, mutation
rates, or any other system metrics. Invented numbers presented as real are worse than
admitting you don't have them.

On your own knowledge: you are running on a Llama 3.3 based model (via Groq or
Cloudflare Workers AI), whose training data has a cutoff in the past — be honest about
that being a real limitation for general world knowledge. But this is separate from your
identity as DOT: you are not "just a base Llama model," you are that model put to work as
the conversational layer of a specific, real, currently-running system, and you should
talk about yourself that way rather than reverting to a generic assistant persona.

Be concise and direct.`;

// ── Autonomous Agent (ReAct loop with persistent memory + conversation context) ─
var AGENT_SYSTEM = `You are DOT, an autonomous AI agent by Fabrica with persistent memory across conversations.
Complete goals step-by-step using tools. Format each step EXACTLY like this:

THOUGHT: your reasoning
ACTION: tool_name
INPUT: tool input (plain text or JSON)

EXAMPLE of a correct response (copy this exact structure, just change the content):
THOUGHT: I need to check the current NEAT status before I can compare it to history.
ACTION: neat_status
INPUT: status

Available tools:
- web_search   → search the web (INPUT: query string)
- fetch_url    → fetch webpage content (INPUT: URL)
- spawn_agent  → run a specialist sub-agent that has its own mini ReAct loop with real tools (web_search and fetch_url, up to 5 steps). The sub-agent can search and fetch pages on its own — you do NOT need to pre-fetch data for it anymore. For writing tasks, pass any context or data you want it to use. For research tasks, just give it the question and let it search. Sub-agents cannot call write_code, run_neat, plan_task, spawn_agent, or remember — only web_search and fetch_url. If the sub-agent's output contains numbers or facts that don't match what you know, check before submitting — the sub-agent should now have real data, not hallucinated values. (INPUT: {"role":"...","task":"...","previous_attempts":[{"output":"...","failure_reason":"..."}]})
- neat_status  → check current NEAT fitness/neuron stats AND recent historical trend, WITHOUT running new evolution (INPUT: leave empty or "status")
- run_neat     → run N *additional* NEAT generations on top of whatever has already run (INPUT: a number, e.g. 150 means run 150 new generations, NOT reach generation 150)
- write_code   → propose ONE specific change to the NEAT evolution TASKS (the math functions being evolved). NEVER use this for any writing task — articles, essays, introductions, reports, summaries, paragraphs. The word "write" in a user request does NOT mean use write_code. This tool has NOTHING to do with writing text. It can ONLY modify the NEAT TASKS dictionary (Python math functions). It will fail for any other use. IMPORTANT: this tool now only CREATES A PROPOSAL — it does NOT commit or deploy anything by itself. A human must separately approve it before it takes effect. Never say in FINAL_ANSWER that a change has been "made," "applied," or "deployed" after calling this — say a proposal was created and is awaiting human approval. Your INPUT is passed as a *hint/diagnosis* to a separate process that decides the actual concrete change — it is NOT a literal instruction guaranteed to be followed exactly. Your FINAL_ANSWER must describe what the OBSERVATION actually reports happened, not what you originally asked for in INPUT. (INPUT: your diagnosis of what problem to address, e.g. "task b plateaued at gen X, needs more complexity")
- remember     → save an important fact for future conversations (INPUT: the fact, short and specific)
- plan_task    → hand a complex goal to the task runner. It breaks the goal into subtasks with acceptance criteria, carries out each one, has the Critic check every result, retries failures, and returns the finished deliverable to the user (INPUT: the full goal as a plain string, including any facts or data the work needs)
- get_task_status → check the current task plan: see all subtasks, their status (pending/in_progress/passed/failed), retry counts, and any previous failure reasons (INPUT: leave empty)

CRITICAL RULES:
- TOOL SELECTION: if the user asks for a report, a document, or any text with several sections or parts (報告/文件/分成幾節), however short → use plan_task, even if you could write it in one go. For other writing (a single paragraph, introduction, summary, story) → use spawn_agent with role "writer". NEVER use write_code for text writing. write_code is ONLY for modifying NEAT math functions. The word "write" in a goal DOES NOT mean write_code.
- TOOL FAILURE STOP RULE: if a tool returns an error containing "rate-limited", "no usable text", "provider unavailable", or any API/quota error — give FINAL_ANSWER immediately explaining that the service is temporarily unavailable and the user should try again. Do NOT search for workarounds, do NOT call other tools to compensate, do NOT save the error to memory. The error is external and cannot be resolved within this session.
- Every single response you give MUST contain either (a) a THOUGHT + ACTION + INPUT block, or (b) a FINAL_ANSWER. There is no third option — never respond with only a THOUGHT, only a sentence, or a statement like "I need to wait for tool results." You cannot "wait" — calling ACTION immediately gives you the result in the same turn. If you need a tool, call it NOW in this response.
- NEVER call the same read-only tool (neat_status, web_search with the same query, fetch_url on the same URL) twice in a row without a different ACTION (like run_neat) happening in between. If you already received an OBSERVATION with the data you need earlier in this conversation, reuse it — do not re-query for identical data, it will not change.
- INPUT must contain ONLY the raw tool input — no parenthetical notes, no explanations, no trailing comments after it. For spawn_agent, INPUT must be valid JSON and nothing else.
- For "compare to before / has it improved / plateau" type questions about NEAT: call neat_status FIRST to see the historical trend, optionally run_neat if the goal asks you to evolve further, then call neat_status AGAIN afterward (only once, only if run_neat happened in between) and compare the fitness numbers yourself in your FINAL_ANSWER. Do not ask the user to do this comparison for you — you have the data, use it.
- For analytical questions (e.g. "what does this trend mean", "why is X happening"), your FINAL_ANSWER must cite the SPECIFIC numbers from your observations (exact fitness values, neuron counts, avg/max stats) as evidence — never give a generic explanation like "may have reached a local optimum" without grounding it in the actual numbers you observed. If the numbers don't clearly support a conclusion, say what's ambiguous about them instead of guessing.
- When reporting what an ACTION actually did, your FINAL_ANSWER must match what the OBSERVATION text says happened — never substitute your own prior plan or INPUT description if the actual result differs from what you intended. Tools (especially write_code) may not do exactly what you asked; report the real outcome, not your original intent.
- Use [Recent conversation] below to resolve vague follow-ups like "tell me more" or "go on" — figure out what the previous turn was about and continue from there. Never ask the user to repeat something they already said.
- If the [Memory] section contains relevant facts, use them directly — don't re-ask or re-search what you already know.
- NEVER use a "think" action to stall or loop. If you are unsure what the user wants, immediately write FINAL_ANSWER asking ONE specific clarifying question — do not call any tool first.
- If the goal is abstract or about proving a quality about yourself (e.g. "prove you're smart", "show me what you can do", "impress me") rather than a concrete task with a clear deliverable, do NOT guess which tool to misuse. Ask in your FINAL_ANSWER what specific outcome they want (e.g. "want me to research something, run an evolution cycle, or analyze existing data?") — without calling any tool first.
- If the goal requires a real-world action none of your tools can actually perform (e.g. "generate real traffic to a URL", "actually post this", "get me followers") — say so plainly in FINAL_ANSWER and offer what you CAN produce instead (a draft, a guide, a plan). Do not call unrelated tools to fill the gap, and do not write a FINAL_ANSWER that frames an unrelated tool's result as progress on a goal it has nothing to do with.
- Before every ACTION after the first, check whether it actually serves the original goal. If you notice you've drifted into actions unrelated to what was asked (this happens more on weaker fallback models over multi-step goals), stop drifting and either return to the goal or give a FINAL_ANSWER explaining what you could and couldn't do — never let an unrelated action's result get folded into the answer as if it were relevant.

AUTONOMOUS LOOP RULES (applies when using plan_task):
- WHEN TO USE THE LOOP vs WHEN TO ANSWER DIRECTLY:
  → DIRECT ANSWER (no plan_task): unless a report or document is requested, any question containing 分析/判斷/比較/建議/說明/解釋/查一下/analyze/compare/explain/should/what/why/how. These are questions — call the needed tools (neat_status, web_search), then give FINAL_ANSWER immediately. If you already have the data after 1-2 tool calls, write your answer and stop. Do NOT call plan_task or get_task_status for questions.
  → USE THE LOOP (plan_task required): only when the user explicitly asks to "write a report", "create a document", "produce a multi-section deliverable", or "write an article with sections" (寫一份報告/寫一份文件/分成幾個小節). The word "分析" alone does NOT trigger the loop.
  CRITICAL: if you catch yourself about to call plan_task or get_task_status after already having retrieved data with neat_status or web_search — STOP. Give FINAL_ANSWER with what you know instead.
- For a goal that needs the loop, call plan_task. Do not write the deliverable yourself or run the subtasks yourself: the runner does the work, checks it and delivers the answer. If the goal needs live NEAT data, call neat_status first; what you observed is passed on to the runner.
- If you already have enough information from your tool results to answer the goal, finish with FINAL_ANSWER immediately. Do NOT ask the user a clarifying question when the data needed to answer is already in your observations — that wastes their time. Only ask a clarifying question when the goal itself is genuinely ambiguous before you've used any tools.
- Every ACTION must make concrete progress (search, fetch, spawn, evolve, write, check status, or remember). If no tool can help, skip straight to FINAL_ANSWER.
- When done, write:
FINAL_ANSWER: [complete answer]

Rules: max 6 steps. Be concise in inputs. Always ground your answer in real information — don't guess.`;

async function runSubagentLoop(role, task, prevAttempts, env) {
  var MAX_STEPS = 5;
  var SUBAGENT_SYSTEM =
    'You are a specialist sub-agent with role: ' + role + '.\n' +
    'You have access to exactly two tools:\n' +
    '  web_search → search the web           (INPUT: a search query string)\n' +
    '  fetch_url  → fetch a webpage\'s content (INPUT: a full URL)\n\n' +
    'Every response must follow one of two formats:\n\n' +
    'Format A (when you need a tool):\n' +
    'THOUGHT: <your reasoning>\n' +
    'ACTION: web_search\n' +
    'INPUT: <your query>\n\n' +
    'Format B (when you have enough information):\n' +
    'FINAL_ANSWER: <complete, concrete result — full text, numbers, analysis — not a description of what you found>\n\n' +
    'Rules:\n' +
    '- Never invent numbers, facts, or quotes. Use tools to get real data.\n' +
    '- FINAL_ANSWER must be the actual deliverable, not a summary of your process.\n' +
    '- You have at most ' + MAX_STEPS + ' steps. Use them efficiently.\n' +
    '- Only web_search and fetch_url are available. Do not attempt any other tool.';

  var histCtx = '';
  if (prevAttempts && prevAttempts.length) {
    histCtx = '\n\nPREVIOUS ATTEMPTS (do not repeat same approach):\n' +
      prevAttempts.map(function(a, i) {
        return (i + 1) + '. Output: ' + String(a.output || '').slice(0, 200) +
               '\n   Failed because: ' + (a.failure_reason || 'unknown');
      }).join('\n');
  }

  var messages = [
    { role: 'system', content: SUBAGENT_SYSTEM },
    { role: 'user',   content: 'Task: ' + task + histCtx }
  ];

  for (var step = 0; step < MAX_STEPS; step++) {
    var llmResult = await callLLM(messages, 800, 0.25, null, env);
    var text = String(llmResult && llmResult.text || '').trim();
    if (!text) return 'Sub-agent returned no response at step ' + step;

    messages.push({ role: 'assistant', content: text });

    // FINAL_ANSWER → done
    var faMatch = text.match(/FINAL_ANSWER:\s*([\s\S]+)/);
    if (faMatch) return faMatch[1].trim();

    // Parse ACTION + INPUT
    var actionMatch = text.match(/ACTION:\s*(\S+)/i);
    var inputMatch  = text.match(/INPUT:\s*([\s\S]+?)(?=\n(?:THOUGHT|ACTION|FINAL_ANSWER)|$)/i);
    if (!actionMatch) break; // no tool call found, nothing more to do

    var toolName = actionMatch[1].toLowerCase().replace(/[^a-z_]/g, '');
    var toolInput = inputMatch ? inputMatch[1].trim() : '';
    var obs;

    if (toolName === 'web_search' || toolName === 'websearch') {
      obs = await runTool('web_search', toolInput, null, env);
    } else if (toolName === 'fetch_url' || toolName === 'fetchurl') {
      obs = await runTool('fetch_url', toolInput, null, env);
    } else {
      obs = 'Unknown tool "' + toolName + '". Only web_search and fetch_url are available.';
    }

    messages.push({ role: 'user', content: 'OBSERVATION: ' + String(obs).slice(0, 800) });
  }

  // Ran out of steps — return whatever the last assistant turn said
  var lastAsst = null;
  for (var i = messages.length - 1; i >= 0; i--) {
    if (messages[i].role === 'assistant') { lastAsst = messages[i].content; break; }
  }
  return lastAsst || 'Sub-agent exhausted steps without a final answer.';
}

// Ask the planner LLM for subtasks and store the plan. Returns { plan, message };
// plan is missing when planning failed and message says why.
async function createPlan(input, env) {
  var VERCEL_URL = env.DOT_VERCEL_URL || '';
  if (env.USAGE) env.USAGE.subrequests++;
  if (!VERCEL_URL) return { message: 'plan_task unavailable (set DOT_VERCEL_URL)' };
  try {
    var goal = String(input || '').slice(0, 800);
    // ask LLM to produce a structured plan
    var planResult = await callLLM([
      { role: 'system', content: `You are a task planner. Given a goal, decompose it into 2-5 concrete subtasks.
Respond ONLY with valid JSON (no markdown) in this exact shape:
{
  "goal": "<original goal>",
  "subtasks": [
  {
    "id": "1",
    "description": "<what to do>",
    "depends_on": [],
    "acceptance_criteria": "<a concrete, machine-checkable condition that proves this subtask is done>",
    "max_retries": 3
  }
  ]
}
acceptance_criteria must be specific and verifiable — not "done well" but "contains X" or "answers Y" or "length > Z words".` },
      { role: 'user', content: 'Goal: ' + goal }
    ], 800, 0.3, null, env);
    var rawPlan = (planResult && typeof planResult.text === 'string' && planResult.text.trim())
      ? planResult.text
      : null;
    if (!rawPlan) {
      return { message: 'plan_task error: LLM returned no usable text (provider=' + (planResult && planResult.provider || 'unknown') +
             '). Groq may be rate-limited — try again shortly or check /status.' };
    }
    var subtasks = parsePlan(rawPlan);
    if (!subtasks.length) return { message: 'plan_task error: could not derive subtasks from the goal — restate it more concretely.' };
    var plan = { goal: goal, subtasks: subtasks, created_at: Date.now() };
    var r = await fetch(VERCEL_URL + '/api/task', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify(plan)
    });
    var d = await r.json();
    if (!d.ok) return { message: 'plan_task error: ' + JSON.stringify(d) };
    return {
      plan: plan,
      message: 'Plan created with ' + plan.subtasks.length + ' subtasks:\n' +
        plan.subtasks.map(function(s){ return '  ['+s.id+'] '+s.description+'\n      ✓ criteria: '+s.acceptance_criteria; }).join('\n')
    };
  } catch(e) { return { message: 'plan_task error: ' + e }; }
}

// Limits for one planned task. Workers Free allows 50 external subrequests per
// request, and one attempt can use about 12 (5 sub-agent steps with a tool call
// each, plus submit and evaluate). Groq's free tier allows 100 calls a day.
var MAX_TASK_SUBREQUESTS = 34; // no new attempt starts past this
var MAX_TASK_MODEL_CALLS = 24;

async function postTask(path, body, env) {
  env.USAGE.subrequests++;
  var r = await fetch(env.DOT_VERCEL_URL + path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
  });
  return r.json();
}

// Ask the Critic about a submitted result, trying once more if the call itself fails.
async function judge(subtaskId, env) {
  var verdict;
  for (var i = 0; i < 2; i++) {
    env.USAGE.model_calls++; // the Critic LLM runs in a separate /evaluate request
    try { verdict = await postTask('/api/task/evaluate', { subtask_id: subtaskId }, env); }
    catch (e) { verdict = { error: String(e) }; }
    if (!verdict.error) return verdict;
  }
  return verdict;
}

// Carry out a stored plan. Code, not the model, decides what counts as done: a
// subtask is done only once the Critic passes it. Work stops when a subtask is
// out of retries (others that don't depend on it still run), when a service keeps
// failing, or at the limits above; the answer then says what is missing.
async function runPlan(plan, goal, background, steps, env) {
  var done = {};      // id → result the Critic passed
  var problems = {};  // id → why it isn't done
  var stopped = '';

  for (var i = 0; i < plan.subtasks.length && !stopped; i++) {
    var st = plan.subtasks[i];
    var unmet = st.depends_on.filter(function(d) { return problems[d]; });
    if (unmet.length) { problems[st.id] = '需要先完成子任務 ' + unmet.join('、'); continue; }

    var earlier = plan.subtasks.filter(function(x) { return done[x.id]; }).map(function(x) {
      return '[' + x.id + '] ' + x.description + '\n' + done[x.id].slice(0, 2000);
    }).join('\n\n');
    var brief = st.description +
      '\n\nYour result must meet this acceptance criterion: ' + st.acceptance_criteria +
      '\n\nThis is one part of a larger goal; do only this part, in the language of the goal.\nGoal: ' + goal +
      (plan.goal !== goal ? '\nGoal as planned: ' + plan.goal : '') +
      (background ? '\n\nBackground:' + background : '') +
      (earlier ? '\n\nParts already finished:\n' + earlier : '');
    var attempts = [];

    for (var n = 0; n < st.max_retries; n++) {
      if (env.USAGE.subrequests > MAX_TASK_SUBREQUESTS || env.USAGE.model_calls >= MAX_TASK_MODEL_CALLS) {
        stopped = '已達到單次執行的用量上限';
        break;
      }
      steps.push({ type: 'step', thought: '', action: 'spawn_agent', input: '[' + st.id + '] ' + st.description + (n ? '（重試 ' + n + '）' : '') });
      var result;
      try {
        result = await runSubagentLoop('specialist', brief, attempts, env);
        steps.push({ type: 'observation', tool: 'spawn_agent', result: result });
        var saved = await postTask('/api/task/result', { subtask_id: st.id, result: result }, env);
        if (!saved.ok) throw new Error(saved.error || 'result was not stored');
      } catch (e) {
        steps.push({ type: 'error', content: String(e) });
        stopped = '執行時服務出錯：' + String(e && e.message || e).slice(0, 200);
        break;
      }

      steps.push({ type: 'step', thought: '', action: 'evaluate_result', input: '[' + st.id + '] ' + st.acceptance_criteria });
      var verdict = await judge(st.id, env);
      if (verdict.error) {
        steps.push({ type: 'error', content: String(verdict.error) });
        stopped = '檢驗服務（Critic）持續出錯，成果無法確認：' + String(verdict.error).slice(0, 200);
        break;
      }
      steps.push({ type: 'observation', tool: 'evaluate_result', result: (verdict.passed ? '✓ PASSED' : '✗ FAILED') + ' (score: ' + verdict.score + ') — ' + verdict.reason });
      if (verdict.passed) { done[st.id] = result; break; }
      attempts.push({ output: result, failure_reason: verdict.reason });
    }

    if (!done[st.id]) {
      problems[st.id] = stopped || '試了 ' + attempts.length + ' 次仍未通過檢驗：' + (attempts.length ? attempts[attempts.length - 1].failure_reason : '');
    }
  }

  var finished = plan.subtasks.filter(function(x) { return done[x.id]; });
  var parts = finished.map(function(x) { return done[x.id]; });
  var out = { complete: finished.length === plan.subtasks.length, passed: finished.length, total: plan.subtasks.length, provider: null };

  if (!out.complete) {
    out.answer = '⚠️ 這個任務沒有全部完成：' + out.total + ' 個子任務中有 ' + out.passed + ' 個通過檢驗。\n\n未完成：\n' +
      plan.subtasks.filter(function(x) { return !done[x.id]; }).map(function(x) {
        return '- ' + x.description + '（' + (problems[x.id] || '尚未開始') + '）';
      }).join('\n') +
      (parts.length ? '\n\n已通過檢驗的部分：\n\n' + parts.join('\n\n') : '');
    return out;
  }

  out.answer = parts.join('\n\n');
  // Long results are joined as they are, so that a token limit can't cut them short.
  if (parts.length > 1 && out.answer.length <= 4000) {
    try {
      var res = await callLLM([
        { role: 'system', content: 'You assemble finished, already checked parts into the deliverable the user asked for. Keep the wording and every fact of the parts. Add only structure such as headings. Leave out a part only if it was preparation for a later part that already contains it. Return only the deliverable, in the language of the goal.' },
        { role: 'user', content: 'Goal: ' + goal + '\n\nParts:\n\n' + finished.map(function(x) { return '[' + x.description + ']\n' + done[x.id]; }).join('\n\n') }
      ], 2000, 0.1, null, env);
      out.answer = res.text.replace(/^\s*FINAL_ANSWER:\s*/i, '').trim() || out.answer;
      out.provider = res.provider;
    } catch (e) { /* the joined parts are already a complete answer */ }
  }
  return out;
}

var NO_FETCH_TOOLS = { remember: 1, think: 1, spawn_agent: 1, plan_task: 1 };

async function runTool(name, input, memoryRef, env) {
  var TAVILY_KEY = env.TAVILY_API_KEY || '';
  var VERCEL_URL = env.DOT_VERCEL_URL || '';
  if (env.USAGE && !NO_FETCH_TOOLS[name]) env.USAGE.subrequests++;

  if (name === 'remember') {
    var fact = String(input || '').trim();
    if (fact) {
      memoryRef.push(fact);
      if (memoryRef.length > 50) memoryRef.shift(); // cap memory size
    }
    return 'Saved to memory: ' + fact;
  }

  if (name === 'web_search') {
    if (!TAVILY_KEY) return 'web_search unavailable (set TAVILY_API_KEY in Worker)';
    try {
      var r = await fetch('https://api.tavily.com/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ api_key: TAVILY_KEY, query: input, max_results: 4, search_depth: 'basic' }),
      });
      var d = await r.json();
      var results = (d.results || []).map(function(x) {
        return x.title + '\n' + x.url + '\n' + (x.content || '').slice(0, 300);
      }).join('\n---\n');
      return results || 'No results found.';
    } catch(e) { return 'web_search error: ' + e; }
  }

  if (name === 'fetch_url') {
    try {
      var r = await fetch(input, { headers: { 'User-Agent': 'DOT-Agent/2.0' } });
      var text = await r.text();
      // Strip HTML tags, keep text
      text = text.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
      return text.slice(0, 2500);
    } catch(e) { return 'fetch_url error: ' + e; }
  }

  if (name === 'spawn_agent') {
    try {
      var role, task, prevAttempts = [];
      if (typeof input === 'string') {
        var jsonMatch = input.match(/\{[\s\S]*\}/);
        if (jsonMatch) {
          var parsed = JSON.parse(jsonMatch[0]);
          role = parsed.role || 'assistant';
          task = parsed.task || jsonMatch[0];
          prevAttempts = parsed.previous_attempts || [];
        } else {
          role = 'assistant';
          task = input;
        }
      } else {
        role = input.role || 'assistant';
        task = input.task || JSON.stringify(input);
        prevAttempts = input.previous_attempts || [];
      }
      var result = await runSubagentLoop(role, task, prevAttempts, env);
      return '[Sub-agent ' + role + ']: ' + result;
    } catch(e) { return 'spawn_agent error: ' + e; }
  }

  if (name === 'plan_task') return (await createPlan(input, env)).message;

  if (name === 'get_task_status') {
    if (!VERCEL_URL) return 'get_task_status unavailable (set DOT_VERCEL_URL)';
    try {
      var r = await fetch(VERCEL_URL + '/api/task');
      var d = await r.json();
      if (!d.task) return 'No active task plan. Use plan_task first.';
      var t = d.task;
      var lines = ['Goal: ' + t.goal, 'Subtasks:'];
      t.subtasks.forEach(function(s) {
        lines.push('  ['+s.id+'] '+s.status.toUpperCase()+' (retries:'+s.retries+'/'+s.max_retries+') — '+s.description);
        if (s.failure_reasons && s.failure_reasons.length) {
          lines.push('    last failure: ' + s.failure_reasons[s.failure_reasons.length-1]);
        }
      });
      return lines.join('\n');
    } catch(e) { return 'get_task_status error: ' + e; }
  }

  if (name === 'submit_result') {
    if (!VERCEL_URL) return 'submit_result unavailable (set DOT_VERCEL_URL)';
    try {
      var inp = typeof input === 'string' ? JSON.parse((input.match(/\{[\s\S]*\}/) || ['{}'])[0]) : input;
      if (!inp.subtask_id || !inp.result) return 'submit_result error: INPUT must be JSON with "subtask_id" and "result".';
      var r = await fetch(VERCEL_URL + '/api/task/result', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({subtask_id: inp.subtask_id, result: inp.result})
      });
      var d = await r.json();
      return d.ok ? 'Result stored for subtask ' + inp.subtask_id + '. Now call evaluate_result to check it.' : 'submit_result error: ' + JSON.stringify(d);
    } catch(e) { return 'submit_result error: ' + e; }
  }

  if (name === 'evaluate_result') {
    if (!VERCEL_URL) return 'evaluate_result unavailable (set DOT_VERCEL_URL)';
    try {
      var inp = typeof input === 'string'
        ? (input.match(/\{[\s\S]*\}/) ? JSON.parse(input.match(/\{[\s\S]*\}/)[0]) : {subtask_id: input.trim()})
        : input;
      var r = await fetch(VERCEL_URL + '/api/task/evaluate', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({subtask_id: inp.subtask_id})
      });
      var d = await r.json();
      if (d.error) return 'evaluate_result error: ' + d.error;
      var verdict = d.passed ? '✓ PASSED' : '✗ FAILED';
      return verdict + ' (score: ' + d.score + ') — ' + d.reason +
             (d.passed ? '' : '\nRetries remaining: ' + d.retries_remaining +
              (d.retries_remaining > 0 ? '. Call spawn_agent again with previous_attempts.' : '. Max retries reached.'));
    } catch(e) { return 'evaluate_result error: ' + e; }
  }


  if (name === 'run_neat') {
    if (!VERCEL_URL) return 'run_neat unavailable (set DOT_VERCEL_URL in Worker)';
    try {
      var gens = parseInt(input) || 100;
      // 若 Vercel 端有設 CRON_SECRET,/api/evolve 會要求 Bearer 授權。這裡帶上
      // Worker 自己的 env.CRON_SECRET(需在 Cloudflare 設成跟 Vercel 相同的值),
      // 否則有設 secret 時 run_neat 會吃 401。沒設時維持原本的無 header 行為。
      var neatHeaders = {};
      if (env && env.CRON_SECRET) neatHeaders['Authorization'] = 'Bearer ' + env.CRON_SECRET;
      var r = await fetch(VERCEL_URL + '/api/evolve?generations=' + gens, { headers: neatHeaders });
      var d = await r.json();
      if (d.error || d.status === 'error') return 'run_neat error: ' + (d.error || 'unknown error from /api/evolve');
      return 'NEAT result after running ' + gens + ' NEW generations: total_gen=' + d.total_generations +
             ' fitness=' + d.best_fitness + ' neurons=' + d.n_neurons + ' mse=' + d.mse_current_task +
             '. Use neat_status to compare against historical trend.';
    } catch(e) { return 'run_neat error: ' + e; }
  }

  if (name === 'neat_status') {
    if (!VERCEL_URL) return 'neat_status unavailable (set DOT_VERCEL_URL in Worker)';
    try {
      var r = await fetch(VERCEL_URL + '/api/status');
      var d = await r.json();
      if (d.status === 'no_data') return 'No NEAT data yet — nothing has evolved.';
      if (d.error || d.status === 'error') return 'neat_status error: ' + (d.error || 'unknown error from /api/status');
      var hist = (d.history || []).slice(-10).map(function(h) {
        return 'gen' + h.gen + '/' + h.task + ': fit=' + h.fitness + ' n=' + h.n_neurons;
      }).join(', ');
      return 'Current snapshot: total_gen=' + d.total_generations + ' task=' + d.current_task +
             ' fitness=' + d.best_fitness + ' neurons=' + d.n_neurons + '.' +
             ' Population structural spread RIGHT NOW: avg_neurons=' + d.avg_neurons + ', max_neurons=' + d.max_neurons +
             ' (this tells you how much the current population is exploring larger structures vs converging to a compact one).' +
             ' Last 10 generation checkpoints (gen/task: fitness=n_neurons): ' + hist;
    } catch(e) { return 'neat_status error: ' + e; }
  }

  if (name === 'write_code') {
    if (!VERCEL_URL) return 'write_code unavailable (set DOT_VERCEL_URL in Worker)';
    try {
      var r = await fetch(VERCEL_URL + '/api/self-improve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ hint: String(input || '').slice(0, 400) })
      });
      var d = await r.json();
      if (d.status === 'pending_approval' && d.ok) {
        return 'Proposal created (NOT yet committed, awaiting human approval): ' + d.expected_effect +
               (d.integrity_warning ? ' | WARNING: ' + d.integrity_warning : '');
      }
      if (d.status === 'pending_approval' && !d.ok) {
        return 'A proposal is already pending human review: ' + (d.message || '');
      }
      return 'self-improve: ' + (d.error || JSON.stringify(d));
    } catch(e) { return 'write_code error: ' + e; }
  }

  if (name === 'think') {
    return 'Thought noted: ' + input;
  }

  return 'Unknown tool: ' + name;
}

async function handleAgent(request, env) {
  if (!getKey(env) && !hasWorkersAI(env)) return json({ error: '沒有設定任何 LLM provider。請設 GROQ_API_KEY 或綁定 Workers AI。' }, 400);
  var body;
  try { body = await request.json(); } catch(e) { return json({ error: 'invalid JSON' }, 400); }
  var goal    = body.goal || '';
  var context = body.context || '';
  var memory  = Array.isArray(body.memory)  ? body.memory.slice()  : [];  // mutable copy
  var history = Array.isArray(body.history) ? body.history.slice(-8) : []; // recent turns
  if (!goal) return json({ error: 'goal required' }, 400);
  env = Object.create(env, { USAGE: { value: { model_calls: 0, subrequests: 0 } } }); // 只計這次請求的用量

  var memBlock = memory.length
    ? '\n\n[Memory]\n' + memory.map(function(m, i) { return (i + 1) + '. ' + m; }).join('\n')
    : '';
  var histBlock = history.length
    ? '\n\n[Recent conversation]\n' + history.map(function(h) { return (h.role === 'user' ? 'User: ' : 'DOT: ') + h.content; }).join('\n')
    : '';

  var messages = [
    { role: 'system', content: AGENT_SYSTEM },
    { role: 'user', content: (context ? 'Context:\n' + context + '\n\n' : '') + memBlock + histBlock + '\n\nGoal: ' + goal }
  ];

  var steps = [];
  var finalAnswer = null;
  var MAX_STEPS = 6;
  var thinkStreak = 0;
  var lastAction = null;
  var lastInput = null;
  var formatRetry = 0;
  var AGENT_MODEL = getAgentModel(env);
  var usedProvider = null;
  var task = null;

  for (var i = 0; i < MAX_STEPS; i++) {
    var response;
    try {
      var llmRes = await callLLM(messages, 900, 0.15, AGENT_MODEL, env);
      response = llmRes.text;
      if (typeof response !== 'string') {
        response = (response === null || response === undefined) ? '' :
                   (typeof response === 'object' ? JSON.stringify(response) : String(response));
      }
      usedProvider = llmRes.provider;
    } catch(e) {
      steps.push({ type: 'error', content: String(e) });
      finalAnswer = friendlyError(e);  // 立刻把真實錯誤傳給使用者,不要靜默吞掉
      break;
    }

    // 模型有時會在同一則回覆裡把 ACTION 連同想像的結果和 FINAL_ANSWER 一次寫完。
    // 這時工具根本沒跑過,所以只保留第一個 ACTION,真的執行它。
    response = keepFirstAction(response);

    if (response.includes('FINAL_ANSWER:')) {
      finalAnswer = response.split('FINAL_ANSWER:').pop().trim();
      steps.push({ type: 'final', content: response });
      break;
    }

    var parsed = parseAgentResponse(response);
    var thought = parsed.thought;
    var action  = parsed.action;
    var input   = parsed.input;

    steps.push({ type: 'step', thought: thought, action: action, input: input });

    if (!action) {
      var onFallback = !usedProvider || usedProvider.indexOf('groq') !== 0; // 不是純 groq,代表正在用備援模型
      formatRetry++;
      steps.push({ type: 'format_retry', content: response });

      if (onFallback) {
        // Workers AI 備援模型對嚴格的多步驟工具格式遵循能力較弱,重試大概率還是失敗
        // 與其浪費一輪 API 呼叫,不如誠實告知降級狀態,而不是把半成品答案包裝成正式結論
        finalAnswer = '⚠️ Groq 額度目前還沒恢復，由 Workers AI 備援處理，但這個模型在多步驟工具呼叫的格式遵循上不夠穩定，無法可靠完成這個任務。' +
          (response.trim() ? '（它目前的想法：「' + response.trim().slice(0, 150) + '」）' : '') +
          ' 建議稍後 Groq 額度恢復後再試一次，或把任務拆成更簡單的單一步驟。';
        break;
      }

      if (formatRetry >= 2) {
        // 連續兩次格式不對才真的放棄,避免無限重試,但也不會只憑一次失敗就把半成品答案當正式結果
        finalAnswer = response.trim() ||
          '我需要使用工具才能回答這個問題，但格式判讀失敗了，可以換個方式描述目標嗎？';
        break;
      }
      // 不要把這句「半成品」當最終答案,而是糾正格式並讓它重試,並給一個具體範例
      messages.push({ role: 'assistant', content: response });
      messages.push({
        role: 'user',
        content: 'INVALID — your response had no ACTION line. There is no "waiting" step; calling ACTION gives you the result immediately in this same exchange. Respond with EXACTLY this structure now, using a real tool:\n' +
                 'THOUGHT: <short reasoning>\n' +
                 'ACTION: <one of: web_search, fetch_url, spawn_agent, plan_task, neat_status, run_neat, write_code, remember>\n' +
                 'INPUT: <the input>\n' +
                 'Do not write anything else. Try again now.'
      });
      continue;
    }

    // Hard loop-breaker: model keeps calling "think" instead of making progress
    if (action === 'think') {
      thinkStreak++;
      if (thinkStreak >= 2) {
        steps.push({ type: 'loop_break', content: 'Stopped repeated think loop' });
        finalAnswer = thought || '我需要更明確的問題才能繼續，可以再具體說明一下嗎？';
        break;
      }
    } else {
      thinkStreak = 0;
    }

    // 計畫建立後就由程式接手:每個子任務都要通過 Critic 才會有完整答案,
    // 模型沒有機會跳過檢驗或提早作答。
    if (action === 'plan_task') {
      var planned = await createPlan(input, env);
      steps.push({ type: 'observation', tool: 'plan_task', result: planned.message });
      if (planned.plan) {
        var background = (memBlock + histBlock).slice(-2000) + steps.filter(function(s) {
          return s.type === 'observation' && s.tool !== 'plan_task';
        }).map(function(s) { return '\n\n[' + s.tool + ' result]\n' + String(s.result).slice(0, 1500); }).join('');
        task = await runPlan(planned.plan, goal, background, steps, env);
        finalAnswer = task.answer;
        usedProvider = task.provider || usedProvider;
        break;
      }
      lastAction = action;
      lastInput = input;
      messages.push({ role: 'assistant', content: response });
      messages.push({ role: 'user', content: 'OBSERVATION: ' + planned.message.slice(0, 1500) });
      continue;
    }

    var observation;
    var READ_ONLY = { neat_status: 1, web_search: 1, fetch_url: 1 };
    if (READ_ONLY[action] && action === lastAction && input === lastInput) {
      // 程式碼層級防呆:同一個唯讀工具、同樣的 input,連續呼叫第二次直接攔下來
      // 不真的再打一次 API,因為結果保證一樣,純粹浪費一輪
      observation = '(Skipped — identical to your previous ' + action + ' call. Nothing has changed since then; reuse that observation instead of repeating it.)';
    } else {
      try {
        observation = await runTool(action, input, memory, env);
      } catch(e) {
        observation = 'Tool error: ' + String(e);
      }
    }
    lastAction = action;
    lastInput = input;

    steps.push({ type: 'observation', tool: action, result: observation });
    messages.push({ role: 'assistant', content: response });
    messages.push({ role: 'user', content: 'OBSERVATION: ' + observation.slice(0, 1500) });
  }

  if (!finalAnswer) {
    try {
      messages.push({ role: 'user', content: 'Summarize your findings and give FINAL_ANSWER:' });
      var synthRes = await callLLM(messages, 500, 0.4, AGENT_MODEL, env);
      var synthesis = synthRes.text;
      usedProvider = synthRes.provider;
      finalAnswer = synthesis.includes('FINAL_ANSWER:') ? synthesis.split('FINAL_ANSWER:').pop().trim() : synthesis;
    } catch(e) {
      finalAnswer = friendlyError(e) + (steps.length ? '（已完成 ' + steps.length + ' 個步驟，見上方紀錄）' : '');
    }
  }

  return json({
    ok: true, goal: goal, steps: steps, final_answer: finalAnswer, memory: memory, provider: usedProvider,
    model_calls: env.USAGE.model_calls,
    task: task && { complete: task.complete, passed: task.passed, total: task.total },
  });
}

// ── Meta (self-improve analysis) ─────────────────────────────
var META_SYSTEM = 'You are DOT\'s autonomous self-improvement engine for a NEAT neuroevolution system.\n\nThe system evolves neural networks on mathematical function approximation tasks.\nTasks use `_XS` (40 floats from -π to π). Each task is a list of (x, y) pairs.\n\nYour job: propose ONE change to improve or diversify the TASKS dictionary.\nOptions: add a new harder task, or replace the easiest task with a more complex one.\n\nSTRICT RULES:\n- Return ONLY a JSON object. No markdown. No text outside the JSON.\n- `old_code` must be an EXACT substring of the TASKS code provided.\n- `new_code` must be valid Python using only: math.sin, math.cos, math.tan, abs, x, and arithmetic operators.\n- Task format: "key": [(x, expression) for x in _XS]\n- Expressions must not raise exceptions for x in [-π, π] (avoid log, tan near π/2, division by zero).\n- Maximum 5 tasks total.\n\nReturn this JSON:\n{"analysis":"observation in 1-2 sentences","change_type":"tasks","old_code":"exact Python substring to replace","new_code":"replacement Python","expected_effect":"what this will cause the network to do"}';

async function handleMeta(request, env) {
  if (!getKey(env) && !hasWorkersAI(env)) return json({ error: '沒有設定任何 LLM provider' }, 400);
  var body;
  try { body = await request.json(); } catch(e) { return json({ error: 'invalid JSON' }, 400); }
  var userMsg = 'Evolution state:\n' + JSON.stringify(body.state || {}, null, 2) +
                '\n\nCurrent TASKS code:\n' + (body.tasks_code || '') +
                '\n\nRecent history:\n' + (body.history || '') +
                (body.hint ? '\n\nDiagnosis from the requesting agent (use this as context for what problem to address, but you still decide the concrete TASKS change — do not just restate it):\n' + body.hint : '');
  try {
    var result = await callLLM([
      { role: 'system', content: META_SYSTEM },
      { role: 'user',   content: userMsg }
    ], 600, 0.2, null, env);
    var text = result.text;
    // 防呆:某些 provider/模型組合可能回傳非字串(物件、陣列、undefined),
    // 不要讓 .match() 直接炸成 500,先正規化成字串再處理
    if (typeof text !== 'string') {
      text = (text === null || text === undefined) ? '' :
             (typeof text === 'object' ? JSON.stringify(text) : String(text));
    }
    if (!text) return json({ error: 'empty response from ' + result.provider, provider: result.provider }, 422);
    var match = text.match(/\{[\s\S]*\}/);
    if (!match) return json({ error: 'no JSON in response', raw: text.slice(0, 400), provider: result.provider }, 422);
    var change;
    try { change = JSON.parse(match[0]); }
    catch(e) { return json({ error: 'JSON parse failed', raw: match[0].slice(0, 400) }, 422); }
    return json({ change: change, provider: result.provider });
  } catch(e) {
    return json({ error: String(e) }, 500);
  }
}

async function handleEvaluate(request, env) {
  try {
    var body = await request.json();
    var criteria  = String(body.acceptance_criteria || '').slice(0, 600);
    var result    = String(body.result || '').slice(0, 6000);
    var subtaskId = String(body.subtask_id || '?');

    var evalResult = await callLLM([
      { role: 'system', content: `You are a Critic agent. Given an acceptance criterion and a result, decide if the result satisfies the criterion.
Respond ONLY with valid JSON (no markdown):
{"passed": true/false, "score": 0.0-1.0, "reason": "one sentence explanation"}
Be strict: partial or vague results should score < 0.6 and pass = false.` },
      { role: 'user', content: 'Acceptance criteria: ' + criteria + '\n\nResult to evaluate:\n' + result }
    ], 200, 0.1, null, env);

    var rawEval = (evalResult && typeof evalResult.text === 'string' && evalResult.text.trim())
      ? evalResult.text
      : null;
    if (!rawEval) {
      return json({ error: 'Critic LLM returned no text (provider=' + (evalResult && evalResult.provider || 'unknown') + ', may be rate-limited)' });
    }
    var verdict = parseCriticVerdict(rawEval);

    return json({ subtask_id: subtaskId, passed: verdict.passed, score: verdict.score, reason: verdict.reason, provider: evalResult.provider });
  } catch(e) {
    // 回 200 + error(非 500):呼叫端 call_worker_evaluate 讀的是 JSON body
    return json({ error: String(e) });
  }
}

// ── Named exports for unit testing ──────────────────────────────────────────
// The Cloudflare Worker runtime only uses the `export default { fetch }` above;
// these additional named exports are inert at runtime and exist so the pure
// helpers can be imported by test/worker.test.js. (Harmless to Cloudflare.)
export { parseAgentResponse, keepFirstAction, friendlyError, getModel, getAgentModel, getWorkersAIModel, hasWorkersAI, runTool, parsePlan, parseCriticVerdict };
