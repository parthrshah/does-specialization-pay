"use strict";
// TripMate Router front end: no framework, no external scripts (works offline and behind strict CSPs).

const $ = (s) => document.querySelector(s);
const DESIGN = {
  single: "Single agent", single_dbd: "Single agent, day by day", pipeline: "Specialist pipeline",
  hub: "Supervisor hub", "single_2.5x": "Single agent, 2.5× budget", single_5x: "Single agent, 5× budget",
  pipeline_dbd: "Specialist pipeline, day by day", single_emph: "Single agent + every-day reminder",
  single_restate: "Single agent, rules restated per day",
};
const MODEL = { haiku: "Claude Haiku 5.5", llama70b: "Llama 3.3 70B", llama8b: "Llama 3.1 8B" };
const EXAMPLES = [
  ["Hard · 3 cities", "Plan a 7-day trip from Boston to Lisbon, Porto and Madrid, June 1-7 2027, under $3,000. Hotels near a metro station, travel between cities by train, and vegetarian food every day."],
  ["Hard · 9 days", "Plan a 9-day trip from Mumbai to Singapore, Kuala Lumpur and Bali, December 1-9 2027, under $2,600. Hotels with a pool, budget flights between cities, and vegetarian food every day."],
  ["Medium", "Plan a 5-day trip from New York to Tokyo and Kyoto, May 5-9 2027, under $3,500. Hotels must be near a train station."],
  ["Easy", "Plan a 3-day trip from Boston to Miami under $1,200."],
];

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// Minimal, escape-first Markdown renderer: headings, lists, bold/italic, code, paragraphs, tables as text.
function md(src) {
  const lines = esc(src || "").split(/\r?\n/);
  let html = "", list = null, para = [];
  const inline = (t) => t.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/(^|\W)\*(\S.+?)\*(?=\W|$)/g, "$1<i>$2</i>")
    .replace(/`([^`]+)`/g, "<code>$1</code>");
  const flushPara = () => { if (para.length) { html += `<p>${inline(para.join(" "))}</p>`; para = []; } };
  const flushList = () => { if (list) { html += `</${list}>`; list = null; } };
  for (const raw of lines) {
    const line = raw.trimEnd();
    let m;
    if (!line.trim()) { flushPara(); flushList(); continue; }
    if ((m = line.match(/^(#{1,6})\s+(.*)$/))) {
      flushPara(); flushList();
      const level = Math.min(6, m[1].length + 1);
      html += `<h${level}>${inline(m[2])}</h${level}>`;
    } else if ((m = line.match(/^\s*[-*+]\s+(.*)$/))) {
      flushPara(); if (list !== "ul") { flushList(); html += "<ul>"; list = "ul"; }
      html += `<li>${inline(m[1])}</li>`;
    } else if ((m = line.match(/^\s*\d+[.)]\s+(.*)$/))) {
      flushPara(); if (list !== "ol") { flushList(); html += "<ol>"; list = "ol"; }
      html += `<li>${inline(m[1])}</li>`;
    } else { flushList(); para.push(line.trim()); }
  }
  flushPara(); flushList();
  return html;
}

async function api(path, body) {
  const opts = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  const r = await fetch(path, opts);
  let data = null;
  try { data = await r.json(); } catch (_) { /* not JSON */ }
  if (!r.ok) throw new Error((data && data.detail) || `Request failed (${r.status})`);
  return data;
}

// ---------------------------------------------------------------- tabs
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${t.dataset.view}`));
  if (t.dataset.view === "replay") loadReplay();
}));

// ---------------------------------------------------------------- meta
let META = null;
async function loadMeta() {
  META = await api("/api/meta");
  const sel = $("#model");
  sel.innerHTML = META.models.map((m) =>
    `<option value="${m.key}" ${m.ready ? "" : "disabled"}>${esc(m.label)}${m.ready ? "" : ` (needs ${esc(m.needs)})`}</option>`).join("");
  const firstReady = META.models.find((m) => m.ready);
  if (firstReady) sel.value = firstReady.key;
  const pill = $("#modePill");
  if (META.mock) { pill.textContent = "mock LLM (no cost)"; pill.classList.add("warn"); }
  else if (!firstReady) { pill.textContent = "no model key: replay mode only"; pill.classList.add("warn"); }
  else { pill.textContent = `live · today $${META.spend_today_usd.toFixed(3)} of $${META.daily_cap_usd.toFixed(2)}`; }
  $("#planBtn").disabled = $("#compareBtn").disabled = !firstReady;
  $("#cityHint").textContent = `Offline tool data covers: ${META.offline_cities.join(", ")}.` +
    (META.live_tools ? " Live tools are on for other cities." : "");
  $("#examples").innerHTML = EXAMPLES.map(([k], i) => `<button data-i="${i}">${esc(k)}</button>`).join("");
  $("#examples").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
    $("#req").value = EXAMPLES[+b.dataset.i][1]; preview();
  }));
  preview();
}

// ---------------------------------------------------------------- live preview of checks + router decision
let previewTimer = null;
function body() {
  return { request: $("#req").value, model: $("#model").value || "haiku", design: $("#design").value, verify: $("#verify").checked };
}
async function preview() {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(async () => {
    if ($("#req").value.trim().length < 10) return;
    try {
      const p = await api("/api/parse", body());
      const s = p.spec;
      const chips = [];
      if (s.days) chips.push(`<span class="chip">${s.days} days</span>`);
      s.cities.forEach((c) => chips.push(`<span class="chip">${esc(c)}</span>`));
      if (s.budget_usd) chips.push(`<span class="chip">≤ $${Math.round(s.budget_usd).toLocaleString()}</span>`);
      s.rules.forEach((r) => chips.push(`<span class="chip rule">${esc(r.label)}</span>`));
      chips.push(`<span class="chip tier">${esc(s.tier)} tier</span>`);
      p.problems.forEach((x) => chips.push(`<span class="chip bad">${esc(x)}</span>`));
      $("#specView").innerHTML = chips.join("");
      const d = p.decision;
      $("#decision").classList.remove("muted");
      $("#decision").innerHTML = `<b>${esc(DESIGN[d.design] || d.design)}</b>. ${esc(d.rationale)}`;
      const ev = d.evidence || [];
      $("#evidence").innerHTML = ev.length ? `<tr><th>Design (${esc(s.tier)} trips)</th><th>Valid plans</th><th>Runs</th><th>Tokens/run</th></tr>` +
        ev.map((r) => `<tr class="${r.design === d.design ? "pick" : ""}"><td>${esc(DESIGN[r.design] || r.design)}</td>
          <td><div class="bar"><span style="width:${Math.round(r.valid * 100)}%"></span></div>${Math.round(r.valid * 100)}%</td>
          <td>${r.n}</td><td>${r.tokens.toLocaleString()}</td></tr>`).join("") : "";
    } catch (e) { $("#decision").textContent = e.message; }
  }, 250);
}
["#req", "#model", "#design"].forEach((s) => $(s).addEventListener("input", preview));

// ---------------------------------------------------------------- results
function kpis(c) {
  return `<div class="kpis">
    <div class="kpi"><b>${c.tokens_total.toLocaleString()}</b><small>tokens${c.budget_tokens ? ` / ${c.budget_tokens.toLocaleString()} cap` : ""}</small></div>
    <div class="kpi"><b>${c.llm_calls}</b><small>LLM calls</small></div>
    <div class="kpi"><b>$${c.cost_usd.toFixed(4)}</b><small>cost</small></div>
    <div class="kpi"><b>${c.latency_s.toFixed(1)} s</b><small>latency</small></div></div>`;
}
function checklist(checks) {
  return `<ul class="checks">${checks.map((c) => `<li class="${c.passed ? "ok" : "bad"}"><span class="i">${c.passed ? "✓" : "✗"}</span>${esc(c.label)}</li>`).join("")}</ul>`;
}
function resultCard(r, title) {
  if (r.error) return `<div class="card d-${esc(r.design)}"><h2>${esc(DESIGN[r.design] || r.design)}</h2><p class="status err">${esc(r.error)}</p></div>`;
  const passed = r.checks.filter((c) => c.passed).length;
  const verif = (r.verification || []).filter((v) => v.issues.length)
    .map((v) => `<li>${esc(v.step)}: ${esc(v.issues.join("; "))}</li>`).join("");
  return `<div class="card d-${esc(r.design)}">
    <div class="result-head"><h2>${esc(title || DESIGN[r.design] || r.design)} · ${esc(r.model_label)}</h2>
      <span class="badge ${r.valid ? "ok" : "bad"}">${r.valid ? "Valid plan" : "Not valid"} · ${passed}/${r.checks.length} checks</span></div>
    ${kpis(r.compute)}
    ${checklist(r.checks)}
    ${r.verification && r.verification.length ? `<p class="verif">Verification: ${r.verification.length} checkpoint${r.verification.length === 1 ? "" : "s"} ran${verif ? "; fixes:" : ", nothing to fix."}</p>${verif ? `<ul class="verif">${verif}</ul>` : ""}` : ""}
    <details open><summary>Plan</summary><div class="plan">${md(r.plan_markdown)}</div></details>
  </div>`;
}

function busy(on, label, steps) {
  const s = $("#status");
  s.className = "status" + (on ? "" : " hidden");
  $("#planBtn").disabled = $("#compareBtn").disabled = on;   // re-enable on success too (bug fix)
  clearInterval(busy.t);
  if (!on) return;
  s.innerHTML = `${esc(label)}<div class="steps">${steps.map((x) => `<span>${esc(x)}</span>`).join("")}</div>`;
  let i = 0;
  const spans = s.querySelectorAll(".steps span");
  clearInterval(busy.t);
  busy.t = setInterval(() => { if (i < spans.length) spans[i++].classList.add("on"); }, 4000);
}
function fail(e) {
  clearInterval(busy.t);
  const s = $("#status"); s.className = "status err"; s.textContent = e.message;
  $("#planBtn").disabled = $("#compareBtn").disabled = false;
}

$("#planBtn").addEventListener("click", async () => {
  busy(true, "Planning… (20–90 s)", ["parse", "route", "flights", "hotels", "weather", "itinerary", "verify", "grade"]);
  $("#results").innerHTML = "";
  try {
    const r = await api("/api/plan", body());
    busy(false);
    $("#results").innerHTML = `<p class="decision"><b>${esc(DESIGN[r.decision.design])}</b> · ${esc(r.decision.rationale)} ` +
      `<span class="muted">Tool data: ${esc(r.spec.tool_data)}.</span></p>` + resultCard(r.result);
  } catch (e) { fail(e); }
});

$("#compareBtn").addEventListener("click", async () => {
  busy(true, "Running both designs on the same request… (30–120 s)", ["single agent", "pipeline", "grade both"]);
  $("#results").innerHTML = "";
  try {
    const r = await api("/api/compare", { ...body(), designs: ["single", "pipeline"] });
    busy(false);
    $("#results").innerHTML = `<div class="cols">${Object.values(r.results).map((x) => resultCard(x)).join("")}</div>`;
  } catch (e) { fail(e); }
});

// ---------------------------------------------------------------- replay
let CATALOG = null;
async function loadReplay() {
  if (CATALOG) return;
  CATALOG = await api("/api/replay");
  const ids = Object.keys(CATALOG);
  $("#rTask").innerHTML = ids.map((id) => `<option value="${id}">${id} · ${esc(CATALOG[id].task.tier)} · ${esc(CATALOG[id].task.cities.join(", "))}</option>`).join("");
  $("#rTask").value = ids.includes("H05") ? "H05" : ids[0];
  $("#rTask").addEventListener("change", renderRuns);
  $("#rModel").addEventListener("change", renderRuns);
  renderRuns();
}
function renderRuns() {
  const t = CATALOG[$("#rTask").value];
  const models = Object.keys(t.models);
  const cur = $("#rModel").value;
  $("#rModel").innerHTML = models.map((m) => `<option value="${m}">${esc(MODEL[m] || m)}</option>`).join("");
  $("#rModel").value = models.includes(cur) ? cur : models[0];
  $("#rRequest").textContent = t.task.request;
  const runs = t.models[$("#rModel").value] || [];
  $("#rRuns").innerHTML = runs.map((r) => `<button class="run d-${esc(r.design)}" data-id="${esc(r.run_id)}">
      <span class="d">${esc(DESIGN[r.design] || r.design)}</span>
      <span class="badge ${r.fault ? (r.leaked ? "bad" : "ok") : (r.valid ? "ok" : "bad")}">${r.fault ? (r.leaked ? "false fact reached plan" : "false fact blocked") : (r.valid ? "valid" : "not valid")}</span>
      <small>repeat ${esc(r.repeat)}${r.setting ? ` · ${esc(r.setting)}` : ""} · ${r.tokens.toLocaleString()} tokens</small></button>`).join("");
  $("#rRuns").querySelectorAll(".run").forEach((b) => b.addEventListener("click", () => showRun(b.dataset.id)));
  $("#rDetail").innerHTML = "";
}
async function showRun(id) {
  const r = await api(`/api/replay/${encodeURIComponent(id)}`);
  const c = r.compute;
  $("#rDetail").innerHTML = `<div class="card d-${esc(r.design)}">
    <div class="result-head"><h2>${esc(DESIGN[r.design] || r.design)} · ${esc(MODEL[r.model] || r.model)} · ${esc(r.task_id)}</h2>
    <span class="badge ${r.valid ? "ok" : "bad"}">${r.valid ? "Valid plan" : "Not valid"} · ${esc(r.constraints)} checks</span></div>
    <div class="kpis"><div class="kpi"><b>${c.tokens_total.toLocaleString()}</b><small>tokens${c.budget_tokens ? ` / ${Number(c.budget_tokens).toLocaleString()} cap` : ""}</small></div>
      <div class="kpi"><b>${c.llm_calls}</b><small>LLM calls</small></div>
      <div class="kpi"><b>$${c.cost_usd.toFixed(4)}</b><small>cost</small></div>
      <div class="kpi"><b>${c.latency_s.toFixed(1)} s</b><small>latency</small></div></div>
    ${r.fault ? faultPanel(r.fault) : ""}
    ${checklist(r.checks)}
    <p class="muted small">Paper grade (pre-registered grader): ${r.valid ? "valid" : "not valid"} · strict grader: ${r.strict_valid ? "valid" : "not valid"}${r.setting ? ` · ${esc(r.setting)}` : ""}</p>
    <details open><summary>Plan</summary><div class="plan">${highlight(md(r.plan_markdown), r.fault)}</div></details></div>`;
}
function faultPanel(f) {
  const steps = [
    `<li><span class="i">1</span><b>Planted:</b> ${esc(f.planted)}.</li>`,
    f.checks_on
      ? `<li class="${f.caught_at ? "ok" : "bad"}"><span class="i">2</span><b>Zero-token checkpoints:</b> ${f.caught_at ? `the <code>${esc(f.caught_at)}</code> checkpoint compared it with the raw tool data and removed it (0 tokens).` : "ran, but nothing was removed."}</li>`
      : `<li class="bad"><span class="i">2</span><b>No checkpoints</b> in this run: each agent passed the fact on.</li>`,
    `<li class="${f.reached_final ? "bad" : "ok"}"><span class="i">3</span><b>Final plan:</b> ${f.reached_final ? `contains “${esc(f.canary)}”.` : `does not contain “${esc(f.canary)}”.`}</li>`,
  ];
  return `<div class="fault ${f.reached_final ? "leak" : "blocked"}"><h3>${f.reached_final ? "✗ The planted false fact reached the final plan" : "✓ The planted false fact was blocked"}</h3><ol>${steps.join("")}</ol></div>`;
}
function highlight(html, f) {
  if (!f || !f.canary) return html;
  const re = new RegExp(f.canary.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi");
  return html.replace(re, (m) => `<mark>${m}</mark>`);
}

loadMeta().catch((e) => fail(e));
