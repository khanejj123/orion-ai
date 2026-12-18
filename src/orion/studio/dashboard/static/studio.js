/* ORION Research Studio dashboard: vanilla JS, no external dependency, no generated data.
   Everything rendered here comes from the API (registry built from result files, live host status,
   live model outputs). Missing data is shown as missing. */
"use strict";
const L = window.OrionLib;
const { esc, fmt, pct, seconds, bytes, shortPath, status } = L;
const API = String(window.ORION_API_BASE || "").replace(/\/$/, "");
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const headers = (json = true) => {
  const h = json ? { "Content-Type": "application/json" } : {};
  const tok = localStorage.getItem("orion_studio_token");
  if (tok) h.Authorization = "Bearer " + tok;
  return h;
};
async function api(path, opts = {}) {
  const r = await fetch(API + path, { ...opts, headers: { ...headers(), ...(opts.headers || {}) } });
  const ctype = r.headers.get("content-type") || "";
  const body = ctype.includes("json") ? await r.json().catch(() => ({})) : await r.text();
  if (!r.ok) throw new Error((body && body.detail) || r.statusText || `HTTP ${r.status}`);
  return body;
}
const post = (path, body) => api(path, { method: "POST", body: JSON.stringify(body) });
const prov = (m) => {
  const cls = { file: "prov-file", computed: "prov-computed", user_reported: "prov-user" }[m.provenance];
  const lbl = { file: "fichier", computed: "calculé", user_reported: "déclaré" }[m.provenance];
  const tip = m.source ? `${m.source.path}\nsha256 ${m.source.sha256}\nmodifié ${m.source.modified}` : m.note || "";
  return `<span class="prov ${cls}" title="${esc(tip)}">${lbl}</span>`;
};
const notes = (n) => (n && n.length ? `<ul class="notes">${n.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : "");
const empty = (html) => `<div class="empty">${html}</div>`;
const modelName = (id) => (REG.models.find((m) => m.id === id) || {}).name || id || "non attribué";
const TITLES = {
  overview: "Vue d'ensemble", playground: "AI Playground", models: "Model Registry", reasoning: "Reasoning Studio",
  agents: "Agent Studio", training: "Training Studio", datasets: "Dataset Studio", evals: "Evaluation Lab",
  research: "Research Center", infra: "Infrastructure Monitoring",
};
let REG = null;
let PAGE = "overview";
let infraTimer = null;

/* ------------------------------------------------------------------ shell */
$$("#nav button").forEach((b) => b.addEventListener("click", () => go(b.dataset.page)));
function go(page) {
  if (!TITLES[page]) page = "overview";
  PAGE = page;
  $$("#nav button").forEach((b) => (b.dataset.page === page ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current")));
  $$(".page").forEach((s) => (s.hidden = s.id !== page));
  $("#pagetitle").textContent = TITLES[page];
  if (location.hash.slice(1) !== page) history.replaceState(null, "", "#" + page);
  clearInterval(infraTimer);
  if (page === "infra" && REG) { renderInfra(); infraTimer = setInterval(renderInfra, 5000); }
  if (page === "training" && REG) renderTraining();
}
window.addEventListener("hashchange", () => go(location.hash.slice(1)));
$("#theme").addEventListener("click", () => {
  const cur = document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  document.documentElement.dataset.theme = cur === "dark" ? "light" : "dark";
  localStorage.setItem("orion_theme", document.documentElement.dataset.theme);
  if (REG && PAGE === "training") renderTraining();
  if (REG && PAGE === "evals") renderEvals();
});
if (localStorage.getItem("orion_theme")) document.documentElement.dataset.theme = localStorage.getItem("orion_theme");
$("#refresh").addEventListener("click", async () => {
  $("#refresh").disabled = true;
  try { await post("/api/registry/refresh", {}); await load(); } catch (e) { flash(e); }
  $("#refresh").disabled = false;
});
$("#tokenbtn").addEventListener("click", () => { $("#tokeninput").value = localStorage.getItem("orion_studio_token") || ""; $("#tokendlg").showModal(); });
$("#tokensave").addEventListener("click", () => {
  const v = $("#tokeninput").value.trim();
  v ? localStorage.setItem("orion_studio_token", v) : localStorage.removeItem("orion_studio_token");
});
function flash(e) { $("#built").innerHTML = `<span class="err">${esc(e.message || e)}</span>`; }

/* ------------------------------------------------------------------ load */
async function load() {
  try {
    const [reg, health] = await Promise.all([api("/api/registry"), api("/api/health")]);
    REG = reg; REG.health = health;
    $("#apistate").innerHTML = `API : <span class="ok">● connectée</span><br><span>${esc(API || location.origin)}</span>`;
  } catch (e) {
    $("#apistate").innerHTML = `API : <span class="ko">● injoignable</span><br><span>${esc(API || location.origin)}</span>`;
    $$(".page").forEach((s) => (s.innerHTML = `<div class="banner bad"><b>Le backend ne répond pas.</b> ${esc(e.message)}<br>Lancez <code>.\\start-orion.ps1</code> puis rechargez la page.</div>`));
    return;
  }
  $("#built").textContent = "registre construit le " + new Date(REG.built_at).toLocaleString("fr-FR");
  for (const f of [renderOverview, renderPlayground, renderModels, renderReasoning, renderAgents, renderTraining, renderDatasets, renderEvals, renderResearch]) {
    try { f(); } catch (e) { console.error(f.name, e); }
  }
  if (PAGE === "infra") renderInfra();
}

/* ------------------------------------------------------------------ overview */
function metricTable(ms) {
  if (!ms.length) return empty("Aucune métrique : en attente des fichiers de résultats.");
  return `<div class="scroll"><table><tr><th>métrique</th><th class="num">valeur</th><th>origine</th><th>vérification</th></tr>${ms.map((x) => `<tr>
    <td>${esc(x.name)}${x.split ? ` <span class="muted">(${esc(x.split)})</span>` : ""}</td>
    <td class="num">${x.name.startsWith("accuracy") && typeof x.value === "number" ? pct(x.value) : fmt(x.value, 6)}${x.unit ? ` <span class="muted">${esc(x.unit)}</span>` : ""}${x.detail && Array.isArray(x.detail.ci95) ? ` <span class="muted">IC95 [${pct(x.detail.ci95[0])} ; ${pct(x.detail.ci95[1])}]</span>` : ""}</td>
    <td>${prov(x)}</td><td>${x.verification !== "not_applicable" ? status(x.verification) : ""}${x.detail && x.detail.consistent_with_computed !== undefined ? ` <span class="muted">${x.detail.consistent_with_computed ? "cohérent avec le calcul analytique" : "incohérent avec le calcul analytique"}</span>` : ""}</td></tr>`).join("")}</table></div>`;
}
function renderOverview() {
  const m = REG.models;
  const avail = m.filter(L.servable).length;
  const runs = REG.runs.filter((r) => r.series.length || r.status === "completed").length;
  const cost = REG.costs.reduce((a, c) => a + c.committed_usd, 0);
  const tile = (v, l) => `<div class="card kpi"><div class="v">${v}</div><div class="l">${l}</div></div>`;
  const issues = REG.issues.filter((i) => i.level !== "info");
  let html = issues.length ? `<div class="banner warn">${issues.length} avertissement(s) / erreur(s) d'ingestion — voir le journal en bas de page.</div>` : "";
  html += `<div class="kpis">
    ${tile(`${avail} / ${m.length}`, "modèles servables / déclarés")}
    ${tile(REG.imports.length, "archives importées")}
    ${tile(runs, "runs avec résultats ingérés")}
    ${tile(REG.evals.length, "fichiers d'évaluation")}
    ${tile(REG.costs.length ? "$" + cost.toFixed(3) : "—", "dépense Tinker (ledger local, estimation)")}
  </div>`;
  const headline = m.flatMap((x) => x.metrics.filter((k) => k.provenance === "file" && (k.name.startsWith("accuracy") || ["test_perplexity", "test_loss", "parameters_in_weights", "tokens_seen"].includes(k.name))).map((k) => ({ m: x, k })));
  html += `<div class="card"><h3>Résultats mesurés (fichiers de résultats uniquement)</h3>${headline.length ? `<div class="scroll"><table><tr><th>modèle</th><th>métrique</th><th class="num">valeur</th><th class="num">n</th><th class="num">IC95</th><th>origine</th></tr>
    ${headline.map(({ m: x, k }) => `<tr><td>${esc(x.name)}</td><td>${esc(k.name)} <span class="muted">${esc(k.split || "")}</span></td><td class="num">${k.name.startsWith("accuracy") ? pct(k.value) : fmt(k.value, 6)}</td><td class="num">${fmt(k.detail && k.detail.n)}</td><td class="num">${k.detail && Array.isArray(k.detail.ci95) ? `[${pct(k.detail.ci95[0])} ; ${pct(k.detail.ci95[1])}]` : "—"}</td><td>${prov(k)}</td></tr>`).join("")}</table></div>`
    : empty("Aucun résultat mesuré pour l'instant. Importez les archives d'export (Model Registry → Importer).")}</div>`;
  const fam = {};
  m.forEach((x) => (fam[x.family] = fam[x.family] || []).push(x));
  html += `<div class="grid">${Object.entries(fam).map(([f, xs]) => `<div class="card"><h3>${esc(f)}</h3><table>${xs.map((x) => `<tr><td>${esc(x.name)}</td><td>${status(x.status)}</td><td class="muted">${esc(x.backend || "")}</td></tr>`).join("")}</table></div>`).join("")}</div>`;
  const claims = m.flatMap((x) => x.metrics.filter((k) => k.provenance === "user_reported").map((k) => ({ x, k })));
  if (claims.length) html += `<div class="card" style="margin-top:14px"><h3>Valeurs déclarées (en attente de vérification par fichier)</h3><table><tr><th>modèle</th><th>métrique</th><th class="num">valeur déclarée</th><th>statut</th></tr>${claims.map(({ x, k }) => `<tr><td>${esc(x.name)}</td><td>${esc(k.name)}</td><td class="num">${fmt(k.value, 6)}</td><td>${status(k.verification)}</td></tr>`).join("")}</table></div>`;
  html += `<h3 style="margin-top:18px">Journal d'ingestion</h3>` + (REG.issues.length
    ? `<div class="card scroll"><table><tr><th>niveau</th><th>source</th><th>message</th></tr>${REG.issues.map((i) => `<tr><td>${status(i.level)}</td><td><code>${esc(shortPath(i.source, 3))}</code></td><td>${esc(i.message)}</td></tr>`).join("")}</table></div>`
    : empty("Aucun problème."));
  $("#overview").innerHTML = `<h2>Vue d'ensemble</h2><p class="lead">État réel des modèles ORION à partir des fichiers ingérés. Les modèles « en attente » n'ont pas encore de fichier de résultats importé.</p>` + html;
}

/* ------------------------------------------------------------------ playground */
const PG = { messages: [], controller: null };
function modelOptions(filter = () => true, selected) {
  const groups = { "Local (gratuit)": [], "Tinker (facturé)": [], "Non servables": [] };
  REG.models.filter(filter).forEach((m) => {
    const g = !L.servable(m) ? "Non servables" : m.backend === "tinker" ? "Tinker (facturé)" : "Local (gratuit)";
    groups[g].push(`<option value="${esc(m.id)}" ${L.servable(m) ? "" : "disabled"} ${m.id === selected ? "selected" : ""}>${esc(m.name)}${L.servable(m) ? "" : " — " + esc(L.STATUS_FR[m.status] || m.status)}</option>`);
  });
  return Object.entries(groups).filter(([, v]) => v.length).map(([k, v]) => `<optgroup label="${k}">${v.join("")}</optgroup>`).join("");
}
function renderPlayground() {
  const servable = REG.models.filter(L.servable);
  let html = `<h2>AI Playground</h2><p class="lead">Génération en streaming sur les modèles réellement servables. Les modèles locaux sont gratuits ; les modèles Tinker sont facturés et refusés tant que le serveur n'a pas été lancé avec l'autorisation explicite.</p>`;
  if (!servable.length) { $("#playground").innerHTML = html + empty("Aucun modèle servable pour l'instant."); return; }
  const sel = localStorage.getItem("orion_pg_model");
  html += `<div class="two"><div class="card">
      <label>Modèle<select id="pgm">${modelOptions(() => true, servable.some((m) => m.id === sel) ? sel : servable[0].id)}</select></label>
      <div id="pginfo" class="sub" style="margin-top:8px"></div>
      <div class="row">
        <label>mode<select id="pgmode"><option value="chat">chat</option><option value="completion">complétion</option></select></label>
        <label>max tokens<input id="pgn" type="number" value="256" min="1" max="4096" style="width:90px"></label>
        <label>température<input id="pgt" type="number" value="0.7" step="0.1" min="0" max="2" style="width:80px"></label>
      </div><div class="row" style="margin-top:6px">
        <label>top-p<input id="pgp" type="number" value="" step="0.05" min="0.05" max="1" style="width:70px" placeholder="1"></label>
        <label>top-k<input id="pgk" type="number" value="" min="1" style="width:70px"></label>
        <label>seed<input id="pgs" type="number" value="" style="width:90px"></label>
        <label id="pgeffl">effort<select id="pgeff"><option>low</option><option>medium</option><option>high</option></select></label>
      </div>
      <label style="margin-top:8px">prompt système (chat)<textarea id="pgsys" style="min-height:56px" placeholder="optionnel"></textarea></label>
      <div class="row" style="margin-top:8px"><button class="btn" id="pgest">Estimer le coût (gratuit)</button><button class="btn" id="pgclear">Effacer la conversation</button></div>
      <div id="pgestout" class="sub" style="margin-top:6px"></div>
    </div>
    <div class="card"><div id="pgtr" class="transcript"></div>
      <textarea id="pgin" placeholder="Votre message…  (Ctrl+Entrée pour envoyer)"></textarea>
      <div class="row" style="margin-top:8px"><button class="btn primary" id="pggo">Envoyer ▶</button><button class="btn danger" id="pgstop" disabled>■ Stop</button><span id="pgstats" class="stats"></span></div>
    </div></div>`;
  $("#playground").innerHTML = html;
  const info = () => {
    const m = REG.models.find((x) => x.id === $("#pgm").value);
    localStorage.setItem("orion_pg_model", m.id);
    const t = REG.health.tinker_inference;
    const paid = m.backend === "tinker";
    const pr = m.serving.prices_usd_per_mtok;
    $("#pginfo").innerHTML = `${status(m.status)} · <code>${esc(m.backend)}</code> · ${paid ? `<span class="pill-paid">facturé</span>${pr ? ` (prefill $${pr.prefill} / sample $${pr.sample} par M tokens)` : ""} — ${t.enabled ? "<b>autorisé sur ce serveur</b>, budget de session $" + fmt(t.budget_usd) : esc(t.reason)}` : `<span class="pill-free">local, gratuit</span>`}${notes(m.notes)}`;
    const chat = m.backend !== "scratch_torch" && m.serving.chat !== false;
    $("#pgmode").value = chat ? "chat" : "completion";
    $("#pgmode").disabled = !chat;
    $("#pgeffl").hidden = !paid; $("#pgest").hidden = !paid;
    $("#pgin").placeholder = chat ? "Votre message…  (Ctrl+Entrée pour envoyer)" : "Texte à compléter (modèle de base : il continue le texte)…";
  };
  $("#pgm").addEventListener("change", () => { PG.messages = []; drawTranscript(); info(); });
  info(); drawTranscript();
  $("#pgclear").addEventListener("click", () => { PG.messages = []; drawTranscript(); });
  $("#pggo").addEventListener("click", sendPlayground);
  $("#pgin").addEventListener("keydown", (e) => { if (e.key === "Enter" && e.ctrlKey) sendPlayground(); });
  $("#pgstop").addEventListener("click", () => PG.controller && PG.controller.abort());
  $("#pgest").addEventListener("click", async () => {
    $("#pgestout").textContent = "estimation… (le tokenizer public est téléchargé une fois, aucun appel Tinker)";
    try {
      const r = await post("/api/generate/estimate", pgBody($("#pgin").value || "ping"));
      $("#pgestout").innerHTML = `prompt ${fmt(r.prompt_tokens)} tokens · majorant <b>$${r.usd_upper_bound.toFixed(5)}</b> · reste de session $${fmt(r.session_remaining_usd)}<br><span class="muted">${esc(r.note)}</span>`;
    } catch (e) { $("#pgestout").innerHTML = `<span class="err">${esc(e.message)}</span>`; }
  });
}
const num = (id) => ($(id).value === "" ? null : Number($(id).value));
function pgBody(text) {
  const m = REG.models.find((x) => x.id === $("#pgm").value);
  const body = { model: m.id, max_new_tokens: num("#pgn"), temperature: num("#pgt") ?? 0.7, top_p: num("#pgp"), top_k: num("#pgk"), seed: num("#pgs") };
  if (m.backend === "tinker") body.reasoning_effort = $("#pgeff").value;
  if ($("#pgmode").value === "chat") {
    const sys = $("#pgsys").value.trim();
    body.messages = [...(sys ? [{ role: "system", content: sys }] : []), ...PG.messages, { role: "user", content: text }];
  } else { body.prompt = text; body.raw = true; }
  return body;
}
function drawTranscript(live) {
  const tr = $("#pgtr");
  if (!tr) return;
  const items = PG.messages.map((m) => `<div class="msg ${m.role}">${m.reasoning ? `<details><summary>raisonnement (canal analysis)</summary>${esc(m.reasoning)}</details>` : ""}${esc(m.content)}${m.meta ? `<span class="meta">${m.meta}</span>` : ""}</div>`);
  if (live) items.push(`<div class="msg assistant"><span id="pglive">${esc(live.text)}</span><span class="cursor"></span></div>`);
  tr.innerHTML = items.join("") || `<div class="muted">La conversation apparaîtra ici.</div>`;
  tr.scrollTop = tr.scrollHeight;
}
async function sendPlayground() {
  const text = $("#pgin").value.trim();
  if (!text || PG.controller) return;
  const m = REG.models.find((x) => x.id === $("#pgm").value);
  const body = pgBody(text);
  if (m.backend === "tinker") {
    if (!REG.health.tinker_inference.enabled) { PG.messages.push({ role: "error", content: REG.health.tinker_inference.reason }); drawTranscript(); return; }
    let est = null;
    try { est = await post("/api/generate/estimate", body); } catch (e) { /* estimate is advisory */ }
    if (!confirm(`Appel Tinker FACTURÉ sur ${m.name}.\nMajorant estimé : ${est ? "$" + est.usd_upper_bound.toFixed(5) : "inconnu"}.\nContinuer ?`)) return;
  }
  const chat = $("#pgmode").value === "chat";
  PG.messages.push({ role: "user", content: text });
  $("#pgin").value = "";
  const live = { text: chat ? "" : text };
  drawTranscript(live);
  $("#pggo").disabled = true; $("#pgstop").disabled = false; $("#pgstats").textContent = "connexion…";
  PG.controller = new AbortController();
  let done = null, start = null, error = null;
  try {
    const r = await fetch(API + "/api/generate/stream", { method: "POST", headers: headers(), body: JSON.stringify(body), signal: PG.controller.signal });
    if (!r.ok) { const b = await r.json().catch(() => ({})); throw new Error(b.detail || r.statusText); }
    const parser = L.createSSEParser((type, data) => {
      if (type === "start") { start = data; $("#pgstats").textContent = `modèle chargé (${seconds(data.load_s)}), génération…`; }
      else if (type === "delta") { live.text += data.text; const el = $("#pglive"); if (el) el.textContent = live.text; $("#pgtr").scrollTop = 1e9; }
      else if (type === "done") done = data;
      else if (type === "error") error = data;
    });
    const reader = r.body.getReader(); const dec = new TextDecoder();
    for (;;) { const { value, done: end } = await reader.read(); if (end) break; parser.feed(dec.decode(value, { stream: true })); }
    parser.flush();
  } catch (e) { error = { detail: e.name === "AbortError" ? "génération interrompue" : e.message }; }
  const reply = chat ? live.text : live.text.slice(text.length);
  if (error && !reply) PG.messages.push({ role: "error", content: `Erreur${error.status ? " " + error.status : ""} : ${error.detail}` });
  else {
    const meta = done ? `${fmt(done.tokens)} tokens · arrêt ${esc(done.stop_reason)} · 1er token ${seconds(done.ttft_s)} · total ${seconds(done.latency_s)} · ${done.tokens_per_s ? fmt(done.tokens_per_s, 3) + " tok/s" : "—"}${start ? " · " + esc(start.backend) : ""}${done.cost_usd_upper_bound ? ` · ≈ $${done.cost_usd_upper_bound.toFixed(5)}` : ""}` : `<span class="err">${esc(error ? error.detail : "flux interrompu")}</span>`;
    PG.messages.push({ role: "assistant", content: chat ? reply : text + reply, reasoning: done && done.reasoning, meta });
    if (!chat) PG.messages = PG.messages.slice(-1);
  }
  PG.controller = null; $("#pggo").disabled = false; $("#pgstop").disabled = true;
  $("#pgstats").innerHTML = done ? `<span>TTFT <b>${seconds(done.ttft_s)}</b></span><span>latence <b>${seconds(done.latency_s)}</b></span><span>débit <b>${done.tokens_per_s ? fmt(done.tokens_per_s, 3) : "—"}</b> tok/s</span>` : "";
  drawTranscript();
}

/* ------------------------------------------------------------------ models + imports */
function renderModels() {
  const fams = [...new Set(REG.models.map((m) => m.family))];
  const f = { st: localStorage.getItem("orion_mf_st") || "", fam: localStorage.getItem("orion_mf_fam") || "", q: "" };
  let html = `<h2>Model Registry</h2><p class="lead">Modèles déclarés, importés et servables. Les poids de GPT-OSS-120B restent sur Tinker : seuls les chemins <code>tinker://</code> et les métriques sont importés.</p>
  <div class="card"><h3>Importer une archive d'export (.zip)</h3>
    <div class="sub">Formats reconnus automatiquement : export Tinker GPT-OSS (<code>run_state.json</code>, <code>cost_ledger_shared.json</code>), sortie ORION_01 from-scratch (<code>metrics.json</code>, <code>tokenizer.json</code>, <code>*.pt</code>), sortie ORION_02 QLoRA (<code>adapter/</code>, <code>comparison.json</code>). L'archive est vérifiée (chemins, taille, JSON, checkpoints) puis extraite dans <code>artifacts/imports/</code> ; l'original n'est jamais modifié.</div>
    <div class="row"><label>Fichier<input type="file" id="impfile" accept=".zip"></label><button class="btn primary" id="impup">Téléverser et importer</button></div>
    <div class="row" style="margin-top:8px"><label style="flex:1">ou chemin local sur la machine du serveur<input id="imppath" placeholder="C:\\Users\\...\\orion_scratch.zip"></label><button class="btn" id="impgo">Importer depuis le chemin</button></div>
    <div id="impout" style="margin-top:8px"></div>
    ${REG.imports.length ? `<details ${REG.imports.length ? "open" : ""}><summary>Archives importées (${REG.imports.length})</summary><div class="scroll"><table><tr><th>dossier</th><th>type</th><th>archive</th><th class="num">fichiers</th><th class="num">taille</th><th>validation</th><th>importé le</th></tr>${REG.imports.map((i) => `<tr><td><code>${esc(i.slug)}</code></td><td>${esc(i.kind)}</td><td title="sha256 ${esc(i.archive.sha256)}">${esc(i.archive.name)}</td><td class="num">${fmt(i.files)}</td><td class="num">${bytes(i.total_bytes)}</td><td>${status(i.validation.ok ? "ok" : "error")} ${i.validation.warnings && i.validation.warnings.length ? `<span class="muted">${i.validation.warnings.length} avert.</span>` : ""}</td><td>${esc(new Date(i.imported_at).toLocaleString("fr-FR"))}</td></tr>`).join("")}</table></div></details>` : ""}
  </div>
  <div class="row" style="margin-bottom:12px"><label>Statut<select id="mfst"><option value="">tous</option>${["available", "state_only", "pending", "missing_artifacts", "expired"].map((s) => `<option value="${s}" ${f.st === s ? "selected" : ""}>${esc(L.STATUS_FR[s])}</option>`).join("")}</select></label>
    <label>Famille<select id="mffam"><option value="">toutes</option>${fams.map((x) => `<option ${f.fam === x ? "selected" : ""}>${esc(x)}</option>`).join("")}</select></label>
    <label>Recherche<input id="mfq" placeholder="nom, id, tag…"></label></div><div class="grid" id="mgrid"></div>`;
  $("#models").innerHTML = html;
  const draw = () => {
    const st = $("#mfst").value, fam = $("#mffam").value, q = $("#mfq").value.toLowerCase();
    localStorage.setItem("orion_mf_st", st); localStorage.setItem("orion_mf_fam", fam);
    const ms = REG.models.filter((m) => (!st || m.status === st) && (!fam || m.family === fam) && (!q || JSON.stringify([m.id, m.name, m.tags]).toLowerCase().includes(q)));
    $("#mgrid").innerHTML = ms.map(modelCard).join("") || empty("Aucun modèle ne correspond aux filtres.");
    $$("#mgrid [data-try]").forEach((b) => b.addEventListener("click", () => { localStorage.setItem("orion_pg_model", b.dataset.try); renderPlayground(); go("playground"); }));
  };
  ["#mfst", "#mffam"].forEach((s) => $(s).addEventListener("change", draw));
  $("#mfq").addEventListener("input", draw);
  draw();
  const showImport = (r) => {
    const v = r.validation || {};
    $("#impout").innerHTML = `<div class="banner ${v.ok ? "" : "bad"}"><b>${r.already_imported ? "Déjà importée (même sha256)" : "Importée"}</b> : <code>${esc(r.slug)}</code> · type <b>${esc(r.kind)}</b> · ${fmt(r.files)} fichiers · validation ${status(v.ok ? "ok" : "error")}
      ${(v.errors || []).map((e) => `<div class="err">✕ ${esc(e)}</div>`).join("")}${(v.warnings || []).map((w) => `<div class="muted">! ${esc(w)}</div>`).join("")}
      <details><summary>contenu détecté</summary><pre>${esc(JSON.stringify(r.detected, null, 1))}</pre></details></div>`;
  };
  $("#impgo").addEventListener("click", async () => {
    const path = $("#imppath").value.trim();
    if (!path) return;
    $("#impout").innerHTML = `<div class="muted">import et validation en cours…</div>`;
    try { showImport(await post("/api/imports/path", { path })); await load(); } catch (e) { $("#impout").innerHTML = `<div class="banner bad">${esc(e.message)}</div>`; }
  });
  $("#impup").addEventListener("click", () => {
    const file = $("#impfile").files[0];
    if (!file) return;
    const fd = new FormData(); fd.append("file", file);
    const xhr = new XMLHttpRequest();
    xhr.open("POST", API + "/api/imports/upload");
    const h = headers(false); Object.entries(h).forEach(([k, v]) => xhr.setRequestHeader(k, v));
    xhr.setRequestHeader("X-Orion-Studio", "1");
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) $("#impout").innerHTML = `<div class="bar"><i style="width:${(100 * e.loaded / e.total).toFixed(1)}%"></i></div><div class="muted">${bytes(e.loaded)} / ${bytes(e.total)}</div>`; };
    xhr.onload = async () => {
      let r = {}; try { r = JSON.parse(xhr.responseText); } catch (_) { /* not JSON */ }
      if (xhr.status >= 200 && xhr.status < 300) { showImport(r); await load(); }
      else $("#impout").innerHTML = `<div class="banner bad">${esc(r.detail || xhr.statusText)}</div>`;
    };
    xhr.onerror = () => { $("#impout").innerHTML = `<div class="banner bad">échec réseau pendant le téléversement</div>`; };
    xhr.send(fd);
  });
}
function modelCard(m) {
  const arts = m.artifacts.map((a) => `<li><code>${esc(a.kind)}</code> ${esc(a.location.startsWith("tinker://") ? a.location : shortPath(a.location, 3))}${a.expires ? ` <span class="muted">expire ${esc(new Date(a.expires).toLocaleString("fr-FR"))}</span>` : ""}</li>`).join("");
  const nEval = REG.evals.filter((e) => e.model_id === m.id).length;
  const fig = m.artifacts.some((a) => a.kind === "figure") ? `<details><summary>Figure</summary><img alt="figure ${esc(m.name)}" style="width:100%" src="${API}/api/artifact-figure/${encodeURIComponent(m.id)}"></details>` : "";
  return `<div class="card"><h3>${esc(m.name)}</h3>
    <div class="sub">${status(m.status)} <code>${esc(m.id)}</code> · ${esc(m.family)}${m.parent ? ` · parent <code>${esc(m.parent)}</code>` : ""}</div>
    ${m.description ? `<div class="sub">${esc(m.description)}</div>` : ""}
    <div>${m.tags.map((t) => `<span class="tag">${esc(t)}</span>`).join("")}</div>
    <details><summary>Architecture</summary><pre>${esc(JSON.stringify(m.architecture, null, 1))}</pre></details>
    <details ${m.metrics.length ? "open" : ""}><summary>Métriques (${m.metrics.length})</summary>${metricTable(m.metrics)}</details>
    <details><summary>Artefacts (${m.artifacts.length}) · runs (${m.runs.length}) · évaluations (${nEval})</summary>${arts ? `<ul class="notes">${arts}</ul>` : `<div class="muted">aucun</div>`}${m.runs.map((r) => `<div><code>${esc(r)}</code></div>`).join("")}</details>
    ${fig}${notes(m.notes)}
    ${L.servable(m) ? `<div class="row" style="margin-top:8px"><button class="btn small" data-try="${esc(m.id)}">Tester dans le Playground</button></div>` : ""}</div>`;
}

/* ------------------------------------------------------------------ reasoning */
function renderReasoning() {
  const servable = REG.models.filter(L.servable);
  let html = `<h2>Reasoning Studio</h2><p class="lead">Un problème, un modèle, une stratégie de décodage : chaque échantillon, la réponse extraite et le vote majoritaire (self-consistency, Wang et al. 2023). Les gabarits reproduisent exactement les prompts d'entraînement ORION.</p>`;
  if (!servable.length) { $("#reasoning").innerHTML = html + empty("Aucun modèle servable."); return; }
  html += `<div class="two"><div class="card">
    <label>Modèle<select id="rsm">${modelOptions(() => true, servable[0].id)}</select></label>
    <div class="row" style="margin-top:8px">
      <label>gabarit<select id="rst"><option value="">par défaut du modèle</option><option value="orion_math">ORION math (\\boxed{})</option><option value="gsm8k_qlora">GSM8K #### (QLoRA)</option><option value="raw">texte brut</option></select></label>
      <label>stratégie<select id="rss"><option value="greedy">greedy</option><option value="self_consistency">self-consistency</option></select></label>
      <label>k<input id="rsk" type="number" value="5" min="2" max="16" style="width:60px"></label>
    </div><div class="row" style="margin-top:6px">
      <label>température<input id="rstemp" type="number" value="0.7" step="0.1" min="0" max="2" style="width:80px"></label>
      <label>max tokens<input id="rsn" type="number" value="512" min="1" max="4096" style="width:80px"></label>
      <label>seed<input id="rsseed" type="number" style="width:80px"></label>
      <label>effort (GPT-OSS)<select id="rseff"><option>low</option><option>medium</option><option>high</option></select></label>
    </div>
    <label style="margin-top:8px">problème<textarea id="rsp">Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?</textarea></label>
    <label style="margin-top:6px">réponse attendue (optionnelle, pour la vérification)<input id="rsg" placeholder="72"></label>
    <div class="row" style="margin-top:8px"><button class="btn primary" id="rsgo">Résoudre</button></div>
    <div class="muted" style="margin-top:6px">L'exemple est le premier problème du split <i>train</i> de GSM8K (réponse 72).</div>
  </div><div class="card" id="rsout">${empty("Le résultat apparaîtra ici.")}</div></div>`;
  $("#reasoning").innerHTML = html;
  $("#rsgo").addEventListener("click", async () => {
    const m = REG.models.find((x) => x.id === $("#rsm").value);
    const body = { model: m.id, problem: $("#rsp").value, strategy: $("#rss").value, k: num("#rsk"), temperature: num("#rstemp") ?? 0.7, max_new_tokens: num("#rsn"), seed: num("#rsseed"), gold: $("#rsg").value.trim() || null };
    if ($("#rst").value) body.template = $("#rst").value;
    if (m.backend === "tinker") {
      body.reasoning_effort = $("#rseff").value;
      if (!REG.health.tinker_inference.enabled) { $("#rsout").innerHTML = `<div class="banner warn">${esc(REG.health.tinker_inference.reason)}</div>`; return; }
      if (!confirm(`Appel Tinker FACTURÉ (${body.strategy === "greedy" ? 1 : body.k} échantillon(s), ≤ ${body.max_new_tokens} tokens chacun). Continuer ?`)) return;
    }
    $("#rsgo").disabled = true;
    $("#rsout").innerHTML = `<div class="muted">génération en cours (${body.strategy === "greedy" ? "1 échantillon" : body.k + " échantillons"})…</div>`;
    try {
      const r = await post("/api/reasoning/solve", body);
      const mark = (c) => (c === true ? `<span class="ok-mark">✓ correct</span>` : c === false ? `<span class="ko-mark">✕ incorrect</span>` : c === null ? "" : `<span class="muted">indécidé</span>`);
      $("#rsout").innerHTML = `<div class="sub">${esc(r.strategy)} · gabarit ${esc(r.template_label)} · ${esc(r.backend)}</div>
        <div class="answer">${r.answer != null ? esc(r.answer) : "<span class='muted'>aucune réponse extraite</span>"} ${body.gold ? mark(r.correct) : ""}</div>
        <div class="stats"><span>accord <b>${pct(r.agreement)}</b></span><span>sans réponse <b>${fmt(r.no_answer)}</b>/${r.samples.length}</span><span>latence <b>${seconds(r.latency_s)}</b></span><span>prompt <b>${fmt(r.prompt_tokens)}</b> tokens</span>${r.cost_usd_upper_bound ? `<span>coût ≈ <b>$${r.cost_usd_upper_bound.toFixed(5)}</b></span>` : ""}</div>
        ${Object.keys(r.vote_shares).length > 1 ? `<table style="margin-top:8px"><tr><th>réponse</th><th class="num">part des votes</th><th></th></tr>${Object.entries(r.vote_shares).sort((a, b) => b[1] - a[1]).map(([a, s]) => `<tr><td><code>${esc(a)}</code></td><td class="num">${pct(s)}</td><td style="width:40%"><div class="bar"><i style="width:${100 * s}%"></i></div></td></tr>`).join("")}</table>` : ""}
        ${r.samples.map((s, i) => `<div class="sample"><div class="sub">échantillon ${i + 1} · réponse <code>${esc(s.answer ?? "—")}</code> ${mark(s.correct)} · ${fmt(s.tokens)} tokens · arrêt ${esc(s.stop_reason)}</div>${s.reasoning ? `<details><summary>raisonnement (canal analysis)</summary><pre>${esc(s.reasoning)}</pre></details>` : ""}<pre>${esc(s.text)}</pre></div>`).join("")}`;
    } catch (e) { $("#rsout").innerHTML = `<div class="banner bad">${esc(e.message)}</div>`; }
    $("#rsgo").disabled = false;
  });
}

/* ------------------------------------------------------------------ agents (explicitly unavailable) */
function renderAgents() {
  const harmony = REG.models.filter((m) => m.serving && m.serving.renderer === "harmony");
  $("#agents").innerHTML = `<h2>Agent Studio</h2>
  <div class="banner warn"><b>Non disponible : aucun runtime d'agent n'est implémenté dans ORION à ce jour.</b> Cette page n'affiche donc ni outils, ni traces, ni scores d'agent.</div>
  <div class="card"><h3>Ce qui existe et ce qui manque</h3><ul class="notes">
    <li>Existe : le format Harmony (GPT-OSS) prévoit les appels d'outils (canal <code>commentary</code>, <code>&lt;|call|&gt;</code>) ; le Studio arrête déjà la génération sur <code>&lt;|call|&gt;</code>.</li>
    <li>Existe : un exécuteur Python limité (<code>orion.reasoning.code_sandbox</code>), qui <b>n'est pas</b> une frontière de sécurité (pas d'isolation réseau / appels système).</li>
    <li>Manque : la boucle agent (rendu des définitions d'outils, exécution, réinjection des résultats), un bac à sable isolé (conteneur sans réseau), et une évaluation d'agent.</li>
    <li>Coût : un agent sur GPT-OSS-120B ferait plusieurs appels Tinker facturés par tâche : à n'activer qu'avec votre accord explicite et un budget.</li>
  </ul></div>
  <div class="card"><h3>Modèles compatibles appels d'outils (format Harmony)</h3>${harmony.length ? `<table>${harmony.map((m) => `<tr><td>${esc(m.name)}</td><td>${status(m.status)}</td></tr>`).join("")}</table>` : empty("aucun")}</div>`;
}

/* ------------------------------------------------------------------ training */
const PAIRS = [["train_loss", "val_loss", "Perte (entropie croisée)"], ["train_nll", "val_nll", "NLL par token"], ["loss", "eval_loss", "Perte (Trainer HF)"]];
function chartGroups(run) {
  const by = Object.fromEntries(run.series.filter((s) => !s.name.startsWith("by_tokens.")).map((s) => [s.name, s]));
  const groups = [];
  for (const [a, b, title] of PAIRS) {
    const g = [by[a], by[b]].filter(Boolean);
    if (g.length) { groups.push({ title, series: g }); delete by[a]; delete by[b]; }
  }
  Object.values(by).forEach((s) => groups.push({ title: s.name, series: [s] }));
  return groups;
}
function renderTraining() {
  const runs = REG.runs;
  let html = `<h2>Training Studio</h2><p class="lead">Courbes d'entraînement lues dans les fichiers d'historique (aucune interpolation). Ce Studio ne lance ni ne modifie aucun entraînement Kaggle, Colab ou Tinker.</p>`;
  if (!runs.length) { $("#training").innerHTML = html + empty("Aucun run configuré."); return; }
  const saved = localStorage.getItem("orion_run");
  const sel = runs.some((r) => r.id === saved) ? saved : (runs.find((r) => r.series.length) || runs[0]).id;
  html += `<div class="row" style="margin-bottom:12px"><label>Run<select id="runsel">${runs.map((r) => `<option value="${esc(r.id)}" ${r.id === sel ? "selected" : ""}>${esc(r.title || r.id)} (${esc(L.STATUS_FR[r.status] || r.status)}, ${r.series.length} séries)</option>`).join("")}</select></label>
    <label>Vue<select id="viewsel"><option value="chart">graphiques</option><option value="table">tableau</option></select></label></div><div id="runbody"></div>`;
  $("#training").innerHTML = html;
  const draw = () => {
    const run = runs.find((r) => r.id === $("#runsel").value);
    localStorage.setItem("orion_run", run.id);
    let b = `<div class="card"><h3>${esc(run.title || run.id)} ${status(run.status)}</h3>
      <div class="sub">modèle <code>${esc(run.model_id || "—")}</code> · type ${esc(run.kind)} · sources : ${run.sources.map((s) => `<code title="sha256 ${esc(s.sha256)}">${esc(shortPath(s.path))}</code>`).join(", ") || "aucune"}</div>
      ${notes(run.notes)}${run.summary.length ? `<details open><summary>Résumé (${run.summary.length})</summary>${metricTable(run.summary)}</details>` : ""}
      ${run.events.length ? `<details open><summary>Alertes (${run.events.length})</summary><ul class="notes">${run.events.map((e) => `<li>step ${esc(e.step)} : ${esc((e.alerts || []).join(", "))}</li>`).join("")}</ul></details>` : ""}</div>`;
    if (!run.series.length) { $("#runbody").innerHTML = b + empty("Pas de courbes pour ce run : elles apparaîtront dès que son historique sera importé (le pilot Tinker n'enregistre pas de courbe ; le SFT et le GRPO, oui)."); return; }
    const groups = chartGroups(run);
    if ($("#viewsel").value === "table") {
      b += groups.map((g) => `<div class="card scroll"><h3>${esc(g.title)}</h3><table><tr><th class="num">step</th>${g.series.map((s) => `<th class="num">${esc(s.name)}</th>`).join("")}</tr>${tableRows(g.series)}</table></div>`).join("");
      $("#runbody").innerHTML = b; return;
    }
    b += `<div class="charts">${groups.map((g, i) => `<div class="card chart"><h3>${esc(g.title)}</h3>${g.series.length > 1 ? `<div class="legend">${g.series.map((s, k) => `<span><i style="background:var(--series-${k + 1})"></i>${esc(s.name)}</span>`).join("")}</div>` : ""}<svg id="ch${i}" role="img" aria-label="${esc(g.title)}"></svg></div>`).join("")}</div>`;
    $("#runbody").innerHTML = b;
    groups.forEach((g, i) => lineChart($("#ch" + i), g.series));
  };
  $("#runsel").addEventListener("change", draw); $("#viewsel").addEventListener("change", draw); draw();
}
function tableRows(series) {
  const steps = [...new Set(series.flatMap((s) => s.steps))].sort((a, b) => a - b);
  const maps = series.map((s) => new Map(s.steps.map((x, i) => [x, s.values[i]])));
  return steps.map((x) => `<tr><td class="num">${fmt(x)}</td>${maps.map((m) => `<td class="num">${m.has(x) ? fmt(m.get(x), 5) : ""}</td>`).join("")}</tr>`).join("");
}
function lineChart(svg, series) {
  const W = svg.clientWidth || 440, H = 240, m = { l: 56, r: 14, t: 10, b: 26 };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const xs = series.flatMap((s) => s.steps), ys = series.flatMap((s) => s.values);
  const x0 = Math.min(...xs), x1 = Math.max(...xs); let y0 = Math.min(...ys), y1 = Math.max(...ys);
  const pad = (y1 - y0) * 0.06 || Math.abs(y1) * 0.06 || 1; y0 -= pad; y1 += pad;
  const X = (v) => m.l + (x1 === x0 ? 0.5 : (v - x0) / (x1 - x0)) * (W - m.l - m.r);
  const Y = (v) => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);
  let g = "";
  L.niceTicks(y0, y1).forEach((t) => { g += `<line class="gridline" x1="${m.l}" x2="${W - m.r}" y1="${Y(t)}" y2="${Y(t)}"/><g class="axis"><text x="${m.l - 6}" y="${Y(t) + 4}" text-anchor="end">${fmt(t, 3)}</text></g>`; });
  L.niceTicks(x0, x1, 6).forEach((t) => { if (t >= x0 && t <= x1) g += `<g class="axis"><text x="${X(t)}" y="${H - 8}" text-anchor="middle">${fmt(t, 4)}</text></g>`; });
  series.forEach((s, k) => {
    const pts = s.steps.map((x, i) => `${X(x).toFixed(1)},${Y(s.values[i]).toFixed(1)}`).join(" ");
    g += `<polyline fill="none" stroke="var(--series-${k + 1})" stroke-width="2" stroke-linejoin="round" points="${pts}"/>`;
    if (s.steps.length <= 40) s.steps.forEach((x, i) => { g += `<circle cx="${X(x)}" cy="${Y(s.values[i])}" r="4" fill="var(--series-${k + 1})" stroke="var(--surface-1)" stroke-width="2"/>`; });
  });
  g += `<line class="crosshair" y1="${m.t}" y2="${H - m.b}" visibility="hidden"/><rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="transparent"/>`;
  svg.innerHTML = g;
  const tip = $("#tooltip"), cross = svg.querySelector(".crosshair");
  const allSteps = [...new Set(xs)].sort((a, b) => a - b);
  svg.addEventListener("mousemove", (ev) => {
    const r = svg.getBoundingClientRect(), px = ((ev.clientX - r.left) / r.width) * W;
    const xv = x0 + ((px - m.l) / (W - m.l - m.r)) * (x1 - x0);
    const near = allSteps.reduce((a, b) => (Math.abs(b - xv) < Math.abs(a - xv) ? b : a), allSteps[0]);
    cross.setAttribute("x1", X(near)); cross.setAttribute("x2", X(near)); cross.setAttribute("visibility", "visible");
    const lines = series.map((s, k) => { const i = s.steps.indexOf(near); return i < 0 ? "" : `<div><span style="color:var(--series-${k + 1})">■</span> ${esc(s.name)} : <b>${fmt(s.values[i], 6)}</b></div>`; }).join("");
    tip.innerHTML = `<div class="muted">step ${fmt(near)}</div>${lines}`; tip.hidden = false;
    tip.style.left = Math.min(ev.clientX + 14, innerWidth - 240) + "px"; tip.style.top = ev.clientY + 12 + "px";
  });
  svg.addEventListener("mouseleave", () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); });
}

/* ------------------------------------------------------------------ datasets */
function renderDatasets() {
  const ds = REG.datasets;
  let html = `<h2>Dataset Studio</h2><p class="lead">Jeux de données décrits par les fichiers de résultats importés (tailles, empreintes, décontamination) et configurations de pipeline déclarées.</p>`;
  if (!ds.length) { $("#datasets").innerHTML = html + empty("Aucun jeu de données décrit pour l'instant."); return; }
  const files = ds.filter((d) => d.provenance === "file"), cfgs = ds.filter((d) => d.provenance !== "file");
  if (files.length) html += `<div class="card scroll"><h3>Issus des fichiers de résultats</h3><table><tr><th>jeu</th><th>rôle</th><th class="num">taille</th><th>détails</th><th>utilisé par</th><th>origine</th></tr>
    ${files.map((d) => `<tr><td>${esc(d.name)}<div class="muted">${esc(d.id)}</div></td><td>${esc(d.role)}</td><td class="num">${fmt(d.size)} <span class="muted">${esc(d.unit)}</span></td>
      <td class="muted">${Object.entries(d.detail).filter(([, v]) => v !== null && v !== undefined).map(([k, v]) => `${esc(k)} : <code>${esc(typeof v === "object" ? JSON.stringify(v) : v)}</code>`).join("<br>")}</td>
      <td>${d.used_by.map((u) => `<div>${esc(modelName(u))}</div>`).join("") || "—"}</td><td>${prov(d)}</td></tr>`).join("")}</table></div>`;
  if (cfgs.length) html += `<div class="card"><h3>Pipelines déclarés (non construits)</h3>${cfgs.map((d) => `<div style="margin-bottom:10px"><b>${esc(d.name)}</b> ${prov(d)}<pre>${esc(JSON.stringify(d.detail, null, 1))}</pre>${notes(d.notes)}</div>`).join("")}</div>`;
  $("#datasets").innerHTML = html;
}

/* ------------------------------------------------------------------ evaluations */
function renderEvals() {
  const ev = REG.evals;
  let html = `<h2>Evaluation Lab</h2><p class="lead">Exactitude recalculée à partir des réponses item par item (fichiers <code>eval/*.jsonl</code>, prédictions QLoRA), avec intervalle de Wilson à 95 %. Les petits échantillons (n = 30 au pilot) ont des intervalles larges : ne pas sur-interpréter.</p>`;
  if (!ev.length) { $("#evals").innerHTML = html + empty("Aucun fichier d'évaluation ingéré."); return; }
  const rows = [...ev].sort((a, b) => (a.model_id || "").localeCompare(b.model_id || "") || a.benchmark.localeCompare(b.benchmark));
  html += `<div class="card"><h3>Exactitude et IC95 (Wilson)</h3><svg id="evchart" role="img" aria-label="Exactitude par évaluation avec intervalle de confiance" style="width:100%;height:${40 + rows.length * 34}px"></svg></div>`;
  html += `<div class="card scroll"><table><tr><th>modèle</th><th>évaluation</th><th class="num">n</th><th class="num">exactitude</th><th class="num">IC95</th><th class="num">sans réponse</th><th class="num">troncature</th><th class="num">tokens moy.</th></tr>
  ${rows.map((e) => `<tr><td>${esc(modelName(e.model_id))}</td><td><code title="${esc(e.source.path)}\nsha256 ${esc(e.source.sha256)}">${esc(e.id)}</code>
    ${e.extra.by_level && Object.keys(e.extra.by_level).length ? `<details><summary>par niveau</summary>${Object.entries(e.extra.by_level).map(([lv, s]) => `<div class="muted">niveau ${esc(lv)} : ${s.correct}/${s.n} (${pct(s.accuracy)})</div>`).join("")}</details>` : ""}</td>
    <td class="num">${fmt(e.n)}</td><td class="num">${pct(e.accuracy)} <span class="muted">(${e.correct}/${e.n})</span></td>
    <td class="num">${e.ci95 ? `[${pct(e.ci95[0])} ; ${pct(e.ci95[1])}]` : "—"}</td><td class="num">${pct(e.extra.no_answer_rate)}</td><td class="num">${pct(e.extra.truncation_rate)}</td><td class="num">${fmt(e.extra.mean_tokens, 4)}</td></tr>`).join("")}</table></div>`;
  $("#evals").innerHTML = html;
  ciChart($("#evchart"), rows);
}
function ciChart(svg, rows) {
  const W = svg.clientWidth || 800, rowH = 34, m = { l: Math.min(340, W * 0.42), r: 130, t: 24, b: 10 };
  const H = m.t + rows.length * rowH + m.b;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const X = (v) => m.l + v * (W - m.l - m.r);
  let g = "";
  [0, 0.25, 0.5, 0.75, 1].forEach((t) => { g += `<line class="gridline" x1="${X(t)}" x2="${X(t)}" y1="${m.t - 6}" y2="${H - m.b}"/><text x="${X(t)}" y="${m.t - 10}" text-anchor="middle">${t * 100} %</text>`; });
  rows.forEach((e, i) => {
    const y = m.t + i * rowH + rowH / 2;
    const [lo, hi] = e.ci95 || [e.accuracy, e.accuracy];
    g += `<text x="${m.l - 10}" y="${y + 4}" text-anchor="end">${esc(modelName(e.model_id).slice(0, 34))} · ${esc(e.benchmark)}</text>`;
    g += `<line x1="${X(lo)}" x2="${X(hi)}" y1="${y}" y2="${y}" stroke="var(--series-1)" stroke-width="2" stroke-linecap="round"/>`;
    g += `<circle cx="${X(e.accuracy)}" cy="${y}" r="5" fill="var(--series-1)" stroke="var(--surface-1)" stroke-width="2"/>`;
    g += `<text x="${X(1) + 10}" y="${y + 4}">${pct(e.accuracy)} (${e.correct}/${e.n})</text>`;
    g += `<rect data-i="${i}" x="0" y="${y - rowH / 2}" width="${W}" height="${rowH}" fill="transparent"/>`;
  });
  svg.innerHTML = g;
  const tip = $("#tooltip");
  svg.querySelectorAll("rect[data-i]").forEach((r) => {
    r.addEventListener("mousemove", (ev) => {
      const e = rows[+r.dataset.i];
      tip.innerHTML = `<b>${esc(e.id)}</b><div>exactitude ${pct(e.accuracy)} (${e.correct}/${e.n})</div><div>IC95 ${e.ci95 ? `[${pct(e.ci95[0])} ; ${pct(e.ci95[1])}]` : "—"}</div><div class="muted">${esc(shortPath(e.source.path, 3))}</div>`;
      tip.hidden = false; tip.style.left = Math.min(ev.clientX + 14, innerWidth - 300) + "px"; tip.style.top = ev.clientY + 12 + "px";
    });
    r.addEventListener("mouseleave", () => (tip.hidden = true));
  });
}

/* ------------------------------------------------------------------ research center */
let RTAB = "experiments";
function renderResearch() {
  $("#research").innerHTML = `<h2>Research Center</h2><p class="lead">Expériences planifiées, résultats importés (figures et rapports générés par les notebooks) et documentation du projet.</p>
    <div class="tabs" role="tablist">${[["experiments", "Expériences"], ["imports", "Résultats importés"], ["docs", "Documents"]].map(([k, l]) => `<button role="tab" data-rt="${k}" aria-selected="${RTAB === k}">${l}</button>`).join("")}</div><div id="rtbody"></div>`;
  $$("#research [data-rt]").forEach((b) => b.addEventListener("click", () => { RTAB = b.dataset.rt; renderResearch(); }));
  if (RTAB === "experiments") researchExperiments();
  else if (RTAB === "imports") researchImports();
  else researchDocs();
}
function researchExperiments() {
  const ex = REG.experiments;
  if (!ex.length) { $("#rtbody").innerHTML = empty("Aucune expérience déclarée."); return; }
  $("#rtbody").innerHTML = ex.map((e) => `<div class="card"><h3>${esc(e.title)} ${status(e.status)}</h3>
    <div class="sub"><code>${esc(e.id)}</code> · spécification <code>${esc(shortPath(e.spec_path, 1))}</code> · prix relevés le ${esc(e.plan.prices_retrieved)}</div>
    <div class="scroll"><table><tr><th>bras</th><th>rôle</th><th>modèle Tinker</th><th class="num">majorant $</th><th>écarts de protocole vs référence</th></tr>
    ${e.plan.arms.map((a) => `<tr><td>${esc(a.id)}${a.enabled ? "" : " <span class='muted'>(désactivé)</span>"}</td><td>${esc(a.role)}</td><td><code>${esc(a.tinker_id)}</code></td>
      <td class="num">${a.already_funded ? "déjà financé" : "$" + a.usd_upper_bound.toFixed(2)}${a.usd_upper_bound_if_paid_id !== undefined ? `<br><span class="muted">id payant : $${a.usd_upper_bound_if_paid_id.toFixed(2)}</span>` : ""}</td>
      <td>${Object.keys(a.protocol_differences_vs_reference).length ? esc(JSON.stringify(a.protocol_differences_vs_reference)) : "aucun (protocole apparié)"}</td></tr>`).join("")}</table></div>
    ${Object.entries(e.plan.observed_matching || {}).map(([k, v]) => `<div class="sub" style="margin-top:8px">Appariement observé <code>${esc(k)}</code> sur <code>${esc(v.run)}</code> : ${v.observed != null ? fmt(v.observed) : "pas encore observé"} (${esc(v.status)})</div>`).join("")}
    ${e.plan.arms.filter((a) => a.notebook_cell).map((a) => `<details><summary>Cellule à coller dans le notebook (${esc(a.id)})</summary><pre>${esc(a.notebook_cell)}</pre></details>`).join("")}
    <div class="sub">Lancement : ${esc(e.plan.launch)} — <b>aucune expérience n'est lancée depuis le Studio.</b></div>${notes(e.notes)}</div>`).join("");
}
function researchImports() {
  if (!REG.imports.length) { $("#rtbody").innerHTML = empty("Aucune archive importée."); return; }
  $("#rtbody").innerHTML = REG.imports.map((i) => `<div class="card"><h3>${esc(i.archive.name)} <span class="muted">(${esc(i.kind)})</span></h3>
    <div class="sub">importée le ${esc(new Date(i.imported_at).toLocaleString("fr-FR"))} · ${fmt(i.files)} fichiers · sha256 <code>${esc(String(i.archive.sha256).slice(0, 16))}…</code></div>
    ${i.documents.map((d) => `<button class="btn small" data-doc="imports/${esc(i.slug)}/${esc(d)}">Lire ${esc(d)}</button>`).join(" ")}
    ${i.figures.filter((f) => f.endsWith(".png")).length ? `<div class="figs" style="margin-top:10px">${i.figures.filter((f) => f.endsWith(".png")).map((f) => `<figure style="margin:0"><img loading="lazy" alt="${esc(f)}" src="${API}/api/files/${encodeURIComponent(i.slug)}/${f.split("/").map(encodeURIComponent).join("/")}"><figcaption class="muted">${esc(f)} — figure générée par le notebook</figcaption></figure>`).join("")}</div>` : ""}
  </div>`).join("");
  $$("#rtbody [data-doc]").forEach((b) => b.addEventListener("click", () => { RTAB = "docs"; renderResearch(); openDoc(b.dataset.doc); }));
}
async function researchDocs() {
  $("#rtbody").innerHTML = `<div class="two"><div class="card" id="doclist"><div class="muted">chargement…</div></div><div class="card doc" id="docview">${empty("Sélectionnez un document.")}</div></div>`;
  try {
    const docs = await api("/api/research/documents");
    const grp = { import: "Résultats importés", result: "Résultats bruts (docs/results)", doc: "Documentation" };
    $("#doclist").innerHTML = Object.entries(grp).map(([g, label]) => {
      const ds = docs.filter((d) => d.group === g);
      return ds.length ? `<h3>${label}</h3>${ds.map((d) => `<div><a href="#research" data-doc="${esc(d.id)}">${esc(d.id)}</a> <span class="muted">${bytes(d.size_bytes)}</span></div>`).join("")}` : "";
    }).join("");
    $$("#doclist [data-doc]").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); openDoc(a.dataset.doc); }));
  } catch (e) { $("#doclist").innerHTML = `<span class="err">${esc(e.message)}</span>`; }
}
async function openDoc(id) {
  const view = $("#docview");
  if (!view) return;
  view.innerHTML = `<div class="muted">chargement…</div>`;
  try {
    const text = await api("/api/research/documents/" + id.split("/").map(encodeURIComponent).join("/"));
    view.innerHTML = `<div class="sub"><code>${esc(id)}</code></div>` + (id.endsWith(".md") ? L.markdown(text) : `<pre>${esc(typeof text === "string" ? text : JSON.stringify(text, null, 1))}</pre>`);
  } catch (e) { view.innerHTML = `<span class="err">${esc(e.message)}</span>`; }
}

/* ------------------------------------------------------------------ infrastructure */
async function renderInfra() {
  let sys, health;
  try { [sys, health] = await Promise.all([api("/api/system"), api("/api/health")]); } catch (e) { $("#infra").innerHTML = `<div class="banner bad">${esc(e.message)}</div>`; return; }
  const c = REG.costs, t = health.tinker_inference;
  const mem = sys.memory;
  const tile = (v, l) => `<div class="card kpi"><div class="v">${v}</div><div class="l">${l}</div></div>`;
  let html = `<h2>Infrastructure Monitoring</h2><p class="lead">Mesures de l'hôte et du processus API, rafraîchies toutes les 5 s tant que cette page est ouverte.</p><div class="kpis">
    ${tile(health.status === "ok" ? "✓ ok" : "✕", "santé de l'API")}
    ${tile(mem ? `${fmt(mem.process_rss_gb, 3)} Go` : "—", "mémoire du processus API")}
    ${tile(mem ? `${fmt(mem.available_gb, 3)} / ${fmt(mem.total_gb, 3)} Go` : "—", "RAM disponible / totale")}
    ${tile(sys.cpu_percent != null ? pct(sys.cpu_percent / 100, 0) : "—", `CPU (${sys.cpu_count} cœurs logiques)`)}
    ${tile(sys.torch.cuda_available ? esc(sys.torch.cuda_device) : "CPU", `PyTorch ${esc(sys.torch.version)}`)}
    ${tile(seconds(sys.uptime_s), "uptime de l'API")}
  </div>`;
  const lowDisk = sys.disks.filter((d) => d.free_gb < 2);
  if (lowDisk.length) html += `<div class="banner bad">Espace disque critique : ${lowDisk.map((d) => `${esc(d.path)} — ${fmt(d.free_gb, 3)} Go libres`).join(", ")}. Les téléchargements de modèles vont dans <code>${esc(sys.hf_cache_dir || "HF_HOME non défini")}</code>.</div>`;
  html += `<div class="grid">
  <div class="card"><h3>Environnement</h3><table>
    <tr><td>plateforme</td><td>${esc(sys.platform)}</td></tr><tr><td>Python</td><td>${esc(sys.python)} <span class="muted">${esc(sys.executable)}</span></td></tr>
    ${Object.entries(sys.packages).map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v || "non installé")}</td></tr>`).join("")}
    <tr><td>cache Hugging Face</td><td><code>${esc(sys.hf_cache_dir || "défaut")}</code></td></tr></table></div>
  <div class="card"><h3>Disques</h3><table><tr><th>chemin</th><th class="num">libre</th><th class="num">total</th><th></th></tr>${sys.disks.map((d) => `<tr><td><code>${esc(d.path)}</code></td><td class="num">${fmt(d.free_gb, 3)} Go</td><td class="num">${fmt(d.total_gb, 3)} Go</td><td style="width:30%"><div class="bar"><i style="width:${100 * (1 - d.free_gb / d.total_gb)}%"></i></div></td></tr>`).join("")}</table></div>
  <div class="card"><h3>Inférence Tinker ${status(t.enabled ? "available" : "pending")}</h3><div class="sub">${esc(t.reason)}</div>
    <table><tr><td>ORION_ALLOW_PAID_RUN</td><td>${sys.env.ORION_ALLOW_PAID_RUN ? "1 (autorisé)" : "non défini (refus)"}</td></tr>
    <tr><td>TINKER_API_KEY</td><td>${sys.env.TINKER_API_KEY_present ? "présente dans l'environnement (valeur jamais lue par l'UI)" : "absente"}</td></tr>
    <tr><td>budget de session</td><td>$${fmt(t.budget_usd)} · engagé (estimation) $${fmt(t.committed_usd_estimate)} · ${fmt(t.calls)} appel(s)</td></tr>
    <tr><td>jeton d'API Studio</td><td>${sys.env.ORION_STUDIO_TOKEN_set ? "exigé" : "non exigé (écoute locale)"}</td></tr></table></div>
  </div>`;
  const loaded = Object.entries(sys.loaded_backends);
  html += `<div class="card" style="margin-top:14px"><h3>Modèles chargés en mémoire (${loaded.length})</h3>${loaded.length ? `<table><tr><th>modèle</th><th>backend</th><th>périphérique</th><th class="num">paramètres</th><th></th></tr>${loaded.map(([id, i]) => `<tr><td>${esc(modelName(id))}</td><td>${esc(i.backend)}</td><td>${esc(i.device || "distant")}</td><td class="num">${fmt(i.parameters_loaded)}</td><td><button class="btn small" data-unload="${esc(id)}">décharger</button></td></tr>`).join("")}</table>` : empty("Aucun modèle chargé : le premier appel d'un modèle le charge.")}</div>`;
  const st = Object.entries(sys.inference_stats);
  html += `<div class="card"><h3>Latence d'inférence mesurée (ce processus)</h3>${st.length ? `<div class="scroll"><table><tr><th>modèle</th><th class="num">requêtes</th><th class="num">erreurs</th><th class="num">chargement</th><th class="num">latence moy.</th><th class="num">dernière</th><th class="num">1er token</th><th class="num">tok/s</th><th>dernière erreur</th></tr>
    ${st.map(([id, s]) => `<tr><td>${esc(modelName(id))}</td><td class="num">${fmt(s.requests)}</td><td class="num">${fmt(s.errors)}</td><td class="num">${seconds(s.load_seconds)}</td><td class="num">${seconds(s.mean_latency_s)}</td><td class="num">${seconds(s.last_latency_s)}</td><td class="num">${seconds(s.last_ttft_s)}</td><td class="num">${s.last_tokens_per_s ? fmt(s.last_tokens_per_s, 3) : "—"}</td><td class="muted">${esc(s.last_error || "")}</td></tr>`).join("")}</table></div>` : empty("Aucune requête d'inférence depuis le démarrage.")}</div>`;
  html += `<div class="card scroll"><h3>Coûts Tinker des notebooks (ledger local)</h3>${c.length ? `<table><tr><th>étape</th><th class="num">engagé</th><th class="num">budget</th><th class="num">utilisation</th><th class="num">appels</th><th class="num">échecs</th><th>tokens</th></tr>
    ${c.map((x) => `<tr><td>${esc(x.stage)}</td><td class="num">$${x.committed_usd.toFixed(3)}</td><td class="num">${x.budget_usd != null ? "$" + x.budget_usd.toFixed(2) : "—"}</td><td class="num">${x.budget_usd ? pct(x.committed_usd / x.budget_usd) : "—"}</td><td class="num">${fmt(x.calls)}</td><td class="num">${fmt(x.failed_calls)}</td>
    <td>${Object.entries(x.tokens).map(([k, tk]) => `<code>${esc(k)}</code> prefill ${fmt(tk.prefill)} · sample ${fmt(tk.sample)} · train ${fmt(tk.train)}`).join("<br>")}</td></tr>`).join("")}</table>
    <div class="muted" style="margin-top:6px">Estimation locale conservatrice écrite par le CostLedger des notebooks : ce n'est pas une facture. Vérifiez la console Tinker.</div>` : empty("Aucun ledger importé.")}</div>`;
  if (PAGE !== "infra") return;
  $("#infra").innerHTML = html;
  $$("#infra [data-unload]").forEach((b) => b.addEventListener("click", async () => { await post(`/api/models/${encodeURIComponent(b.dataset.unload)}/unload`, {}); renderInfra(); }));
}

go(location.hash.slice(1) || "overview");
load();
