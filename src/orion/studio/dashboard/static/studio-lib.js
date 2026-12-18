/* ORION Studio dashboard: pure helpers (no DOM). Loaded by the page as window.OrionLib and by
   Node's test runner through module.exports (tests/frontend/studio-lib.test.mjs). */
(function (root, factory) {
  const lib = factory();
  if (typeof module === "object" && module.exports) module.exports = lib;
  else root.OrionLib = lib;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const esc = (v) =>
    String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const fmt = (v, d = 4) => {
    if (v === null || v === undefined || (typeof v === "number" && !Number.isFinite(v))) return "—";
    if (typeof v !== "number") return esc(v);
    if (Number.isInteger(v)) return v.toLocaleString("fr-FR");
    return Math.abs(v) >= 1000
      ? v.toLocaleString("fr-FR", { maximumFractionDigits: 1 })
      : v.toLocaleString("fr-FR", { maximumSignificantDigits: d });
  };

  const pct = (v, digits = 1) =>
    v === null || v === undefined || !Number.isFinite(v) ? "—" : (100 * v).toLocaleString("fr-FR", { maximumFractionDigits: digits }) + " %";

  const seconds = (s) => (s === null || s === undefined ? "—" : s < 1 ? `${Math.round(s * 1000)} ms` : `${s.toFixed(2)} s`);

  const bytes = (n) => {
    if (n === null || n === undefined) return "—";
    const u = ["o", "Ko", "Mo", "Go", "To"];
    let i = 0;
    while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
    return `${n.toLocaleString("fr-FR", { maximumFractionDigits: i ? 1 : 0 })} ${u[i]}`;
  };

  const shortPath = (p, parts = 2) => String(p ?? "").split(/[\\/]/).filter(Boolean).slice(-parts).join("/");

  function niceTicks(lo, hi, n = 5) {
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [];
    if (lo === hi) { lo -= 1; hi += 1; }
    const step = Math.pow(10, Math.floor(Math.log10((hi - lo) / n)));
    const err = (hi - lo) / n / step;
    const s = step * (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1);
    const out = [];
    for (let v = Math.ceil(lo / s) * s; v <= hi + 1e-12; v += s) out.push(+v.toPrecision(12));
    return out;
  }

  /* Server-sent events parser for fetch() streams. feed() accepts arbitrary chunks (an event may be
     split across chunks); onEvent(type, data) receives parsed JSON data (or the raw string). */
  function createSSEParser(onEvent) {
    let buf = "";
    const dispatch = (block) => {
      let type = "message";
      const data = [];
      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith(":")) continue;
        const i = line.indexOf(":");
        const field = i < 0 ? line : line.slice(0, i);
        const value = i < 0 ? "" : line.slice(i + 1).replace(/^ /, "");
        if (field === "event") type = value;
        else if (field === "data") data.push(value);
      }
      if (!data.length) return;
      const raw = data.join("\n");
      let parsed = raw;
      try { parsed = JSON.parse(raw); } catch (_) { /* keep raw */ }
      onEvent(type, parsed);
    };
    return {
      feed(chunk) {
        buf += chunk;
        let k;
        while ((k = buf.search(/\r?\n\r?\n/)) >= 0) {
          const block = buf.slice(0, k);
          buf = buf.slice(k).replace(/^\r?\n\r?\n/, "");
          if (block.trim()) dispatch(block);
        }
      },
      flush() { if (buf.trim()) dispatch(buf); buf = ""; },
    };
  }

  /* Minimal, safe Markdown: everything is escaped first; then headings, lists, code, bold, tables. */
  function markdown(src) {
    const lines = String(src ?? "").replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let inCode = false, list = null, table = [];
    const inline = (t) => esc(t)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
      .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<i>$2</i>");
    const closeList = () => { if (list) { out.push(`</${list}>`); list = null; } };
    const closeTable = () => {
      if (!table.length) return;
      const rows = table.filter((r) => !/^\s*\|?\s*:?-{2,}/.test(r));
      const cells = (r) => r.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      out.push("<table class=\"md\">" + rows.map((r, i) => `<tr>${cells(r).map((c) => (i ? `<td>${inline(c)}</td>` : `<th>${inline(c)}</th>`)).join("")}</tr>`).join("") + "</table>");
      table = [];
    };
    for (const line of lines) {
      if (line.startsWith("```")) { closeList(); closeTable(); out.push(inCode ? "</pre>" : "<pre>"); inCode = !inCode; continue; }
      if (inCode) { out.push(esc(line)); continue; }
      if (/^\s*\|.*\|\s*$/.test(line)) { closeList(); table.push(line); continue; }
      closeTable();
      const h = line.match(/^(#{1,4})\s+(.*)$/);
      if (h) { closeList(); out.push(`<h${h[1].length + 2}>${inline(h[2])}</h${h[1].length + 2}>`); continue; }
      const li = line.match(/^\s*(?:[-*]|\d+\.)\s+(.*)$/);
      if (li) {
        const kind = /^\s*\d+\./.test(line) ? "ol" : "ul";
        if (list !== kind) { closeList(); out.push(`<${kind}>`); list = kind; }
        out.push(`<li>${inline(li[1])}</li>`);
        continue;
      }
      closeList();
      if (line.trim()) out.push(`<p>${inline(line)}</p>`);
    }
    closeList(); closeTable();
    if (inCode) out.push("</pre>");
    return out.join("\n");
  }

  const STATUS_FR = {
    available: "disponible", pending: "en attente", missing_artifacts: "fichiers manquants", expired: "expiré",
    possibly_expired: "expiration possible", state_only: "état d'entraînement seul", completed: "terminé",
    in_progress: "en cours", unknown: "inconnu", planned: "planifiée", running: "en cours", confirmed: "confirmé",
    mismatch: "écart", unverified: "non vérifié", ok: "ok", error: "erreur", warning: "avertissement", info: "info",
  };
  const ICON = {
    available: "●", completed: "✓", confirmed: "✓", ok: "✓", pending: "○", planned: "○", unverified: "?",
    in_progress: "◐", running: "◐", missing_artifacts: "!", possibly_expired: "!", state_only: "◇", expired: "✕",
    mismatch: "✕", unknown: "?", error: "✕", warning: "!", info: "i",
  };
  const status = (s) => `<span class="status st-${esc(s)}">${ICON[s] || ""} ${esc(STATUS_FR[s] || s)}</span>`;

  /* Model ids usable in the Playground: servable status and a backend. */
  const servable = (m) => !!m.backend && ["available", "possibly_expired"].includes(m.status);

  return { esc, fmt, pct, seconds, bytes, shortPath, niceTicks, createSSEParser, markdown, STATUS_FR, ICON, status, servable };
});
