// Frontend unit tests (Node's built-in test runner, no dependency): node --test tests/frontend
import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const L = require("../../src/orion/studio/dashboard/static/studio-lib.js");

test("esc neutralises HTML", () => {
  assert.equal(L.esc(`<img src=x onerror="a('b')">&`), "&lt;img src=x onerror=&quot;a(&#39;b&#39;)&quot;&gt;&amp;");
  assert.equal(L.esc(null), "");
});

test("SSE parser handles events split across chunks", () => {
  const got = [];
  const p = L.createSSEParser((type, data) => got.push([type, data]));
  p.feed('event: start\ndata: {"type":"start","model":"m"}\n\nevent: del');
  p.feed('ta\ndata: {"type":"delta","text":"Hel"}\n');
  p.feed('\nevent: delta\r\ndata: {"type":"delta","text":"lo"}\r\n\r\n: comment\n\n');
  p.feed('event: done\ndata: {"type":"done","tokens":2}');
  p.flush();
  assert.deepEqual(got.map((g) => g[0]), ["start", "delta", "delta", "done"]);
  assert.equal(got.filter((g) => g[0] === "delta").map((g) => g[1].text).join(""), "Hello");
  assert.equal(got[3][1].tokens, 2);
});

test("SSE parser keeps non-JSON data as text", () => {
  const got = [];
  const p = L.createSSEParser((type, data) => got.push([type, data]));
  p.feed("data: plain text\n\n");
  assert.deepEqual(got, [["message", "plain text"]]);
});

test("markdown is safe and renders the basics", () => {
  const html = L.markdown("# Title\n\n- a **b**\n- `c`\n\n| x | y |\n|---|---|\n| 1 | 2 |\n\n<script>alert(1)</script>");
  assert.ok(html.includes("<h3>Title</h3>"));
  assert.ok(html.includes("<li>a <b>b</b></li>") && html.includes("<code>c</code>"));
  assert.ok(html.includes("<th>x</th>") && html.includes("<td>2</td>"));
  assert.ok(!html.includes("<script>") && html.includes("&lt;script&gt;"));
});

test("formatters show missing values as missing", () => {
  assert.equal(L.fmt(null), "—");
  assert.equal(L.fmt(NaN), "—");
  assert.equal(L.pct(undefined), "—");
  assert.equal(L.pct(0.9).replace(/\s/g, " "), "90 %");
  assert.equal(L.seconds(0.25), "250 ms");
  assert.equal(L.shortPath("C:\\a\\b\\c.json"), "b/c.json");
});

test("niceTicks covers the range", () => {
  const t = L.niceTicks(0.13, 0.91);
  assert.ok(t.length >= 3 && t[0] >= 0.13 && t[t.length - 1] <= 0.91);
  assert.deepEqual(L.niceTicks(NaN, 1), []);
});

test("servable mirrors the backend rule", () => {
  assert.equal(L.servable({ backend: "tinker", status: "available" }), true);
  assert.equal(L.servable({ backend: null, status: "state_only" }), false);
  assert.equal(L.servable({ backend: "hf_local", status: "pending" }), false);
});
