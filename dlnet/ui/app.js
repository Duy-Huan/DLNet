/* DLNet dashboard (`dlnet ui`). Plain JavaScript, no build step, no network access beyond this
 * machine. Every visible word comes from i18n/<lang>.json through t(); the two language files must
 * have the same keys (tests/test_ui.py). Data is put on the page with textContent only (h()), never
 * as HTML. Help texts of CLI options come from the CLI itself (English), shown as data. */
"use strict";

const TOKEN = document.querySelector('meta[name="dlnet-token"]').content;
const VERSION = document.querySelector('meta[name="dlnet-version"]').content;
const LANGS = ["en", "vi"];
const BUDGETS = ["5m", "10m", "1h", "400ep"];
const DATA_EXT = [".npz", ".npy", ".mat", ".csv"];
const TEXT_EXT = [".md", ".py", ".yaml", ".yml", ".json", ".txt", ".tex", ".log", ".csv", ".ipynb"];
const CLIENTS = ["claude", "codex", "antigravity"];
const S = { dict: {}, lang: "en", state: null, timer: null, view: null, chrome: null };

/* ------------------------------------------------------------------ helpers */

function store(key, value) {
  try {
    if (value === undefined) return localStorage.getItem("dlnet." + key);
    localStorage.setItem("dlnet." + key, value);
  } catch (e) { /* private mode: settings are not remembered */ }
  return null;
}

function t(key, params) {
  let s = (S.dict[S.lang] || {})[key];
  if (s === undefined) s = (S.dict.en || {})[key];
  if (s === undefined) return key;
  if (params) for (const k of Object.keys(params)) s = s.split("{" + k + "}").join(String(params[k]));
  return s;
}

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "class") el.className = v;
    else if (k === "value") el.value = v;
    else if (k === "checked") el.checked = !!v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

const ICONS = {
  overview: ["M3 13h8V3H3z", "M13 21h8V11h-8z", "M3 21h8v-6H3z", "M13 9h8V3h-8z"],
  runs: ["M4 6h16", "M4 12h16", "M4 18h10"],
  models: ["M12 3l8 4.5v9L12 21l-8-4.5v-9z", "M12 12l8-4.5", "M12 12v9", "M12 12L4 7.5"],
  lab: ["M9 3h6", "M10 3v6l-5 9a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-9V3", "M8 15h8"],
  jobs: ["M4 5h16v14H4z", "M8 10l3 2-3 2", "M13 15h3"],
  files: ["M3 7h6l2 2h10v10H3z"],
  commands: ["M5 7l5 5-5 5", "M12 19h7"],
  ai: ["M12 3v4", "M5 11a7 7 0 0 1 14 0v4H5z", "M9 19h6", "M9 13h.01", "M15 13h.01"],
  system: ["M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z", "M4 12h2", "M18 12h2", "M12 4v2", "M12 18v2", "M6.3 6.3l1.4 1.4", "M16.3 16.3l1.4 1.4", "M6.3 17.7l1.4-1.4", "M16.3 7.7l1.4-1.4"],
};
function icon(name) {
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  for (const d of ICONS[name] || []) {
    const p = document.createElementNS(NS, "path");
    p.setAttribute("d", d);
    svg.append(p);
  }
  return svg;
}

async function api(method, path, body) {
  const opt = { method, headers: { "X-DLNet-Token": TOKEN } };
  if (body !== undefined) {
    opt.headers["Content-Type"] = "application/json";
    opt.body = JSON.stringify(body);
  }
  const r = await fetch(path, opt);
  let data = {};
  try { data = await r.json(); } catch (e) { data = {}; }
  if (!r.ok) throw new Error(data.error || r.status + " " + r.statusText);
  return data;
}

const tool = async (name, args) => (await api("POST", "/api/tool/" + name, args || {})).result;
const fileUrl = (rel, download) => "/files/" + rel.split("/").map(encodeURIComponent).join("/") +
  "?t=" + encodeURIComponent(TOKEN) + (download ? "&download=1" : "");

function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => el.classList.remove("show"), 3200);
}

async function copy(text) {
  try { await navigator.clipboard.writeText(text); toast(t("common.copied")); }
  catch (e) { toast(t("common.copy_failed")); }
}

/** Runs an async action from a button: disables it meanwhile and reports an error as a toast. */
function act(fn) {
  return async (e) => {
    const btn = e && e.currentTarget;
    if (btn) btn.disabled = true;
    try { await fn(e); } catch (err) { toast(err.message); } finally { if (btn) btn.disabled = false; }
  };
}

const fmt = (x, d = 4) => (x === null || x === undefined || Number.isNaN(x) ? "—" : Number(x).toFixed(d));
const ext = (p) => { const i = p.lastIndexOf("."); return i < 0 ? "" : p.slice(i).toLowerCase(); };
function bytes(n) {
  if (n === undefined || n === null) return "";
  const u = ["B", "KB", "MB", "GB"];
  let i = 0;
  while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
  return (i ? n.toFixed(1) : n) + " " + u[i];
}
function count(n) {
  if (n === null || n === undefined) return "—";
  if (n >= 1e9) return (n / 1e9).toFixed(1) + "G";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + "M";
  if (n >= 1e3) return (n / 1e3).toFixed(1) + "k";
  return String(n);
}
function duration(s) {
  if (s === null || s === undefined) return "—";
  if (s < 90) return t("unit.seconds", { n: Math.round(s) });
  if (s < 5400) return t("unit.minutes", { n: Math.round(s / 60) });
  if (s < 172800) return t("unit.hours", { n: (s / 3600).toFixed(1) });
  return t("unit.days", { n: Math.round(s / 86400) });
}
function ago(ts) {
  if (!ts) return "—";
  return t("unit.ago", { d: duration(Math.max(0, Date.now() / 1000 - ts)) });
}
const when = (ts) => (ts ? new Date(ts * 1000).toLocaleString(S.lang) : "—");
const statusText = (s) => t("status." + (s || "empty"));
const statusEl = (s) => h("span", { class: "status s-" + (s || "empty") }, statusText(s));
const busy = (s) => s === "running" || s === "queued";

/** argv of a job -> the command a user would type (`dlnet design ...`), one option per line. */
function commandText(argv) {
  if (!argv || !argv.length) return "";
  let i = argv.findIndex((a) => a === "-m" || /(^|[\\/])dlnet(\.exe)?$/.test(a));
  if (i >= 0 && argv[i] === "-m") i += 1;
  const rest = i >= 0 ? argv.slice(i + 1) : argv;
  const parts = i >= 0 ? ["dlnet", ...rest] : argv;
  const quote = (a) => (/^[\w./:=+,@%-]+$/.test(a) ? a : "'" + a.replace(/'/g, "'\\''") + "'");
  const lines = [];
  let cur = [];
  for (const p of parts) {
    if (p.startsWith("--") && cur.length > 1) { lines.push(cur.join(" ")); cur = []; }
    cur.push(quote(p));
  }
  lines.push(cur.join(" "));
  return lines.join(" \\\n  ");
}
const oneLine = (cmd) => cmd.replace(/ \\\n {2}/g, " ");

function every(ms, fn) {
  clearInterval(S.timer);
  S.timer = setInterval(() => { if (!document.hidden) fn(); }, ms);
}

function kv(k, v) { return h("div", { class: "kv" }, h("div", { class: "k" }, k), h("div", { class: "v" }, v)); }
function head(title, lead, ...actions) {
  return h("div", { class: "head" }, h("div", {}, h("h1", {}, title), lead ? h("p", { class: "lead" }, lead) : null),
    actions.length ? h("div", { class: "row" }, actions) : null);
}
function table(cols, rows, minWidth) {
  return h("div", { class: "scroll" }, h("table", { style: minWidth ? "min-width:" + minWidth + "px" : null },
    h("thead", {}, h("tr", {}, cols.map((c) => h("th", { class: c.r ? "r" : null }, c.label)))),
    rows instanceof HTMLTableSectionElement ? rows : h("tbody", {}, rows)));
}

/* ------------------------------------------------------------------ modal */

function modal(...kids) {
  const m = document.getElementById("modal");
  const close = () => { m.hidden = true; m.replaceChildren(); document.removeEventListener("keydown", esc); };
  const esc = (e) => { if (e.key === "Escape") close(); };
  m.replaceChildren(h("div", { class: "box", role: "dialog", "aria-modal": "true" }, ...kids));
  m.onclick = (e) => { if (e.target === m) close(); };
  document.addEventListener("keydown", esc);
  m.hidden = false;
  return close;
}

/** Folder browser of this computer. mode "folder": returns a folder; "file": returns a file path. */
function pickPath(mode, start) {
  return new Promise((resolve) => {
    let cur = start || "";
    const list = h("div", { class: "list", style: "max-height:46vh; overflow:auto" });
    const input = h("input", { type: "text", class: "mono", style: "flex:1", "aria-label": t("ws.folder") });
    const pick = h("button", { type: "button", class: "primary", onclick: () => { close(); resolve(cur); } }, t("pick.this_folder"));
    async function go(p) {
      try {
        const r = await api("GET", "/api/browse?files=" + (mode === "file" ? "1" : "") + "&path=" + encodeURIComponent(p || ""));
        cur = r.path;
        input.value = r.path;
        const sep = r.path.includes("\\") && !r.path.includes("/") ? "\\" : "/";
        const join = (n) => r.path.replace(/[\\/]$/, "") + sep + n;
        list.replaceChildren(
          r.parent ? h("button", { class: "item", type: "button", onclick: () => go(r.parent) }, h("span", { class: "mono" }, "../"), h("span", { class: "meta" }, t("ws.up"))) : null,
          r.dirs.map((d) => h("button", { class: "item", type: "button", onclick: () => go(join(d.name)) },
            h("span", { class: "mono" }, d.name + "/"), d.workspace ? h("span", { class: "meta" }, t("ws.badge")) : null)),
          mode === "file" ? r.files.map((f) => h("button", { class: "item", type: "button", onclick: () => { close(); resolve(join(f.name)); } },
            h("span", { class: "mono" }, f.name), h("span", { class: "meta" }, bytes(f.bytes)))) : null,
          !r.dirs.length && !(r.files || []).length ? h("p", { class: "hint" }, t("ws.no_subfolders")) : null);
      } catch (e) { toast(e.message); }
    }
    const close = modal(h("h3", {}, mode === "file" ? t("pick.file_title") : t("pick.folder_title")),
      h("p", { class: "hint", style: "margin-bottom:12px" }, mode === "file" ? t("pick.file_hint") : t("pick.folder_hint")),
      h("div", { class: "row", style: "margin-bottom:10px" }, input, h("button", { type: "button", onclick: () => go(input.value) }, t("ws.go"))),
      list,
      h("div", { class: "row", style: "margin-top:14px; justify-content:flex-end" },
        h("button", { type: "button", onclick: () => { close(); resolve(null); } }, t("common.cancel")), mode === "folder" ? pick : null));
    go(cur);
  });
}

async function importFromComputer(after) {
  const src = await pickPath("file", store("import_dir") || "");
  if (!src) return;
  store("import_dir", src.replace(/[\\/][^\\/]*$/, ""));
  toast(t("files.importing"));
  try {
    const r = await api("POST", "/api/import", { src });
    toast(t("files.imported", { path: r.path }));
    if (after) after(r.path);
  } catch (e) {
    if (/exists/.test(e.message) && confirm(t("files.overwrite", { msg: e.message }))) {
      const r = await api("POST", "/api/import", { src, overwrite: true });
      toast(t("files.imported", { path: r.path }));
      if (after) after(r.path);
    } else toast(e.message);
  }
}

/* ------------------------------------------------------------------ shell */

function applyChrome() {
  document.documentElement.lang = S.lang;
  document.title = "DLNet " + VERSION;
  for (const el of document.querySelectorAll("[data-i18n]")) el.textContent = t(el.dataset.i18n);
  for (const el of document.querySelectorAll("[data-ico]")) el.replaceChildren(icon(el.dataset.ico));
  document.getElementById("ver").textContent = VERSION;
  document.getElementById("lang").textContent = t("chrome.other_lang");
  document.getElementById("lang").setAttribute("aria-label", t("chrome.language"));
  const th = store("theme") || "auto";
  document.getElementById("theme").textContent = t("theme." + th);
  document.getElementById("theme").setAttribute("aria-label", t("chrome.theme"));
  const ws = S.state ? S.state.workspace : "";
  const link = document.getElementById("ws-link");
  link.textContent = ws ? "▸ " + ws : t("nav.workspace");
  link.title = t("nav.workspace") + (ws ? ": " + ws : "");
}

function setTheme(next) {
  store("theme", next);
  if (next === "auto") document.documentElement.removeAttribute("data-theme");
  else document.documentElement.setAttribute("data-theme", next);
  applyChrome();
}

async function loadState() {
  S.state = await api("GET", "/api/state");
  applyChrome();
}

/** The sidebar's live signals: jobs running, MCP server up. */
async function pollChrome() {
  try {
    const { jobs } = await api("GET", "/api/jobs");
    const n = jobs.filter((j) => busy(j.status)).length;
    const b = document.getElementById("jobs-badge");
    b.hidden = !n;
    b.textContent = n;
    const st = await api("GET", "/api/state");
    const dot = document.getElementById("mcp-dot");
    dot.classList.toggle("on", !!st.mcp.running);
    dot.title = st.mcp.running ? t("ai.running") : t("ai.stopped");
  } catch (e) { /* the next tick tries again */ }
}

const ROUTES = {
  overview: viewOverview, workspace: viewWorkspace, runs: viewRuns, run: viewRun, models: viewModels, model: viewModel,
  jobs: viewJobs, lab: viewLab, files: viewFiles, new: viewNew, commands: viewCommands, ai: viewAI, system: viewSystem,
};
const PARENT = { run: "runs", model: "models", new: "runs", workspace: "overview" };

async function route() {
  clearInterval(S.timer);
  const raw = location.hash.replace(/^#\/?/, "") || "overview";
  const [path, query] = raw.split("?");
  const [name, ...rest] = path.split("/");
  const params = Object.fromEntries(new URLSearchParams(query || ""));
  const fn = ROUTES[name] || viewOverview;
  const nav = ROUTES[name] ? (PARENT[name] || name) : "overview";
  for (const a of document.querySelectorAll("[data-nav]")) a.classList.toggle("on", a.dataset.nav === nav);
  const main = document.getElementById("view");
  main.className = name === "new" || name === "workspace" ? "narrow" : "";
  S.view = name;
  try {
    await fn(main, decodeURIComponent(rest.join("/")), params);
  } catch (e) {
    main.replaceChildren(h("h1", {}, t("error.title")), h("p", { class: "bad" }, e.message));
  }
}

/* ------------------------------------------------------------------ overview */

async function viewOverview(main) {
  const kpis = h("div", { class: "kpis" });
  const jobsBox = h("div");
  const runsBox = h("div");
  const clientsBox = h("div", { class: "cols3" });
  const callsBox = h("div");
  main.replaceChildren(
    head(t("overview.title"), t("overview.lead", { ws: S.state.workspace }),
      h("a", { class: "btn", href: "#/files" }, t("overview.add_data")), h("a", { class: "btn primary", href: "#/new" }, t("runs.new"))),
    kpis,
    h("div", { class: "cols2", style: "margin-top:20px" },
      h("div", { class: "card" }, h("h2", {}, t("overview.active_jobs")), jobsBox),
      h("div", { class: "card" }, h("h2", {}, t("overview.best")), runsBox)),
    h("section", {}, h("div", { class: "head", style: "margin-bottom:12px" }, h("h2", { style: "margin:0" }, t("overview.ai")), h("a", { href: "#/ai" }, t("overview.manage"))), clientsBox),
    h("section", {}, h("h2", {}, t("overview.calls")), callsBox));
  async function load() {
    const o = await api("GET", "/api/overview");
    const c = o.counts;
    const kpi = (href, k, v, s) => h("a", { class: "kpi", href }, h("div", { class: "k" }, k), h("div", { class: "v" }, v), h("div", { class: "s" }, s || " "));
    const activeClients = o.clients.filter((x) => x.state === "active").length;
    kpis.replaceChildren(
      kpi("#/runs", t("overview.k_runs"), c.runs, t("overview.k_data", { n: c.data })),
      kpi("#/models", t("overview.k_models"), c.models),
      kpi("#/jobs", t("overview.k_jobs"), c.running, t("overview.k_queued", { n: c.queued })),
      kpi("#/jobs", t("overview.k_failed"), c.failed),
      kpi("#/ai", t("overview.k_mcp"), o.mcp.running ? t("ai.running") : t("ai.stopped"), o.mcp.running ? o.mcp.local_url : null),
      kpi("#/ai", t("overview.k_clients"), activeClients + " / " + CLIENTS.length, t("overview.k_clients_sub", { n: o.clients.filter((x) => x.registered).length })));
    const active = o.jobs.filter((j) => busy(j.status));
    jobsBox.replaceChildren(active.length ? h("div", { class: "list" }, active.map((j) => jobItem(j))) :
      h("div", {}, h("p", { class: "hint", style: "margin:0 0 10px" }, t("overview.no_active")),
        o.jobs.length ? h("div", { class: "list" }, o.jobs.slice(0, 4).map((j) => jobItem(j))) : null));
    runsBox.replaceChildren(o.runs.length ? table([{ label: t("runs.col.run") }, { label: t("runs.col.top1") }, { label: t("runs.col.val"), r: 1 }, { label: t("runs.col.test"), r: 1 }],
      o.runs.map((r) => h("tr", { class: "click", onclick: () => { location.hash = "#/run/" + encodeURIComponent(r.name); } },
        h("td", {}, r.name, h("span", { class: "sub" }, r.task || "")), h("td", { class: "mono", style: "font-size:12px" }, r.top1),
        h("td", { class: "r num" }, fmt(r.val)), h("td", { class: "r num" }, fmt(r.test))))) : h("p", { class: "hint" }, t("runs.empty")));
    clientsBox.replaceChildren(...o.clients.map((x) => h("a", { class: "kpi", href: "#/ai" },
      h("div", { class: "row", style: "justify-content:space-between" }, h("span", { style: "font-weight:500" }, x.title), clientState(x.state)),
      h("div", { class: "s", style: "margin-top:6px" }, x.last_seen ? t("ai.last_seen", { t: ago(x.last_seen) }) : x.program ? t("ai.installed") : t("ai.not_installed")))));
    callsBox.replaceChildren(o.calls.length ? callsTable(o.calls) : h("p", { class: "hint" }, o.mcp.running ? t("ai.no_calls") : t("overview.mcp_off")));
  }
  await load();
  every(4000, () => { if (S.view === "overview") load(); });
}

function jobItem(j) {
  return h("a", { class: "item", href: "#/jobs?id=" + encodeURIComponent(j.job_id) },
    h("span", { class: "two" }, h("span", { class: "mono", title: j.title }, j.title), h("span", { class: "meta" }, t("origin." + j.origin) + " · " + ago(j.created))),
    statusEl(j.status));
}
function clientState(s) { return h("span", { class: "status s-" + s }, t("client.state." + s)); }
function callsTable(calls) {
  return table([{ label: t("ai.col.time") }, { label: t("ai.col.client") }, { label: t("ai.col.tool") }, { label: t("ai.col.seconds"), r: 1 }, { label: t("ai.col.result") }],
    calls.map((c) => h("tr", {}, h("td", { class: "muted" }, ago(c.time)), h("td", { class: "mono", style: "font-size:12px" }, c.client),
      h("td", { class: "mono", style: "font-size:12px" }, c.tool), h("td", { class: "r num" }, fmt(c.seconds, 2)),
      h("td", { class: c.ok ? "good" : "bad" }, c.ok ? t("ai.ok") : t("ai.error")))), 560);
}

/* ------------------------------------------------------------------ workspace */

async function viewWorkspace(main) {
  const newName = h("input", { type: "text", class: "mono", placeholder: t("ws.new_placeholder"), "aria-label": t("ws.new_name") });
  async function openWs(path, create) {
    try {
      await api("POST", "/api/workspace", { path, create });
      await loadState();
      toast(t("ws.opened", { path: S.state.workspace }));
      location.hash = "#/overview";
    } catch (e) { toast(e.message); }
  }
  const recent = S.state.recent || [];
  main.replaceChildren(
    head(t("ws.title"), t("ws.lead")),
    h("div", { class: "card" }, h("h2", {}, t("ws.current_title")), h("div", { class: "mono", style: "overflow-wrap:anywhere" }, S.state.workspace),
      h("div", { class: "row", style: "margin-top:12px" },
        h("button", { type: "button", class: "primary", onclick: async () => { const p = await pickPath("folder", S.state.workspace); if (p) openWs(p, false); } }, t("ws.choose")),
        h("button", { type: "button", onclick: act(() => api("POST", "/api/reveal", { path: "." })) }, t("common.reveal")))),
    h("section", {}, h("h2", {}, t("ws.recent")),
      recent.length ? h("div", { class: "list card", style: "padding:6px" }, recent.map((p) => h("button", { class: "item" + (p === S.state.workspace ? " on" : ""), type: "button", onclick: () => openWs(p, false) },
        h("span", { class: "mono" }, p), p === S.state.workspace ? h("span", { class: "meta" }, t("ws.current")) : null)))
        : h("p", { class: "hint" }, t("ws.no_recent"))),
    h("section", {}, h("h2", {}, t("ws.create")),
      h("div", { class: "row" }, newName, h("button", { type: "button", onclick: async () => {
        const n = newName.value.trim();
        if (!/^[\w.-]+$/.test(n)) { toast(t("ws.bad_name")); return; }
        const parent = await pickPath("folder", S.state.workspace.replace(/[\\/][^\\/]*$/, ""));
        if (parent) openWs(parent.replace(/[\\/]$/, "") + "/" + n, true);
      } }, t("ws.create_btn"))),
      h("p", { class: "hint" }, t("ws.create_hint"))));
}

/* ------------------------------------------------------------------ runs */

async function viewRuns(main) {
  const body = h("tbody");
  const lead = h("p", { class: "lead" });
  const search = h("input", { type: "search", placeholder: t("common.search"), "aria-label": t("common.search"), oninput: () => draw() });
  let runs = [];
  main.replaceChildren(
    h("div", { class: "head" }, h("div", {}, h("h1", {}, t("runs.title")), lead),
      h("div", { class: "row" }, search, h("a", { class: "btn primary", href: "#/new" }, t("runs.new")))),
    h("div", { class: "scroll" }, h("table", { style: "min-width:760px" },
      h("thead", {}, h("tr", {}, h("th", {}, t("runs.col.run")), h("th", {}, t("runs.col.top1")),
        h("th", { class: "r" }, t("runs.col.val")), h("th", { class: "r" }, t("runs.col.test")), h("th", {}, t("runs.col.when")), h("th", { class: "r" }, t("runs.col.status")))),
      body)),
    h("p", { class: "hint mono", style: "margin-top:24px" }, "dlnet ui --workspace " + S.state.workspace));
  function draw() {
    const q = search.value.trim().toLowerCase();
    const shown = runs.filter((r) => !q || [r.name, r.task, r.top1].join(" ").toLowerCase().includes(q));
    if (!shown.length) {
      body.replaceChildren(h("tr", {}, h("td", { colspan: 6 }, h("div", { class: "empty" }, runs.length ? t("common.no_match") : t("runs.empty")))));
      return;
    }
    body.replaceChildren(...shown.map((r) => {
      const sub = [r.task, r.budget, r.papers ? t("runs.papers", { n: r.papers }) : null].filter(Boolean).join(" · ");
      return h("tr", { class: "click", onclick: () => { location.hash = "#/run/" + encodeURIComponent(r.name); } },
        h("td", {}, h("span", { style: "font-weight:500" }, r.name), h("span", { class: "sub" }, sub || r.path)),
        h("td", {}, busy(r.status) ? h("span", { class: "muted mono", style: "font-size:12px" }, (r.progress || "").slice(0, 80)) : h("span", { class: "mono", style: "font-size:12px" }, r.top1 || "—")),
        h("td", { class: "r num" }, fmt(r.val), r.val_std ? h("span", { class: "pm" }, " ±" + fmt(r.val_std)) : null),
        h("td", { class: "r num" }, fmt(r.test)),
        h("td", { class: "muted" }, ago(r.modified)),
        h("td", { class: "r" }, statusEl(r.status)));
    }));
  }
  async function load() {
    runs = (await api("GET", "/api/runs")).runs;
    lead.textContent = t("runs.lead", { n: runs.length });
    draw();
    return runs.some((r) => busy(r.status));
  }
  await load();
  every(4000, () => { if (S.view === "runs") load(); });
}

function verdictText(v) {
  const k = { better: "better", worse: "worse", "no significant difference": "same", "not tested": "untested" }[v];
  return k ? t("verdict." + k) : "—";
}

async function viewRun(main, name) {
  async function load() {
    const d = await api("GET", "/api/run/" + encodeURIComponent(name));
    const b = d.board;
    const run = d.run || {};
    const kids = [];
    const actions = [
      h("button", { type: "button", onclick: act(() => api("POST", "/api/reveal", { path: run.path || "runs/" + name })) }, t("common.reveal")),
      run.job_id ? h("a", { class: "btn", href: "#/jobs?id=" + encodeURIComponent(run.job_id) }, t("run.open_log")) : null,
      busy(run.status) ? h("button", { type: "button", class: "danger", onclick: act(async () => { await api("POST", "/api/job/cancel", { id: run.job_id }); toast(t("run.cancelled")); load(); }) }, t("run.cancel"))
        : h("button", { type: "button", class: "danger", onclick: act(async () => {
          if (!confirm(t("run.trash_confirm", { name }))) return;
          const r = await api("POST", "/api/run/trash", { name });
          toast(t("run.trashed", { path: r.moved_to }));
          location.hash = "#/runs";
        }) }, t("run.trash")),
    ].filter(Boolean);
    if (b) {
      const top = b.top_k[0];
      const v = b.verdict || {};
      kids.push(h("p", { class: v.beats_reference ? "good" : "warn" }, v.beats_reference ? t("run.beats") : t("run.not_beats")));
      const rows = b.top_k.map((r) => h("tr", { class: "click", onclick: () => { location.hash = "#/model/" + encodeURIComponent(name + "/" + r.name); } },
        h("td", { class: "muted" }, r.rank), h("td", {}, h("span", { class: "mono", style: r.rank === 1 ? "font-weight:600" : "" }, r.name)),
        h("td", { class: "r num" }, (r.params || 0).toLocaleString()),
        h("td", { class: "r num" }, fmt(r.val_mean), h("span", { class: "pm" }, r.val_std ? " ±" + fmt(r.val_std) : "")),
        h("td", { class: "r num" }, fmt((r.test || {}).score)), h("td", {}, "")));
      const ref = (b.reference || []).slice().sort((a, c) => (c.val || 0) - (a.val || 0))[0];
      if (ref) rows.push(h("tr", { class: "sep" }, h("td", { class: "muted" }, "R"),
        h("td", {}, ref.name, h("span", { class: "sub" }, t("run.classical"))), h("td", { class: "r num" }, "—"),
        h("td", { class: "r num" }, fmt(ref.val)), h("td", { class: "r num" }, fmt((ref.test || {}).score)), h("td", {}, "")));
      const papers = (b.papers || []).filter((p) => p.common);
      papers.forEach((p, i) => {
        const vs = p.vs_top1 || {};
        rows.push(h("tr", { class: i === 0 ? "sep" : "" }, h("td", { class: "muted" }, "P"),
          h("td", {}, p.paper || p.name, h("span", { class: "sub" }, t("run.paper_level", { l: p.level || "?" }))),
          h("td", { class: "r num" }, (p.params || 0).toLocaleString()),
          h("td", { class: "r num" }, fmt(p.common.val_mean), h("span", { class: "pm" }, p.common.val_std ? " ±" + fmt(p.common.val_std) : "")),
          h("td", { class: "r num" }, fmt((p.common.test || {}).score)),
          h("td", { class: "num", style: "font-size:12px" }, vs.diff === null || vs.diff === undefined ? "—"
            : (vs.diff >= 0 ? "+" : "") + fmt(vs.diff) + (vs.p_holm === null || vs.p_holm === undefined ? "" : " · p " + fmt(vs.p_holm, 3)),
            h("span", { class: "sub" }, verdictText(vs.verdict)))));
      });
      kids.push(h("section", { style: "margin-top:16px" }, h("h2", {}, t("run.results")), table([{ label: "#" }, { label: t("run.col.network") }, { label: t("run.col.params"), r: 1 },
        { label: t("run.col.val", { n: top.n_runs || 1 }), r: 1 }, { label: t("run.col.test"), r: 1 }, { label: t("run.col.vs") }], rows, 700),
        h("p", { class: "hint" }, t("run.click_model")),
        papers.length ? h("p", { class: "hint" }, t("run.papers_note", { n: top.n_runs || 1 })) : null,
        (b.papers_failed || []).length ? h("p", { class: "hint warn" }, t("run.papers_failed", { n: b.papers_failed.length }) + " " +
          b.papers_failed.map((f) => f.card.split("/").pop() + ": " + f.error).join("; ")) : null));
      const files = (d.files || []).filter((f) => f.type === "file");
      const svg = files.find((f) => f.path.endsWith("/architecture.svg") && f.path.includes("/" + top.name + "/"));
      kids.push(h("section", { class: "split" },
        h("div", { class: "grow" }, h("h2", {}, top.name),
          svg ? h("div", { class: "diagram" }, h("img", { src: fileUrl(svg.path), alt: t("run.diagram_alt", { name: top.name }) }))
            : h("div", { class: "empty" }, t("run.no_diagram"))),
        h("div", { class: "side" }, h("h2", {}, t("run.files")), h("div", { class: "list" },
          files.filter((f) => /\/(leaderboard\.md|results\.tex|baselines\.ipynb)$/.test(f.path) || /\/top\d+_[^/]+\/(model\.py|report\.md|train\.py)$/.test(f.path))
            .slice(0, 14).map((f) => h("a", { class: "item", href: fileUrl(f.path), target: "_blank", rel: "noopener" },
              h("span", { class: "mono", title: f.path }, f.path.split("/").slice(2).join("/")), h("span", { class: "meta" }, bytes(f.bytes))))),
          h("button", { type: "button", style: "margin-top:12px", onclick: act(async () => {
            const z = await tool("dlnet_archive", { path: run.path || "runs/" + name });
            location.href = fileUrl(z.path || z.zip, true);
          }) }, t("run.download_zip")))));
    } else {
      kids.push(h("p", { class: "lead" }, statusText(run.status)));
    }
    const cmd = commandText(run.command);
    kids.push(h("section", {}, h("h2", {}, t("run.command")),
      cmd ? h("div", { class: "row", style: "align-items:flex-start" }, h("pre", { class: "code", style: "flex:1 1 420px" }, cmd),
        h("button", { type: "button", onclick: () => copy(oneLine(cmd)) }, t("common.copy")))
        : h("p", { class: "hint" }, t("run.no_command"))));
    if (d.latex) {
      kids.push(h("section", {}, h("h2", {}, t("run.latex")),
        h("div", { class: "row", style: "margin-bottom:10px" }, h("button", { type: "button", onclick: () => copy(d.latex) }, t("common.copy")),
          h("a", { class: "btn", href: fileUrl(run.path + "/results.tex", true) }, t("common.download"))),
        h("pre", { class: "code" }, d.latex)));
    }
    if (d.log && d.log.length && busy(run.status)) kids.push(h("section", {}, h("h2", {}, t("run.log")), h("pre", { class: "code" }, d.log.join("\n"))));
    const sub = b ? [b.task, t("run.metric", { m: b.metric }), (b.budget || {}).budget ? t("run.budget", { b: b.budget.budget }) : null].filter(Boolean).join(" · ") : null;
    main.replaceChildren(h("p", { style: "margin:0 0 8px" }, h("a", { href: "#/runs" }, "← " + t("nav.runs"))),
      head(name, sub, ...actions), ...kids);
    return busy(run.status);
  }
  if (await load()) every(4000, async () => { if (S.view === "run" && !(await load())) clearInterval(S.timer); });
}

/* ------------------------------------------------------------------ models */

async function viewModels(main) {
  const { models } = await api("GET", "/api/models");
  const runs = [...new Set(models.map((m) => m.run))];
  const st = { q: "", run: "", sort: store("models_sort") || "recent" };
  const body = h("tbody");
  const search = h("input", { type: "search", placeholder: t("common.search"), "aria-label": t("common.search"), oninput: (e) => { st.q = e.target.value.toLowerCase(); draw(); } });
  const runSel = h("select", { "aria-label": t("models.run"), onchange: (e) => { st.run = e.target.value; draw(); } },
    h("option", { value: "" }, t("models.all_runs")), runs.map((r) => h("option", { value: r }, r)));
  const sortSel = h("select", { "aria-label": t("models.sort"), onchange: (e) => { st.sort = e.target.value; store("models_sort", st.sort); draw(); } },
    ["recent", "val", "test", "params"].map((k) => h("option", { value: k, selected: st.sort === k ? "selected" : null }, t("models.sort." + k))));
  function draw() {
    let rows = models.filter((m) => (!st.run || m.run === st.run) && (!st.q || [m.name, m.run, m.family, m.task].join(" ").toLowerCase().includes(st.q)));
    const key = { val: (m) => -(m.val ?? -Infinity), test: (m) => -(m.test ?? -Infinity), params: (m) => m.params ?? Infinity }[st.sort];
    if (key) rows = rows.slice().sort((a, b) => key(a) - key(b));
    body.replaceChildren(...(rows.length ? rows.map((m) => h("tr", { class: "click", onclick: () => { location.hash = "#/model/" + encodeURIComponent(m.run + "/" + m.name); } },
      h("td", {}, m.diagram ? h("img", { class: "thumb", src: fileUrl(m.diagram), alt: "", loading: "lazy" }) : h("span", { class: "tag" }, "—")),
      h("td", {}, h("span", { class: "mono", style: "font-weight:500" }, m.name), h("span", { class: "sub" }, [m.family, m.task].filter(Boolean).join(" · "))),
      h("td", {}, m.run, h("span", { class: "sub" }, "#" + m.rank)),
      h("td", { class: "r num" }, count(m.params)), h("td", { class: "r num" }, count(m.flops)),
      h("td", { class: "r num" }, fmt(m.val), m.val_std ? h("span", { class: "pm" }, " ±" + fmt(m.val_std)) : null),
      h("td", { class: "r num" }, fmt(m.test)),
      h("td", {}, m.trained ? h("span", { class: "tag" }, t("models.trained")) : null)))
      : [h("tr", {}, h("td", { colspan: 8 }, h("div", { class: "empty" }, models.length ? t("common.no_match") : t("models.empty"))))]));
  }
  main.replaceChildren(
    head(t("models.title"), t("models.lead", { n: models.length, r: runs.length }), search, runSel, sortSel),
    table([{ label: "" }, { label: t("run.col.network") }, { label: t("models.run") }, { label: t("run.col.params"), r: 1 }, { label: t("models.flops"), r: 1 },
      { label: t("runs.col.val"), r: 1 }, { label: t("runs.col.test"), r: 1 }, { label: "" }], body, 820));
  draw();
}

async function viewModel(main, path) {
  const pkg = "runs/" + path;
  const [run, name] = path.split("/");
  const info = await tool("dlnet_package", { package: pkg });
  const files = (await tool("dlnet_files", { folder: pkg, depth: 1, limit: 100 })).entries.filter((e) => e.type === "file");
  const has = (f) => files.some((e) => e.path.endsWith("/" + f));
  const out = h("div");
  const cfg = info.config || {};
  const row = ((await api("GET", "/api/models")).models || []).find((r) => r.package === pkg) || {};
  async function job(toolName, args) {
    const j = await tool(toolName, { ...args, wait: 0 });
    toast(t("models.job_started"));
    location.hash = "#/jobs?id=" + encodeURIComponent(j.job_id);
  }
  async function dataPicker(title, onPick) {
    const r = await tool("dlnet_files", { folder: "data", depth: 3, limit: 500 });
    const list = r.entries.filter((e) => e.type === "file" && DATA_EXT.includes(ext(e.path)));
    const close = modal(h("h3", {}, title), h("p", { class: "hint", style: "margin-bottom:12px" }, t("models.pick_data_hint")),
      list.length ? h("div", { class: "list" }, list.map((e) => h("button", { class: "item", type: "button", onclick: () => { close(); onPick(e.path); } },
        h("span", { class: "mono" }, e.path), h("span", { class: "meta" }, bytes(e.bytes))))) : h("p", { class: "hint" }, t("new.no_data")),
      h("div", { class: "row", style: "margin-top:14px; justify-content:flex-end" },
        h("button", { type: "button", onclick: () => { close(); importFromComputer((p) => onPick(p)); } }, t("files.import")),
        h("button", { type: "button", onclick: () => close() }, t("common.cancel"))));
  }
  async function trainDialog(data) {
    // the options of train.py: the target column of a table, the ground truth of a hyperspectral cube, epochs, seed, device
    const o = { data, target: "", gt: "", epochs: "", seed: "", device: "auto" };
    const fields = [];
    if (ext(data) === ".csv") {
      let cols = [];
      try { cols = await csvColumns(data); } catch (e) { toast(e.message); return; }
      o.target = guessTarget(cols);
      fields.push(h("label", { class: "field" }, h("span", {}, t("new.target")),
        h("select", { onchange: (e) => { o.target = e.target.value; } }, cols.map((c) => h("option", { value: c, selected: c === o.target ? "selected" : null }, c)))));
    }
    if (/hsi/.test(cfg.plugin || "")) {
      const r = await tool("dlnet_files", { folder: "data", depth: 3, limit: 500 });
      const others = r.entries.filter((e) => e.type === "file" && DATA_EXT.includes(ext(e.path)) && e.path !== data);
      fields.push(h("label", { class: "field" }, h("span", {}, t("new.gt")),
        h("select", { onchange: (e) => { o.gt = e.target.value; } }, h("option", { value: "" }, t("new.gt_none")), others.map((f) => h("option", { value: f.path }, f.path)))));
    }
    const dflt = (cfg.recipe || {}).epochs || (cfg.hyperparameters || {}).epochs || "";
    fields.push(
      h("label", { class: "field" }, h("span", {}, t("models.epochs")), h("input", { type: "number", min: 1, placeholder: String(dflt), style: "width:110px", oninput: (e) => { o.epochs = e.target.value; } })),
      h("label", { class: "field" }, h("span", {}, t("models.seed")), h("input", { type: "number", min: 0, placeholder: "0", style: "width:110px", oninput: (e) => { o.seed = e.target.value; } })),
      h("label", { class: "field" }, h("span", {}, t("models.device")),
        h("select", { onchange: (e) => { o.device = e.target.value; } }, ["auto", "cpu", "cuda", "mps"].map((d) => h("option", { value: d }, d)))));
    const close = modal(h("h3", {}, t("models.train")), h("p", { class: "hint mono", style: "margin-bottom:12px" }, data), ...fields,
      h("div", { class: "row", style: "margin-top:14px; justify-content:flex-end" },
        h("button", { type: "button", class: "primary", onclick: () => {
          const a = { package: pkg, data };
          for (const k of ["target", "gt", "epochs", "seed"]) if (o[k] !== "") a[k] = o[k];
          if (o.device !== "auto") a.device = o.device;
          close();
          job("dlnet_train", a).catch((e) => toast(e.message));
        } }, t("models.train_start")),
        h("button", { type: "button", onclick: () => close() }, t("common.cancel"))));
  }
  const show = async (f) => {
    const r = await tool("dlnet_read_file", { path: pkg + "/" + f, limit: 60000 });
    out.replaceChildren(h("div", { class: "row", style: "justify-content:space-between; margin-bottom:8px" }, h("span", { class: "mono" }, f),
      h("div", { class: "row" }, h("button", { type: "button", class: "chip", onclick: () => copy(r.text) }, t("common.copy")), h("a", { class: "btn", href: fileUrl(pkg + "/" + f, true) }, t("common.download")))),
      h("pre", { class: "code", style: "max-height:60vh; overflow:auto" }, r.text + (r.more ? "\n…" : "")));
  };
  const tabs = h("div", { class: "tabs", role: "tablist" }, ["report.md", "model.py", "config.yaml", "train.py", "predict.py"].filter(has).map((f) =>
    h("button", { type: "button", role: "tab", onclick: (e) => { for (const b of tabs.children) b.classList.toggle("on", b === e.currentTarget); show(f).catch((err) => toast(err.message)); } }, f)));
  const spec = cfg.spec || cfg.architecture;
  main.replaceChildren(
    h("p", { style: "margin:0 0 8px" }, h("a", { href: "#/models" }, "← " + t("nav.models")), " · ", h("a", { href: "#/run/" + encodeURIComponent(run) }, run)),
    head(name, [cfg.family, cfg.task || cfg.domain].filter(Boolean).join(" · ") || pkg,
      h("button", { type: "button", class: "primary", onclick: () => dataPicker(t("models.train"), (d) => trainDialog(d)) }, t("models.train")),
      h("button", { type: "button", onclick: () => dataPicker(t("models.predict"), (d) => job("dlnet_predict", { package: pkg, data: d }).catch((e) => toast(e.message))) }, t("models.predict")),
      h("button", { type: "button", onclick: act(async () => { const r = await api("POST", "/api/command", { command: "standalone", values: { packages: [pkg] } }); location.hash = "#/jobs?id=" + encodeURIComponent(r.job_id); }) }, t("models.standalone")),
      h("button", { type: "button", onclick: act(async () => { const z = await tool("dlnet_archive", { path: pkg }); location.href = fileUrl(z.path || z.zip, true); }) }, t("common.zip")),
      h("button", { type: "button", onclick: act(() => api("POST", "/api/reveal", { path: pkg })) }, t("common.reveal"))),
    h("div", { class: "grid3 sunken" },
      kv(t("run.col.params"), count(row.params)), kv(t("models.flops"), count(row.flops)),
      kv(t("runs.col.val"), row.val === null || row.val === undefined ? "—" : fmt(row.val) + (row.val_std ? " ± " + fmt(row.val_std) : "")),
      kv(t("runs.col.test"), fmt(row.test)),
      kv(t("models.weights"), has("model.pt") ? t("models.trained") : t("models.not_trained"))),
    h("section", { class: "split" },
      h("div", { class: "grow" }, h("h2", {}, t("models.diagram")), has("architecture.svg") ? h("div", { class: "diagram" }, h("img", { src: fileUrl(pkg + "/architecture.svg"), alt: t("run.diagram_alt", { name }) }))
        : h("div", { class: "empty" }, t("run.no_diagram"))),
      h("div", { class: "side" }, h("h2", {}, t("run.files")), h("div", { class: "list" }, files.map((f) => h("a", { class: "item", href: fileUrl(f.path), target: "_blank", rel: "noopener" },
        h("span", { class: "mono" }, f.path.split("/").pop()), h("span", { class: "meta" }, bytes(f.bytes))))))),
    spec ? h("section", {}, h("h2", {}, t("models.spec")), h("pre", { class: "code", style: "max-height:320px; overflow:auto" }, JSON.stringify(spec, null, 1))) : null,
    h("section", {}, tabs, out));
  if (tabs.firstChild) tabs.firstChild.click();
}

/* ------------------------------------------------------------------ jobs */

async function viewJobs(main, _rest, params) {
  const st = { id: params.id || null, filter: store("jobs_filter") || "all", offset: 0, follow: true, jobs: [] };
  const list = h("div", { class: "list" });
  const detail = h("div", { class: "grow card" });
  const logPre = h("pre", { class: "log" });
  const filters = h("div", { class: "tabs" });
  logPre.addEventListener("scroll", () => { st.follow = logPre.scrollTop + logPre.clientHeight >= logPre.scrollHeight - 8; });
  function drawFilters() {
    filters.replaceChildren(...["all", "active", "failed", "ui", "mcp"].map((f) => h("button", { type: "button", class: f === st.filter ? "on" : "",
      onclick: () => { st.filter = f; store("jobs_filter", f); drawFilters(); drawList(); } }, t("jobs.filter." + f))));
  }
  function drawList() {
    const keep = (j) => st.filter === "all" || (st.filter === "active" && busy(j.status)) || (st.filter === "failed" && (j.status === "failed" || j.status === "lost")) || j.origin === st.filter;
    const shown = st.jobs.filter(keep);
    list.replaceChildren(...(shown.length ? shown.map((j) => h("button", { class: "item" + (j.job_id === st.id ? " on" : ""), type: "button", onclick: () => select(j.job_id) },
      h("span", { class: "two" }, h("span", { class: "mono", title: j.title }, j.title), h("span", { class: "meta" }, t("origin." + j.origin) + " · " + ago(j.created) + (j.run_seconds ? " · " + duration(j.run_seconds) : ""))),
      statusEl(j.status))) : [h("p", { class: "hint", style: "padding:8px" }, t("jobs.empty"))]));
  }
  function select(id) {
    st.id = id;
    st.offset = 0;
    st.follow = true;
    logPre.textContent = "";
    history.replaceState(null, "", "#/jobs?id=" + encodeURIComponent(id));
    drawList();
    tick();
  }
  async function tick() {
    if (!st.id) { detail.replaceChildren(h("p", { class: "hint" }, t("jobs.pick"))); return; }
    const r = await api("GET", "/api/job/log?id=" + encodeURIComponent(st.id) + "&offset=" + st.offset);
    const j = r.job;
    if (r.offset < st.offset || st.offset === 0) logPre.textContent = "";
    logPre.append(r.text);
    st.offset = r.offset + new TextEncoder().encode(r.text).length;
    if (st.follow) logPre.scrollTop = logPre.scrollHeight;
    const cmd = commandText(j.argv);
    const headEl = h("div", { class: "head", style: "margin-bottom:12px" },
      h("div", { style: "min-width:0" }, h("h3", { class: "mono", style: "overflow-wrap:anywhere" }, j.title),
        h("div", { class: "row", style: "font-size:12px; color:var(--muted)" }, statusEl(j.status), t("origin." + j.origin), "·", when(j.created),
          j.run_seconds ? "· " + duration(j.run_seconds) : null, j.error ? h("span", { class: "bad" }, "· " + j.error) : null)),
      h("div", { class: "row" },
        j.out ? h("a", { class: "btn", href: j.out.startsWith("runs/") && j.out.split("/").length === 2 ? "#/run/" + encodeURIComponent(j.out.split("/")[1]) : fileUrl(j.out) }, t("jobs.output")) : null,
        h("a", { class: "btn", href: fileUrl(j.log, true) }, t("jobs.download_log")),
        busy(j.status) ? h("button", { type: "button", class: "danger", onclick: act(async () => { await api("POST", "/api/job/cancel", { id: j.job_id }); toast(t("run.cancelled")); tick(); }) }, t("jobs.cancel")) : null));
    detail.replaceChildren(headEl, cmd ? h("details", { style: "margin-bottom:10px" }, h("summary", { class: "hint" }, t("run.command")),
      h("div", { class: "row", style: "align-items:flex-start; margin-top:8px" }, h("pre", { class: "code", style: "flex:1" }, cmd), h("button", { type: "button", class: "chip", onclick: () => copy(oneLine(cmd)) }, t("common.copy")))) : null,
      logPre, h("p", { class: "hint" }, t("jobs.log_hint", { size: bytes(r.size) })));
  }
  async function load() {
    st.jobs = (await api("GET", "/api/jobs")).jobs;
    if (!st.id && st.jobs.length) st.id = (st.jobs.find((j) => busy(j.status)) || st.jobs[0]).job_id;
    drawList();
  }
  main.replaceChildren(head(t("jobs.title"), t("jobs.lead")),
    h("div", { class: "split" }, h("div", { class: "side" }, filters, h("div", { class: "card", style: "padding:6px; max-height:70vh; overflow:auto" }, list)), detail));
  drawFilters();
  await load();
  await tick();
  let n = 0;
  every(1500, async () => {
    if (S.view !== "jobs") return;
    try { if (++n % 3 === 0) await load(); await tick(); } catch (e) { /* next tick */ }
  });
}

/* ------------------------------------------------------------------ lab (recorded trainings) */

const LAB_COLORS = ["#1F5FD1", "#B42318", "#1E7F4F", "#A15C00", "#7B3FB5", "#0E7C86"];

/** Training loss / validation score per epoch as inline SVG; `series` = [{rows, color}] drawn over each other. */
function curvesChart(series, key, label, xlabel) {
  const NS = "http://www.w3.org/2000/svg";
  const W = 420, H = 190, L = 44, B = 24, T = 18, R = 8;
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("class", "curve");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", label);
  const add = (tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    svg.append(e);
    return e;
  };
  add("text", { x: L, y: 12, class: "ct" }, label);
  const pts = series.map((s) => ({ ...s, p: s.rows.filter((r) => r[key] !== null && r[key] !== undefined && Number.isFinite(r[key])).map((r) => [r.epoch, r[key]]) }));
  const all = pts.flatMap((s) => s.p);
  add("rect", { x: L, y: T, width: W - L - R, height: H - T - B, class: "cf" });
  if (all.length < 2) { add("text", { x: W / 2, y: H / 2, "text-anchor": "middle", class: "ct" }, t("lab.no_curve")); return svg; }
  const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const sx = (x) => L + ((x - x0) / (x1 - x0 || 1)) * (W - L - R);
  const sy = (y) => T + (H - T - B) - ((y - y0) / (y1 - y0 || 1)) * (H - T - B);
  add("text", { x: L - 4, y: T + 9, "text-anchor": "end", class: "ct" }, Number(y1).toPrecision(3));
  add("text", { x: L - 4, y: H - B, "text-anchor": "end", class: "ct" }, Number(y0).toPrecision(3));
  add("text", { x: L, y: H - 6, class: "ct" }, (xlabel || t("lab.epoch")) + " " + x0);
  add("text", { x: W - R, y: H - 6, "text-anchor": "end", class: "ct" }, String(x1));
  for (const s of pts) if (s.p.length) add("path", { d: s.p.map((p, i) => (i ? "L" : "M") + sx(p[0]).toFixed(1) + "," + sy(p[1]).toFixed(1)).join(" "), fill: "none", stroke: s.color, "stroke-width": 1.8 });
  return svg;
}

/** The Google Colab card of the Lab page: login, compute units, sessions, thresholds. */
function colabCard() {
  const box = h("details", { class: "card", style: "margin-bottom:16px", open: store("colab_open") !== "0" ? "open" : null });
  box.addEventListener("toggle", () => store("colab_open", box.open ? "1" : "0"));
  const body = h("div");
  const codeIn = h("input", { type: "text", class: "mono", placeholder: t("colab.code_ph"), "aria-label": t("colab.code_ph"), style: "min-width:260px" });
  const st = { data: null };
  const post = (sub, b) => api("POST", "/api/lab/colab" + sub, b || {});
  function alertsBox(d) {
    return d.alerts.map((a) => h("p", { class: a.level === "block" ? "bad" : "warn", style: "margin:6px 0" },
      t("colab.alert." + a.code, { balance: a.balance !== undefined ? a.balance.toFixed(2) : "", limit: a.limit, hours: a.hours })));
  }
  function loginPart(d) {
    const lg = d.login || {};
    const parts = [h("p", { class: "hint" }, t("colab.not_logged_in"))];
    if (lg.state === "url" || lg.state === "checking") {
      parts.push(h("p", {}, h("a", { href: lg.url, target: "_blank", rel: "noopener" }, t("colab.open_url"))),
        h("div", { class: "row" }, codeIn, h("button", { type: "button", class: "primary", disabled: lg.state === "checking" ? "disabled" : null,
          onclick: act(async () => { await post("/login/code", { code: codeIn.value }); codeIn.value = ""; refresh(); }) }, t("colab.submit_code"))),
        h("p", { class: "hint" }, lg.state === "checking" ? t("colab.checking") : t("colab.paste_hint")));
    } else {
      if (lg.state === "failed") parts.push(h("p", { class: "bad" }, lg.error || t("colab.login_failed")));
      parts.push(h("button", { type: "button", class: "primary", disabled: lg.state === "starting" ? "disabled" : null,
        onclick: act(async () => { await post("/login"); refresh(); }) }, t("colab.login")));
    }
    return parts;
  }
  function settingsForm(d) {
    const v = { ...d.settings };
    const num = (k, lab, step) => h("label", { class: "field" }, h("span", {}, lab),
      h("input", { type: "number", min: 0, step: step || "any", value: String(v[k]), style: "width:110px", oninput: (e) => { v[k] = e.target.value; } }));
    return h("details", {}, h("summary", { class: "hint" }, t("colab.settings")),
      h("div", { class: "row", style: "margin-top:8px" }, num("warn_units", t("colab.warn_units")), num("warn_hours", t("colab.warn_hours")), num("block_units", t("colab.block_units")), num("max_sessions", t("colab.max_sessions"), 1),
        h("button", { type: "button", onclick: act(async () => { await post("/settings", v); toast(t("colab.saved")); refresh(); }) }, t("colab.save"))),
      h("p", { class: "hint" }, t("colab.settings_hint")));
  }
  function draw(d) {
    st.data = d;
    const kids = [];
    if (!d.installed) kids.push(h("p", {}, d.platform_ok ? t("colab.not_installed") : t("colab.no_windows")));
    else if (d.logged_in === false) kids.push(...loginPart(d));
    else {
      if (d.logged_in === null) kids.push(h("p", { class: "warn" }, t("colab.unknown") + " " + (d.error || "")), d.raw ? h("pre", { class: "code" }, d.raw) : null);
      kids.push(...alertsBox(d));
      kids.push(h("div", { class: "kpis", style: "margin:8px 0" },
        h("div", { class: "kpi" }, h("div", { class: "k" }, t("colab.balance")), h("div", { class: "v" }, d.balance === null ? "—" : d.balance.toFixed(2))),
        h("div", { class: "kpi" }, h("div", { class: "k" }, t("colab.rate")), h("div", { class: "v" }, d.rate === null ? "—" : d.rate.toFixed(2))),
        h("div", { class: "kpi" }, h("div", { class: "k" }, t("colab.hours_left")), h("div", { class: "v" }, d.hours_left === null ? "—" : d.hours_left.toFixed(1))),
        h("div", { class: "kpi" }, h("div", { class: "k" }, t("colab.active")), h("div", { class: "v" }, d.assignments === null ? "—" : d.assignments))));
      const hist = d.history.map((r, i) => ({ epoch: i + 1, balance: r.balance }));
      if (hist.length > 1) kids.push(curvesChart([{ rows: hist, color: LAB_COLORS[0] }], "balance", t("colab.history"), t("colab.sample")));
      kids.push(h("h3", {}, t("colab.sessions")));
      kids.push(d.sessions.length ? table([{ label: t("colab.s_name") }, { label: t("colab.s_hw") }, { label: t("colab.s_shape") }, { label: t("colab.s_status") }, { label: "" }],
        d.sessions.map((x) => h("tr", {}, h("td", { class: "mono" }, x.name), h("td", {}, x.hardware), h("td", {}, x.shape), h("td", {}, x.status || ""),
          h("td", { class: "r" }, x.name !== "?" ? h("button", { type: "button", class: "danger", onclick: act(async () => { await post("/stop", { name: x.name }); refresh(); }) }, t("lab.stop")) : "")))) :
        h("p", { class: "hint" }, d.sessions_error || t("colab.no_sessions")));
      if (d.unparsed.length) kids.push(h("p", { class: "warn" }, t("colab.unparsed")), h("pre", { class: "code" }, d.unparsed.join("\n")));
      kids.push(settingsForm(d), h("div", { class: "row", style: "margin-top:8px" }, h("button", { type: "button", onclick: act(async () => { await post("/logout"); refresh(); }) }, t("colab.logout")),
        h("button", { type: "button", onclick: () => refresh(true) }, t("colab.refresh"))));
    }
    kids.push(h("p", { class: "hint" }, t("colab.privacy")));
    box.replaceChildren(h("summary", {}, h("strong", {}, t("colab.title")), " ", d.logged_in ? h("span", { class: "status s-succeeded" }, t("colab.ready")) : h("span", { class: "status s-empty" }, t("colab.off"))), body);
    body.replaceChildren(...kids.filter(Boolean));
  }
  async function refresh(fresh) { draw(await api("GET", "/api/lab/colab" + (fresh ? "?refresh=1" : ""))); }
  return { el: box, refresh, get data() { return st.data; } };
}

/* ------------------------------------------------------------------ sweeps (Lab page) */

function sweepsCard(colabData) {
  const box = h("details", { class: "card", style: "margin-bottom:16px", open: store("sweep_open") === "1" ? "open" : null });
  box.addEventListener("toggle", () => store("sweep_open", box.open ? "1" : "0"));
  const body = h("div");
  const st = { id: null, list: [], cur: null };
  const verdictText = (v) => ({ best: t("sweep.v_best"), worse: t("sweep.v_worse"), better: t("sweep.v_better"), "no significant difference": t("sweep.v_same"),
    "not tested": t("sweep.v_untested"), "-": t("sweep.v_none") })[v] || v;
  const cfg = (hp) => Object.entries(hp).filter(([k]) => k !== "target").sort().map(([k, v]) => k + "=" + (typeof v === "number" ? +v.toPrecision(4) : v)).join(" ");
  function detail(g) {
    const kids = [h("div", { class: "row", style: "align-items:center" }, h("strong", { class: "mono" }, g.id), statusEl(g.status),
      h("span", { class: "hint" }, g.done + "/" + g.total + " · " + g.backends.join(" + ") + (g.colab_units !== null && g.colab_units !== undefined ? " · " + t("colab.units_used", { n: g.colab_units }) : "")))];
    if (g.estimate) kids.push(h("p", { class: "hint" }, t("sweep.estimate", { units: g.estimate.units === null ? "?" : g.estimate.units, n: g.estimate.trials, balance: g.estimate.balance === null ? "?" : g.estimate.balance })));
    if (g.waiting) kids.push(h("p", { class: "warn" }, t("sweep.waiting") + " " + g.waiting));
    if (g.error) kids.push(h("p", { class: "bad" }, g.error));
    const refused = g.items.find((i) => i.error);
    if (refused) kids.push(h("p", { class: "bad" }, refused.error));
    if (g.promoted) kids.push(h("p", { class: "hint" }, t("sweep.promoted", { pkg: g.promoted.package })));
    kids.push(g.ranking.length ? table([{ label: "#" }, { label: t("lab.network") }, { label: t("sweep.config") }, { label: "n", r: true }, { label: t("sweep.mean"), r: true }, { label: "±", r: true }, { label: "p (Holm)", r: true }, { label: t("sweep.verdict") }],
      g.ranking.map((r) => h("tr", {}, h("td", {}, r.rank), h("td", { class: "mono" }, r.package.split("/").slice(-1)[0]), h("td", { class: "mono" }, cfg(r.hparams)), h("td", { class: "r" }, r.n),
        h("td", { class: "r" }, fmt(r.mean)), h("td", { class: "r" }, r.std === null ? "—" : fmt(r.std)), h("td", { class: "r" }, r.p_adj === null ? "—" : r.p_adj.toFixed(3)), h("td", {}, verdictText(r.verdict)))), 560) :
      h("p", { class: "hint" }, t("sweep.no_rank")));
    kids.push(h("p", { class: "hint" }, t("sweep.rule")));
    kids.push(h("div", { class: "row" },
      g.status === "running" ? h("button", { type: "button", class: "danger", onclick: act(async () => { await tool("dlnet_sweep", { action: "cancel", sweep: g.id }); refresh(); }) }, t("lab.stop")) : null,
      g.ranking.length ? h("button", { type: "button", onclick: act(async () => { await tool("dlnet_sweep", { action: "promote", sweep: g.id }); toast(t("sweep.promote_done")); refresh(); }) }, t("sweep.promote")) : null,
      g.status !== "running" ? h("button", { type: "button", class: "danger", onclick: act(async () => { if (!confirm(t("sweep.confirm_delete"))) return; await tool("dlnet_sweep", { action: "delete", sweep: g.id }); st.id = null; refresh(); }) }, t("lab.delete")) : null));
    return kids;
  }
  async function newDialog() {
    const models = (await api("GET", "/api/models")).models.filter((m) => m.package);
    if (!models.length) { toast(t("lab.no_models")); return; }
    const files = (await tool("dlnet_files", { folder: "data", depth: 3, limit: 500 })).entries.filter((e) => e.type === "file" && DATA_EXT.includes(ext(e.path)));
    if (!files.length) { toast(t("files.empty")); return; }
    const cd = colabData() || {};
    const colabReady = cd.installed && cd.logged_in;
    const o = { packages: new Set([models[0].package]), data: files[0].path, target: "", space: "", mode: "grid", n: 8, seeds: 3, local: true, colab: false, gpu: "T4", slots: 1, hours: 0.25, promote: false, epochs: "" };
    const targetBox = h("div");
    async function drawTarget() {
      o.target = "";
      if (ext(o.data) !== ".csv") { targetBox.replaceChildren(); return; }
      try {
        const cols = await csvColumns(o.data);
        o.target = guessTarget(cols);
        targetBox.replaceChildren(h("label", { class: "field" }, h("span", {}, t("new.target")), h("select", { onchange: (e) => { o.target = e.target.value; } }, cols.map((c) => h("option", { value: c, selected: c === o.target ? "selected" : null }, c)))));
      } catch (e) { targetBox.replaceChildren(h("p", { class: "bad" }, e.message)); }
    }
    const note = h("p", { class: "hint" });
    const preview = async () => {
      try {
        const a = { action: "plan", packages: [...o.packages], space: o.space, mode: o.mode, n: Number(o.n), seeds: Number(o.seeds) };
        const r = await tool("dlnet_sweep", a);
        note.className = "hint";
        note.textContent = t("sweep.plan_n", { n: r.count });
      } catch (e) { note.className = "bad"; note.textContent = e.message; }
    };
    const field = (k, lab, type, w) => h("label", { class: "field" }, h("span", {}, lab), h("input", { type: type || "text", class: type ? null : "mono", style: "width:" + (w || 150) + "px", value: String(o[k]), oninput: (e) => { o[k] = e.target.value; preview(); } }));
    const close = modal(h("h3", {}, t("sweep.new_title")),
      h("div", { class: "field" }, h("span", {}, t("sweep.packages")), h("div", { style: "max-height:140px; overflow:auto" }, models.map((m) => h("label", { class: "row", style: "margin:2px 0" },
        h("input", { type: "checkbox", checked: o.packages.has(m.package), onchange: (e) => { if (e.target.checked) o.packages.add(m.package); else o.packages.delete(m.package); preview(); } }), m.package)))),
      h("label", { class: "field" }, h("span", {}, t("lab.dataset")), h("select", { onchange: (e) => { o.data = e.target.value; drawTarget(); } }, files.map((f) => h("option", { value: f.path }, f.path)))),
      targetBox,
      h("label", { class: "field" }, h("span", {}, t("sweep.space")), h("input", { type: "text", class: "mono", placeholder: "lr=0.001,0.003 wd=0.01,0.05", style: "width:100%", oninput: (e) => { o.space = e.target.value; preview(); } })),
      h("p", { class: "hint" }, t("sweep.space_hint")),
      h("div", { class: "row" }, h("label", { class: "field" }, h("span", {}, t("sweep.mode")), h("select", { onchange: (e) => { o.mode = e.target.value; preview(); } }, h("option", { value: "grid" }, t("sweep.grid")), h("option", { value: "random" }, t("sweep.random")))),
        field("n", t("sweep.n"), "number", 80), field("seeds", t("sweep.seeds"), "number", 80), field("epochs", t("models.epochs"), "number", 90)),
      note,
      h("div", { class: "row" },
        h("label", { class: "row" }, h("input", { type: "checkbox", checked: true, onchange: (e) => { o.local = e.target.checked; } }), t("colab.local")),
        h("label", { class: "row" }, h("input", { type: "checkbox", disabled: colabReady ? null : "disabled", onchange: (e) => { o.colab = e.target.checked; } }), t("colab.colab") + (colabReady ? "" : " (" + t("colab.login_first") + ")")),
        field("slots", t("sweep.slots"), "number", 70), field("hours", t("sweep.hours_each"), "number", 80)),
      h("p", { class: "hint" }, t("colab.privacy")),
      h("label", { class: "row", style: "margin:8px 0" }, h("input", { type: "checkbox", onchange: (e) => { o.promote = e.target.checked; } }), t("sweep.promote_opt")),
      h("div", { class: "row", style: "margin-top:14px; justify-content:flex-end" },
        h("button", { type: "button", class: "primary", onclick: act(async () => {
          const backends = [o.local ? "local" : null, o.colab ? "colab" : null].filter(Boolean);
          const a = { action: "start", packages: [...o.packages], data: o.data, space: o.space, mode: o.mode, n: Number(o.n), seeds: Number(o.seeds), backends,
            gpu: o.gpu, hours_each: Number(o.hours), local_slots: Number(o.slots), promote_best: o.promote };
          if (o.target) a.target = o.target;
          if (o.epochs !== "") a.epochs = Number(o.epochs);
          const g = await tool("dlnet_sweep", a);
          close();
          toast(t("sweep.started"));
          st.id = g.id;
          box.open = true;
          await refresh();
        }) }, t("lab.start")),
        h("button", { type: "button", onclick: () => close() }, t("common.cancel"))));
    drawTarget();
    preview();
  }
  function draw() {
    const list = st.list.length ? table([{ label: "id" }, { label: t("sweep.status") }, { label: t("sweep.progress"), r: true }, { label: t("sweep.best"), r: true }],
      st.list.map((x) => h("tr", { class: x.id === st.id ? "on" : "", style: "cursor:pointer", onclick: () => { st.id = x.id; refresh(); } },
        h("td", { class: "mono" }, x.id), h("td", {}, statusEl(x.status)), h("td", { class: "r" }, x.done + "/" + x.total), h("td", { class: "r" }, x.best === null || x.best === undefined ? "—" : fmt(x.best))))) :
      h("p", { class: "hint" }, t("sweep.empty"));
    box.replaceChildren(h("summary", {}, h("strong", {}, t("sweep.title")), " ", h("span", { class: "hint" }, String(st.list.length))), body);
    body.replaceChildren(h("p", { class: "hint" }, t("sweep.lead")), h("div", { class: "row" }, h("button", { type: "button", class: "primary", onclick: act(newDialog) }, t("sweep.new"))), list,
      ...(st.cur ? [h("div", { style: "margin-top:12px" }, ...detail(st.cur))] : []));
  }
  async function refresh() {
    st.list = (await tool("dlnet_sweep", { action: "list" })).sweeps;
    if (!st.id && st.list.length) st.id = (st.list.find((x) => x.status === "running") || st.list[0]).id;
    st.cur = st.id && st.list.some((x) => x.id === st.id) ? await tool("dlnet_sweep", { action: "show", sweep: st.id }) : null;
    draw();
  }
  return { el: box, refresh };
}

async function viewLab(main, _rest, params) {
  const st = { id: params.id || null, filter: store("lab_filter") || "all", trials: [], picked: new Set(), compare: false, offset: 0, rows: [], report: "" };
  const list = h("div", { class: "list" });
  const detail = h("div", { class: "grow card" });
  const filters = h("div", { class: "tabs" });
  const cmpBtn = h("button", { type: "button", onclick: () => { st.compare = true; drawDetail(); } });
  const FIN = ["succeeded", "failed", "cancelled", "lost"];
  const test = (x) => ((x.final || {}).test || {}).score;
  function drawFilters() {
    filters.replaceChildren(...["all", "active", "succeeded", "failed"].map((f) => h("button", { type: "button", class: f === st.filter ? "on" : "",
      onclick: () => { st.filter = f; store("lab_filter", f); drawFilters(); drawList(); } }, t("lab.filter." + f))));
  }
  function drawList() {
    const keep = (x) => st.filter === "all" || (st.filter === "active" && busy(x.status)) || (st.filter === "succeeded" && x.status === "succeeded") || (st.filter === "failed" && (x.status === "failed" || x.status === "lost"));
    const shown = st.trials.filter(keep);
    cmpBtn.textContent = t("lab.compare", { n: st.picked.size });
    cmpBtn.disabled = st.picked.size < 2;
    list.replaceChildren(...(shown.length ? shown.map((x) => h("div", { class: "item" + (x.id === st.id && !st.compare ? " on" : ""), style: "gap:8px" },
      h("input", { type: "checkbox", "aria-label": t("lab.compare", { n: "" }), checked: st.picked.has(x.id),
        onchange: (e) => { if (e.target.checked) st.picked.add(x.id); else st.picked.delete(x.id); drawList(); } }),
      h("button", { type: "button", class: "item", style: "flex:1; min-width:0", onclick: () => { st.id = x.id; st.compare = false; st.offset = 0; st.rows = []; history.replaceState(null, "", "#/lab?id=" + encodeURIComponent(x.id)); drawList(); drawDetail(); } },
        h("span", { class: "two" }, h("span", { class: "mono", title: x.title }, x.title),
          h("span", { class: "meta" }, x.id + " · " + (x.epochs_done || 0) + " " + t("lab.k_epochs").toLowerCase() + (x.best_val !== null && x.best_val !== undefined ? " · " + fmt(x.best_val) : ""))),
        statusEl(x.status)))) : [h("p", { class: "hint", style: "padding:8px" }, t("lab.empty"))]));
  }
  async function control(action, extra) {
    return tool("dlnet_trial_control", { trial: st.id, action, ...(extra || {}) });
  }
  async function drawDetail() {
    if (st.compare) return drawCompare();
    if (!st.id) { detail.replaceChildren(h("p", { class: "hint" }, t("lab.pick"))); return; }
    const id = st.id;
    const x = await tool("dlnet_trial", { trial: id });
    if (id !== st.id || st.compare) return;
    const m = await tool("dlnet_trial_curve", { trial: id, offset: st.offset });
    if (id !== st.id) return;
    st.rows = st.offset && m.offset >= st.offset ? st.rows.concat(m.rows) : m.rows;
    st.offset = m.offset;
    if (!busy(x.status) && (!st.report || st.reportId !== id || st.reportFor !== x.status + x.epochs_done)) {
      st.report = (await tool("dlnet_trial_report", { trial: id })).report;
      st.reportId = id;
      st.reportFor = x.status + x.epochs_done;
    } else if (busy(x.status)) st.report = "";
    const hp = x.hparams || {}, se = x.searched || {};
    const rowsHp = [["lr", t("lab.lr")], ["wd", t("lab.wd")], ["batch", t("lab.batch")], ["epochs", t("lab.k_epochs")]].map(([k, lab]) =>
      h("tr", {}, h("td", {}, lab), h("td", { class: "r num" }, hp[k] !== undefined ? String(hp[k]) : h("span", { class: "hint" }, t("lab.hp.default"))), h("td", { class: "r num" }, se[k] !== undefined && se[k] !== null ? String(se[k]) : "—")));
    for (const k of ["seed", "device", "amp", "target"]) if (hp[k] !== undefined) rowsHp.push(h("tr", {}, h("td", {}, k), h("td", { class: "r num" }, String(hp[k])), h("td", {}, "")));
    const fin = FIN.includes(x.status);
    const kpi = (k, v) => h("div", { class: "kpi" }, h("div", { class: "k" }, k), h("div", { class: "v" }, v));
    detail.replaceChildren(...[
      h("div", { class: "head", style: "margin-bottom:12px" },
        h("div", { style: "min-width:0" }, h("h3", { style: "overflow-wrap:anywhere" }, x.title),
          h("div", { class: "row", style: "font-size:12px; color:var(--muted)" }, statusEl(x.status), h("span", { class: "mono" }, x.id), "·", when(x.created), x.error ? h("span", { class: "bad" }, "· " + x.error) : null)),
        h("div", { class: "row" },
          busy(x.status) ? h("button", { type: "button", class: "danger", onclick: act(async () => { await control("cancel"); toast(t("run.cancelled")); drawDetail(); }) }, t("lab.stop")) : null,
          fin && x.files.includes("last.pt") ? h("button", { type: "button", onclick: act(async () => { await control("resume"); drawDetail(); }) }, t("lab.resume")) : null,
          h("button", { type: "button", onclick: act(async () => { const c = await control("clone"); st.id = c.id; st.offset = 0; st.rows = []; await load(); drawDetail(); }) }, t("lab.clone")),
          x.weights && fin ? h("button", { type: "button", onclick: act(async () => { await control("promote"); toast(t("lab.promoted")); }) }, t("lab.promote")) : null,
          fin ? h("button", { type: "button", class: "danger", onclick: act(async () => { if (!confirm(t("lab.confirm_delete"))) return; await control("delete"); st.id = null; history.replaceState(null, "", "#/lab"); await load(); drawDetail(); }) }, t("lab.delete")) : null)),
      h("div", { class: "kpis", style: "margin-bottom:16px" }, kpi(t("lab.k_epochs"), String(x.epochs_done) + (se.epochs ? " / " + (hp.epochs || se.epochs) : "")), kpi(t("lab.k_best"), fmt(x.best_val)), kpi(t("lab.k_test"), fmt(((x.final || {}).test || {}).score)), kpi(t("lab.k_time"), duration(x.seconds))),
      h("h2", {}, t("lab.curves")),
      h("div", { class: "cols2", style: "grid-template-columns:repeat(auto-fit,minmax(280px,1fr))" }, curvesChart([{ rows: st.rows, color: LAB_COLORS[1] }], "train_loss", t("lab.loss")), curvesChart([{ rows: st.rows, color: LAB_COLORS[2] }], "val", t("lab.val"))),
      h("h2", {}, t("lab.hparams")),
      table([{ label: "" }, { label: t("lab.hp.used"), r: 1 }, { label: t("lab.hp.searched"), r: 1 }], rowsHp),
      h("p", { class: "hint" }, t("lab.package") + ": ", h("a", { href: "#/model/" + encodeURIComponent(x.package) }, x.package), " · " + t("lab.data") + ": ", h("span", { class: "mono" }, x.data), " · " + t("lab.backend") + ": " + (x.host || x.backend) + (x.colab_units !== null && x.colab_units !== undefined ? " · " + t("colab.units_used", { n: x.colab_units }) : "") + " · " + t("lab.files") + ": " + x.files.join(", ")),
      x.job_id ? h("p", {}, h("a", { href: "#/jobs?id=" + encodeURIComponent(x.job_id) }, t("lab.open_job"))) : null,
      st.report ? h("details", { open: true }, h("summary", { class: "hint" }, t("lab.report")), h("pre", { class: "code", style: "white-space:pre-wrap" }, st.report)) : null].filter(Boolean));
  }
  async function drawCompare() {
    const ids = [...st.picked];
    const c = await tool("dlnet_trial_compare", { trials: ids });
    const series = c.trials.map((x, i) => ({ rows: x.curve, color: LAB_COLORS[i % LAB_COLORS.length] }));
    detail.replaceChildren(
      h("div", { class: "head", style: "margin-bottom:12px" }, h("h3", {}, t("lab.cmp_title")), h("button", { type: "button", onclick: () => { st.compare = false; drawList(); drawDetail(); } }, t("lab.cmp_back"))),
      curvesChart(series, "val", t("lab.cmp_curves")),
      h("div", { class: "row", style: "margin:8px 0" }, c.trials.map((x, i) => h("span", { class: "chip", style: "border-left:4px solid " + LAB_COLORS[i % LAB_COLORS.length] }, x.id))),
      table([{ label: t("lab.col.trial") }, { label: t("lab.col.network") }, { label: "lr", r: 1 }, { label: "wd", r: 1 }, { label: "batch", r: 1 }, { label: t("lab.k_epochs"), r: 1 }, { label: t("lab.col.val"), r: 1 }, { label: t("lab.col.test"), r: 1 }, { label: t("lab.col.time"), r: 1 }],
        c.trials.map((x) => { const hp = x.hparams || {}, se = x.searched || {}; const v = (k) => (hp[k] !== undefined ? hp[k] : se[k]);
          return h("tr", {}, h("td", { class: "mono" }, x.id, x.id === c.best ? h("span", { class: "sub" }, t("lab.cmp_best")) : null), h("td", {}, x.package.split("/").pop()),
            h("td", { class: "r num" }, v("lr") ?? "—"), h("td", { class: "r num" }, v("wd") ?? "—"), h("td", { class: "r num" }, v("batch") ?? "—"), h("td", { class: "r num" }, v("epochs") ?? "—"),
            h("td", { class: "r num" }, fmt(x.best_val)), h("td", { class: "r num" }, fmt(test(x))), h("td", { class: "r num" }, duration(x.seconds))); })));
  }
  async function newDialog() {
    const models = (await api("GET", "/api/models")).models.filter((m) => m.package);
    if (!models.length) { toast(t("lab.no_models")); return; }
    const files = (await tool("dlnet_files", { folder: "data", depth: 3, limit: 500 })).entries.filter((e) => e.type === "file" && DATA_EXT.includes(ext(e.path)));
    if (!files.length) { toast(t("files.empty")); return; }
    const cd = cc.data || {};
    const o = { package: models[0].package, data: files[0].path, target: "", epochs: "", seed: "", lr: "", wd: "", batch: "", device: "auto", amp: "auto", promote: false, backend: "local", gpu: "T4" };
    const colabReady = cd.installed && cd.logged_in;
    const colabNote = h("p", { class: "hint", hidden: true }, t("colab.privacy"));
    const deviceRow = h("div", { class: "row" });
    const drawBackend = () => {
      colabNote.hidden = o.backend !== "colab";
      deviceRow.replaceChildren(o.backend === "colab" ?
        h("label", { class: "field" }, h("span", {}, t("colab.gpu")), h("select", { onchange: (e) => { o.gpu = e.target.value; } }, [...(cd.gpus || ["T4"]), "cpu"].map((d) => h("option", { value: d, selected: d === o.gpu ? "selected" : null }, d)))) :
        h("label", { class: "field" }, h("span", {}, t("models.device")), h("select", { onchange: (e) => { o.device = e.target.value; } }, ["auto", "cpu", "cuda", "mps"].map((d) => h("option", { value: d }, d)))),
        h("label", { class: "field" }, h("span", {}, t("lab.amp")), h("select", { onchange: (e) => { o.amp = e.target.value; } }, ["auto", "off", "bf16", "fp16"].map((d) => h("option", { value: d }, d)))));
    };
    const targetBox = h("div");
    async function drawTarget() {
      o.target = "";
      if (ext(o.data) !== ".csv") { targetBox.replaceChildren(); return; }
      try {
        const cols = await csvColumns(o.data);
        o.target = guessTarget(cols);
        targetBox.replaceChildren(h("label", { class: "field" }, h("span", {}, t("new.target")),
          h("select", { onchange: (e) => { o.target = e.target.value; } }, cols.map((c) => h("option", { value: c, selected: c === o.target ? "selected" : null }, c)))));
      } catch (e) { targetBox.replaceChildren(h("p", { class: "bad" }, e.message)); }
    }
    const num = (k, lab, step) => h("label", { class: "field" }, h("span", {}, t(lab)), h("input", { type: "number", step: step || "any", min: 0, style: "width:120px", oninput: (e) => { o[k] = e.target.value; } }));
    const close = modal(h("h3", {}, t("lab.new_title")),
      h("label", { class: "field" }, h("span", {}, t("lab.network")), h("select", { onchange: (e) => { o.package = e.target.value; } }, models.map((m) => h("option", { value: m.package }, m.package + (m.trained ? " ✓" : ""))))),
      h("label", { class: "field" }, h("span", {}, t("lab.dataset")), h("select", { onchange: (e) => { o.data = e.target.value; drawTarget(); } }, files.map((f) => h("option", { value: f.path }, f.path)))),
      targetBox,
      h("div", { class: "row" }, num("epochs", "models.epochs", 1), num("seed", "models.seed", 1), num("batch", "lab.batch", 1)),
      h("div", { class: "row" }, num("lr", "lab.lr"), num("wd", "lab.wd")),
      h("label", { class: "field" }, h("span", {}, t("colab.where")),
        h("select", { onchange: (e) => { o.backend = e.target.value; drawBackend(); } }, h("option", { value: "local" }, t("colab.local")), h("option", { value: "colab", disabled: colabReady ? null : "disabled" }, t("colab.colab") + (colabReady ? "" : " (" + t("colab.login_first") + ")")))),
      deviceRow, colabNote,
      h("label", { class: "row", style: "margin:8px 0" }, h("input", { type: "checkbox", onchange: (e) => { o.promote = e.target.checked; } }), t("lab.promote_opt")),
      h("div", { class: "row", style: "margin-top:14px; justify-content:flex-end" },
        h("button", { type: "button", class: "primary", onclick: act(async () => {
          const a = { package: o.package, data: o.data, promote: o.promote };
          for (const k of ["target", "epochs", "seed", "lr", "wd", "batch"]) if (o[k] !== "") a[k] = ["target"].includes(k) ? o[k] : Number(o[k]);
          if (o.backend === "local" && o.device !== "auto") a.device = o.device;
          if (o.amp !== "auto") a.amp = o.amp;
          if (o.backend === "colab") { a.backend = "colab"; a.gpu = o.gpu; }
          const r = await tool("dlnet_train", { ...a, wait: 0 });
          close();
          toast(t("lab.started"));
          if (r.trial) { st.id = r.trial; st.compare = false; st.offset = 0; st.rows = []; }
          await load();
          drawDetail();
        }) }, t("lab.start")),
        h("button", { type: "button", onclick: () => close() }, t("common.cancel"))));
    drawTarget();
    drawBackend();
  }
  async function load() {
    st.trials = (await tool("dlnet_trials", { limit: 200 })).trials;
    for (const id of [...st.picked]) if (!st.trials.some((x) => x.id === id)) st.picked.delete(id);
    if (!st.id && st.trials.length) st.id = (st.trials.find((x) => busy(x.status)) || st.trials[0]).id;
    drawList();
  }
  const cc = colabCard();
  const sc = sweepsCard(() => cc.data);
  main.replaceChildren(head(t("lab.title"), t("lab.lead"), h("button", { type: "button", class: "primary", onclick: act(newDialog) }, t("lab.new")), cmpBtn), cc.el, sc.el,
    h("div", { class: "split" }, h("div", { class: "side" }, filters, h("div", { class: "card", style: "padding:6px; max-height:70vh; overflow:auto" }, list), h("p", { class: "hint" }, t("lab.compare_hint"))), detail));
  drawFilters();
  await load();
  cc.refresh().catch((e) => toast(e.message));
  sc.refresh().catch((e) => toast(e.message));
  await drawDetail();
  let tick = 0;
  every(2000, async () => {
    if (S.view !== "lab") return;
    try {
      await load();
      if (!st.compare) await drawDetail();
      const lg = (cc.data || {}).login || {};
      if (tick % 2 === 0) await sc.refresh();
      if (++tick % 10 === 0 || ["starting", "url", "checking"].includes(lg.state)) await cc.refresh();
    } catch (e) { /* next tick */ }
  });
}

/* ------------------------------------------------------------------ files */

async function viewFiles(main) {
  const tree = h("div", { class: "list" });
  const preview = h("div", { class: "grow card" });
  let selected = null;
  const drop = h("div", { class: "drop" }, t("files.drop"));
  const picker = h("input", { type: "file", multiple: true, style: "display:none", onchange: () => upload(picker.files) });
  drop.append(" ", h("button", { type: "button", class: "chip", onclick: () => picker.click() }, t("files.choose")), picker);
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); upload(e.dataTransfer.files); });

  async function upload(files) {
    for (const f of files) {
      const dest = (/\.ya?ml$/i.test(f.name) ? "papers/" : "data/") + f.name.replace(/[^\w.-]/g, "_");
      toast(t("files.uploading", { name: f.name }));
      const r = await fetch(fileUrl(dest).split("?")[0], { method: "PUT", body: f, headers: { "X-DLNet-Token": TOKEN } });
      if (!r.ok) { toast(((await r.json().catch(() => ({}))).error) || r.statusText); return; }
    }
    toast(t("files.uploaded", { n: files.length }));
    load();
  }
  async function show(entry) {
    selected = entry.path;
    for (const b of tree.querySelectorAll(".item")) b.classList.toggle("on", b.dataset.path === selected);
    const kids = [h("div", { class: "mono", style: "font-weight:500; overflow-wrap:anywhere" }, entry.path),
      h("div", { class: "hint", style: "margin:4px 0 16px" }, bytes(entry.bytes) + " · " + entry.modified)];
    const e = ext(entry.path);
    const actions = h("div", { class: "row", style: "margin-top:16px" });
    if (DATA_EXT.includes(e) && entry.path.startsWith("data/")) {
      const info = h("div", { class: "grid3 sunken" }, h("div", { class: "hint" }, t("files.detecting")));
      kids.push(info);
      actions.append(h("a", { class: "btn primary", href: "#/new?data=" + encodeURIComponent(entry.path) }, t("files.use_input")));
      if (e === ".csv") {
        info.replaceChildren(h("p", { class: "hint" }, t("files.csv_hint")));
      } else tool("dlnet_profile", { data: entry.path }).then((p) => {
        if (selected !== entry.path) return;
        const pr = p.profile || {};
        info.replaceChildren(
          kv(t("files.kind"), t("kind." + (p.plugin || "unknown"))),
          kv(t("files.task"), pr.task || "—"),
          kv(t("files.shape"), pr.shape ? pr.shape.join(" × ") : (pr.n_features ? t("files.features", { n: pr.n_features }) : "—")),
          kv(t("files.samples"), pr.n_train ? t("files.train_samples", { n: pr.n_train }) : "—"),
          kv(t("files.classes"), pr.n_classes || "—"));
      }).catch((err) => { if (selected === entry.path) info.replaceChildren(h("p", { class: "hint warn" }, t("files.not_data") + " " + err.message)); });
    }
    if (TEXT_EXT.includes(e) && entry.bytes < 2_000_000) {
      const pre = h("pre", { class: "code", style: "max-height:420px; overflow:auto" }, "…");
      kids.push(h("div", { style: "margin-top:14px" }, pre));
      tool("dlnet_read_file", { path: entry.path, limit: 6000 }).then((r) => { pre.textContent = r.text + (r.more ? "\n…" : ""); })
        .catch((err) => { pre.textContent = err.message; });
    }
    actions.append(h("a", { class: "btn", href: fileUrl(entry.path), target: "_blank", rel: "noopener" }, t("files.open_raw")),
      h("a", { class: "btn", href: fileUrl(entry.path, true) }, t("common.download")));
    kids.push(actions);
    preview.replaceChildren(...kids);
  }
  async function load() {
    const r = await tool("dlnet_files", { depth: 3, limit: 600 });
    const entries = r.entries.filter((e) => !e.path.startsWith("jobs/") && !e.path.startsWith("runs/_trash"));
    let last = null;
    const items = [];
    for (const e of entries) {
      const folder = e.path.includes("/") ? e.path.slice(0, e.path.lastIndexOf("/") + 1) : "./";
      if (folder !== last) { items.push(h("div", { class: "mono hint", style: "padding:12px 10px 4px; overflow-wrap:anywhere" }, folder)); last = folder; }
      if (e.type === "dir") continue;
      items.push(h("button", { class: "item", type: "button", "data-path": e.path, onclick: () => show(e) },
        h("span", { class: "mono", title: e.path }, e.path.slice(folder === "./" ? 0 : folder.length)), h("span", { class: "meta" }, bytes(e.bytes))));
    }
    tree.replaceChildren(...(items.length ? items : [h("p", { class: "hint" }, t("files.empty"))]));
    if (!selected) preview.replaceChildren(h("p", { class: "hint" }, t("files.pick")));
  }
  main.replaceChildren(
    head(t("files.title"), t("files.lead"),
      h("button", { type: "button", class: "primary", onclick: () => importFromComputer(() => load()) }, t("files.import")),
      h("button", { type: "button", onclick: act(() => api("POST", "/api/reveal", { path: "data" })) }, t("common.reveal"))),
    drop,
    h("div", { class: "split", style: "margin-top:20px" }, h("nav", { class: "side card", style: "padding:6px; max-height:70vh; overflow:auto", "aria-label": t("files.title") }, tree), preview));
  await load();
}

/* ------------------------------------------------------------------ CLI forms (shared) */

let COMMANDS = null;
async function commands() {
  if (!COMMANDS) COMMANDS = (await api("GET", "/api/commands")).commands;
  return COMMANDS;
}

/** One input per CLI option; `values` is filled in place. Returns the form element. */
function optionForm(options, values, onChange) {
  const fields = options.map((o) => {
    const label = (o.flag || o.dest) + (o.required ? " *" : "");
    const set = (v) => { values[o.dest] = v; onChange(); };
    let input;
    if (o.kind === "bool") {
      return h("label", { class: "check", style: "display:flex", title: o.help }, h("input", { type: "checkbox", checked: values[o.dest] === true, onchange: (e) => set(e.target.checked) }),
        h("span", { class: "mono", style: "font-size:12px" }, label));
    }
    if (o.choices) {
      input = h("select", { onchange: (e) => set(e.target.value || null) }, h("option", { value: "" }, o.default !== null && o.default !== undefined ? t("cmd.default", { v: o.default }) : "—"),
        o.choices.map((c) => h("option", { value: c, selected: String(values[o.dest]) === c ? "selected" : null }, c)));
    } else {
      const ph = o.default !== null && o.default !== undefined && o.default !== false && String(o.default) !== "" ? String(Array.isArray(o.default) ? o.default.join(" ") : o.default) : "";
      input = h("input", { type: o.kind === "int" || o.kind === "float" ? "number" : "text", step: o.kind === "float" ? "any" : null, class: "mono", placeholder: ph,
        value: Array.isArray(values[o.dest]) ? values[o.dest].join(" ") : values[o.dest] ?? "",
        oninput: (e) => {
          const v = e.target.value.trim();
          if (!v) return set(null);
          if (o.kind === "list") return set(v.split(/\s+/));
          if (o.kind === "int") return set(parseInt(v, 10));
          if (o.kind === "float") return set(parseFloat(v));
          return set(v);
        } });
    }
    return h("label", { class: "field" }, h("span", { class: "mono" }, label), input, o.help ? h("span", { class: "hint" }, o.help) : null);
  });
  return h("div", { class: "form-grid" }, fields);
}

function cliLine(name, options, values) {
  const argv = ["dlnet", name];
  for (const o of options.filter((x) => x.positional)) {
    const v = values[o.dest];
    if (v !== undefined && v !== null && v !== "") argv.push(...(Array.isArray(v) ? v : [v]).map(String));
  }
  for (const o of options.filter((x) => !x.positional)) {
    const v = values[o.dest];
    if (v === undefined || v === null || v === "" || v === false || (Array.isArray(v) && !v.length)) continue;
    if (v === true) argv.push(o.flag);
    else argv.push(o.flag, ...(Array.isArray(v) ? v : [v]).map(String));
  }
  return commandText(argv);
}

async function viewCommands(main, rest) {
  const cmds = await commands();
  const runnable = cmds.filter((c) => c.options);
  const current = runnable.find((c) => c.name === rest) || runnable.find((c) => c.name === "plan") || runnable[0];
  const values = {};
  const pre = h("pre", { class: "code" });
  const update = () => { pre.textContent = cliLine(current.name, current.options, values); };
  const req = current.options.filter((o) => o.required);
  const opt = current.options.filter((o) => !o.required);
  main.replaceChildren(
    head(t("cmd.title"), t("cmd.lead")),
    h("div", { class: "split" },
      h("nav", { class: "side" }, h("div", { class: "list card", style: "padding:6px" }, cmds.map((c) => c.options
        ? h("a", { class: "item" + (c === current ? " on" : ""), href: "#/commands/" + c.name }, h("span", { class: "two" }, h("span", { class: "mono" }, "dlnet " + c.name), h("span", { class: "meta", style: "white-space:normal" }, c.help)))
        : h("div", { class: "item", style: "opacity:.7" }, h("span", { class: "two" }, h("span", { class: "mono" }, "dlnet " + c.name), h("span", { class: "meta", style: "white-space:normal" }, t("cmd.managed", { where: t("cmd.where." + c.name) }))))))),
      h("div", { class: "grow card" },
        h("h3", { class: "mono" }, "dlnet " + current.name), h("p", { class: "hint", style: "margin:0 0 16px" }, current.help),
        req.length ? optionForm(req, values, update) : null,
        opt.length ? h("details", { class: "more", open: req.length ? null : true }, h("summary", {}, t("cmd.options", { n: opt.length })), optionForm(opt, values, update)) : h("p", { class: "hint" }, t("cmd.no_options")),
        h("h2", { style: "margin-top:18px" }, t("run.command")), pre,
        h("div", { class: "row", style: "margin-top:12px" },
          h("button", { type: "button", class: "primary", onclick: act(async () => {
            const r = await api("POST", "/api/command", { command: current.name, values });
            toast(t("cmd.started"));
            location.hash = "#/jobs?id=" + encodeURIComponent(r.job_id);
          }) }, t("cmd.run")),
          h("button", { type: "button", onclick: () => copy(oneLine(pre.textContent)) }, t("new.copy_command")),
          h("button", { type: "button", onclick: () => pickPath("file", store("import_dir") || "").then((p) => { if (p) copy(p); }) }, t("cmd.copy_path"))),
        h("p", { class: "hint" }, t("cmd.paths_hint")))));
  update();
}

/* ------------------------------------------------------------------ new run (+ plan) */

const BASIC = ["data", "gt", "out", "budget", "topk", "papers", "paper_recipe"];

/* the header of a CSV: the target column is chosen from it (DLNet cannot guess which one is the label) */
async function csvColumns(path) {
  const r = await tool("dlnet_read_file", { path, limit: 8192 });
  const line = (r.text || "").split(/\r?\n/)[0] || "";
  const sep = [",", ";", "\t", "|"].map((c) => [c, line.split(c).length]).sort((a, b) => b[1] - a[1])[0][0];
  return line.split(sep).map((c) => c.trim().replace(/^"|"$/g, "")).filter(Boolean);
}
const guessTarget = (cols) => cols.find((c) => /^(label|target|class|y|outcome|species)$/i.test(c)) || cols[cols.length - 1] || "";

async function viewNew(main, _rest, params) {
  const r = await tool("dlnet_files", { depth: 4, limit: 1000 });
  const files = r.entries.filter((e) => e.type === "file");
  const dataFiles = files.filter((e) => e.path.startsWith("data/") && DATA_EXT.includes(ext(e.path)));
  const cards = files.filter((e) => /\.ya?ml$/i.test(e.path) && !e.path.startsWith("runs/"));
  const st = { data: params.data || (dataFiles[0] || {}).path || "", gt: "", name: "", budget: "10m", topk: 3,
    papers: new Set(), recipe: false, plugin: null, extra: {}, target: "", cols: [] };
  if (!dataFiles.length) {
    main.replaceChildren(head(t("new.title"), t("new.lead")), h("div", { class: "empty" }, t("new.no_data"), " ",
      h("a", { href: "#/files" }, t("new.go_files")), " ",
      h("button", { type: "button", class: "primary", onclick: () => importFromComputer((p) => { location.hash = "#/new?data=" + encodeURIComponent(p); route(); }) }, t("files.import"))));
    return;
  }
  const design = (await commands()).find((c) => c.name === "design");
  const advanced = design.options.filter((o) => !BASIC.includes(o.dest));
  const info = h("div", { class: "grid3 sunken" });
  const gtWrap = h("div", { class: "field" });
  const targetWrap = h("div", { class: "field" });
  const cmdPre = h("pre", { class: "code" });
  const planBox = h("div");
  const budgets = h("div", { class: "row" });
  const custom = h("input", { type: "text", class: "mono", style: "width:110px", placeholder: "2h", "aria-label": t("new.custom_budget"),
    oninput: () => { if (custom.value.trim()) { st.budget = custom.value.trim(); drawBudgets(); update(); } } });

  function extra() {
    const o = {};
    for (const [k, v] of Object.entries(st.extra)) if (v !== null && v !== undefined && v !== "" && v !== false) o[k] = v;
    return o;
  }
  function values() {
    const v = { data: st.data, budget: st.budget, topk: Number(st.topk) || 3, out: "runs/" + (st.name || autoName()), ...extra() };
    if (st.gt) v.gt = st.gt;
    if (st.target && !v.target) v.target = st.target;
    if (st.papers.size) { v.papers = [...st.papers]; if (st.recipe) v.paper_recipe = true; }
    return v;
  }
  function autoName() {
    const base = st.data.split("/").pop().replace(/\.[^.]+$/, "").replace(/[^\w.-]/g, "_");
    const d = new Date();
    const p = (n) => String(n).padStart(2, "0");
    return base + "-" + p(d.getMonth() + 1) + p(d.getDate()) + "-" + p(d.getHours()) + p(d.getMinutes());
  }
  function update() { cmdPre.textContent = cliLine("design", design.options, values()); }
  function drawBudgets() {
    budgets.replaceChildren(...BUDGETS.map((b) => h("button", { type: "button", class: "choice" + (b === st.budget ? " on" : ""),
      onclick: () => { st.budget = b; custom.value = ""; drawBudgets(); update(); } }, b)), custom);
  }
  function drawTarget() {
    if (ext(st.data) !== ".csv" || !st.cols.length) { targetWrap.replaceChildren(); return; }
    targetWrap.replaceChildren(h("span", {}, t("new.target")),
      h("select", { "aria-label": t("new.target"), onchange: (e) => { st.target = e.target.value; update(); detect(true); } },
        st.cols.map((c) => h("option", { value: c, selected: c === st.target ? "selected" : null }, c))),
      h("p", { class: "hint" }, t("new.target_hint")));
  }
  async function detect(keepTarget) {
    info.replaceChildren(h("div", { class: "hint" }, t("files.detecting")));
    gtWrap.replaceChildren();
    if (!keepTarget) { st.target = ""; st.cols = []; targetWrap.replaceChildren(); }
    try {
      if (ext(st.data) === ".csv" && !keepTarget) {
        st.cols = await csvColumns(st.data);
        st.target = guessTarget(st.cols);
        drawTarget();
        update();
      }
      const args = { data: st.data };
      if (st.gt) args.gt = st.gt;
      if (st.target) args.target = st.target;
      const p = await tool("dlnet_profile", args);
      const pr = p.profile || {};
      st.plugin = p.plugin;
      info.replaceChildren(kv(t("files.kind"), t("kind." + (p.plugin || "unknown"))),
        kv(t("files.task"), pr.task || "—"),
        kv(t("files.shape"), pr.shape ? pr.shape.join(" × ") : (pr.n_features ? t("files.features", { n: pr.n_features }) : "—")),
        kv(t("files.classes"), pr.n_classes || "—"));
    } catch (e) {
      info.replaceChildren(h("p", { class: "hint warn" }, e.message));
    }
    if (ext(st.data) === ".mat" || st.plugin === "hsi" || st.plugin === "hsi_sr") drawGt();
  }
  function drawGt() {
    const others = dataFiles.filter((f) => f.path !== st.data && DATA_EXT.includes(ext(f.path)));
    if (!st.gt) {
      const guess = others.find((f) => /gt|ground/i.test(f.path) && f.path.split("/").slice(0, -1).join("/") === st.data.split("/").slice(0, -1).join("/"));
      if (guess) { st.gt = guess.path; update(); }
    }
    gtWrap.replaceChildren(h("span", {}, t("new.gt")), h("select", { onchange: (e) => { st.gt = e.target.value; update(); } },
      h("option", { value: "" }, t("new.gt_none")), others.map((f) => h("option", { value: f.path, selected: f.path === st.gt ? "selected" : null }, f.path))),
      h("p", { class: "hint" }, t("new.gt_hint")));
  }
  function toolArgs() {
    const v = values();
    const a = { data: v.data, budget: v.budget, topk: v.topk };
    if (v.gt) a.gt = v.gt;
    if (v.target) a.target = v.target;
    if (v.papers) { a.papers = v.papers; if (v.paper_recipe) a.paper_recipe = true; }
    return a;
  }
  const useCli = () => Object.keys(extra()).length > 0;  // advanced options: run through the CLI itself
  async function estimate(btn) {
    btn.disabled = true;
    planBox.replaceChildren(h("p", { class: "hint" }, t("new.estimating")));
    try {
      let job = await tool("dlnet_plan", toolArgs());
      while (job.ok === null || job.ok === undefined) {
        if (S.view !== "new") return;
        planBox.replaceChildren(h("p", { class: "hint" }, t("new.estimating"), " ", h("span", { class: "mono" }, ((job.log_tail || []).slice(-1)[0] || "").slice(0, 90))));
        await new Promise((res) => setTimeout(res, 2000));
        job = await tool("dlnet_job", { job_id: job.job_id, log_lines: 2 });
      }
      if (!job.ok) throw new Error((job.error || "") + " " + (job.log_tail || []).slice(-3).join(" "));
      planBox.replaceChildren(renderPlan(job.plan));
    } catch (e) {
      planBox.replaceChildren(h("p", { class: "bad" }, t("new.plan_failed") + " " + e.message));
    } finally { btn.disabled = false; }
  }
  async function start(btn) {
    btn.disabled = true;
    try {
      const v = values();
      if (useCli()) {
        const r = await api("POST", "/api/command", { command: "design", values: v });
        toast(t("new.started"));
        location.hash = "#/jobs?id=" + encodeURIComponent(r.job_id);
        return;
      }
      const job = await tool("dlnet_design", { ...toolArgs(), name: v.out.split("/").pop() });
      toast(t("new.started"));
      const name = (job.out || "").split("/").pop();
      location.hash = name ? "#/run/" + encodeURIComponent(name) : "#/runs";
    } catch (e) { toast(e.message); btn.disabled = false; }
  }
  const nameInput = h("input", { type: "text", class: "mono", placeholder: autoName(), "aria-label": t("new.output"), oninput: (e) => { st.name = e.target.value.trim(); update(); } });
  main.replaceChildren(
    head(t("new.title"), t("new.lead")),
    h("div", { class: "card" }, h("h2", {}, t("new.input")),
      h("div", { class: "row", style: "margin-bottom:12px" },
        h("select", { style: "flex:1", "aria-label": t("new.input"), onchange: (e) => { st.data = e.target.value; st.gt = ""; nameInput.placeholder = autoName(); update(); detect(); } },
          dataFiles.map((f) => h("option", { value: f.path, selected: f.path === st.data ? "selected" : null }, f.path + "  (" + bytes(f.bytes) + ")"))),
        h("button", { type: "button", onclick: () => importFromComputer((p) => { location.hash = "#/new?data=" + encodeURIComponent(p); route(); }) }, t("files.import"))),
      info, targetWrap, gtWrap),
    h("div", { class: "card", style: "margin-top:16px" }, h("h2", {}, t("new.output")),
      h("div", { class: "row" }, h("span", { class: "mono muted" }, "runs/"), nameInput),
      h("p", { class: "hint" }, t("new.output_hint")),
      h("h2", { style: "margin-top:20px" }, t("new.budget")), budgets, h("p", { class: "hint" }, t("new.budget_hint")),
      h("label", { class: "check", style: "margin-top:8px" }, t("new.topk"), h("input", { type: "number", min: 1, max: 10, value: st.topk, style: "width:72px",
        oninput: (e) => { st.topk = e.target.value; update(); } }))),
    h("div", { class: "card", style: "margin-top:16px" }, h("h2", {}, t("new.papers")),
      cards.length ? h("div", {}, cards.map((c) => h("label", { class: "check", style: "display:flex" },
        h("input", { type: "checkbox", onchange: (e) => { if (e.target.checked) st.papers.add(c.path); else st.papers.delete(c.path); update(); } }),
        h("span", { class: "mono" }, c.path))),
        h("label", { class: "check" }, h("input", { type: "checkbox", onchange: (e) => { st.recipe = e.target.checked; update(); } }), t("new.recipe")))
        : h("p", { class: "hint" }, t("new.no_cards")),
      h("p", { class: "hint" }, t("new.papers_hint")),
      h("details", { class: "more" }, h("summary", {}, t("new.advanced", { n: advanced.length })),
        h("p", { class: "hint", style: "margin:0 0 12px" }, t("new.advanced_hint")), optionForm(advanced, st.extra, update))),
    h("section", {}, h("h2", {}, t("new.command")), cmdPre,
      h("div", { class: "row", style: "margin-top:12px" },
        h("button", { type: "button", onclick: (e) => estimate(e.currentTarget) }, t("new.estimate")),
        h("button", { type: "button", class: "primary", onclick: (e) => start(e.currentTarget) }, t("new.run")),
        h("button", { type: "button", onclick: () => copy(oneLine(cmdPre.textContent)) }, t("new.copy_command"))),
      planBox));
  drawBudgets();
  update();
  detect();
}

function renderPlan(p) {
  const rows = [];
  const tm = p.timing || {};
  rows.push(kv(t("plan.candidates"), t("plan.candidates_v", { valid: p.candidates.valid, gen: p.candidates.generated, fam: p.candidates.families.length })));
  rows.push(kv(t("plan.epoch"), tm.sec_per_epoch_median ? t("plan.epoch_v", { s: tm.sec_per_epoch_median.toFixed(2), lo: tm.sec_per_epoch_range[0].toFixed(2), hi: tm.sec_per_epoch_range[1].toFixed(2) }) : "—"));
  rows.push(kv(t("plan.design"), duration(p.seconds_design)));
  if (p.papers) rows.push(kv(t("plan.papers_time"), duration(p.seconds_papers)));
  rows.push(kv(t("plan.total"), duration(p.seconds_total)));
  const ref = (p.reference || [])[0];
  if (ref) rows.push(kv(t("plan.to_beat"), ref.name + " · val " + fmt(ref.val) + " · test " + fmt(ref.test)));
  const kids = [h("h2", { style: "margin-top:24px" }, t("plan.title")), h("div", { class: "grid3 sunken" }, rows)];
  if (p.rungs) kids.push(h("p", { class: "hint" }, p.rungs.map((r) => t("plan.rung", { r: r.rung, e: r.epochs, n: r.candidates })).join(" → ")));
  if (p.papers) {
    kids.push(h("div", { style: "margin-top:14px" }, table([{ label: t("plan.paper") }, { label: t("run.col.params"), r: 1 }, { label: t("plan.time"), r: 1 }, { label: t("plan.reported") }, { label: t("runs.col.status") }],
      p.papers.map((x) => h("tr", {}, h("td", {}, x.paper || x.card.split("/").pop()),
        h("td", { class: "r num" }, x.params ? x.params.toLocaleString() : "—"), h("td", { class: "r num" }, x.code === "ok" ? duration(x.seconds) : "—"),
        h("td", { style: "font-size:12px" }, (x.reported || []).filter((y) => y.metric).map((y) => (y.dataset || "?") + ": " + y.metric + " " + y.value).join("; ") || "—"),
        h("td", { class: x.code === "ok" ? "good" : "warn", style: "font-size:12px" }, t("plan.status." + (x.code || "fail"), x.detail || {})))))));
  }
  for (const w of p.warnings || []) kids.push(h("p", { class: "warn" }, t("plan.warn." + w.code, w.params || {})));
  kids.push(h("p", { class: "hint" }, t("plan.note")));
  return h("div", {}, kids);
}

/* ------------------------------------------------------------------ AI / MCP */

function clientSnippet(c, url, token) {
  const tok = token || "<token>";
  if (c === "claude") return 'claude mcp add --scope user --transport http dlnet ' + url + ' \\\n  --header "Authorization: Bearer ' + tok + '"';
  if (c === "codex") return '# ~/.codex/config.toml\n[mcp_servers.dlnet]\nurl = "' + url + '"\nhttp_headers = { Authorization = "Bearer ' + tok + '" }';
  return '// ~/.gemini/config/mcp_config.json\n{\n  "mcpServers": {\n    "dlnet": {\n      "serverUrl": "' + url + '",\n      "headers": { "Authorization": "Bearer ' + tok + '" }\n    }\n  }\n}';
}

async function viewAI(main) {
  const st = { showToken: false, form: null, data: null, snippet: null };
  const serverBox = h("div", { class: "card" });
  const clientsBox = h("div", { class: "cols3" });
  const sessionsBox = h("div");
  const callsBox = h("div");
  const logPre = h("pre", { class: "code", style: "max-height:280px; overflow:auto" });
  const testOut = h("p", { class: "hint" });
  const { tools } = await api("GET", "/api/tools");

  async function refresh() {
    st.data = await api("GET", "/api/mcp");
    if (!st.form) st.form = { ...st.data.settings };
    if (!serverBox.contains(document.activeElement) || document.activeElement.tagName === "BUTTON") drawServer();
    drawClients();
    const a = st.data.activity;
    sessionsBox.replaceChildren(a && a.sessions.length ? table([{ label: t("ai.col.client") }, { label: t("ai.col.protocol") }, { label: t("ai.col.since") }, { label: t("ai.col.seen") }],
      a.sessions.map((s) => h("tr", {}, h("td", { class: "mono", style: "font-size:12px" }, s.client), h("td", { class: "mono", style: "font-size:12px" }, s.version),
        h("td", { class: "muted" }, ago(s.created)), h("td", { class: "muted" }, ago(s.seen)))), 520)
      : h("p", { class: "hint" }, st.data.running ? t("ai.no_sessions") : t("overview.mcp_off")));
    callsBox.replaceChildren(a && a.calls.length ? callsTable(a.calls.slice(0, 30)) : h("p", { class: "hint" }, st.data.running ? t("ai.no_calls") : t("overview.mcp_off")));
    const stick = logPre.scrollTop + logPre.clientHeight >= logPre.scrollHeight - 8;
    logPre.textContent = (st.data.log || []).slice(-60).join("\n") || t("ai.no_activity");
    if (stick) logPre.scrollTop = logPre.scrollHeight;
  }
  function field(label, input) { return h("label", { class: "field", style: "margin:0" }, h("span", {}, label), input); }
  function drawServer() {
    const d = st.data;
    const f = st.form;
    const on = d.running;
    const token = on ? d.token : d.settings.token;
    const num = (k, w) => h("input", { type: "number", value: f[k], style: "width:" + w + "px", oninput: (e) => { f[k] = Number(e.target.value); } });
    const chk = (k, label) => h("label", { class: "check", style: "display:flex" }, h("input", { type: "checkbox", checked: f[k], onchange: (e) => { f[k] = e.target.checked; } }), label);
    serverBox.replaceChildren(
      h("div", { class: "head", style: "margin-bottom:8px" },
        h("div", {}, h("div", { class: "row" }, h("span", { class: "status " + (on ? "s-active" : "s-offline") }, on ? t("ai.running") : t("ai.stopped")),
          on ? h("span", { class: "mono muted", style: "font-size:12px" }, d.url) : null),
          on ? h("p", { class: "hint" }, t("ai.uptime", { d: duration(d.activity ? d.activity.uptime : null), pid: d.pid })) : null),
        h("div", { class: "row" },
          on ? h("button", { type: "button", onclick: act(async () => { await api("POST", "/api/mcp/stop", {}); await refresh(); }) }, t("ai.stop"))
            : h("button", { type: "button", class: "primary", onclick: act(async () => { await api("POST", "/api/mcp/start", f); toast(t("ai.started")); await refresh(); }) }, t("ai.start")),
          on ? h("button", { type: "button", onclick: act(async () => { await api("POST", "/api/mcp/start", f); toast(t("ai.restarted")); await refresh(); }) }, t("ai.restart")) : null,
          h("button", { type: "button", disabled: !on, onclick: act(test) }, t("ai.test")))),
      testOut, d.container ? h("p", { class: "hint" }, t("ai.container_hint", { url: d.url })) : null,
      h("div", { class: "row", style: "margin-top:12px" }, h("span", { class: "muted" }, t("ai.token")),
        h("span", { class: "mono", style: "font-size:12px; overflow-wrap:anywhere" }, st.showToken ? token : "•".repeat(16)),
        h("button", { type: "button", class: "chip", onclick: () => { st.showToken = !st.showToken; drawServer(); } }, st.showToken ? t("ai.hide") : t("ai.show")),
        h("button", { type: "button", class: "chip", onclick: () => copy(token) }, t("common.copy")),
        h("button", { type: "button", class: "chip", onclick: act(async () => {
          if (!confirm(t("ai.rotate_confirm"))) return;
          await api("POST", "/api/mcp/settings", { rotate_token: true });
          if (on) await api("POST", "/api/mcp/start", f);
          st.form = null;
          await refresh();
          toast(t("ai.rotated"));
        }) }, t("ai.rotate"))),
      h("p", { class: "hint" }, t("ai.token_hint")),
      h("details", { class: "more", open: !on ? true : null }, h("summary", {}, t("ai.settings")),
        h("div", { class: "row", style: "gap:18px; align-items:flex-end" },
          field(t("ai.port"), num("port", 100)), field(t("ai.max_jobs"), num("max_jobs", 80)),
          field(t("ai.max_budget"), h("input", { type: "text", class: "mono", value: f.max_budget, style: "width:100px", oninput: (e) => { f.max_budget = e.target.value; } }))),
        h("div", { style: "margin-top:10px" }, d.container ? null : chk("lan", t("ai.lan")), chk("allow_fetch", t("ai.fetch")), chk("autostart", t("ai.autostart"))),
        h("p", { class: "hint" }, t("ai.lan_hint")),
        h("div", { class: "row", style: "margin-top:10px" }, h("button", { type: "button", onclick: act(async () => {
          await api("POST", "/api/mcp/settings", f);
          if (on) { await api("POST", "/api/mcp/start", f); toast(t("ai.restarted")); } else toast(t("ai.saved"));
          await refresh();
        }) }, on ? t("ai.save_restart") : t("ai.save")),
        h("span", { class: "hint mono", style: "margin:0" }, "dlnet serve --port " + f.port + (f.lan ? " --host 0.0.0.0" : "") + " --max-jobs " + f.max_jobs + " --max-budget " + f.max_budget + (f.allow_fetch ? " --allow-fetch" : "")))));
  }
  function drawClients() {
    const d = st.data;
    clientsBox.replaceChildren(...d.clients.map((c) => {
      const url = d.running ? d.url : "http://127.0.0.1:" + d.settings.port + "/mcp";
      const connectBtn = h("button", { type: "button", class: c.state === "not_configured" || c.state === "stale" ? "primary" : "", onclick: act(async () => {
        const r = await api("POST", "/api/clients/connect", { client: c.client });
        toast(t("ai.registered", { client: c.title, file: r.file }));
        await refresh();
      }) }, c.registered ? (c.state === "stale" ? t("ai.update") : t("ai.rewrite")) : t("ai.register"));
      const offBtn = c.registered ? h("button", { type: "button", class: "danger", onclick: act(async () => {
        if (!confirm(t("ai.unregister_confirm", { client: c.title }))) return;
        await api("POST", "/api/clients/connect", { client: c.client, on: false });
        toast(t("ai.unregistered", { client: c.title }));
        await refresh();
      }) }, t("ai.unregister")) : null;
      const snip = h("pre", { class: "code", hidden: !c.container && st.snippet !== c.client }, clientSnippet(c.client, url, st.showToken ? (d.running ? d.token : d.settings.token) : null));
      return h("div", { class: "card client" },
        h("div", { class: "top" }, h("h3", { style: "margin:0" }, c.title), clientState(c.state)),
        h("p", { class: "hint", style: "margin:0" }, t("client.help." + (c.container ? "container." : "") + c.state)),
        h("div", { class: "facts" },
          c.container ? null : h("span", {}, c.program ? t("ai.program_found", { p: c.program }) : t("ai.not_installed")),
          c.container ? null : h("span", { class: "mono", style: "overflow-wrap:anywhere" }, t("ai.config_file", { f: c.file })),
          c.url && c.url !== url ? h("span", { class: "warn" }, t("ai.points_to", { u: c.url })) : null,
          c.last_seen ? h("span", {}, t("ai.last_seen", { t: ago(c.last_seen) }) + " · " + t("ai.calls_n", { n: c.calls }) + (c.reported_as ? " · " + c.reported_as : "")) : null,
          c.error ? h("span", { class: "bad" }, c.error) : null),
        c.container ? h("div", { class: "row" }, h("button", { type: "button", class: "chip", onclick: () => copy(snip.textContent) }, t("common.copy")))
          : h("div", { class: "row" }, connectBtn, offBtn,
            h("button", { type: "button", class: "chip", onclick: () => { st.snippet = st.snippet === c.client ? null : c.client; drawClients(); } }, t("ai.manual"))),
        snip);
    }));
  }
  async function test() {
    testOut.className = "hint";
    testOut.textContent = t("ai.testing");
    const r = await api("POST", "/api/mcp/test", {});
    testOut.className = r.ok ? "good" : "bad";
    testOut.textContent = r.ok ? t("ai.test_ok", { tools: r.tools, ms: r.ms, proto: r.protocol }) : t("ai.test_fail", { err: r.error });
  }
  main.replaceChildren(
    head(t("ai.title"), t("ai.lead")),
    h("h2", {}, t("ai.server")), serverBox,
    h("section", {}, h("h2", {}, t("ai.clients")), h("p", { class: "hint", style: "margin:-6px 0 12px" }, t("ai.clients_hint")), clientsBox),
    h("div", { class: "cols2", style: "margin-top:32px" },
      h("div", { class: "card" }, h("h2", {}, t("ai.sessions")), sessionsBox),
      h("div", { class: "card" }, h("h2", {}, t("ai.calls")), callsBox)),
    h("section", {}, h("h2", {}, t("ai.activity")), logPre),
    h("section", {}, h("details", {}, h("summary", { class: "hint" }, t("ai.abilities", { n: tools.length })),
      h("ul", { class: "plain", style: "margin-top:10px" }, tools.map((x) => h("li", {}, h("span", { class: "mono", style: "font-size:12px" }, x.name), " — ", t("tool." + x.name)))))));
  await refresh();
  every(3000, () => { if (S.view === "ai") refresh().catch(() => {}); });
}

/* ------------------------------------------------------------------ system */

async function viewSystem(main) {
  const gpuBox = h("div", { class: "card" }, h("p", { class: "hint" }, t("files.detecting")));
  const runEnv = (values) => act(async () => { const r = await api("POST", "/api/command", { command: "env", values }); location.hash = "#/jobs?id=" + encodeURIComponent(r.job_id); });
  tool("dlnet_env", { action: "status" }).then((e) => {
    const sc = e.scan, tc = e.torch || {};
    gpuBox.replaceChildren(
      sc.gpus.length ? h("div", { class: "list" }, sc.gpus.map((g) => h("div", { class: "item" }, h("span", { class: "two" }, h("span", { class: "mono" }, "GPU " + g.index + " · " + g.name),
        h("span", { class: "meta" }, g.memory_mb ? bytes(g.memory_mb * 1048576) + " · driver " + g.driver : ""))))) : h("p", { class: "hint" }, t("system.no_gpu")),
      h("div", { class: "grid3 sunken", style: "margin:12px 0" }, kv(t("system.torch_seen"), (tc.version || tc.error || "—") + " (" + (e.build || "—") + ")"),
        kv(t("system.torch_dev"), (tc.devices || []).join(", ") || "CPU"), kv(t("system.plan"), e.plan.wheel), kv(t("system.env_ready"), e.ready ? t("common.yes") : t("common.no"))),
      h("p", { class: "hint" }, e.plan.reason + " · " + e.env_dir),
      h("div", { class: "row" },
        h("button", { type: "button", class: "primary", onclick: runEnv({ action: "setup" }) }, t("system.env_setup")),
        h("button", { type: "button", onclick: runEnv({ action: "setup", dry_run: true }) }, t("system.env_dry")),
        h("button", { type: "button", onclick: () => route() }, t("system.env_scan"))),
      h("p", { class: "hint" }, t("system.env_note")));
  }).catch((err) => gpuBox.replaceChildren(h("p", { class: "bad" }, err.message)));
  const infoBox = h("div", { class: "grid3 sunken" }, h("p", { class: "hint" }, t("files.detecting")));
  const zooBody = h("tbody");
  const kindSel = h("select", { "aria-label": t("system.kind"), onchange: () => loadZoo() }, h("option", { value: "" }, t("system.all_kinds")),
    ["vec", "seq", "ser", "map", "vol", "graph", "ids"].map((k) => h("option", { value: k }, k)));
  const q = h("input", { type: "search", placeholder: t("common.search"), "aria-label": t("common.search"), oninput: () => drawZoo() });
  let ops = [];
  function drawZoo() {
    const s = q.value.trim().toLowerCase();
    const rows = ops.filter((o) => !s || JSON.stringify(o).toLowerCase().includes(s)).slice(0, 400);
    zooBody.replaceChildren(...rows.map((o) => h("tr", {}, h("td", { class: "mono", style: "font-size:12px" }, o.op || o.name),
      h("td", { style: "font-size:12px" }, (o.kinds || o.kind || []).toString()), h("td", { style: "font-size:12px" }, (o.tags || []).join(", ")),
      h("td", { class: "muted", style: "font-size:12px" }, o.source || o.paper || ""))));
  }
  async function loadZoo() {
    const r = await tool("dlnet_zoo", kindSel.value ? { kind: kindSel.value } : {});
    const raw = r.ops || r.modules || r.catalogue || r;
    ops = Array.isArray(raw) ? raw : Object.entries(raw).map(([k, v]) => ({ op: k, ...(typeof v === "object" ? v : {}) }));
    drawZoo();
  }
  main.replaceChildren(
    head(t("system.title"), t("system.lead"),
      h("button", { type: "button", class: "primary", onclick: act(async () => { const r = await api("POST", "/api/command", { command: "selfcheck", values: {} }); location.hash = "#/jobs?id=" + encodeURIComponent(r.job_id); }) }, t("system.selfcheck"))),
    infoBox,
    h("section", {}, h("h2", {}, t("system.gpu")), gpuBox),
    h("section", {}, h("div", { class: "head", style: "margin-bottom:10px" }, h("h2", { style: "margin:0" }, t("system.zoo")), h("div", { class: "row" }, q, kindSel)),
      table([{ label: t("system.col.op") }, { label: t("system.col.kinds") }, { label: t("system.col.tags") }, { label: t("system.col.source") }], zooBody, 640)));
  tool("dlnet_info", {}).then((i) => {
    const dev = i.device || {};
    infoBox.replaceChildren(kv("DLNet", i.dlnet), kv("PyTorch", i.torch),
      kv(t("system.device"), dev.cuda ? "CUDA · " + dev.gpu : dev.mps ? "Apple MPS" : "CPU"), kv(t("system.threads"), dev.cpu_threads),
      kv(t("system.modules"), (i.zoo || {}).modules));
  }).catch((e) => infoBox.replaceChildren(h("p", { class: "bad" }, e.message)));
  loadZoo().catch((e) => toast(e.message));
}

/* ------------------------------------------------------------------ start */

async function boot() {
  const saved = store("lang");
  S.lang = LANGS.includes(saved) ? saved : ((navigator.language || "en").toLowerCase().startsWith("vi") ? "vi" : "en");
  const [en, vi] = await Promise.all(LANGS.map((l) => fetch("/static/i18n/" + l + ".json").then((r) => r.json())));
  S.dict = { en, vi };
  document.getElementById("lang").addEventListener("click", () => {
    S.lang = S.lang === "en" ? "vi" : "en";
    store("lang", S.lang);
    applyChrome();
    route();
  });
  document.getElementById("theme").addEventListener("click", () => {
    const order = ["auto", "light", "dark"];
    setTheme(order[(order.indexOf(store("theme") || "auto") + 1) % order.length]);
  });
  await loadState();
  window.addEventListener("hashchange", route);
  route();
  pollChrome();
  setInterval(() => { if (!document.hidden) pollChrome(); }, 5000);
}

boot();
