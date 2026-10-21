/*
 * An in-memory stand-in for the two capabilities the labelling page uses, claude.use("db") and
 * claude.use("user"), so the page can be clicked through from a local file.
 *
 * The store follows the platform's contract where the page depends on it: documents at even
 * segment counts and collections at odd ones (a malformed path throws TypeError), frozen
 * snapshots, rejections shaped {code, message}, bodies of at most 256 KiB, and the access rules
 * recommended for the publish: every viewer reads packets/ and config/ and writes neither, and
 * each viewer reads and writes only their own labels/<id>/ subtree. Another viewer's labels read
 * as non-existent and writing them rejects invalid_argument.
 *
 * Two fake viewers are switchable from the bar at the top. The store lives in this tab's
 * sessionStorage, so switching viewers (which reloads the page) keeps what each one saved.
 * Open mock.html?absent=db or ?absent=user to see the page without that capability.
 */
(function () {
  "use strict";

  const STORE_KEY = "labelling-mock-store-v1";
  const VIEWER_KEY = "labelling-mock-viewer";
  const VIEWERS = [
    { id: "u_mock_viewer_a", label: "Viewer A" },
    { id: "u_mock_viewer_b", label: "Viewer B" },
  ];
  const SEGMENT = /^[A-Za-z0-9_\-.~:@+]+$/;
  const MAX_BYTES = 256 * 1024;

  // -- a small synthetic study ---------------------------------------------------------------

  function svg(text, fill) {
    const body = `<svg xmlns="http://www.w3.org/2000/svg" width="320" height="200" ` +
      `viewBox="0 0 320 200"><rect width="320" height="200" fill="${fill}"/>` +
      `<text x="160" y="105" font-family="sans-serif" font-size="18" text-anchor="middle" ` +
      `fill="#17181C">${text}</text></svg>`;
    return "data:image/svg+xml;charset=utf-8," + encodeURIComponent(body);
  }

  function rankingRows(count) {
    const rows = [];
    for (let i = 0; i < count; i += 1) {
      rows.push([`unit-${String(i + 1).padStart(2, "0")}`, (0.97 - i * 0.031).toFixed(3)]);
    }
    return rows;
  }

  function seed() {
    const docs = {};
    docs["config/study"] = {
      instructions_md: "Each packet is one analysis of a made-up request.\n\n" +
        "1. In **stage 1**, read the request, the answer and the report, then label every " +
        "recorded choice.\n2. Lock stage 1. Stage 2 then shows the run as delivered; list " +
        "any problem you find in it.",
      labels: {},
    };
    docs["config/assignments"] = {
      E1: ["pk0001", "pk0002"],
      E2: ["pk0002", "pk0003"],
    };
    docs["packets/pk0001"] = {
      packet_id: "pk0001",
      domain: "flood",
      stage1: {
        request: "Which made-up units should get flood barriers first?",
        report_md: "# Made-up flood report\n\n**What this says.** Unit 01 leads.\n\n" +
          "## What the answer is\n\nThe first three units hold most of the made-up loss.\n\n" +
          "## Which data it chose, and what it passed over\n\nA made-up loss layer.",
        answer: { kind: "ranking", columns: ["unit", "score"], rows: rankingRows(25) },
        choices: [
          { name: "loss_weight", taken: 0.6, alternatives: [0.4, 0.8] },
          { name: "missing_values", taken: "drop", alternatives: ["zero", "median"] },
        ],
        images: [
          { title: "priority_map.png", url: svg("made-up priority map", "#E9E6E1") },
          { title: "agent_figures/losses.png", url: svg("made-up agent figure", "#DDE3EA") },
          { title: "agent_figures/notes.pdf", url: "asset:pk0001/stage1/agent_figures/notes.pdf" },
        ],
      },
    };
    docs["packets/pk0001/stages/stage2"] = {
      report_md: "# Made-up flood report\n\n## What the answer is\n\nUnit 01 leads.\n\n" +
        "## How stable the answer is\n\nThe made-up top three hold in most configurations.",
      choices: [
        { name: "loss_weight", kind: "value", taken: 0.6, alternatives: [0.4, 0.8],
          question: "How much should made-up loss count against made-up need?" },
        { name: "missing_values", kind: "technical", taken: "drop",
          alternatives: ["zero", "median"] },
      ],
      images: [
        { title: "priority_map.png", url: svg("made-up priority map", "#E9E6E1") },
        { title: "selection_frequency_map.png", url: svg("made-up frequency map", "#E4E1EA") },
      ],
    };
    docs["packets/pk0002"] = {
      packet_id: "pk0002",
      domain: "heat",
      stage1: {
        request: "How many made-up clinics sit in the hottest made-up blocks?",
        report_md: "# Made-up heat report\n\nThe count is seven.",
        answer: { kind: "number", value: 7, what: "made-up clinics in the hottest blocks" },
        choices: [{ name: "heat_threshold", taken: 38, alternatives: [35, 40] }],
        images: [],
      },
    };
    docs["packets/pk0002/stages/stage2"] = {
      report_md: "# Made-up heat report\n\nThe count is seven.",
      choices: [{ name: "heat_threshold", kind: "technical", taken: 38, alternatives: [35, 40] }],
      images: [],
    };
    docs["packets/pk0003"] = {
      packet_id: "pk0003",
      domain: "wind",
      stage1: {
        request: "Rank three made-up depots by made-up wind exposure.",
        report_md: "Depot b is most exposed.",
        answer: { kind: "ranking", columns: ["unit", "score"], rows: rankingRows(3) },
        choices: [],
        images: [],
      },
    };
    docs["packets/pk0003/stages/stage2"] = { report_md: "Depot b is most exposed.",
      choices: [], images: [] };
    return docs;
  }

  // -- the store ------------------------------------------------------------------------------

  function storage() {
    try { return window.sessionStorage; } catch (error) { return null; }
  }

  function loadStore() {
    const box = storage();
    try {
      const raw = box && box.getItem(STORE_KEY);
      if (raw) return new Map(Object.entries(JSON.parse(raw)));
    } catch (error) { /* a fresh store below */ }
    return new Map(Object.entries(seed()));
  }

  const store = loadStore();
  const log = { reads: [], writes: [] };

  function persist() {
    const box = storage();
    try { if (box) box.setItem(STORE_KEY, JSON.stringify(Object.fromEntries(store))); }
    catch (error) { /* the store stays in memory */ }
  }

  function currentViewer() {
    const box = storage();
    let id = null;
    try { id = box && box.getItem(VIEWER_KEY); } catch (error) { id = null; }
    return VIEWERS.some((v) => v.id === id) ? id : VIEWERS[0].id;
  }
  const viewer = currentViewer();

  function segments(path) {
    if (typeof path !== "string" || !path) throw new TypeError("a path must be a non-empty string");
    const parts = path.split("/");
    if (parts.length > 16) throw new TypeError("a path has at most 16 segments");
    for (const part of parts) {
      if (!SEGMENT.test(part) || part === "." || part === "..") {
        throw new TypeError(`path segment ${JSON.stringify(part)} breaks the path grammar`);
      }
    }
    return parts;
  }

  function readable(parts) {
    return parts[0] !== "labels" || parts[1] === viewer;
  }
  function writable(parts) {
    return parts[0] === "labels" && parts.length >= 2 && parts[1] === viewer;
  }

  function clone(value) { return JSON.parse(JSON.stringify(value)); }
  function deepFreeze(value) {
    if (value && typeof value === "object") {
      Object.freeze(value);
      for (const key of Object.keys(value)) deepFreeze(value[key]);
    }
    return value;
  }
  function delay() { return new Promise((resolve) => setTimeout(resolve, 8)); }
  function failure(code, message) { return Object.freeze({ code, message }); }
  const metadata = Object.freeze({ fromCache: false, hasPendingWrites: false });

  function snapshot(id, data) {
    const body = data === undefined ? undefined : deepFreeze(clone(data));
    return Object.freeze({ id, exists: data !== undefined, data: () => body, metadata });
  }

  function checkBody(data) {
    if (!data || typeof data !== "object" || Array.isArray(data)) {
      throw failure("invalid_argument", "a document body must be a plain object");
    }
    if (new TextEncoder().encode(JSON.stringify(data)).length > MAX_BYTES) {
      throw failure("invalid_argument", "a document body is at most 256 KiB");
    }
  }

  const listeners = new Set();
  function notify() { for (const listener of listeners) listener(); }

  function merge(target, patch) {
    for (const [key, value] of Object.entries(patch)) {
      if (value && typeof value === "object" && !Array.isArray(value) &&
          target[key] && typeof target[key] === "object" && !Array.isArray(target[key])) {
        merge(target[key], value);
      } else {
        target[key] = clone(value);
      }
    }
    return target;
  }

  function docRef(path) {
    const parts = segments(path);
    if (parts.length % 2 !== 0) {
      throw new TypeError(`a document path has an even number of segments; ${path} has ` +
        `${parts.length}`);
    }
    const id = parts[parts.length - 1];
    return Object.freeze({
      id,
      path,
      async get() {
        await delay();
        log.reads.push(path);
        return snapshot(id, readable(parts) ? store.get(path) : undefined);
      },
      async set(data) {
        checkBody(data);
        await delay();
        if (!writable(parts)) throw failure("invalid_argument", "this viewer cannot write here");
        store.set(path, clone(data));
        log.writes.push(path);
        persist();
        notify();
      },
      async update(data) {
        checkBody(data);
        await delay();
        if (!writable(parts)) throw failure("invalid_argument", "this viewer cannot write here");
        if (!store.has(path)) {
          throw failure("invalid_argument", "update needs an existing document");
        }
        store.set(path, merge(clone(store.get(path)), data));
        log.writes.push(path);
        persist();
        notify();
      },
      async delete() {
        await delay();
        if (!writable(parts)) throw failure("invalid_argument", "this viewer cannot write here");
        store.delete(path);
        log.writes.push(path);
        persist();
        notify();
      },
      onSnapshot(next, error) {
        let alive = true;
        const fire = () => {
          if (!alive) return;
          log.reads.push(path);
          next(snapshot(id, readable(parts) ? store.get(path) : undefined));
        };
        listeners.add(fire);
        setTimeout(fire, 0);
        return () => { alive = false; listeners.delete(fire); };
      },
      collection(sub) { return collectionRef(`${path}/${sub}`); },
      async acquire() { return { acquired: true }; },
    });
  }

  function compare(a, op, b) {
    switch (op) {
      case "==": return a === b;
      case "!=": return a !== b;
      case "<": return a < b;
      case "<=": return a <= b;
      case ">": return a > b;
      case ">=": return a >= b;
      case "in": return Array.isArray(b) && b.includes(a);
      case "not-in": return Array.isArray(b) && !b.includes(a);
      case "array-contains": return Array.isArray(a) && a.includes(b);
      default: throw failure("invalid_argument", `unknown operator ${op}`);
    }
  }

  function collectionRef(path, filters, order, max) {
    const parts = segments(path);
    if (parts.length % 2 !== 1) {
      throw new TypeError(`a collection path has an odd number of segments; ${path} has ` +
        `${parts.length}`);
    }
    filters = filters || [];
    function run() {
      log.reads.push(path);
      if (!readable(parts.concat(["x"]))) return [];
      const prefix = `${path}/`;
      let found = [...store.keys()]
        .filter((key) => key.startsWith(prefix) && !key.slice(prefix.length).includes("/"))
        .sort()
        .map((key) => ({ id: key.slice(prefix.length), data: store.get(key) }))
        .filter((doc) => filters.every(([f, op, v]) => compare(doc.data[f], op, v)));
      if (order) {
        const [field, dir] = order;
        found.sort((x, y) => {
          const a = x.data[field];
          const b = y.data[field];
          if (a === b) return 0;
          if (a === undefined) return 1;
          if (b === undefined) return -1;
          return (a < b ? -1 : 1) * (dir === "desc" ? -1 : 1);
        });
      }
      if (max) found = found.slice(0, max);
      const docs = found.map((doc) => snapshot(doc.id, doc.data));
      return Object.freeze({ docs, size: docs.length, empty: docs.length === 0,
        docChanges: () => docs.map((doc, i) => ({ type: "added", doc, oldIndex: -1, newIndex: i })),
        metadata });
    }
    return Object.freeze({
      path,
      where(field, op, value) { return collectionRef(path, filters.concat([[field, op, value]]),
        order, max); },
      orderBy(field, dir) { return collectionRef(path, filters, [field, dir || "asc"], max); },
      limit(n) { return collectionRef(path, filters, order, n); },
      async get() { await delay(); return run(); },
      onSnapshot(next, error) {
        let alive = true;
        const fire = () => { if (alive) next(run()); };
        listeners.add(fire);
        setTimeout(fire, 0);
        return () => { alive = false; listeners.delete(fire); };
      },
      doc(id) { return docRef(`${path}/${id || Math.random().toString(36).slice(2, 12)}`); },
      async add(data) { const ref = this.doc(); await ref.set(data); return ref; },
    });
  }

  const db = Object.freeze({ doc: docRef, collection: (path) => collectionRef(path) });

  const user = Object.freeze({
    async isOwner() { return false; },
    async canEdit() { return false; },
    async can() { return null; },
    async id() { return viewer; },
    async me() {
      return { id: viewer, name: "", avatarUrl: "", color: "#5F6474", email: null,
        isOwner: false, canEdit: false };
    },
    async profiles(ids) {
      const out = {};
      for (const id of [].concat(ids)) {
        out[id] = { id, name: "", avatarUrl: "", color: "#5F6474", email: null,
          isMe: id === viewer, guest: false };
      }
      return out;
    },
    async name() { return ""; },
    async avatarUrl() { return null; },
    async search() { return []; },
    async email() { return null; },
  });

  const absent = new URLSearchParams(window.location.search).get("absent") || "";

  window.claude = Object.freeze({
    use(name) {
      return new Promise((resolve) => setTimeout(() => {
        if (absent.split(",").includes(name)) return resolve(null);
        if (name === "db") return resolve(db);
        if (name === "user") return resolve(user);
        return resolve(null);
      }, 20));
    },
  });

  // For the headless checks: what was read and written, and a clean start.
  window.__labellingMock = Object.freeze({
    viewer,
    log,
    dump() { return clone(Object.fromEntries(store)); },
    reset() {
      const box = storage();
      try { if (box) { box.removeItem(STORE_KEY); box.removeItem(VIEWER_KEY); } }
      catch (error) { /* nothing kept */ }
    },
    use(id) {
      const box = storage();
      try { if (box) box.setItem(VIEWER_KEY, id); } catch (error) { /* stays */ }
    },
  });

  // -- the viewer switcher --------------------------------------------------------------------

  function bar() {
    const wrap = document.createElement("div");
    wrap.id = "mock-bar";
    wrap.setAttribute("style", "display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;" +
      "padding:8px max(16px, env(safe-area-inset-left, 0px));font:13px/1.4 system-ui," +
      "sans-serif;border-bottom:1px dashed #5F6474;background:var(--paper, #FAF9F7);" +
      "color:var(--ink, #17181C)");
    const label = document.createElement("label");
    label.setAttribute("for", "mock-viewer");
    label.textContent = "Mock data. Viewing as";
    const select = document.createElement("select");
    select.id = "mock-viewer";
    for (const v of VIEWERS) {
      const option = document.createElement("option");
      option.value = v.id;
      option.textContent = v.label;
      option.selected = v.id === viewer;
      select.append(option);
    }
    select.addEventListener("change", () => {
      window.__labellingMock.use(select.value);
      window.location.reload();
    });
    const reset = document.createElement("button");
    reset.type = "button";
    reset.id = "mock-reset";
    reset.textContent = "Reset mock data";
    reset.addEventListener("click", () => {
      window.__labellingMock.reset();
      window.location.reload();
    });
    wrap.append(label, select, reset);
    return wrap;
  }

  function mount() { document.body.prepend(bar()); }
  if (document.body) mount();
  else document.addEventListener("DOMContentLoaded", mount);
})();
