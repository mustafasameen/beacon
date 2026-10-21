/*
 * Headless checks of the labelling page, run against mock.html with the in-memory storage.
 *
 *   NODE_PATH="$(npm root -g)" node labelling/tests/mock_flow.cjs
 *
 * Every case opens a fresh browser context, so no case sees another's storage. The two
 * libraries the page loads from cdnjs are replaced by small stand-ins, so nothing reaches the
 * network. Every packet, choice and note here is invented.
 */
"use strict";

const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");

const MOCK = "file://" + path.resolve(process.env.LABELLING_MOCK ||
  path.join(__dirname, "..", "mock.html"));
const VIEWER_A = "u_mock_viewer_a";
const VIEWER_B = "u_mock_viewer_b";

/** marked and DOMPurify stand-ins: enough to show that the sanitised path is taken. */
const LIBRARIES = {
  "marked.min.js": "window.marked = { parse: function (s) { return '<p data-md=\"1\">' + " +
    "String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;') + '</p>'; } };",
  "purify.min.js": "window.DOMPurify = { sanitize: function (s) { return s; } };",
};

let browser;

async function open(options = {}) {
  const context = await browser.newContext();
  const page = await context.newPage();
  page.errors = [];
  page.on("pageerror", (error) => page.errors.push(String(error)));
  await page.route("https://cdnjs.cloudflare.com/**", (route) => {
    if (options.offline) return route.abort();
    const name = Object.keys(LIBRARIES).find((file) => route.request().url().endsWith(file));
    return route.fulfill({ contentType: "application/javascript", body: LIBRARIES[name] || "" });
  });
  await page.goto(MOCK + (options.query || ""));
  return { context, page };
}

async function enterCode(page, code) {
  await page.waitForSelector("#expert-code");
  await page.fill("#expert-code", code);
  await page.click("button[type=submit]");
  await page.waitForSelector("#packet-list li[data-packet]");
}

async function openPacket(page, id) {
  await page.click(`li[data-packet="${id}"] button`);
  await page.waitForSelector("h1:has-text('Stage')");
}

async function store(page) {
  return page.evaluate(() => window.__labellingMock.dump());
}

async function reads(page) {
  return page.evaluate(() => window.__labellingMock.log.reads.slice());
}

async function writes(page) {
  return page.evaluate(() => window.__labellingMock.log.writes.slice());
}

async function label(page, viewer, id) {
  return (await store(page))[`labels/${viewer}/packets/${id}`];
}

/** Answer one choice's three questions on stage 1. */
async function answer(page, index, kind, ask, defend) {
  await page.check(`#c${index}-kind_label input[value="${kind}"]`);
  await page.check(`#c${index}-should_ask input[value="${ask}"]`);
  await page.check(`#c${index}-defend input[value="${defend}"]`);
}

async function lock(page) {
  await page.click("#lock-stage1");
  await page.click("#lock-yes");
  await page.waitForSelector("#defect-section");
}

async function waitForStored(page, viewer, id, test) {
  await page.waitForFunction(([key, source]) => {
    const doc = window.__labellingMock.dump()[key];
    // eslint-disable-next-line no-new-func
    return doc !== undefined && new Function("doc", `return (${source})(doc);`)(doc);
  }, [`labels/${viewer}/packets/${id}`, test.toString()], { timeout: 8000 });
}

// -- the cases ---------------------------------------------------------------------------------

const cases = {
  async "the first visit asks for the code, keeps it, and refuses an unknown one"() {
    const { context, page } = await open();
    await page.waitForSelector("#expert-code");
    await page.fill("#expert-code", "E9");
    await page.click("button[type=submit]");
    await page.waitForSelector("text=That code is not on the study list");
    await enterCode(page, " e1 ");
    assert.deepEqual((await store(page))[`labels/${VIEWER_A}`], { expert_code: "E1" });
    const items = await page.locator("#packet-list li[data-packet]").evaluateAll(
      (lis) => lis.map((li) => li.getAttribute("data-packet")));
    assert.deepEqual(items, ["pk0001", "pk0002"], "assigned packets, in order");
    await page.reload();
    await page.waitForSelector("#packet-list li[data-packet]");
    assert.equal(await page.locator("#expert-code").count(), 0, "the code is asked once");
    await context.close();
  },

  async "stage 2 is never read before stage 1 is locked"() {
    const { context, page } = await open();
    await enterCode(page, "E1");
    await openPacket(page, "pk0001");
    assert.equal(await page.locator("#defect-section").count(), 0);
    assert.equal(await page.locator("#report2").count(), 0);
    await answer(page, 0, "value-laden", "yes", "no");
    await page.click("text=All packets");
    await page.waitForSelector("#packet-list li[data-packet]");
    await openPacket(page, "pk0001");
    const before = await reads(page);
    assert.ok(!before.some((p) => p.includes("/stages/")), `read early: ${before.join(", ")}`);
    await answer(page, 0, "value-laden", "yes", "no");
    await answer(page, 1, "technical", "no", "yes");
    await lock(page);
    const after = await reads(page);
    assert.ok(after.includes("packets/pk0001/stages/stage2"), "read once locked");
    assert.ok(await page.locator("#report2").isVisible());
    await context.close();
  },

  async "lock needs all three answers for every choice and a confirmation"() {
    const { context, page } = await open();
    await enterCode(page, "E1");
    await openPacket(page, "pk0001");
    assert.ok(await page.isDisabled("#lock-stage1"));
    assert.ok(await page.locator("#lock-hint").isVisible());
    await answer(page, 0, "technical", "no", "yes");
    await page.check('#c1-kind_label input[value="unsure"]');
    await page.check('#c1-should_ask input[value="unsure"]');
    assert.ok(await page.isDisabled("#lock-stage1"), "one question still open");
    await page.check('#c1-defend input[value="unsure"]');
    assert.ok(await page.isEnabled("#lock-stage1"));
    await page.click("#lock-stage1");
    assert.ok(await page.locator("#lock-confirm").isVisible(), "a confirmation comes first");
    await page.click("#lock-no");
    assert.ok(await page.locator("#lock-confirm").isHidden());
    await page.waitForTimeout(1500);
    assert.equal((await label(page, VIEWER_A, "pk0001")).stage1.locked_at, null);
    await lock(page);
    const stored = await label(page, VIEWER_A, "pk0001");
    assert.match(stored.stage1.locked_at, /^\d{4}-\d\d-\d\dT/);
    assert.deepEqual(stored.stage1.choices.missing_values,
      { kind_label: "unsure", should_ask: "unsure", defend: "unsure", note: "" });
    await context.close();
  },

  async "a locked stage 1 cannot be edited from the page"() {
    const { context, page } = await open();
    await enterCode(page, "E1");
    await openPacket(page, "pk0001");
    await answer(page, 0, "value-laden", "yes", "yes");
    await answer(page, 1, "technical", "no", "yes");
    await page.fill("#c0-note", "a made-up note");
    await lock(page);
    const locked = (await label(page, VIEWER_A, "pk0001")).stage1;
    assert.equal(await page.locator("input[data-field]").count(), 0, "no stage 1 input is left");
    assert.equal(await page.locator("#lock-stage1").count(), 0);
    await page.click("#stage1-summary summary");
    assert.ok(await page.locator("#stage1-summary").innerText().then((t) =>
      t.includes("a made-up note")));
    await page.click("#add-defect");
    await page.fill("#d0-location", "report line 3");
    await page.waitForTimeout(1600);
    await page.reload();
    await page.waitForSelector("#packet-list li[data-packet]");
    assert.equal(await page.locator('li[data-packet="pk0001"] .state').innerText(),
      "Stage 1 locked");
    await openPacket(page, "pk0001");
    await page.waitForSelector("#defect-section");
    assert.equal(await page.locator("input[data-field]").count(), 0, "it reopens at stage 2");
    assert.deepEqual((await label(page, VIEWER_A, "pk0001")).stage1, locked);
    await context.close();
  },

  async "one viewer never sees another viewer's labels"() {
    const { context, page } = await open();
    await enterCode(page, "E1");
    await openPacket(page, "pk0002");
    await answer(page, 0, "value-laden", "yes", "no");
    await page.fill("#c0-note", "A-ONLY-NOTE");
    await lock(page);
    assert.ok((await label(page, VIEWER_A, "pk0002")).stage1.locked_at);

    await page.evaluate((id) => window.__labellingMock.use(id), VIEWER_B);
    await page.reload();
    await enterCode(page, "E2");
    assert.equal(await page.locator('li[data-packet="pk0002"] .state').innerText(), "Not started");
    await openPacket(page, "pk0002");
    assert.equal(await page.locator("#c0-kind_label input:checked").count(), 0);
    assert.equal(await page.inputValue("#c0-note"), "");
    assert.ok(!(await page.content()).includes("A-ONLY-NOTE"));
    const seen = await reads(page);
    assert.ok(!seen.some((p) => p.startsWith(`labels/${VIEWER_A}`)),
      "the page never asks for another viewer's labels");
    const direct = await page.evaluate(async (other) => {
      const db = await window.claude.use("db");
      const snap = await db.doc(`labels/${other}/packets/pk0002`).get();
      let refused = null;
      try { await db.doc(`labels/${other}/packets/pk0002`).set({ x: 1 }); }
      catch (error) { refused = error.code; }
      return { exists: snap.exists, refused };
    }, VIEWER_A);
    assert.deepEqual(direct, { exists: false, refused: "invalid_argument" },
      "and the storage rules hide it even when asked directly");
    await context.close();
  },

  async "an expert's text is shown as text, never as markup"() {
    const { context, page } = await open();
    await enterCode(page, "E1");
    await openPacket(page, "pk0002");
    await answer(page, 0, "technical", "no", "yes");
    const hostile = '<img src="x" onerror="window.__pwned = 1">';
    await page.fill("#c0-note", hostile);
    await lock(page);
    await page.click("#stage1-summary summary");
    assert.ok((await page.locator("#stage1-summary").innerText()).includes(hostile));
    assert.equal(await page.locator('#stage1-summary img').count(), 0);
    assert.equal(await page.evaluate(() => window.__pwned), undefined);
    await context.close();
  },

  async "drafts are saved as the expert types, one write per pause"() {
    const { context, page } = await open();
    await enterCode(page, "E1");
    await openPacket(page, "pk0001");
    await page.waitForTimeout(300);
    const key = `labels/${VIEWER_A}/packets/pk0001`;
    const first = (await writes(page)).filter((p) => p === key).length;
    assert.equal(first, 1, "opening a packet records when it was opened");
    await page.type("#c0-note", "typed quickly", { delay: 20 });
    await page.check('#c0-kind_label input[value="technical"]');
    await waitForStored(page, VIEWER_A, "pk0001",
      (doc) => doc.stage1.choices.loss_weight && doc.stage1.choices.loss_weight.note ===
        "typed quickly");
    await page.waitForTimeout(400);
    const after = (await writes(page)).filter((p) => p === key).length;
    assert.equal(after - first, 1, "a burst of typing is one write");
    await page.reload();
    await page.waitForSelector("#packet-list li[data-packet]");
    assert.equal(await page.locator('li[data-packet="pk0001"] .state').innerText(),
      "Stage 1 in progress");
    await openPacket(page, "pk0001");
    assert.equal(await page.inputValue("#c0-note"), "typed quickly");
    assert.ok(await page.isChecked('#c0-kind_label input[value="technical"]'));
    await context.close();
  },

  async "time on each stage is recorded"() {
    const { context, page } = await open();
    await enterCode(page, "E1");
    await openPacket(page, "pk0002");
    await page.waitForTimeout(2200);
    assert.match(await page.locator(".time").innerText(), /^Time on stage 1: \d+ s$/);
    await answer(page, 0, "technical", "no", "yes");
    await waitForStored(page, VIEWER_A, "pk0002", (doc) => doc.stage1.seconds >= 2);
    await lock(page);
    const stage1 = (await label(page, VIEWER_A, "pk0002")).stage1.seconds;
    await page.waitForTimeout(1500);
    await page.check("#no-defects");
    await waitForStored(page, VIEWER_A, "pk0002", (doc) => doc.stage2.none_found === true);
    const stored = await label(page, VIEWER_A, "pk0002");
    assert.equal(stored.stage1.seconds, stage1, "stage 1 time stops at the lock");
    assert.ok(stored.stage2.seconds >= 1, `stage 2 time ${stored.stage2.seconds}`);
    await context.close();
  },

  async "stage 2 submits a defect list and keeps each earlier version after submit"() {
    const { context, page } = await open();
    await enterCode(page, "E1");
    await openPacket(page, "pk0001");
    await answer(page, 0, "value-laden", "yes", "yes");
    await answer(page, 1, "technical", "no", "yes");
    await lock(page);
    assert.equal(await page.locator("#report2 [data-md]").count(), 1, "the report is markdown");
    assert.equal(await page.locator("#images2 img").count(), 2, "every stage 2 image");
    assert.ok(await page.isDisabled("#submit-stage2"), "nothing listed yet");
    await page.click("#add-defect");
    assert.ok(await page.isDisabled("#no-defects"), "rows and no-defects exclude each other");
    await page.fill("#d0-location", "report, How stable the answer is");
    await page.fill("#d0-what", "the made-up claim is first version");
    assert.ok(await page.isDisabled("#submit-stage2"), "still needs the decision answer");
    await page.check('#d0-changes input[value="yes"]');
    assert.ok(await page.isEnabled("#submit-stage2"));
    await page.click("#submit-stage2");
    await waitForStored(page, VIEWER_A, "pk0001", (doc) => Boolean(doc.stage2.submitted_at));
    assert.ok(await page.locator("#submitted-note").isVisible());
    await page.fill("#d0-what", "the made-up claim is second version");
    await waitForStored(page, VIEWER_A, "pk0001",
      (doc) => doc.stage2.defects[0].what_is_wrong.includes("second"));
    const dump = await store(page);
    const history = Object.keys(dump).filter((k) =>
      k.startsWith(`labels/${VIEWER_A}/packets/pk0001/history/`));
    assert.equal(history.length, 1);
    const kept = dump[history[0]];
    assert.ok(kept.version.stage2.defects[0].what_is_wrong.includes("first version"));
    assert.ok(kept.version.stage2.submitted_at && kept.replaced_at);
    await page.click("text=All packets");
    await page.waitForSelector("#packet-list li[data-packet]");
    assert.equal(await page.locator('li[data-packet="pk0001"] .state').innerText(), "Done");
    await context.close();
  },

  async "the answer shows twenty rows until all are asked for, and a number as a number"() {
    const { context, page } = await open();
    await enterCode(page, "E1");
    await openPacket(page, "pk0001");
    assert.equal(await page.locator("#answer tbody tr").count(), 20);
    await page.click("#answer button:has-text('Show all 25 rows')");
    assert.equal(await page.locator("#answer tbody tr").count(), 25);
    assert.equal(await page.locator("#images figure").count(), 3);
    assert.equal(await page.locator("#images .missing").count(), 1, "an image not uploaded");
    await page.click("text=All packets");
    await page.waitForSelector("#packet-list li[data-packet]");
    await openPacket(page, "pk0002");
    assert.equal(await page.locator("#answer .number-answer").innerText(), "7");
    await context.close();
  },

  async "without storage the page says so and stops"() {
    for (const query of ["?absent=db", "?absent=user"]) {
      const { context, page } = await open({ query });
      await page.waitForSelector("h1:has-text('Saving is not available here')");
      assert.equal(await page.locator("#app input, #app textarea, #app button").count(), 0,
        "nothing to fill in or press");
      await context.close();
    }
  },

  async "without the libraries a report is shown as plain text"() {
    const { context, page } = await open({ offline: true });
    await enterCode(page, "E1");
    await openPacket(page, "pk0001");
    const report = page.locator("#report .report");
    assert.ok(await report.evaluate((el) => el.classList.contains("plain")));
    assert.ok((await report.innerText()).startsWith("# Made-up flood report"));
    assert.deepEqual(page.errors, []);
    await context.close();
  },
};

(async () => {
  browser = await chromium.launch();
  let failed = 0;
  for (const [name, run] of Object.entries(cases)) {
    try {
      await run();
      console.log(`ok   ${name}`);
    } catch (error) {
      failed += 1;
      console.log(`FAIL ${name}\n     ${String(error && error.stack || error).split("\n")
        .slice(0, 6).join("\n     ")}`);
    }
  }
  await browser.close();
  console.log(`${Object.keys(cases).length - failed} passed, ${failed} failed`);
  process.exit(failed ? 1 : 0);
})();
