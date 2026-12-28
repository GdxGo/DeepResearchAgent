// Browser-level checks for the generated demo, independent of API keys.
const assert = require("node:assert/strict");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright-core");

async function check() {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    page.on("console", (m) => {
      if (m.type() === "error") errors.push(m.text());
    });
    page.on("request", (req) => {
      if (!req.url().startsWith("file:")) errors.push("unexpected network request");
    });
    page.setDefaultTimeout(5000);
    await page.goto(pathToFileURL("data/evaluations/studio/index.html").href);
    const text = (selector) => page.locator(selector).innerText();
    assert.match(await text("#details"), /14 days/);
    await page.getByText("同轮消息", { exact: false }).click();
    assert.match(await text("#details"), /appendix/);
    await page.locator(".alert").first().click();
    await page.getByText("复查提交", { exact: false }).click();
    assert.match(await text("#details"), /Conflicting durations/);
    await page.click("#back");
    const start = await text("#counter");
    await page.click("#play");
    await page.waitForFunction((s) => document.querySelector("#counter").textContent !== s, start);
    await page.click("#play");
    await page.selectOption("#filter", "decision");
    await page.fill("#search", "W2");
    assert((await page.locator(".entry").count()) > 0);
    await page.click("#report");
    assert.match(await text("article"), /30 days/);
    await page.click("#close");
    for (let i = 1; i < 7; i++) {
      await page.selectOption("#choose", String(i));
      assert.match(await text("#counter"), /\d+ \/ \d+/);
    }
    await page.click("[data-view=bench]");
    assert.equal(await page.locator("tbody tr").count(), 6);
    await page.locator(".matrix summary").nth(3).click();
    assert.match(await text(".matrix[open]"), /py-division-follow/);
    await page.click("[data-budget=standard]");
    assert.match(await text("tbody"), /560/);
    await page.click("[data-budget=tight]");
    await page.locator(".jump").first().click();
    assert.match(await text(".heading"), /retrieval/i);
    await page.click("[data-view=arch]");
    await page.click('[data-node="3"]');
    assert.match(await text("#explain"), /team_memory/);
    await page.setViewportSize({ width: 390, height: 840 });
    for (const tab of ["arch", "bench", "replay"]) {
      await page.click("[data-view=" + tab + "]");
      if (tab === "replay") await page.selectOption("#choose", "0");
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    }
    await page.goto(pathToFileURL("data/evaluations/field-v3-public.html").href);
    assert.match(await text("h1"), /真实模型/);
    assert.equal(await page.locator("tbody tr").count(), 8);
    assert.equal(await page.locator("[data-run]").count(), 0);
    await page.locator("main summary").click();
    assert.match(await text("main details"), /cedar-gap-citation/);
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.goto(pathToFileURL("data/evaluations/field-v4-public.html").href);
    assert.match(await text("#distribution"), /18,522/);
    await page.selectOption("#breakdown", "cache");
    assert.match(await text("#distribution"), /23,332/);
    assert.equal(await page.locator("[data-trial]").count(), 0);
    await page.selectOption("#review", "probe");
    assert.equal(await page.locator(".probe").count(), 7);
    await page.selectOption("#review", "all");
    await page.locator("[data-pair]").nth(8).click();
    assert.equal(await page.locator("#pair").inputValue(), "4");
    assert.equal(await page.locator(".study-pair > div").count(), 2);
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.goto(pathToFileURL("data/evaluations/field-v5-public.html").href);
    assert.equal(await page.locator(".delta-line").count(), 12);
    assert.match(await text("#cal-agreement"), /22 \/ 24/);
    await page.selectOption("#cal-view", "kinds");
    assert.equal(await page.locator("#cal-kinds tbody tr").count(), 6);
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.goto(pathToFileURL("data/evaluations/holdout-v1-public.html").href);
    assert.equal(await page.locator(".hold-grid > div").count(), 4);
    await page.selectOption("#subset", "outage");
    assert.equal(await page.locator("#hold-cases tbody tr").count(), 6);
    assert.match(await text("#hold-cases"), /引用无正文来源/);
    await page.selectOption("#subset", "changed");
    assert.equal(await page.locator("#hold-cases tbody tr").count(), 10);
    await page.selectOption("#sweep", "2");
    assert.match(await text("#retrieval"), /6\/12/);
    assert.equal(await page.locator("[data-run]").count(), 0);
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.goto(pathToFileURL("data/evaluations/workers-v1-offline/index.html").href);
    assert.equal(await page.locator("#worker-fixtures tbody tr").count(), 7);
    await page.locator('[data-worker-case="fail"]').click();
    assert.match(await text("#details"), /W1 → W2/);
    await page.goto(pathToFileURL("data/evaluations/workers-v1-public.html").href);
    assert.equal(await page.locator("#worker-pairs tbody tr").count(), 12);
    assert.doesNotMatch(await text("#worker-pairs"), /0 \/ 0/);
    await page.selectOption("#worker-filter", "refused");
    assert.equal(await page.locator("#worker-pairs tbody tr").count(), 7);
    assert.equal(await page.locator("[data-run]").count(), 0);
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.goto(pathToFileURL("data/evaluations/repair-v1-public.html").href);
    assert.equal(await page.locator("#repair-pairs tbody tr").count(), 12);
    assert.equal(await page.locator("[data-run]").count(), 0);
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.goto(pathToFileURL("data/evaluations/repair-v1-offline/index.html").href);
    assert.match(await text("h1"), /纠错/);
    assert.equal(await page.locator("#repair-table tbody tr").count(), 6);
    await page.locator('[data-scenario="outage"]').click();
    assert.match(await text("#details"), /S3/);
    assert.match(await text("#details"), /已采用/);
    await page.goto(pathToFileURL("data/evaluations/multihop/index.html").href);
    assert.match(await text("h1"), /多跳/);
    assert.match(await text("tbody"), /160 \/ 240/);
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.click("[data-budget=standard]");
    assert.doesNotMatch(await text("tbody"), /160 \/ 240/);
    await page.locator(".hop-row button").nth(3).click();
    assert.match(await text("#details"), /备用路径/);
    await page.selectOption("#choose", "2");
    assert.match(await text("#details"), /检测到循环/);
    await page.selectOption("#choose", "1");
    assert.match(await text("#details"), /S2 → S3 → S4/);
    await page.click("#report");
    assert.match(await text("article"), /py-division-b = -2/);
    await page.click("#close");
    await page.goto(pathToFileURL("data/evaluations/economy/fixtures.html").href);
    assert.match(await text("h1"), /上下文复用/);
    await page.selectOption("#metric", "reuses");
    assert.match(await text("main tbody >> nth=0"), /合计/);
    assert.equal(await page.locator("main tbody").count(), 2);
    assert.deepEqual(errors, []);
    console.log("Studio replay, budget comparison and architecture passed.");
  } finally {
    await browser.close();
  }
}
check().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
