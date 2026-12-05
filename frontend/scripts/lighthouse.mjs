// Lighthouse on the landing page with Playwright's Chromium. Usage: node scripts/lighthouse.mjs [url] [mobile|desktop]
import lighthouse from "lighthouse";
import * as chromeLauncher from "chrome-launcher";
import { chromium } from "playwright";
import fs from "node:fs";

const url = process.argv[2] || "http://127.0.0.1:8610/";
const form = process.argv[3] || "mobile";
const chrome = await chromeLauncher.launch({ chromePath: chromium.executablePath(), chromeFlags: ["--headless=new", "--no-sandbox"] });
const cfg = form === "desktop"
  ? { extends: "lighthouse:default", settings: { formFactor: "desktop", screenEmulation: { mobile: false, width: 1366, height: 768, deviceScaleFactor: 1, disabled: false }, throttlingMethod: "simulate",
      throttling: { rttMs: 40, throughputKbps: 10240, cpuSlowdownMultiplier: 1, requestLatencyMs: 0, downloadThroughputKbps: 0, uploadThroughputKbps: 0 } } }
  : undefined;
const r = await lighthouse(url, { port: chrome.port, output: "html", onlyCategories: ["performance", "accessibility", "best-practices", "seo"] }, cfg);
const c = r.lhr.categories, a = r.lhr.audits;
console.log(form, JSON.stringify(Object.fromEntries(Object.entries(c).map(([k, v]) => [k, Math.round(v.score * 100)]))));
for (const k of ["first-contentful-paint", "largest-contentful-paint", "total-blocking-time", "cumulative-layout-shift", "speed-index"]) console.log(" ", k, a[k].displayValue);
fs.mkdirSync("../docs", { recursive: true });
fs.writeFileSync(`../docs/lighthouse-landing-${form}.html`, r.report);
await chrome.kill();
