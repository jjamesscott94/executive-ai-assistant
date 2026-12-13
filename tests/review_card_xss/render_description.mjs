import { createRequire } from "node:module";
import { spawnSync } from "node:child_process";
import http from "node:http";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);

function chromePath() {
  const candidates = [
    process.env.CHROME_PATH,
    "/usr/local/bin/google-chrome",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
  ].filter(Boolean);
  return candidates.find((candidate) => fs.existsSync(candidate));
}

function ensureInstalled() {
  const reactMarkdown = path.join(here, "node_modules", "react-markdown");
  if (fs.existsSync(reactMarkdown)) {
    return;
  }
  const install = spawnSync("npm", ["install", "--silent", "--no-fund", "--no-audit"], {
    cwd: here,
    stdio: "inherit",
  });
  if (install.status !== 0) {
    throw new Error("npm install failed for the review-card renderer");
  }
}

function bundle() {
  ensureInstalled();
  const esbuild = require("esbuild");
  const outfile = path.join(os.tmpdir(), "review-card-page-bundle.js");
  esbuild.buildSync({
    absWorkingDir: here,
    entryPoints: [path.join(here, "page-entry.jsx")],
    bundle: true,
    outfile,
    format: "esm",
    platform: "browser",
    logLevel: "silent",
  });
  return outfile;
}

function readStdin() {
  return new Promise((resolve, reject) => {
    const chunks = [];
    process.stdin.on("data", (chunk) => chunks.push(chunk));
    process.stdin.on("end", () => {
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString("utf8")));
      } catch (error) {
        reject(error);
      }
    });
    process.stdin.on("error", reject);
  });
}

const input = await readStdin();
const cases = input.cases || [];
const executable = chromePath();
if (!executable) {
  throw new Error("Chrome is required to render the review card");
}
const bundlePath = bundle();
const puppeteer = require("puppeteer-core");

const server = http.createServer((req, res) => {
  const url = new URL(req.url, "http://127.0.0.1");
  if (url.pathname === "/page-bundle.js") {
    res.writeHead(200, { "content-type": "text/javascript" });
    res.end(fs.readFileSync(bundlePath));
    return;
  }
  const markdown = cases[Number(url.searchParams.get("i"))]?.markdown ?? "";
  const html = `<!doctype html><html><body><div id="root"></div>
<script>window.__markdown = ${JSON.stringify(markdown)};</script>
<script type="module" src="/page-bundle.js"></script></body></html>`;
  res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
  res.end(html);
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const { port } = server.address();

const browser = await puppeteer.launch({
  executablePath: executable,
  headless: true,
  args: ["--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage"],
});

const results = [];
try {
  for (let index = 0; index < cases.length; index += 1) {
    const page = await browser.newPage();
    await page.evaluateOnNewDocument(() => {
      localStorage.setItem("inbox:langchain_api_key", "PLACEHOLDER_API_KEY");
      localStorage.setItem(
        "inbox:agent_inboxes",
        JSON.stringify([
          {
            deploymentUrl: "https://deployment.example",
            graphId: "main",
            selected: true,
          },
        ]),
      );
    });
    await page.goto(`http://127.0.0.1:${port}/?i=${index}`, {
      waitUntil: "domcontentloaded",
    });
    const report = await page
      .waitForFunction(() => typeof window.__report === "function", { timeout: 10000 })
      .then(() => new Promise((resolve) => setTimeout(resolve, 400)))
      .then(() => page.evaluate(() => window.__report()));
    results.push({
      id: cases[index].id,
      executed: Boolean(report.executed),
      text: report.text,
    });
    await page.close();
  }
} finally {
  await browser.close();
  server.close();
}

process.stdout.write(JSON.stringify({ results }));
