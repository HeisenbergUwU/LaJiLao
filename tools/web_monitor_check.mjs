#!/usr/bin/env node
// Offline check for the pixel-art system monitor in web/index.html.
// Serves the page with a mock /api/status and inspects the DOM rendered by
// headless Chromium. Usage: node tools/web_monitor_check.mjs [system|gpu|edge] [--reduced]
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import http from "node:http";
import { fileURLToPath } from "node:url";

const mode = process.argv.find((a) => ["system", "gpu", "gpu-edge", "edge"].includes(a)) || "system";
const reduced = process.argv.includes("--reduced");

const systemBase = {
  hostname: "testhost",
  kernel: "6.8.0-test",
  cpu: { cores: 16, percent: 75, load1: 1.2, load5: 0.8, load15: 0.5, model: "Test CPU" },
  memory: { total_mb: 1024, used_mb: 647, available_mb: 377, percent: 63.2 },
  disk: { path: "/", total_mb: 2048, used_mb: 1126, free_mb: 922, percent: 55 },
};

let status;
if (mode === "system") {
  status = { status: "ok", engine_state: "idle", system: systemBase, gpus: [] };
} else if (mode === "gpu-edge") {
  status = {
    status: "ok",
    engine_state: "idle",
    system: systemBase,
    gpus: [
      {
        id: 0,
        name: "RTX 2080 Ti",
        used_mb: 900,
        total_mb: 1000,
        free_mb: 100,
        utilization_percent: 150,
        temperature_c: 80,
        power_w: 280,
        cc: "7.5",
      },
      {
        id: 1,
        name: "RTX 2080 Ti",
        used_mb: 0,
        total_mb: 0,
        free_mb: 0,
        utilization_percent: -10,
        temperature_c: 40,
        power_w: 20,
        cc: "7.5",
      },
    ],
  };
} else if (mode === "gpu") {
  status = {
    status: "ok",
    engine_state: "idle",
    system: systemBase,
    gpus: [
      {
        id: 0,
        name: "RTX 2080 Ti",
        used_mb: 700,
        total_mb: 1000,
        free_mb: 300,
        utilization_percent: 80,
        temperature_c: 71,
        power_w: 250,
        cc: "7.5",
      },
    ],
  };
} else {
  status = {
    status: "ok",
    engine_state: "idle",
    system: {
      ...systemBase,
      cpu: { ...systemBase.cpu, percent: -5 },
      memory: { total_mb: 0, used_mb: 0, available_mb: 0, percent: 0 },
      disk: { ...systemBase.disk, total_mb: 2048, used_mb: 3072, free_mb: 0, percent: 150 },
    },
    gpus: [],
  };
}

const html = readFileSync(fileURLToPath(new URL("../web/index.html", import.meta.url)), "utf8");
const server = http.createServer((req, res) => {
  if (req.url === "/" || req.url.startsWith("/?")) {
    res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
    res.end(html);
  } else if (req.url.startsWith("/api/status")) {
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify(status));
  } else if (req.url.startsWith("/api/requests")) {
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify({ summary: {}, requests: [] }));
  } else if (req.url.startsWith("/v1/models")) {
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify({ data: [] }));
  } else {
    res.writeHead(404, { "content-type": "application/json" });
    res.end("{}");
  }
});

function countFill(dom, name) {
  const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  return (dom.match(new RegExp(`fill="var\\(--px-${escaped}\\)"`, "g")) || []).length;
}
function fillRows(dom, name) {
  const escaped = name.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const re = new RegExp(`<rect[^>]*fill="var\\(--px-${escaped}\\)"[^>]*>`, "g");
  return (dom.match(re) || []).map((tag) => Number((tag.match(/y="(\d+)"/) || [])[1]));
}

await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
const port = server.address().port;
const args = [
  "--headless=new",
  "--no-sandbox",
  "--disable-gpu",
  "--virtual-time-budget=7000",
  "--dump-dom",
];
if (reduced) args.push("--force-prefers-reduced-motion");
args.push(`http://127.0.0.1:${port}/`);

const bin = process.env.CHROMIUM || "chromium";
const out = await new Promise((resolve, reject) => {
  const child = spawn(bin, args, { stdio: ["ignore", "pipe", "pipe"] });
  let stdout = "";
  let stderr = "";
  child.stdout.setEncoding("utf8");
  child.stderr.setEncoding("utf8");
  child.stdout.on("data", (chunk) => (stdout += chunk));
  child.stderr.on("data", (chunk) => (stderr += chunk));
  const timer = setTimeout(() => {
    child.kill("SIGKILL");
    reject(new Error("chromium timed out"));
  }, 30000);
  child.on("error", reject);
  child.on("close", (code) => {
    clearTimeout(timer);
    resolve({ status: code, stdout, stderr });
  });
});
server.close();
assert.equal(out.status, 0, `chromium exited ${out.status}: ${out.stderr}`);
const dom = out.stdout;

try {
  if (mode === "system" || mode === "edge") {
    for (const icon of ["cpu", "mem", "disk"]) {
      assert.ok(dom.includes(`id="${icon}-art"`), `missing #${icon}-art`);
      assert.ok(!dom.includes(`id="${icon}-bar"`), `old #${icon}-bar still present`);
    }
    assert.equal((dom.match(/class="px-svg"/g) || []).length, 3, "expected 3 pixel SVGs");
    assert.ok(dom.includes("75.0%") || mode === "edge", "cpu percent text missing");
  }

  if (mode === "system") {
    const cpu = countFill(dom, "cpu");
    const mem = countFill(dom, "mem");
    const disk = countFill(dom, "disk");
    assert.ok(cpu >= 24 && cpu <= 30, `cpu lit cells ${cpu}, expected 24..30`);
    assert.equal(mem, 8, `mem lit cells ${mem}, expected 8`);
    assert.equal(disk, 11, `disk lit cells ${disk}, expected 11`);
    assert.ok(dom.includes('id="cpu-percent"'), "cpu-percent missing");
    assert.ok(/>75\.0%</.test(dom), "cpu percent 75.0% not rendered");
  } else if (mode === "edge") {
    assert.equal(countFill(dom, "cpu"), 0, "cpu -5% should clamp to 0");
    assert.equal(countFill(dom, "mem"), 0, "memory total 0 should be unlit");
    assert.equal(countFill(dom, "disk"), 20, "disk 150% should clamp to 100% (full ring)");
    assert.ok(/>100\.0%</.test(dom), "disk percent should clamp to 100.0%");
  } else if (mode === "gpu-edge") {
    assert.ok(dom.includes("100% util"), "150% util should clamp to 100% in text");
    assert.ok(dom.includes("0% util"), "-10% util should clamp to 0% in text");
    assert.ok(!dom.includes("150% util"), "raw 150% util leaked into text");
    assert.ok(!dom.includes("-10% util"), "raw -10% util leaked into text");
  } else if (mode === "gpu") {
    assert.ok(dom.includes('data-icon="gpu"'), "missing GPU pixel icon");
    assert.ok(dom.includes('data-key="gpu-0"'), "missing GPU pixel key");
    assert.equal((dom.match(/class="px-svg"/g) || []).length, 4, "expected 4 pixel SVGs");
    assert.ok(!dom.includes("gpu-bars"), "old gpu-bars still present");
    const rows = fillRows(dom, "gpu");
    const vram = rows.filter((y) => y === 40).length;
    const fan = rows.filter((y) => y >= 10 && y <= 35).length;
    assert.equal(vram, 8, `GPU VRAM lit cells ${vram}, expected 8 (70% of 12)`);
    assert.ok(fan >= 4, `GPU fan lit cells ${fan}, expected >= 4`);
    assert.ok(dom.includes("GPU 0 · RTX 2080 Ti"), "GPU name missing");
    assert.ok(dom.includes("80% util"), "GPU util text missing");
    assert.ok(!dom.includes('class="bar"'), "plain .bar meters should be gone from GPU card");
  }
  console.log(`PASS ${mode}${reduced ? " (reduced)" : ""}`);
} catch (err) {
  console.error(`FAIL ${mode}: ${err.message}`);
  process.exitCode = 1;
}
