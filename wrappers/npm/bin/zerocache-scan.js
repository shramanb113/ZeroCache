#!/usr/bin/env node
"use strict";
// Fetches the matching ZeroCache release binary once, then runs it.
const { spawnSync } = require("node:child_process");
const crypto = require("node:crypto");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");

const VERSION = require("../package.json").version;
const REPO = "shramanb113/ZeroCache";

const TARGETS = {
  "linux-x64": ["x86_64-unknown-linux-musl", "tar.gz"],
  "darwin-arm64": ["aarch64-apple-darwin", "tar.gz"],
  "win32-x64": ["x86_64-pc-windows-msvc", "zip"],
};

function fail(msg) {
  console.error(`zerocache-scan: ${msg}`);
  process.exit(1);
}

function cacheDir() {
  if (process.env.ZEROCACHE_CACHE) return process.env.ZEROCACHE_CACHE;
  if (process.platform === "win32" && process.env.LOCALAPPDATA)
    return path.join(process.env.LOCALAPPDATA, "zerocache");
  return path.join(process.env.XDG_CACHE_HOME || path.join(os.homedir(), ".cache"), "zerocache");
}

async function download(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} answered ${res.status}`);
  return Buffer.from(await res.arrayBuffer());
}

async function ensureBinary() {
  if (process.env.ZEROCACHE_BIN) return process.env.ZEROCACHE_BIN;
  const key = `${process.platform}-${process.arch}`;
  const target = TARGETS[key];
  if (!target) {
    fail(`no prebuilt binary for ${key}. Build it from source: cargo build --release -p zerocache-migrate`);
  }
  const [triple, ext] = target;
  const name = `zerocache-v${VERSION}-${triple}`;
  const exe = process.platform === "win32" ? "zerocache.exe" : "zerocache";
  const dir = path.join(cacheDir(), `v${VERSION}`);
  const bin = path.join(dir, name, exe);
  if (fs.existsSync(bin)) return bin;

  const base = `https://github.com/${REPO}/releases/download/v${VERSION}/${name}.${ext}`;
  console.error(`zerocache-scan: downloading v${VERSION} (first run only)`);
  const archive = await download(base);
  const expected = (await download(`${base}.sha256`)).toString().trim().split(/\s+/)[0].toLowerCase();
  const actual = crypto.createHash("sha256").update(archive).digest("hex");
  if (expected !== actual) fail("the download did not match its checksum, so it was not used");

  fs.mkdirSync(dir, { recursive: true });
  const file = path.join(dir, `${name}.${ext}`);
  fs.writeFileSync(file, archive);
  // Windows ships bsdtar, which reads zip. A git-bash tar on PATH would not.
  const tar = process.platform === "win32"
    ? path.join(process.env.SystemRoot || "C:\Windows", "System32", "tar.exe")
    : "tar";
  const untar = spawnSync(tar, ["-xf", path.basename(file)], { cwd: dir, stdio: "inherit" });
  fs.rmSync(file, { force: true });
  if (untar.status !== 0 || !fs.existsSync(bin)) fail("could not unpack the download (is `tar` installed?)");
  if (process.platform !== "win32") fs.chmodSync(bin, 0o755);
  return bin;
}

(async () => {
  const bin = await ensureBinary();
  const args = process.argv.slice(2);
  // `zerocache-scan ./app` means a scan. `zerocache-scan migrate plan ...` runs any step.
  const full = args[0] === "migrate" ? args : ["migrate", "scan", ...args];
  const run = spawnSync(bin, full, { stdio: "inherit" });
  if (run.error) fail(run.error.message);
  process.exit(run.status === null ? 1 : run.status);
})().catch((e) => fail(e.message));
