import { spawn } from "node:child_process";

export interface TestResult {
  passed: number;
  failed: number;
  ok: boolean;
  output: string;
}

/** Hard ceiling on a single `node --test` invocation. A generated test that
 * leaves a handle open (an unclosed server, a pending fetch) would otherwise
 * hang the runner — and the whole orchestrator — forever. */
const TEST_TIMEOUT_MS = 150_000;

export function runNodeTests(cwd: string): Promise<TestResult> {
  return new Promise((resolve) => {
    const child = spawn(
      process.execPath,
      ["--experimental-strip-types", "--test", "--test-force-exit", "test/**/*.test.ts"],
      { cwd, env: process.env },
    );
    let output = "";
    let timedOut = false;
    const kill = setTimeout(() => {
      timedOut = true;
      child.kill("SIGKILL");
    }, TEST_TIMEOUT_MS);

    child.stdout.on("data", (d) => (output += d));
    child.stderr.on("data", (d) => (output += d));
    child.on("close", (code) => {
      clearTimeout(kill);
      const passed = Number(/^# pass (\d+)/m.exec(output)?.[1] ?? "0");
      const failed = Number(/^# fail (\d+)/m.exec(output)?.[1] ?? "0");
      if (timedOut) {
        output += `\n# runNodeTests: killed after ${TEST_TIMEOUT_MS}ms (hung test)\n`;
        resolve({ passed, failed: Math.max(failed, 1), ok: false, output });
        return;
      }
      resolve({ passed, failed, ok: code === 0 && failed === 0, output });
    });
  });
}

/**
 * A deterministic, path-normalised extract of a failing `node --test` run,
 * safe to embed in a cached prompt: absolute paths collapsed to repo-relative,
 * all timing/duration lines dropped, only the failure-bearing lines kept.
 */
export function distillFailure(output: string, workDir: string): string {
  const norm = output.split(workDir).join(".").replace(/\\/g, "/");
  const keep: string[] = [];
  for (const raw of norm.split("\n")) {
    const line = raw.replace(/\s+$/, "");
    const t = line.trim();
    if (!t) continue;
    if (/duration_ms|^# (pass|suites|tests|todo|skipped|cancelled)\b/.test(t)) continue;
    if (
      /^not ok /.test(t) ||
      /^# fail /.test(t) ||
      /\b(Error|SyntaxError|TypeError|ReferenceError|AssertionError)\b/.test(t) ||
      /does not provide an export|Cannot find (module|package)|is not (defined|a function)|ERR_[A-Z_]+|expected|actual:/.test(
        t,
      )
    ) {
      keep.push(t);
    }
  }
  const distilled = [...new Set(keep)].slice(0, 40).join("\n");
  return distilled || norm.slice(0, 2000);
}
