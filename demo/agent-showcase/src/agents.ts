import type { Chunk } from "./rag.ts";

export interface Task {
  title: string;
  brief: string;
  targetFiles: string[];
}

const TARGET_FILES = [
  "src/rateLimit.ts",
  "src/routes/links.ts",
  "src/config.ts",
  "test/rateLimit.test.ts",
];

export const RATE_LIMIT_TASK: Task = {
  title: "Add per-API-key rate limiting (60/min) with tests",
  brief:
    "Add per-API-key token-bucket rate limiting to the links API: 60 requests " +
    "per minute per `X-Api-Key`, return `429` with a `Retry-After` header when " +
    "exceeded, make the limit configurable in `src/config.ts`, wire it into the " +
    "`/links` routes, and add tests covering allowed / throttled / reset.",
  targetFiles: TARGET_FILES,
};

export const RATE_LIMIT_TASK_PARAPHRASED: Task = {
  title: "Add per-API-key rate limiting (60/min) with tests",
  brief:
    "Clients are hammering the links API. Put a cap on how many requests each " +
    "API key can make per minute (sixty), answer with 429 and a Retry-After " +
    "header past that, keep the number in src/config.ts, hook it into the " +
    "/links routes, and cover it with tests.",
  targetFiles: TARGET_FILES,
};

const CODER_SYSTEM =
  "You are a senior TypeScript engineer. You will be assigned exactly ONE " +
  "file. Reply with the COMPLETE new contents of that file and nothing else " +
  "— no prose, no markdown fences, no diff. Hard rules for this repo: every " +
  "relative import MUST end in an explicit `.ts` extension AND use the right " +
  "depth (a file in `src/routes/` imports `src/config.ts` as `../config.ts`; " +
  "a file in `test/` imports `src/config.ts` as `../src/config.ts`); no " +
  "external dependencies (Node built-ins only); the result must pass " +
  "`node --experimental-strip-types --test`. Keep field and function names " +
  "consistent with the other files shown to you. A test file MUST start with " +
  "`import { test } from \"node:test\";` and `import assert from \"node:assert/strict\";`, " +
  "use `test(name, async () => { ... })` blocks with `assert` calls, import the " +
  "code under test from `../src/...`, and never define a long-running server or " +
  "unresolved promise that would hang the runner. TIME must be injectable: any " +
  "time-dependent logic (rate-limit refill, TTL, backoff) MUST read the current " +
  "time from an injectable seam — an optional `now: number = Date.now()` " +
  "argument, or a module-level `let clock = () => Date.now()` with an exported " +
  "`setClock(fn)` hook — and the test MUST drive that seam to simulate elapsed " +
  "time. A test MUST NOT call `setTimeout`/`setInterval`/sleep with a real delay " +
  "over 50 ms; the whole `node --test` run has to finish within a few seconds.";

function contextBlock(context: Chunk[]): string {
  if (context.length === 0) return "(no repository context retrieved)";
  return context
    .map((c) => `// ${c.path}\n${c.text}`)
    .join("\n\n---\n\n");
}

export interface RepoFile {
  path: string;
  content: string;
}

function repoSnapshotBlock(files: RepoFile[]): string {
  if (files.length === 0) return "";
  return (
    "\nCURRENT CONTENTS OF THE FILES IN SCOPE (keep names consistent):\n" +
    files
      .map(
        (f) =>
          `--- ${f.path} ---\n${f.content.trim() || "(does not exist yet — create it)"}`,
      )
      .join("\n\n") +
    "\n"
  );
}

/** A one-line, path-derived description of what a target file is for. Placed at
 * the very top of the coder/fixer prompt so the four sibling calls in a run —
 * which are otherwise ~99% identical text — embed to clearly distinct vectors
 * and a semantic completion cache can't collapse them onto one another. */
function fileRole(file: string): string {
  if (/\.test\.tsx?$/.test(file))
    return "the node:test test suite — it must contain `test(...)` cases with assertions, NOT implementation code";
  if (/(^|\/)config\./.test(file))
    return "shared runtime configuration: exported constants and settings other modules import";
  if (/(^|\/)routes?\//.test(file))
    return "the HTTP route handler module — request/response wiring for these endpoints";
  return "a core implementation module — the actual feature logic and its exports";
}

function referenceBlock(files: RepoFile[]): string {
  if (files.length === 0) return "";
  return (
    "\nREAD-ONLY REFERENCE — other files already in the repo, NOT in your scope. " +
    "Do not resend or edit them. When you import from one, use the exact export " +
    "names shown here (e.g. import the symbol that actually exists, do not guess):\n" +
    files
      .map((f) => `--- ${f.path} ---\n${f.content.trim()}`)
      .join("\n\n") +
    "\n"
  );
}

export function architectPlanBody(
  model: string,
  task: Task,
  context: Chunk[],
): object {
  return {
    model,
    temperature: 0,
    messages: [
      {
        role: "system",
        content:
          "You are a software architect. Given a task and repository context, " +
          "produce a short, concrete implementation plan: which files to create " +
          "or edit and what each change is. Be specific about function names and " +
          "the token-bucket algorithm. Keep it under 200 words.",
      },
      {
        role: "user",
        content:
          `TASK: ${task.title}\n\n${task.brief}\n\n` +
          `REPOSITORY CONTEXT:\n${contextBlock(context)}`,
      },
    ],
  };
}

export function repoBriefBody(model: string, conventionsText: string): object {
  return {
    model,
    temperature: 0,
    messages: [
      {
        role: "system",
        content:
          "You summarize a TypeScript repo's conventions in exactly 6 bullet points.",
      },
      { role: "user", content: conventionsText },
    ],
  };
}

/** The assigned file, folded into the *system* message. With
 * ZEROCACHE_SEMANTIC_MATCH_UNIT=last-user the semantic tier's byte-for-byte
 * coarse-key gate covers everything except the final user message — so a
 * per-file system message is what makes the four otherwise ~identical sibling
 * coder calls in one run keep distinct cache identities and never collapse
 * onto each other, at any similarity threshold. Same file across runs keeps
 * the same line, so warm/reworded runs still hit. */
function assignmentLine(file: string): string {
  return (
    `\n\nASSIGNED FILE FOR THIS CALL: ${file}\n` +
    `THIS FILE IS: ${fileRole(file)}.\n` +
    `Output only the complete new contents of ${file}.`
  );
}

export function coderBody(
  model: string,
  task: Task,
  file: string,
  currentContent: string,
  plan: string,
  repoSnapshot: RepoFile[] = [],
  reference: RepoFile[] = [],
): object {
  return {
    model,
    temperature: 0,
    messages: [
      { role: "system", content: CODER_SYSTEM + assignmentLine(file) },
      {
        // The per-file discriminator (target path + its current body) leads the
        // message on purpose: a fixed-window embedder truncates long prompts, so
        // if the only thing that varies between the sibling coder calls sat at
        // the end (after the shared task/plan/snapshot) it would fall outside
        // the window and a semantic cache would collapse all four onto one.
        role: "user",
        content:
          `FILE TO WRITE: ${file}\n` +
          `THIS FILE IS: ${fileRole(file)}.\n` +
          `You write ONLY this file. The other files below are read-only context.\n` +
          (currentContent.trim()
            ? `CURRENT CONTENT OF ${file}:\n${currentContent}\n`
            : `${file} does not exist yet — create it from scratch.\n`) +
          `\n--- shared context ---\n` +
          `TASK: ${task.title}\n${task.brief}\n\n` +
          `PLAN:\n${plan}\n` +
          repoSnapshotBlock(repoSnapshot) +
          referenceBlock(reference) +
          `\nReply with the complete new contents of ${file}. Nothing else.`,
      },
    ],
  };
}

export function reviewerMessagesBody(
  model: string,
  task: Task,
  diffs: { path: string; unifiedDiff: string }[],
): object {
  const body = diffs
    .map((d) => `### ${d.path}\n\`\`\`diff\n${d.unifiedDiff}\n\`\`\``)
    .join("\n\n");
  return {
    model,
    max_tokens: 1024,
    temperature: 0,
    stream: true,
    messages: [
      {
        role: "user",
        content:
          `Review this change for correctness against the task.\n\n` +
          `TASK: ${task.title}\n${task.brief}\n\n` +
          `PROPOSED DIFFS:\n${body}\n\n` +
          `List concrete problems as a numbered list. If the change is correct ` +
          `and complete, reply with exactly: APPROVED`,
      },
    ],
  };
}

export function fixerBody(
  model: string,
  task: Task,
  file: string,
  currentContent: string,
  review: string,
  repoSnapshot: RepoFile[] = [],
  reference: RepoFile[] = [],
): object {
  return {
    model,
    temperature: 0,
    messages: [
      { role: "system", content: CODER_SYSTEM + assignmentLine(file) },
      {
        // Discriminator first — see the note in coderBody.
        role: "user",
        content:
          `FILE TO WRITE: ${file}\n` +
          `THIS FILE IS: ${fileRole(file)}.\n` +
          `You write ONLY this file. The other files below are read-only context.\n` +
          `CURRENT CONTENT OF ${file}:\n${currentContent}\n` +
          `\n--- shared context ---\n` +
          `TASK: ${task.title}\n${task.brief}\n\n` +
          `REVIEW FEEDBACK:\n${review}\n` +
          repoSnapshotBlock(repoSnapshot) +
          referenceBlock(reference) +
          `\nReply with the complete corrected contents of ${file}. Nothing else.`,
      },
    ],
  };
}
