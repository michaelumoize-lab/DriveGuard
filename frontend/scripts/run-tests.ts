/**
 * Runs every tsx test file (`__tests__/*.test.ts`) and the parity check, then lists all failures.
 *
 * Each file runs in its own process, a few at a time. Output is printed file by file, so the
 * results of two files never mix. Component tests run separately with Vitest.
 *
 * Usage: `npx tsx scripts/run-tests.ts [name-filter]`
 */

import { spawn } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const FRONTEND_ROOT = path.resolve(__dirname, "..");
const TSX_CLI = require.resolve("tsx/cli");
const MAX_PARALLEL = Math.max(1, Math.min(4, Math.floor(os.availableParallelism() / 2)));

function listTestFiles(filter = ""): string[] {
  const tests = fs
    .readdirSync(path.join(FRONTEND_ROOT, "__tests__"))
    .filter((name) => name.endsWith(".test.ts"))
    .map((name) => `__tests__/${name}`);
  return [...tests, "scripts/verify-parity-harness.ts"].filter((file) => file.includes(filter));
}

function runFile(file: string): Promise<boolean> {
  return new Promise((resolve) => {
    const child = spawn(process.execPath, [TSX_CLI, file], { cwd: FRONTEND_ROOT });
    const output: Buffer[] = [];
    child.stdout.on("data", (chunk) => output.push(chunk));
    child.stderr.on("data", (chunk) => output.push(chunk));
    child.on("close", (code) => {
      console.log(`\n=== ${code === 0 ? "PASS" : "FAIL"} ${file}`);
      process.stdout.write(Buffer.concat(output));
      resolve(code === 0);
    });
  });
}

async function main() {
  const files = listTestFiles(process.argv[2]);
  const queue = [...files];
  const failures: string[] = [];

  const worker = async () => {
    for (let file = queue.shift(); file; file = queue.shift()) {
      if (!(await runFile(file))) failures.push(file);
    }
  };
  await Promise.all(Array.from({ length: MAX_PARALLEL }, worker));

  console.log(`\n${files.length - failures.length} of ${files.length} test files passed.`);
  for (const file of failures) console.error(`  FAILED ${file}`);
  process.exitCode = files.length === 0 || failures.length > 0 ? 1 : 0;
}

void main();
