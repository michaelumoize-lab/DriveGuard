import fs from "node:fs";
import path from "node:path";

export const PARITY_FIXTURES_PATH = path.resolve(
  __dirname,
  "../../../scripts/validation/parity_fixtures.json"
);

/**
 * Reads the recorded frames and Python results that the TypeScript engine is compared with.
 * The file is generated, not stored in Git.
 */
export function loadParityFixtures() {
  if (!fs.existsSync(PARITY_FIXTURES_PATH)) {
    throw new Error(
      "The parity fixtures are missing. Create them from the repository root with:\n" +
        "  .venv311\\Scripts\\python.exe scripts/validation/cross_language_parity_harness.py"
    );
  }
  return JSON.parse(fs.readFileSync(PARITY_FIXTURES_PATH, "utf8"));
}
