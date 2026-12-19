import path from "node:path";
import { defineConfig } from "vitest/config";

/** Component and hook tests (jsdom). The engine, contract and parity suites run with tsx. */
export default defineConfig({
  resolve: { alias: { "@": path.resolve(import.meta.dirname) } },
  test: {
    environment: "jsdom",
    include: ["__tests__/components/**/*.test.tsx"],
    setupFiles: ["__tests__/components/setup.ts"],
    restoreMocks: true,
    coverage: {
      include: ["components/**", "hooks/**", "lib/**"],
      exclude: ["components/ui/**"],
      reporter: ["text-summary", "html"],
    },
  },
});
