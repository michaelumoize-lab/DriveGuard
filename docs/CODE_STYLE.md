# DriveGuard — Code Style and Organisation

One pattern for the whole repository. Tools decide everything they can, so reviews can be about
behaviour. The rules follow published guides (listed at the end), adapted to this project.

## 1. The tools

| | Python | TypeScript |
| :--- | :--- | :--- |
| Formatting | `ruff format .` (120 columns) | `npm run format` (Prettier, 100 columns) |
| Linting | `ruff check .` (errors, unused code, import order) | `npm run lint` (Next.js, React hooks, type-only imports) |
| Types | Type hints on public functions | `npm run typecheck` (strict mode) |

Run all of these before every push, together with the tests ([commands](DEVELOPMENT.md#5-tests-and-checks)).

`frontend/components/ui/` (shadcn/ui) and `frontend/components/auth/` (Better Auth UI) are copied
from their publishers and are not reformatted, so they stay easy to update. `backend/research/` and
`backend/app/ai/legacy/` are kept as they were when their results were recorded.

## 2. Rules for both languages

- **One job per file and per function.** Aim for files under 500 lines and functions under 50.
  Split a file when it has two reasons to change, not only because it is long.
- **Names say what a thing is, with its unit:** `closure_duration_ms`, `yawDeg`, `perclosPct`.
  Yes/no values start with `is`, `has`, `can` or `should`.
- **No unexplained numbers.** Give thresholds a named constant and say where the value comes from.
- **Comments explain why,** not what the next line does.
- **Return early** instead of nesting deeper than about four levels.
- **Never hide an error.** Catch the specific exception, and log it or explain why it can be ignored.
- **Detection logic lives in two places only:** `backend/app/` and `frontend/lib/ai/`. A change to
  one is mirrored in the other and checked by the parity harness.

## 3. Python

- `snake_case` for functions and variables, `PascalCase` for classes, `UPPER_CASE` for constants,
  and a leading `_` for anything private to its module.
- Another module must not import a `_private` name. If it needs one, make the name public.
- A docstring on every public module, class and function. Add `Args:`, `Returns:` and `Raises:`
  when the signature does not make them obvious.
- Imports in three groups (standard library, installed packages, `backend.app`), sorted by Ruff.

| Folder in `backend/app/` | What belongs there |
| :--- | :--- |
| `api/routes/` | HTTP and WebSocket routes: check the input, call a service, return the result |
| `services/` | Orchestration and storage |
| `vision/`, `features/`, `intelligence/` | Landmarks → measurements → decisions |
| `ai/` | Calibration and the passive eye model |
| `alerts/` | Alert states and sound |
| `camera/` | Cameras, plus the desktop views in `dashboard/` and `hud/` |
| `core/` | Settings and access control |

## 4. TypeScript and React

- `camelCase` for functions and variables, `PascalCase` for components and types, `UPPER_CASE` for
  constants. File names are `kebab-case`; a hook is `use-something.ts`.
- **Named exports.** Default exports only where Next.js requires them (pages, layouts, configuration).
- `import type` or inline `type` for anything used only as a type.
- `unknown` with a check, or a Zod schema, instead of `any`.
- Imports in three groups (packages, `@/…`, `./…`).
- Server Components by default. Add `"use client"` only for state, effects or browser APIs.

| Folder in `frontend/` | What belongs there |
| :--- | :--- |
| `app/` | Pages and API routes. A route checks the session, validates the input and calls `lib/` |
| `components/<feature>/` | What the user sees. No detection maths, no direct database calls |
| `hooks/` | State and side effects that connect components to `lib/` |
| `lib/<feature>/` | Plain functions and classes without React, testable on their own |
| `types/` | Types shared by several features |

A screen component wires hooks to smaller components. When one hook or component starts doing a
second job, move that job out, as in `components/monitor/unified-live-monitor.tsx` and its hooks.

## 5. Tests

- Test what the code does, not how its source text looks. Some older tests search source files for a
  pattern; replace them with behaviour tests when you change that code.
- Name a test after the behaviour: `test_alerts_are_logged_when_sound_is_off`.
- A bug fix comes with a test that fails without it.

| Kind | Where | Runs with |
| :--- | :--- | :--- |
| Python | `backend/tests/` | pytest |
| Engine, contract and parity | `frontend/__tests__/*.test.ts` | `scripts/run-tests.ts` |
| Screens and hooks | `frontend/__tests__/components/` | Vitest |

## 6. Known exceptions

These files predate the 500-line guide. They work and are well tested, so split them only when a
change there needs it: `pdbp_calibration.py`, `feature_extractor.py`, `local_monitoring_service.py`,
`decision_engine.py`, `local_camera_controller.py`, `head_pose.py` and `local_db.py`;
`browser-detection-engine.ts`, `pdbp-calibration.ts`, `decision-engine.ts` and
`unified-live-monitor.tsx`.

## 7. Sources

- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html) and
  [PEP 8](https://peps.python.org/pep-0008/)
- [The GDS Way: Python](https://gds-way.digital.cabinet-office.gov.uk/manuals/programming-languages/python/python.html)
  (a formatter and linter decide the style)
- [FastAPI: Bigger Applications](https://fastapi.tiangolo.com/tutorial/bigger-applications/)
- [Google TypeScript Style Guide](https://google.github.io/styleguide/tsguide.html)
- [Next.js: Project Structure](https://nextjs.org/docs/app/getting-started/project-structure)
