This is a [Next.js](https://nextjs.org) project bootstrapped with [`create-next-app`](https://nextjs.org/docs/app/api-reference/cli/create-next-app).

## Getting Started

First, run the development server:

```bash
npm run dev
# or
yarn dev
# or
pnpm dev
# or
bun dev
```

Open [http://localhost:3000](http://localhost:3000) with your browser to see the result.

You can start editing the page by modifying `app/page.tsx`. The page auto-updates as you edit the file.

## Learn More

To learn more about Next.js, take a look at the following resources:

- [Next.js Documentation](https://nextjs.org/docs) - learn about Next.js features and API.
- [Learn Next.js](https://nextjs.org/learn) - an interactive Next.js tutorial.

You can check out [the Next.js GitHub repository](https://github.com/vercel/next.js) - your feedback and contributions are welcome!

## Deploy on Vercel

The easiest way to deploy your Next.js app is to use the [Vercel Platform](https://vercel.com/new?utm_medium=default-template&filter=next.js&utm_source=create-next-app&utm_campaign=create-next-app-readme) from the creators of Next.js.

Check out our [Next.js deployment documentation](https://nextjs.org/docs/app/building-your-application/deploying) for more details.

<!-- phase6a-checkpoint:start -->
## Enterprise Hybrid Search — Phase 6A

This is the locally tested frontend scaffold, not an integrated RAG product.
Architecture: [ADR-006](ARCHITECTURE.md). The FastAPI backend is preserved at
`03b794cb45bdcf59ae24ffccdb034086f96fe834`.

From this directory, use `npm ci` to install from the lockfile, then run
`npm run lint`, `npx --no-install tsc --noEmit`, and `npm run build`.
For a local development server, use `npm run dev -- --hostname 127.0.0.1`.
For a local production-build smoke, use `npm run start -- --hostname 127.0.0.1`.
A clean `npm ci` and production-server HTTP smoke remain to be verified.

The next batch implements a typed server-side API client and allowlisted
BFF routes. Backend credentials must never be exposed to browser code.
Do not publicly expose this demo until authentication and deployment
controls are reviewed. Search, comparison, citations and grounded answers
are not yet integrated into this scaffold.
<!-- phase6a-checkpoint:end -->

## Phase 6B — Integrated API foundation (15 December 2026)

The Phase 6A section above is historical. The typed client, runtime validators,
server-only BFF adapter and five routes are now implemented. The home page
remains a placeholder; the search and answer UI will be built in later batches.

Run these commands from `frontend` with Node 24.13.0 and Python 3.12 available:

```cmd
npm ci
npm ls --all
python scripts\generate-api-contract.py contracts\openapi.v1.json --check
python scripts\run-api-tests.py
npm run lint
npx --no-install tsc --noEmit
npm run build
node tests\bff-next-smoke.mjs
```

The offline suite has 204 checks, and the production HTTP fixture adds 10.
The fixture uses temporary credentials and synthetic responses, not a real
provider. The frozen schema-only fixture is `contracts/openapi.v1.json`.

| BFF route | Backend route |
| --- | --- |
| GET /api/ehs/health | GET /health |
| GET /api/ehs/ready | GET /ready |
| POST /api/ehs/search | POST /v1/search |
| POST /api/ehs/compare | POST /v1/compare |
| POST /api/ehs/answer | POST /v1/answer |

For local integration, configure the authenticated FastAPI backend using the
root README, and inject the following values into the Next.js server process:

| Server-only variable | Local configuration |
| --- | --- |
| `EHS_BFF_FRONTEND_ORIGIN` | `http://127.0.0.1:3000` |
| `EHS_BFF_BACKEND_ORIGIN` | `http://127.0.0.1:8000` |
| `EHS_BFF_API_KEY` | Same temporary URL-safe key as backend `EHS_API_KEY` |

Never use a `NEXT_PUBLIC_` prefix for credentials. Start the built frontend with
`npm run start -- --hostname 127.0.0.1 --port 3000`. Use the literal loopback
origin, not `localhost`. No public deployment is authorized by these checks.
Normal backend startup requires a real dense readiness probe; the Windows
BM25-only diagnostic was intentionally narrower. Colab GPU integration covered
all three retrieval modes, comparison and one real answer with citations.

Known limitations: schema validation is scoped to the frozen contract; backend
semantic validators still enforce blank queries and duplicate comparison modes.
There is no end-user authorization or public ingress security. Browser E2E,
scientific RAG acceptance, production deployment and operational readiness
remain open. Hosted CI status is pending until a run on the published commit.

## Phase 6C — Search workspace

The home page uses the existing same-origin typed API client, with query, mode
and integer top-K controls. Results retain backend rank and provenance; returned
source content is rendered as text, not HTML or executable links. The diagnostics
show the client-observed HTTP round trip and backend timing fields separately.
No fabricated relevance scores, example results, or provider credentials are shown.
The UI trims outer query whitespace and rejects blank, over-limit or malformed
Unicode input. New submissions and cancellation invalidate old request results.
Cancelling the browser request does not guarantee that the backend computation stops.

From `frontend`, validate without installing new dependencies:

```cmd
python scripts\run-api-tests.py
node --test tests\search-state.test.mjs
npm run lint
npx --no-install next typegen
npx --no-install tsc --noEmit
npm run build
node tests\bff-next-smoke.mjs
```

Search state tests use synthetic in-memory responses and are not browser E2E or
retrieval-quality tests. Phase 6C real-backend UI and browser acceptance must be
recorded from actual runs; this section does not assert those gates passed.
The application remains a private loopback demo; do not expose it publicly.

## Phase 6D — Retrieval comparison workspace

The home workspace switcher offers Search and Compare modes. Switching views
unmounts the old workspace, cancels its active browser request, and resets its
local draft/results. This does not guarantee upstream computation stops.
The comparison issues one typed same-origin compare request for two or three
distinct modes and equal top K. A neural-enabled backend is required for any
valid comparison; the BM25-only diagnostic profile cannot run it.

Comparison rejects missing, duplicate or unexpected result modes, mismatched
top K/index/corpus identity, and malformed ranked-hit sequences before showing
results. Each ranked chunk is displayed in its original backend order. The
overlap table counts unique document IDs, using the best returned chunk rank
per mode; the rank delta is relative to the first requested mode, only when
both return the same document. Documents not returned in a mode have no rank.
Overlap and rank differences are descriptive, not gold-label relevance metrics.
Response timing fields are shown as reported; they are not latency benchmarks.
No new API routes, dependencies, secrets or backend changes are introduced.

Run from `frontend`:

```cmd
node --test tests/search-state.test.mjs tests/compare-state.test.mjs
python scripts\run-api-tests.py
npm run lint
npx --no-install next typegen
npx --no-install tsc --noEmit
npm run build
node tests\bff-next-smoke.mjs
```

Comparison state tests use synthetic replies. The existing HTTP fixture checks
are not a browser comparison-workspace test. Local build, browser acceptance,
real neural-enabled search/compare parity and hosted CI must be established with
actual runs. This remains a private loopback demo, not a public deployment.

## Phase 6E — Grounded answer workspace

Ask Question uses the existing same-origin typed answer client.
The backend must be configured for RAG. A real provider call may consume
quota. There is no automatic retry. The submit button is disabled while
pending; cancel and switching views invalidate stale browser responses
but do not assert cancellation of upstream provider computation.

Answered, abstained, invalid, cancelled and error states are distinct.
The answer is rendered as plain React text; returned reference identities,
provider metadata, evidence counts and timing fields are displayed as
reported. Nullable metrics are not rendered as zero. Request mode/top K
and minimal display invariants are checked after wire validation.
Clickable citation navigation, full evidence/provenance inspection and
fresh neural/provider browser E2E are separate remaining steps.
The UI does not independently establish citation relevance, factual
correctness, quote verification or answer faithfulness.

Run from frontend:

```cmd
node --test tests/search-state.test.mjs tests/compare-state.test.mjs tests/answer-state.test.mjs
python scripts/run-api-tests.py
npm run lint
npx --no-install next typegen
npx --no-install tsc --noEmit
npm run build
node tests/bff-next-smoke.mjs
```

State tests use synthetic replies; the transport fixture smoke is not
a real provider or browser acceptance test. Local build, inspected
browser rendering and hosted CI require actual runs. The demo remains
private loopback, not a deployed service.

## Phase 6F — Citation evidence inspection

Expand each returned reference with its native details/summary control.
The view preserves response order and repeated evidence IDs rather than
inventing inline citation markers, merging separate references or
fetching external sources. It exposes the returned quote, full evidence
text, document/chunk identities, rank and backend-reported revision
hashes. Missing quotes are explicit; the literal substring check
compares only the quote to its returned text, not scientific support,
gold relevance, source authenticity or independent hash integrity.
All backend content is React text, not interpreted HTML or Markdown.
No additional network request or backend contract change is needed.

Run from frontend:

```cmd
node --test tests/search-state.test.mjs tests/compare-state.test.mjs tests/answer-state.test.mjs tests/citation-view.test.mjs
python scripts/run-api-tests.py
npm run lint
npx --no-install next typegen
npx --no-install tsc --noEmit
npm run build
node tests/bff-next-smoke.mjs
```

Pure state/presentation tests use synthetic contract data. Browser
interaction, keyboard and responsive checks require actual inspection.
A labelled historical replay tests rendering only; fresh GPU/provider
browser E2E is still open.
