

# ADR-006: Enterprise Hybrid Search Frontend Architecture



Date: 2026-12-15

Status: Accepted architecture decision; integration and publication gates remain separate.

Branch: phase6-demo

Backend baseline: 03b794cb45bdcf59ae24ffccdb034086f96fe834



## Context



Phase 5 provides the existing FastAPI retrieval and grounded RAG API.

Phase 6 introduces a user-facing interface without modifying the

published backend contract or scientific evaluation acceptance gates.



## Decision



Use Next.js App Router, React, TypeScript and Tailwind CSS.



Use a server-side Backend for Frontend (BFF) between the browser

and the existing FastAPI backend.



Use the existing OpenAPI contract as the source of truth for API types.



Production API integration requires a Next.js server runtime.

A static-only export is not the selected deployment architecture.



## Dependency Baseline



- Next.js: 16.5.1

- React: 19.3.1

- React DOM: 19.3.1

- TypeScript resolved version: 5.9.3

- ESLint: 9.39.5

- ESLint Config Next: 16.5.1

- Tailwind CSS: 4.3.3

- Tailwind Turbopack: 4.3.3



Commit package-lock.json and use npm ci for reproducible installs.



## Backend Contract



- GET /health

- GET /ready

- POST /v1/search

- POST /v1/compare

- POST /v1/answer



Preserve exact request and response schemas.

Preserve backend authentication and typed errors.

Do not invent unsupported fields or endpoints.



Document filtering is not supported by the published API.

The frontend may inspect returned documents but must not claim

server-side document filtering support.



Scope decision (G05 / original step 6.2): implement query, retrieval mode
and k selection plus inspection of returned documents. Server-side document
filtering is deferred; it requires a separately reviewed backend change.
The original roadmap numbering and denominator remain unchanged.

## Security



- Store backend credentials only on the server.

- Never use NEXT\_PUBLIC\_ variables for secrets.

- Allow only explicitly approved backend routes and methods.

- Do not implement an arbitrary URL forwarding proxy.

- Validate request bodies and upstream responses.

- Do not log credentials or authorization headers.

- Preserve backend admission control and deadline semantics.

- Do not automatically retry search or answer requests.

- Render untrusted document content as escaped text.

- Prevent authenticated responses from being shared through caches.

- Keep the initial demo local-only.

- Public exposure requires a separate authentication and deployment review.



The BFF does not by itself provide end-user authentication,

multi-tenancy, RBAC, TLS or production authorization.



## Scientific Integrity



- Distinguish live responses from historical or replayed results.

- Preserve document IDs, ranks, hashes and citations.

- Do not compare incompatible raw retrieval scores.

- Display abstention explicitly.

- Never fabricate answers, citations or benchmark metrics.

- Preserve Phase 4 evaluation gates and artifacts.



## Alternatives Considered



Direct browser-to-FastAPI:

Rejected because backend credentials would require browser exposure

or a different authentication architecture.



Static-only frontend:

Rejected because the selected BFF requires server execution.



Additional independent proxy service:

Deferred because it introduces unnecessary operational complexity

for the current demo.



## Acceptance Criteria



- Valid dependency tree.

- Successful lint and TypeScript checks.

- Successful production build.

- Isolated Phase 6 worktree.

- No unintended changes to the published backend.

- API contract parity verified during Batch 6B.

- Security and end-to-end integration verified in subsequent batches.



## Current Status



Frontend scaffold: BUILT and TESTED.

Dependency remediation: TESTED.

BFF and typed API client: PROPOSED.

Live frontend-backend integration: NOT VERIFIED.

Production deployment: NOT DEPLOYED.
