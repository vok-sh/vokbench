<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/vokbench-logo-dark.svg">
  <img src="docs/images/vokbench-logo-light.svg" alt="VokBench" width="320">
</picture>

# VokBench

**VokBench is the benchmark site of [Vok](https://github.com/vok-sh/vok)**, live at [bench.vok.sh](https://bench.vok.sh): every area that Vok covers beside the other products measured with it, where it wins and where it loses. Each number is a row of a record that `vok bench` wrote (`vok.bench.v1`) and names its machine, date, build and method.

It is also **a public leaderboard of LLM servers**: anyone measures a server with `vok bench` and sends the result in.

Written end-to-end in [Vok](https://github.com/vok-sh/vok) (Apache-2.0) as a single native binary with zero Python dependencies.

## Features

- **Attested Official-Tool Submissions**: No manual raw-number web form. Every submission to the public leaderboard requires **GitHub authentication** (`read:user`, zero repository access) and a **4-layer live challenge attestation** (`POST /api/v1/challenge` single-use HMAC nonce, server wall-clock elapsed check, dynamic arithmetic/JSON/NIAH correctness gates, and SSE telemetry coherence), paired with **3× outlier auto-quarantine** and moderation review.
- **Automatic Config Deduplication & Version History**: Re-running the same configuration on the same `engine_version` updates the existing row in place (slot-key upsert). Upgrading to a new `engine_version` creates a distinct row, while the default leaderboard shows the latest version per config with an optional `"Show older versions"` view.
- **Explicit Provenance**: Official-tool runs display the authenticated GitHub `@username` and avatar; curated internet benchmarks (Reddit, GitHub, vendor reports) require an explicit source label and clickable source URL.
- **Public Leaderboard & Engine Advisor (`vokbench serve`)**:
  - Zero-reload SPA morphing UI powered by `@vok/app` with fixed table geometry (zero scroll jump, zero column jitter)
  - One run explorer (**Runs Table** + **Hardware × Engine Matrix**) on the leaderboard and on every entity page
  - Entity pages with an index each: `/models/<slug>`, `/engines/<slug>`, `/gpus/<slug>`, and contributor pages `/users/<github-login>` (with the GitHub link)
  - One link rule: an entity name opens its page, a metric opens its run (`/runs/<id>`), an attribute (quant, workload, OS, backend, source) filters the current list
  - **Engine Advisor** (`/advisor`), **Methodology & API** (`/methodology`), and the official-tool **Submit** hub (`/submit`)
  - **Zero-Deploy DB Catalog Sync** (`vokbench sync <catalog.json>` / `/api/v1/admin/catalog`) so models, engines, hardware, and curated runs update live in SQLite without rebuilding or restarting the server

## Quick Start

### Measure a server and send the result

`vok bench` comes with [Vok](https://github.com/vok-sh/vok) (`curl -fsSL https://vok.sh/install | sh`). It works with every server that speaks the OpenAI chat protocol.

```sh
vok bench run ai/endpoint -- --url http://127.0.0.1:8000             # measure only
vok bench login                                                     # sign in with GitHub, once
vok bench run ai/endpoint -- --url http://127.0.0.1:8000 --submit    # measure and send
```

The [suite's README](https://github.com/vok-sh/vok/tree/main/bench/ai/endpoint) says how each value is measured.

### Run the site yourself

```sh
git clone https://github.com/vok-sh/vokbench.git
cd vokbench
vok build --release --single-binary main.vok -o vokbench
./vokbench serve --port 8810 --db bench.db
# Open http://127.0.0.1:8810
```

## REST API

All `/api/*` endpoints include `Access-Control-Allow-Origin: *`:

| Method & Route | Description |
| --- | --- |
| `GET /api/v1/runs` | Filterable, sortable JSON leaderboard (`model`, `engine`, `gpu`, `user`, `os`, `backend`, `workload`, `verified`, `exact`, `versions`, `sort`); `model`, `engine`, `gpu`, and `user` take the keys of the entity page URLs |
| `GET /api/v1/runs/ID/document` | One run in the format of `vok bench` (`vok.bench.v1`) |
| `POST /api/v1/challenge` | Issue a single-use HMAC live attestation challenge (nonce + dynamic correctness gates) |
| `POST /api/v1/runs` | Submit a run of `vok bench` as its document (requires `Authorization: Bearer t....` + live challenge proof) |
| `POST /api/v1/ingest/monitor` | Submit an attested run from an inference `/monitor` console (requires GitHub `t....` token + live challenge proof) |
| `POST /api/v1/admin/ingest` | Admin verified lab/CI batch ingestion |
| `POST /api/v1/admin/records` | Admin: publish a `vok bench` record (a new comparison must come from one run) |
| `DELETE /api/v1/admin/records/SUITE` | Admin: take a suite off the pages; its records stay in the database |
| `GET /api/v1/admin/catalog` | Admin-only live DB catalog snapshot (models, engines, hardware, runs) |
| `POST /api/v1/admin/catalog` | Admin-only declarative DB catalog upsert/removal (`vokbench sync <catalog.json>`) with zero redeploy |
| `GET /api/v1/meta` | Canonical models, engines, workloads, and aggregate counts |
| `GET /api/v1/advisor?model=qwen4-35b-a3b` | Ranked engine recommendations with relative throughput and launch commands |
| `GET /api/v1/summary` | Compact hardware summary grouped by GPU/engine/model |
| `POST /api/v1/auth/github-token` | Exchange a GitHub OAuth / `gh` access token for a revocable VokBench `t.*` API token |
| `POST /api/v1/auth/cli/start` | Start the sign-in of an older client; `vok bench login` uses `/oauth/device_authorization` |
| `POST /api/v1/runs/{id}/flag` | Submit an accuracy or abuse report |
| `POST /api/v1/runs/{id}/moderate` | Admin moderation (`verify`, `unverify`, `flag`, `supersede`, `remove`, `restore`) |

## Repository Layout

```text
vokbench/
├── main.vok               # The program: serve and sync
├── data/
│   ├── engines.json       # Single source of truth for canonical engine slugs, aliases, lineage & metadata
│   └── catalog.json       # Declarative seed & curated benchmark catalog (same schema as /api/v1/admin/catalog)
├── common/
│   ├── engines.vok        # Shared engine registry loader & matcher backed by data/engines.json
│   ├── format.vok         # Shared constants (VERSION, MAX_SLOTS), date/text hygiene, OS/vendor/backend canonicalizers & formatters
│   ├── http_client.vok    # Shared HTTP/TLS JSON & URL request client
│   └── wire.vok           # Canonical JSON wire records decoded via Json.decode
├── pages/
│   ├── _layout.vhtml      # Shared VokBench chrome & navigation wrapper
│   ├── _error.vhtml       # Custom 500 error page
│   ├── 404.vhtml          # Custom 404 page
│   ├── index.vhtml        # Leaderboard home page (/)
│   ├── advisor.vhtml      # Engine Advisor (/advisor)
│   ├── methodology.vhtml  # Suite methodology & REST API docs (/methodology)
│   ├── (entities)/        # Entity index & detail pages (/models, /engines, /gpus, /users)
│   ├── runs/[id].vhtml    # Run detail, flagging & moderation (/runs/{id})
│   ├── submit/            # Authenticated CLI token management (/submit)
│   ├── moderate/          # Admin moderation queue & catalog sync (/moderate)
│   ├── auth/              # GitHub login, CLI device flow & /monitor token handoff
│   ├── health.vok         # Health endpoint (/health)
│   └── api/v1/            # REST API endpoints (/api/v1/*)
├── components/            # Shared VHTML UI components (BenchChrome, Conditions, EntityView, Explorer)
├── public/                # Static installer script (install.sh) & SVG brand assets
├── web/
│   ├── schema.vok         # Normalized VokModel @Table definitions & physics-based run classification
│   ├── document.vok       # A run as the vok.bench.v1 document of `vok bench`, and back
│   ├── device.vok         # Sign-in of a program by the standard device grant (`vok bench login`)
│   ├── sync.vok           # `vokbench sync`: the catalog of a running site
│   ├── attest.vok         # 4-layer HMAC challenge, elapsed wall-time, dynamic gate & telemetry verifier
│   ├── auth.vok           # GitHub-only OAuth 2.0 (read:user) via @vok/app Auth & revocable API tokens
│   ├── normalize.vok      # Canonical slug normalization, slot-key hashing & DB-aware run classification
│   ├── catalog.vok        # Declarative JSON catalog sync & round-trip exporter (/api/v1/admin/catalog)
│   ├── catalog_query.vok  # Typed catalog loading, filtering & entity URL helpers
│   ├── analytics.vok      # Hardware × Engine matrix, Pareto frontier, peer runs & Engine Advisor ranking
│   ├── seed.vok           # Compile-time loader applying data/engines.json + data/catalog.json via applyCatalog
│   ├── store.vok          # Bootstrap, JSON/JSONL import, slot-key upsert, outlier flagging, moderation
│   ├── ingest.vok         # Shared transactional attested submission & telemetry validation helper
│   ├── input.vok          # Query filter parsing & typed input validators
│   ├── api_util.vok       # Runtime registry, per-client throttling & cache invalidation
│   ├── format.vok         # Web formatting helpers & URL builders
│   ├── theme.vok          # Design tokens & leaderboard CSS theme layer
│   └── server.vok         # VokApp Pages.appOn composition root, CORS/throttling, OAuth & hosted entrypoint
├── tests/                 # The site, a run sent by `vok bench` itself, and real Chrome CDP browser E2E tests
└── docs/                  # Suite methodology and self-hosting guide
```

## Testing

```sh
vok check main.vok tests/server.test.vok tests/submit.test.vok tests/browser_e2e.vok
vok test tests/server.test.vok tests/submit.test.vok
VOK_BROWSER=/usr/bin/google-chrome vok run tests/browser_e2e.vok
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
