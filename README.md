<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/vokbench-logo-dark.svg">
  <img src="docs/images/vokbench-logo-light.svg" alt="VokBench" width="320">
</picture>

# VokBench

**VokBench** ([bench.vok.sh](https://bench.vok.sh)) answers which LLM engine, language, database or agent to choose, from measurements that anybody can repeat. The makers of [Vok](https://github.com/vok-sh/vok) run it, and Vok is one of the products on it.

[Live Leaderboard (bench.vok.sh)](https://bench.vok.sh/llm) · [Submit your GPU run](https://bench.vok.sh/submit)

[![VokBench LLM scaling leaderboard on RTX 5090](docs/images/vokbench-llm.png)](https://bench.vok.sh/llm?model=qwen4-35b-a3b&gpu=nvidia-geforce-rtx-5090)

The site is one program, written in Vok.

## What is on it

- **Databases, Languages, and Web** (`/databases/...`, `/languages/...`, `/web/...`, with `/compare/*` redirecting): each is one run of `vok bench` on one machine, at least three times for each product, with the day, the machine, the versions and the command. Unmeasured systems are omitted and failed runs are labeled explicitly; a comparison without a complete run is not on the site.
- **Overview** (`/`): shows benchmark leaders across LLM serving, databases, languages, and web servers.
- **LLM Leaderboard** (`/llm`): opens unfiltered across all models and GPUs. One ranking groups runs of the same model, GPU model & count, workload, and concurrency (including near values such as 30–32). Every engine with a public number gets a place (1 row per engine = best run of its newest version; older and other runs open under it; ties within 2% on one computer or 5% across computers). Only flagged runs, failed correctness checks, and mismatched work kinds stay out. Each view discloses how many runs come from the makers of Vok.
- **Pages** for each model, engine, GPU, and contributor, and one for each run.
- **Submit** (`/submit`): sign in with GitHub and use `vok bench`. Nobody types a number. The site sends live challenges and checks that tokens, timings, and rates agree.

[How we measure](https://bench.vok.sh/how-we-measure) documents all rules and metric formulas in full.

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
| `GET /api/v1/runs` | The runs (`model`, `engine`, `gpu`, `user`, `os`, `backend`, `quant`, `workload`, `scope`, `versions`, `sort`); `not_ranked` is empty for normal public runs and non-empty only when excluded (flagged, failed correctness, or wrong kind of work); `model`, `engine`, `gpu`, and `user` take the keys of the entity page URLs |
| `GET /api/v1/runs/ID/document` | One run in the format of `vok bench` (`vok.bench.v1`) |
| `POST /api/v1/challenge` | Issue a single-use HMAC live attestation challenge (nonce + dynamic correctness gates) |
| `POST /api/v1/runs` | Submit a run of `vok bench` as its document (requires `Authorization: Bearer t....` + live challenge proof) |
| `POST /api/v1/ingest/monitor` | Submit an attested run from an inference `/monitor` console (requires GitHub `t....` token + live challenge proof) |
| `POST /api/v1/admin/ingest` | Admin verified lab/CI batch ingestion |
| `POST /api/v1/admin/records` | Admin: publish a `vok bench` record (a new comparison must come from one run) |
| `DELETE /api/v1/admin/records/SUITE` | Admin: take a suite off the pages; its records stay in the database |
| `GET /api/v1/admin/catalog` | Admin-only live DB catalog snapshot (models, engines, hardware, runs) |
| `POST /api/v1/admin/catalog` | Admin-only declarative DB catalog upsert/removal (`vokbench sync <catalog.json>`) with zero redeploy |
| `GET /api/v1/meta` | The models, engines, workloads, and counts |
| `GET /api/v1/summary` | One row for each machine, model and engine |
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
│   ├── index.vhtml        # Four-area overview and featured LLM snapshot (/)
│   ├── llm.vhtml          # The LLM leaderboard, scaling curves, Pareto & GPU matrix (/llm)
│   ├── databases/         # Database benchmarks (/databases/{clickbench,tpch,ssb,olap,records,kv,search,pgbench})
│   ├── languages/         # Language & runtime benchmarks (/languages/{langarena,tasks})
│   ├── web/               # Web server & framework benchmarks (/web/{http,frameworks})
│   ├── compare/           # Side-by-side LLM compare (/compare) and legacy 301 redirects to area pages
│   ├── advisor.vok        # Legacy advisor route: redirects 301 to /llm
│   ├── how-we-measure.vhtml # Glossary, ranking rules, formulas, and REST API (/how-we-measure)
│   ├── methodology.vhtml  # Legacy route: redirects 301 to /how-we-measure
│   ├── (entities)/        # Entity index & detail pages (/models, /engines, /gpus, /users)
│   ├── runs/[id].vhtml    # Run detail, flagging & moderation (/runs/{id})
│   ├── submit/            # Authenticated CLI token management (/submit)
│   ├── moderate/          # Admin moderation queue & catalog sync (/moderate)
│   ├── auth/              # GitHub login, CLI device flow & /monitor token handoff
│   ├── health.vok         # Health endpoint (/health)
│   └── api/v1/            # REST API endpoints (/api/v1/*)
├── components/            # Shared VHTML UI components (BenchKit, BenchChrome, CompareView, LlmHome, RunBoards, EntityView, Conditions)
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
│   ├── answers.vok        # Memory-fit lookup, throughput vs latency, and GPU × engine matrix
│   ├── ranking.vok        # Unified LLM leaderboard ranking, neutral default pair, and comparability rules
│   ├── comparisons.vok    # The comparisons, made from the records of `vok bench`
│   ├── records.vok        # The records of `vok bench` that an admin publishes
│   ├── seed.vok           # Compile-time loader applying data/engines.json + data/catalog.json via applyCatalog
│   ├── store.vok          # Bootstrap, JSON/JSONL import, slot-key upsert, outlier flagging, moderation
│   ├── ingest.vok         # Shared transactional attested submission & telemetry validation helper
│   ├── input.vok          # Query filter parsing & typed input validators
│   ├── api_util.vok       # Runtime registry, per-client throttling & cache invalidation
│   ├── format.vok         # Web formatting helpers & URL builders
│   ├── theme.vok          # Design tokens & leaderboard CSS theme layer
│   └── server.vok         # VokApp Pages.appOn composition root, CORS/throttling, OAuth & hosted entrypoint
├── tests/                 # The site, a run sent by `vok bench` itself, and real Chrome CDP browser E2E tests
└── docs/                  # Self-hosting guide
```

## Testing

```sh
vok check main.vok tests/server.test.vok tests/submit.test.vok tests/browser_e2e.vok
vok test tests/server.test.vok tests/submit.test.vok
VOK_BROWSER=/usr/bin/google-chrome vok run tests/browser_e2e.vok
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
