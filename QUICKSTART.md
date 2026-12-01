# SHERLOC Pipeline — Quickstart

Two paths are documented below. **Path A** verifies your install with no external data. **Path B** runs the same server against an existing PHASE database (Loupe-derived or PDS-derived).

---

## Prerequisites

- Python 3.12+
- `git`, `npm` (to build the web UI; the source tree has no built frontend, and without one the server answers API requests but serves no UI)
- `sqlite3` (CLI useful for database inspection but not required at runtime)

```bash
git clone https://github.com/archaeon-ai/sherloc-pipeline.git
cd sherloc-pipeline
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .[dev]

# Build the web UI into src/sherloc_pipeline/web/frontend/dist/
(cd src/sherloc_pipeline/web/frontend && npm ci && npm run build)
```

---

## Path A — Smoke test (no instrument data)

Verifies the install. Runs the test suite, initializes an empty schema, and starts the API server. The UI loads but shows no scans.

```bash
# Run unit + integration tests, skipping the slow golden baseline
pytest -m "not slow"

# Initialize an empty database at ./phase.db
PHASE_DATABASE_PATH=./phase.db alembic upgrade head

# Start the API server (binds to 127.0.0.1:8000 by default)
SHERLOC_AUTH_MODE=dev SHERLOC_DB=./phase.db ./scripts/serve.sh
```

Then point a browser at `http://127.0.0.1:8000`. The Scan Browser will be empty; Processing Workbench, ACI Viewer, and PDS Browser will load with no data. Estimated time: ~5 minutes.

Hit `/api/health` to confirm liveness:

```bash
curl -fsS http://127.0.0.1:8000/api/health
```

---

## Path B — Run against an existing PHASE database

If you already have a `phase.db` (Loupe-derived) or `phase_pds.db` (PDS-derived):

```bash
# Make sure the schema is at the current migration head. Data commands
# (ingest, process-new, pds-ingest) refuse a database that is missing or not at
# head and never migrate it themselves; db-stats opens it read-only.
PHASE_DATABASE_PATH=/path/to/your/phase.db alembic upgrade head

# Start the server pointing at your DB
SHERLOC_AUTH_MODE=dev SHERLOC_DB=/path/to/your/phase.db ./scripts/serve.sh
```

The UI will load with your scans visible.

A public fixture database is **not** included in the initial release; the server requires either an existing PHASE database or a PDS ingestion run to produce one (see `docs/guides/PDS_INGESTION_GUIDE.md`).

---

## Production deployment

For deployments behind Cloudflare Access (or another reverse proxy that performs JWT-based authentication), see `SECURITY.md`. The required environment variables are:

| Variable | Purpose |
|----------|---------|
| `SHERLOC_DB` | Absolute or relative path to the PHASE SQLite database |
| `SHERLOC_CORS_ALLOWED_ORIGINS` | Comma-separated list of origins allowed for browser cross-origin requests; empty by default (no cross-origin requests) |
| `SHERLOC_CF_TEAM_DOMAIN` | Cloudflare Access team domain, e.g. `your-team.cloudflareaccess.com` (required unless `SHERLOC_AUTH_MODE=dev`) |
| `SHERLOC_CF_AUDIENCE` | Cloudflare Access app AUD tag (required unless `SHERLOC_AUTH_MODE=dev`) |
| `SHERLOC_AUTH_MODE` | `cf-access` when unset, except that `scripts/serve.sh` sets `dev` when it is unset. `dev` bypasses authentication: use it only on your own machine. Deployments set `auth0` or `cf-access` explicitly, and the container's startup check refuses `dev` when `PHASE_TIER` is set. |

The server binds to `127.0.0.1` by default and is intended to run behind a reverse proxy in production. Direct exposure on a public interface without an auth proxy is unsupported.
