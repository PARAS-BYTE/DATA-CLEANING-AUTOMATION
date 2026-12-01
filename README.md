# CleanSheet

CleanSheet is a reviewed CSV cleaning workbench for a university practical. It preserves uploaded cell strings, profiles the data, proposes safe local operations, previews their exact impact, then applies the approved sequence and exports a cleaned CSV and audit files. The main workflow works without a Groq key. AI-assisted planning is optional.

## Scope and architecture

The root `app.py` is the Streamlit entry point for a single-service deployment. It provides upload, schema editing, plan review, preview, apply, issue exploration, and downloads. The React and FastAPI interface remains available for a two-service deployment. Both interfaces reuse the Python CSV parser, rule models, LangGraph planner, and deterministic executor in `backend/cleansheet/`. The Python `csv` module imports strings without automatic type conversion.

```text
backend/
  cleansheet/
    api.py          HTTP endpoints and review binding
    engine.py       import, profile, validate, execute, export
    models.py       strict Pydantic request models
    planning.py     LangGraph local and optional AI planner
  benchmark.py      reproducible demo comparison
  main.py           ASGI entry point
  requirements.txt
  .env.example
frontend/
  src/main.jsx      React workflow
  src/style.css     responsive styling
  package.json
  .env.example
data/
  student_records.csv
  expected.csv
  expected_issues.json
tests/               Pytest checks
app.py               deployable Streamlit entry point
```

```mermaid
flowchart LR
  Upload --> Profile --> Schema --> Plan --> Review --> Preview --> Apply --> Verify --> Export
  Plan --> Local[Local rules]
  Plan --> Optional[Groq when configured]
  Local --> Review
  Optional --> Review
  Preview --> Executor[Deterministic executor]
  Apply --> Executor
```

## Streamlit Community Cloud deployment

This is the shortest route to a public app URL. The repository must contain the latest commit on GitHub. From [Streamlit Community Cloud](https://share.streamlit.io), sign in with GitHub and choose **Create app**. Select `PARAS-BYTE/DATA-CLEANING-AUTOMATION`, branch `main`, and set the main file path to `app.py`. Streamlit installs the root `requirements.txt` and starts the app. Open the resulting `*.streamlit.app` URL. Upload `data/student_records.csv` from your computer to run the demo without a Groq key.

For optional AI planning, open the app's **Settings → Secrets** in Streamlit Community Cloud and add:

```toml
GROQ_API_KEY = "your_key_from_groq"
GROQ_MODEL = "llama-3.3-70b-versatile"
```

Replace the example value in Streamlit settings. The key is read on the server through `st.secrets`, and the rule-based workflow works without it. If your Groq account uses another model, set `GROQ_MODEL` accordingly. Community Cloud apps can sleep when idle, so the first load may take longer.

To run the same entry point locally:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows PowerShell, replace the first two commands with `py -m venv .venv` and `.\.venv\Scripts\Activate.ps1`. The local Streamlit URL is normally `http://localhost:8501`.

## Requirements and local setup

Install Python 3.11 or newer, Node.js 20 or newer, and npm. Run these commands from a fresh checkout. Use two terminals for the two services.

macOS or Linux, terminal one:

```sh
git clone https://github.com/PARAS-BYTE/DATA-CLEANING-AUTOMATION.git
cd DATA-CLEANING-AUTOMATION
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r backend/requirements.txt
cd backend
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

macOS or Linux, terminal two:

```sh
cd DATA-CLEANING-AUTOMATION/frontend
npm ci
npm run dev
```

Windows PowerShell, terminal one:

```powershell
git clone https://github.com/PARAS-BYTE/DATA-CLEANING-AUTOMATION.git
cd DATA-CLEANING-AUTOMATION
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements.txt
cd backend
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Windows PowerShell, terminal two:

```powershell
cd DATA-CLEANING-AUTOMATION\frontend
npm ci
npm run dev
```

Open **http://localhost:5173** for the app and **http://localhost:8000/docs** for API documentation. If PowerShell blocks activation, use `Set-ExecutionPolicy -Scope Process RemoteSigned` in that terminal. Use another free port if either default is occupied, and set `VITE_API_URL` and `FRONTEND_ORIGIN` to match.

### Configuration

`backend/.env.example` lists `GROQ_API_KEY`, `GROQ_MODEL`, `FRONTEND_ORIGIN`, `MAX_UPLOAD_BYTES`, `MAX_ROWS`, and `MAX_COLUMNS`. Python does not load this file automatically. Export variables before starting the backend. For example, use `export GROQ_API_KEY=...` on macOS/Linux or `$env:GROQ_API_KEY='...'` in PowerShell. Set `GROQ_MODEL` to the Groq model available to your account. The key stays on the server. Do not commit real keys. `frontend/.env.example` lists `VITE_API_URL`, whose default is `http://localhost:8000`. Vite loads a copied `frontend/.env` when needed. CORS admits only the configured frontend origin.

## Practical demo

1. Start both services and upload `data/student_records.csv`.
2. Leave the delimiter as comma and click **Profile CSV**. The file has 6 data rows and a protected leading-zero `student_id` value of `00163`.
3. Review the Student Records rules. The preset sets the mark range to 0–100 and uses `%d/%m/%Y` for dates. These are explicit demo business rules and can be edited for other datasets.
4. Leave **Rule based** selected and generate a plan. Review trim, placeholder conversion, category mapping, and keep-first exact deduplication. You can deselect suggestions or add an operation.
5. Click **Preview selected changes**. The duplicate at source record 5 is removed, ` CSE ` and `cse` become `CSE`, ` Cara ` becomes `Cara`, and `?` becomes blank. Review each operation count and samples.
6. Click **Apply approved plan**. Download the cleaned CSV, JSON audit, and unresolved issues CSV. Compare the cleaned CSV with `data/expected.csv`. The literal `NA` and `00163` stay as strings. The mark `112`, conflicting `00164` key, and backward date order remain flagged for human review. With the explicit preset, `03/04/2026` means 3 April. Without an explicit date format, date values are flagged as ambiguous.

## CSV import, rules, and exports

UTF-8 and UTF-8 BOM are supported. Choose comma, semicolon, or tab before profiling. Quoted delimiters and multiline fields use Python CSV parsing. All cells are imported as strings. Literal `NA`, long numbers, phone numbers, dates, and leading zeros are preserved. A valid header-only CSV has zero rows. Wholly blank records are skipped. The `record` reference is the one-based *logical CSV record*, with the header as record 1. It does not mean physical line number when a quoted field spans lines.

The backend rejects non-`.csv` filenames, unsupported encoding, malformed or ragged records, empty or duplicate headers, and files above the configured byte, row, or column limits. Defaults are 5 MiB, 10,000 data rows, and 100 columns. The preview shows five rows. Each issue and operation shows at most five examples, while counts are computed from all accepted rows. Audit and unresolved CSV exports retain full issue references.

Per-column rules allow text, identifier, number, date, and category types. Required values, unique keys, regular expression patterns, category allowlists, numeric ranges, date formats, placeholders, date order, and optional IQR checks are supported. Inferred types and parse success counts are advisory. Repeated keys show whether rows are identical or conflicting. IQR needs at least four valid numeric values and a positive IQR. Otherwise it produces no outlier finding. Invalid dates and numeric strings remain visible. A date format should be selected before normalizing ambiguous dates.

Operations run in the reviewed order. `trim` removes edge whitespace. `case` selects upper, lower, or title case. `placeholder` converts only explicitly configured exact strings to blank. `fill` uses a constant or the median of currently valid numeric values, and rejects median when none exist. `number` accepts explicit decimal and grouping separators and changes only strings matching the selected format. `date` parses an explicit input format and outputs `YYYY-MM-DD`. `category_map` uses exact approved mappings to allowed categories. `deduplicate` keeps the first exact row after earlier operations. Protected identifiers cannot be edited. The operation editor sends its choices through the same backend validator as generated plans.

A blank plan is valid. Preview changes a copy of the original rows. Apply reimports the same file, checks its SHA-256 fingerprint, schema, parse settings, ordered operations, and a server-signed preview token, then runs the same executor. Changing the file or any reviewed input requires a new preview. Row reconciliation and retained protected IDs are checked. Repeating an identical application yields the same output. CSV export preserves values for round trips through the selected delimiter, quoting, and multiline fields. CSV files opened in spreadsheet software may interpret cells beginning with formula characters. The export preserves original data and does not escape such formulas.

## API

Every POST endpoint accepts `multipart/form-data` with a `file` part. `settings` and `review` are JSON strings in form fields. Responses are JSON. `Review` has `fingerprint`, `settings` (`delimiter`), `schema` (`columns` and optional `date_orders`), ordered `operations`, `plan_source`, and, for Apply, `preview_token`. An operation has a strict `name`, optional `column`, compatible parameters, and optional `reason`. Unsupported names, columns, parameters, or protected edits are rejected.

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Application and docs paths |
| `GET /api/health` | Readiness and `ai_configured` boolean |
| `POST /api/profile` | Parse, fingerprint, preset schema, metrics, bounded rows |
| `POST /api/plan` | Local or AI-assisted plan, with fallback source and reason |
| `POST /api/preview` | Simulate operations, impact counts, bounded samples, preview token |
| `POST /api/apply` | Verify review and return CSV, full audit, unresolved CSV |
| `POST /api/clean` | Legacy convenience endpoint that applies local rules without review |

`422` means invalid CSV, schema, operation, or request shape. `409` means the file changed or preview is missing or stale. `500` indicates an internal reconciliation failure. The normal reviewed workflow uses the five `/api` endpoints above `/api/clean`.

Example for a shell, from the repository root:

```sh
curl -s -F 'file=@data/student_records.csv' -F 'settings={"delimiter":","}' http://localhost:8000/api/profile > profile.json
```

Use the response `fingerprint` and `schema` in the next request. For example, `review.json` should contain the response fingerprint, the profile settings and schema, and an empty operations list:

```json
{"fingerprint":"PROFILE_SHA256_HERE","settings":{"delimiter":","},"schema":{"columns":{},"date_orders":[]},"operations":[],"plan_source":"rules"}
```

Then call the remaining endpoints with `-F 'file=@data/student_records.csv' -F "review=$(cat review.json)"` on macOS/Linux, adding `-F 'mode=rules'` for `/api/plan`. Replace the operations in `review.json` with selected plan operations, call `/api/preview`, then add its `preview_token` before `/api/apply`. The React UI performs this exchange automatically.

## AI mode and privacy

When AI assisted planning is selected, LangGraph first produces a valid local plan, then optionally asks Groq for another plan. Groq receives column names and stable positions, configured type constraints, missing and distinct counts, and issue categories and counts. Filenames, raw rows, and raw cell values are excluded. Groq supplies candidate operations and reasons. FastAPI validates the JSON against the operation allowlist, and the local executor calculates the actual impact. Missing credentials, timeout, provider error, and invalid responses return the local plan with `source: fallback` and a message. This deployment has no live Groq verification. Tests cover the missing-key fallback.

## Verification and benchmark

From the repository root, with the Python environment active:

```sh
python -m pytest -q tests
python backend/benchmark.py
npm ci --prefix frontend
npm run build --prefix frontend
```

The local run on 1 December 2026 passed **9 Pytest tests**, the frontend production build, and the rule-based benchmark. The benchmark matched `data/expected.csv`, retained source records 2, 3, 4, 6, and 7, reported zero missed or unintended changes, flagged all listed unresolved issues, and produced the same result on a repeat run. Runtime varies by machine. AI benchmark numbers are not claimed without a live key.

## Troubleshooting and current limits

- If the UI reports a network error, check that FastAPI runs on port 8000, `VITE_API_URL` points to it, and `FRONTEND_ORIGIN` names the exact UI origin.
- If a port is occupied, pick another free port and update both frontend URL and backend CORS origin as needed.
- If import fails, check `.csv` extension, UTF-8 encoding, chosen delimiter, unique nonempty headers, and limits.
- If startup fails with a missing module, reactivate the Python environment and install `backend/requirements.txt`. Run `npm ci` again for frontend dependencies.
- If Groq is unavailable, use Rule based mode or check the server's `GROQ_API_KEY` and `GROQ_MODEL`. The key is not entered into the browser.
- If Apply says the preview is stale, preview again after the latest schema, operation, parse, or file change.

Both interfaces present schema and operation controls. The local plan deliberately avoids guessing business rules such as a valid score range or source date convention. It does not automatically resolve out-of-range marks or conflicting identifiers. The Streamlit and React interfaces share the parser, planner, and executor, while the FastAPI preview token applies only to API clients.

For a viva demonstration, show the profile and preserved `00163`, select the preset, inspect the local plan, compare per-operation impact in Preview, then Apply and open all three downloads. Explain that Groq only proposes operations, while the deterministic executor performs and verifies every approved change.
