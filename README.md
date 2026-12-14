<div align="center">

# Compliance Officer &mdash; AI-Powered Regulatory Intelligence

**Turn privacy policies into evidence-linked GDPR assessments that reviewers can inspect.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-61DAFB?logo=react&logoColor=17212B)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)
![Vector retrieval](https://img.shields.io/badge/Vector%20retrieval-Pinecone-334155)
![LLM routing](https://img.shields.io/badge/LLM%20routing-Groq%20%7C%20Gemini%20%7C%20NVIDIA-475569)

[Architecture](#architecture) · [Quick start](#quick-start) · [API](#api) · [Testing](#testing) · [Benchmark](#benchmark) · [Security](#security-and-document-isolation)

</div>

## Contents

| Build and run | Design and evaluation |
| --- | --- |
| [Quick start](#quick-start) ? [Docker](#docker) | [Problem and scope](#problem-and-scope) |
| [Configuration](#configuration) | [Architecture](#architecture) |
| [API](#api) | [Technology stack](#technology-stack) |
| [Repository layout](#repository-layout) | [Benchmark](#benchmark) |
| [Testing](#testing) | [Limitations and roadmap](#limitations-and-roadmap) |

## Problem and scope

Privacy policies mix declarations, operational claims, and omissions. Reviewers need to see which passages support each finding, where the policy is silent, and which parts of an assessment were never processed. Compliance Officer indexes policy documents, retrieves evidence for GDPR obligations, and produces assessments with citation provenance, coverage, and review flags.

The React dashboard supports uploads, progress tracking, retry, report export, and a regulatory library. The backend supports GDPR assessment. HIPAA and RBI appear in the library as unavailable for assessment. Scores are provisional AI output and require expert interpretation before use in a compliance decision.

<details>
<summary>Dashboard preview</summary>

![Compliance Officer dashboard with synthetic assessments](docs/dashboard.png)

Captured locally with synthetic benchmark fixtures. The screenshot shows an earlier dashboard build.

</details>

## Architecture

```mermaid
flowchart LR
    U([Reviewer]) --> UI[React workspace] --> API[FastAPI]
    subgraph Indexing["Document indexing"]
        L[Extract and clean] --> C[Chunk and attach document ID]
        C --> E[Google embeddings] --> P[(Pinecone)]
    end
    subgraph Assessment["GDPR assessment"]
        O[Job orchestrator] --> W[Parallel group workers]
        K[(GDPR knowledge base)] --> O
        W --> R[Document-filtered retrieval]
        R --> Q[Query embedding or cache]
        Q -->|Vector and document filter| P
        P -->|Matching chunks| R
        R --> M[LLM provider pool]
        M --> V[Structured verdict validator]
        V --> J[(Job checkpoints)]
        V --> G[JSON, Markdown and PDF]
    end
    API -->|Upload| L
    P -->|Indexed document ID| O
    API -->|Existing document ID| O
    G --> API
    classDef interface fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e
    classDef process fill:#ede9fe,stroke:#6d28d9,color:#312e81
    classDef store fill:#dcfce7,stroke:#15803d,color:#14532d
    class U,UI,API interface
    class L,C,E,O,W,R,Q,M,V,G process
    class P,K,J store
```

### Document to report

1. Submit one supported document or reuse an existing indexed document ID.
2. Extract text, preserve available source metadata, normalize text, and split it into chunks. PDFs use local text extraction first. Textless pages can use configured Gemini vision within the page limit.
3. Embed chunks and index them in Pinecone. Scope every policy query to the selected document.
4. Load GDPR requirements for the requested article range and schedule requirement groups across workers.
5. Retrieve evidence, request structured verdicts, and validate each obligation independently. Track technical failures separately from legal outcomes.
6. Write group and article checkpoints and publish report artifacts. Incomplete jobs retain available findings and report coverage.

### Provider routing and failover

```mermaid
flowchart LR
    A[Group or batch] --> B{Job and provider budget}
    B -->|Slot available| P[Provider pool]
    B -->|Exhausted| X[Technical failure]
    P --> G[Groq]
    P --> E[Gemini]
    P --> N[NVIDIA NIM]
    G & E & N --> R{Response}
    R -->|Usable| V[Validate obligations]
    R -->|Retryable| F[Cooldown or alternate provider]
    F --> B
    classDef interface fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e
    classDef process fill:#ede9fe,stroke:#6d28d9,color:#312e81
    classDef store fill:#dcfce7,stroke:#15803d,color:#14532d
    class A,G,E,N interface
    class B,P,R,F process
    class X,V store
```

The pool balances configured providers, applies provider-specific concurrency and token limits, and records sanitized attempt outcomes. Optional batching sends up to three groups per call. In capped jobs, initial assessments take priority over retries and high-risk findings are flagged for human review without spending an independent LLM call.

### Obligation assessment

```mermaid
flowchart LR
    A[Requirement and applicability conditions] --> B[Retrieve scoped evidence]
    B --> C[Judge proposes verdict and evidence roles]
    C --> D{Structured proof passes?}
    D -->|Yes| E[Store provisional verdict]
    D -->|No, budget remains| F[Retry unresolved obligations]
    F --> C
    D -->|No, attempts exhausted| G[Record technical failure]
    classDef interface fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e
    classDef process fill:#ede9fe,stroke:#6d28d9,color:#312e81
    classDef store fill:#dcfce7,stroke:#15803d,color:#14532d
    class A interface
    class B,C,D,F process
    class E,G store
```

### Evidence and citation validation

```mermaid
flowchart LR
    A[Retrieved policy chunks] --> B[Exact spans and stable IDs]
    B --> C[Model selects evidence IDs and roles]
    C --> D[Check IDs, document, schema and required roles]
    D --> E[Reconstruct exact quotes and offsets]
    E --> F[Reviewer checks relevance and semantic support]
    classDef interface fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e
    classDef process fill:#ede9fe,stroke:#6d28d9,color:#312e81
    classDef store fill:#dcfce7,stroke:#15803d,color:#14532d
    class A interface
    class B,C,D process
    class E,F store
```

The validator can establish that a quoted span came from the selected document. Semantic support requires separate review. A missing record or explanation generally warrants an insufficient-evidence finding. A technical error means the system could not complete validation and carries no legal conclusion.

### Checkpoint and resume

```mermaid
flowchart LR
    A[Retry an eligible job] --> B[Load prior job checkpoints]
    B --> C{Compatible document, rules and settings?}
    C -->|Yes| D[Reuse completed groups]
    C -->|Yes, partial| E[Revalidate retained obligations]
    C -->|No| F[Assess selected groups]
    D & E --> G[Assess outstanding obligations]
    F & G --> H[Write checkpoints atomically]
    classDef interface fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e
    classDef process fill:#ede9fe,stroke:#6d28d9,color:#312e81
    classDef store fill:#dcfce7,stroke:#15803d,color:#14532d
    class A interface
    class B,C,E,F,G process
    class D,H store
```

## Technology stack

| Layer | Components |
| --- | --- |
| Dashboard | React, TypeScript, Vite, Tailwind CSS, Recharts |
| API and background jobs | FastAPI, Uvicorn, Pydantic settings, Python thread pools |
| Ingestion | pypdfium2, python-docx, python-pptx, pandas, openpyxl, LangChain splitters |
| Evidence | Google embeddings, Pinecone, GDPR knowledge base |
| Inference | Groq, Google Gemini, NVIDIA NIM over HTTP |
| Reports | JSON, Markdown, ReportLab PDF |
| Tests | pytest, FastAPI TestClient, Node test runner |
| Alternate interface | Streamlit |

## Repository layout

```text
app/
  api/             HTTP routes and workspace data
  compliance/      GDPR requirements, retrieval, judge and validation
  core/            Settings, logging and atomic writes
  ingestion/       File extraction, normalization and chunking
  integrations/    Embeddings, Pinecone and LLM provider pool
  jobs/            Job lifecycle, scheduling and resume
  reports/         Structured reports and PDF export
  resources/       Bundled regulatory reference data
frontend/          React workspace and optional Streamlit interface
scripts/           CLI analysis, diagnostics and maintenance
tests/             Offline unit and integration suites
```

## Quick start

Use Python 3.10+ and Node.js 22 with npm. The following commands use PowerShell.

```powershell
git clone https://github.com/vaibhav200-4/compliance_officer.git
cd compliance_officer
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
if (-not (Test-Path -LiteralPath .env)) { Copy-Item .env.example .env }
npm --prefix frontend ci
```

Configure a Pinecone index whose dimension matches the embedding configuration. Set the Google embedding key and at least one LLM provider for live assessment. Health, library, and offline tests do not require paid calls.

Start FastAPI from the repository root.

```powershell
.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Start the React dashboard in a second terminal.

```powershell
npm --prefix frontend run dev -- --host 127.0.0.1
```

Open [the dashboard](http://127.0.0.1:5173) or [interactive API documentation](http://127.0.0.1:8000/docs). Vite proxies relative API requests to port 8000. For a local production build, run `npm --prefix frontend run build` followed by `npm --prefix frontend run preview -- --host 127.0.0.1`.

On Linux or macOS, use `.venv/bin/python` and `cp .env.example .env`. PowerShell users can also launch the backend with `run_backend.ps1`.

<details>
<summary>Optional Streamlit interface</summary>

Run `.venv/Scripts/python.exe -m streamlit run frontend/app.py` while FastAPI is running. The Streamlit interface reads `BACKEND_URL` and defaults to port 8000. The existing `run.py` launches FastAPI and Streamlit together.

</details>

## Docker

Use Docker with Compose v2.24 or later. From the repository root:

```powershell
if (-not (Test-Path -LiteralPath .env)) { Copy-Item .env.example .env }
docker compose config --quiet
docker compose up --build --wait
```

The dashboard is available at
[localhost:8080](http://localhost:8080) and the API documentation at [localhost:8000/docs](http://localhost:8000/docs).
Both ports bind to loopback by default. The React build is served by Nginx, which also forwards
`/api/` to FastAPI. Compose accepts an optional root `.env` for backend runtime settings. Credentials
are only needed for live assessments. Neither image copies that file. [Compose environment file reference](https://docs.docker.com/compose/how-tos/environment-variables/set-environment-variables/)

The `runtime` named volume persists uploads, query caches, checkpoints, and reports. The `logs`
volume persists backend logs. Compose sets their container paths independently of the source-tree
settings. `docker compose down` stops the services and retains both volumes. The volumes may
contain policy text and should be treated as private.

```powershell
docker compose ps
curl.exe http://127.0.0.1:8080/api/health
docker compose down
```

## Configuration

Backend settings load from the repository-root `.env`. The example contains empty credential fields.

| Variable | Purpose |
| --- | --- |
| `GOOGLE_API_KEY`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSION` | Google embeddings and index dimensionality |
| `PINECONE_API_KEY`, `PINECONE_INDEX_NAME` | Policy vector index. The application uses the `company-policy` namespace. |
| `LLM_PROVIDER` | Blank or `auto` uses configured providers; select `groq`, `gemini`, or `nvidia` to use one |
| `GROQ_API_KEY` / `GROQ_API_KEYS`, `GROQ_MODEL` | Groq credential or comma-separated keys and model |
| `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_VISION_MODEL` | Gemini judge and optional PDF vision model |
| `NVIDIA_NIM_API_KEYS`, `NVIDIA_NIM_MODEL`, `NVIDIA_NIM_BASE_URL` | NVIDIA keys, model and compatible endpoint |
| `LLM_JOB_REQUEST_LIMIT`, `LLM_MAX_RETRIES`, `LLM_REQUEST_TIMEOUT` | Optional hard cap, attempts per request flow and HTTP timeout |
| `LLM_PROVIDER_LIMITS`, `LLM_SLOT_WAIT_SECONDS`, `MAX_CONCURRENT_LLM_REQUESTS` | Provider quotas and global request concurrency |
| `ANALYSIS_WORKERS`, `RAG_BATCH_SIZE`, `RAG_QUERY_CACHE`, `RAG_RECHECK_HIGH_RISK` | Worker, batching, embedding cache and review settings |
| `CHUNK_SIZE`, `CHUNK_OVERLAP`, `MAX_UPLOAD_BYTES`, `PDF_VISION_MAX_PAGES` | Input and extraction limits |
| `RUNTIME_DIR`, `LOG_DIR` | Local runtime data and log locations |
| `COMPLIANCE_ENV_FILE` | Optional Compose backend environment file override, defaulting to `.env` |
| `COMPLIANCE_API_PORT`, `COMPLIANCE_WEB_PORT` | Docker Compose host ports, defaulting to 8000 and 8080 |
| `COMPLIANCE_BACKEND_URL` | Override the Vite proxy target from the frontend environment |

## API

| Method and path | Purpose |
| --- | --- |
| `GET /api/health` | Application liveness |
| `POST /api/analyze` | Queue a multipart upload or reuse a `document_id` |
| `GET /api/analyze/{job_id}/status` | Progress, coverage and artifact readiness |
| `GET /api/analyze/{job_id}/result` | Structured result with available findings |
| `GET /api/analyze/{job_id}/download` | PDF when ready; `/report` is an alias |
| `POST /api/analyze/{job_id}/retry` | Queue a retry for an eligible failed or incomplete job |
| `GET /api/assessments`, `GET /api/system` | Workspace history and configuration summary |
| `GET /api/regulations`, `GET /api/regulations/gdpr` | Supported regulations and GDPR article library |

Supported uploads include PDF, DOCX, PPTX, CSV, XLSX, TXT, and Markdown. An actual assessment can use external provider quota. These examples specify a bounded article range.

```powershell
curl.exe http://127.0.0.1:8000/api/health
curl.exe -X POST http://127.0.0.1:8000/api/analyze -F "file=@synthetic-policy.txt" -F "start_article=6" -F "end_article=8"
curl.exe http://127.0.0.1:8000/api/analyze/JOB_ID/status
curl.exe http://127.0.0.1:8000/api/analyze/JOB_ID/result
curl.exe -o assessment.pdf http://127.0.0.1:8000/api/analyze/JOB_ID/download
```

Replace `JOB_ID` with the returned value. To reuse an indexed policy, supply its ID with `-F "document_id=DOCUMENT_ID"` in place of the upload. Markdown and JSON files are stored in the job's runtime directory.

## Testing

```powershell
.venv/Scripts/python.exe -m pytest tests -q
node frontend/tests/polling.test.mjs
npm --prefix frontend run build
```

These suites exercise the API lifecycle, document isolation, provider budgets, checkpoint recovery, structured verdicts, reporting, and frontend polling with offline fixtures. Scripts under `scripts/diagnostics/` are separate and may call external services.

## Benchmark

The latest authorized live benchmark used a synthetic Nexora policy and GDPR Articles 6–8.

| Metric | Observed |
| --- | ---: |
| LLM requests / reported tokens | 9 / 22,571 |
| Structurally validated groups | 5/9 |
| Structurally validated obligations | 11/17 |
| Exact citation occurrences | 27/27 |
| Substantive conclusions confirmed as written | 0/7 |
| Recall@5, vector / experimental hybrid | 68.8% / 79.5% |
| Labeled obligations with retrieved evidence, vector / hybrid | 10/10 / 10/10 |

Hybrid remains experimental because it did not increase obligation-level coverage on this dataset. The latest prompt and validation safeguards were tested offline after the live run. The benchmark measures one document and one narrow article range.

## Security and document isolation

- Policy retrieval uses the selected document ID and verifies returned evidence provenance. This protects retrieval scope within a job.
- The API is designed for trusted local use. It has no built-in authentication or tenant access controls. Restrict access to the app, job artifacts, and underlying vector namespace.
- Embeddings and assessment requests can send policy text to configured external services. Obtain the appropriate authorization before processing sensitive documents.
- Keep credentials, uploads, logs, virtual environments, and generated reports outside version control. Review staged files before publishing.

## Limitations and roadmap

- **Semantic verification.** Exact text and consistent evidence roles cannot prove that the policy entails the model's conclusion. Prioritize independently reviewed evidence-to-verdict evaluation.
- **Coverage and uncertainty.** Missing evidence, technical errors, and genuine non-applicability have distinct meanings. Provisional scores apply to score-eligible observations and must be read with coverage.
- **Retrieval evaluation.** Expand the labeled corpus before changing the default vector retrieval strategy.
- **Operational hardening.** Authentication, tenant authorization, and retention controls remain future work.
