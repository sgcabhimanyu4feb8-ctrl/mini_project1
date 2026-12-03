# HeartShield architecture

```text
Next.js / TypeScript / Tailwind / Recharts / Lucide / Framer Motion
                         │ REST / JSON / multipart CSV
                         ▼
FastAPI + Pydantic ─ Dataset workspace and experiment API
                         │
                         ▼
Pandas ingestion → sklearn preprocessing pipelines → base models
                                                   → OOF stack
                                                   → calibration
                                                   → evaluation / explanation
```

The frontend is independently deployable to Vercel. The FastAPI service is independently deployable to Render. `NEXT_PUBLIC_API_BASE_URL` configures the frontend API endpoint and `HEARTSHIELD_CORS_ORIGINS` configures backend CORS.

The current backend stores the active CSV in process memory and saves fitted bundles and experiment summaries under `backend/artifacts`. The data must be uploaded again after a process restart. This single-workspace implementation is intended for local academic demonstration; it does not isolate multiple users.
