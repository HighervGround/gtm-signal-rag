# Territory Brief Sample

Trimmed sample (recorded from a run against the 3-document corpus; next-step text matches the templates in `app/gtm.py`) of what `GET /territory-brief` returns for the three ingested documents. Each row in the live response also carries a citation (town, state, meeting date, page, source URL, chunk id) and a stage-specific AE next step.

| Town | Stage | Signal | Date | AE next step |
|---|---|---|---|---|
| St. Cloud, FL | Advisory (pre-RFP) | ERP advisory agreement up to $206,000 (GFOA consulting) | 2024-12-12 | Engage finance/IT director before requirements lock |
| Columbus, GA | Live RFP | Enterprise Resource Planning (ERP) System, RFP No. 27-0008 | 2026-08-25 | Ask winner timeline, identify module gaps, demo gaps |
| Garden City, GA | Vendor agreement | Tyler Technologies agreement for financial/revenue management | 2025-02-03 | Land contract, expand to Tyler modules, clarify displacement timing |

Suwanee and Duluth are not ingested yet (Georgia Procurement Registry returned HTML/access denied), so they do not appear in the brief and questions about them refuse honestly.
