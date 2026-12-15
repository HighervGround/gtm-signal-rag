# Territory Brief Sample Output

This document shows a live output from the `/territory-brief` endpoint. The endpoint returns the latest signal per town with citations and rule-based next steps.

## Endpoint

```bash
curl http://localhost:8000/territory-brief
```

## Sample Response

```json
[
  {
    "town": "Columbus",
    "state": "GA",
    "latest_signal": "regularly scheduled Council meetings for the month of November 2026.",
    "tags": [
      "erp_rfp",
      "council_minutes"
    ],
    "meeting_date": "2026-08-25",
    "citation": {
      "town": "Columbus",
      "state": "GA",
      "meeting_date": "2026-08-25",
      "page": 16,
      "source_url": "https://mccmeetingspublic.blob.core.usgovcloudapi.net/columga-meet-71aa648697644fc1874e0e2f82011a2b/ITEM-Attachment-001-359c85834ad942dd8613b9357e6fb7a2.pdf",
      "chunk_id": 28,
      "similarity": 1.0
    },
    "next_step": "Follow up on developments in Columbus, GA"
  },
  {
    "town": "Garden City",
    "state": "GA",
    "latest_signal": "CITY COUNCIL MINUTES – FEBRUARY 3, 2025 1 M I N U T E S City Council Meeting Monday, February 3,2025 – 6:00 p.",
    "tags": [
      "council_vote",
      "incumbent_tyler",
      "budget_approved"
    ],
    "meeting_date": "2025-02-03",
    "citation": {
      "town": "Garden City",
      "state": "GA",
      "meeting_date": "2025-02-03",
      "page": 1,
      "source_url": "https://www.gardencity-ga.gov/files/assets/city/v/1/council/documents/council-meetings/archives/minutes/city-council-minutes-2325.pdf",
      "chunk_id": 1,
      "similarity": 1.0
    },
    "next_step": "Follow up on developments in Garden City, GA"
  },
  {
    "town": "St. Cloud",
    "state": "FL",
    "latest_signal": "a motion to approve Ordinance No.",
    "tags": [
      "erp_advisory",
      "council_vote",
      "early_signal"
    ],
    "meeting_date": "2024-12-12",
    "citation": {
      "town": "St. Cloud",
      "state": "FL",
      "meeting_date": "2024-12-12",
      "page": 18,
      "source_url": "https://stcloudfl.gov/DocumentCenter/View/37022/12-12-24-Minutes-ADA",
      "chunk_id": 64,
      "similarity": 1.0
    },
    "next_step": "Follow up on developments in St. Cloud, FL"
  }
]
```

## Key Fields

- **town, state**: Territory identifier
- **latest_signal**: Extractive snippet from most recent council document
- **tags**: Signal classification (erp_rfp, council_vote, etc.)
- **meeting_date**: Date of council meeting
- **citation**: Full source reference with page number and URL
- **next_step**: Rule-based AE action recommendation
