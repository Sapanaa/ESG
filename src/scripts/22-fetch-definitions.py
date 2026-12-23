"""22 - Fetch indicator definitions (source notes) from the public World Bank Indicators API.

The Sovereign ESG workbook has no definitions (data/processed/indicator_catalog.* has an empty `definition` column), so the
"What does X measure?" questions cannot be answered from it. This script asks the public API
(https://api.worldbank.org/v2/indicator/<code>?format=json) for each catalog indicator and records what it returns.
Only indicator codes are sent. Codes the API does not know (for example the GOV_WGI_* codes) are listed with an empty
definition and a reason: nothing is invented and nothing is copied from elsewhere. Definitions come from the World Bank, are
stored with the API URL and fetch time, and are NOT yet wired into the pipeline (doing so changes the evidence and needs a rerun).
Output: data/processed/indicator_definitions.csv  (code, definition, source_name, source_org, url, status, fetched_at_utc)
Run: uv run python src/scripts/22-fetch-definitions.py
"""
import time
from datetime import datetime, timezone

import pandas as pd
import requests

from esg_gpt import config

catalog = pd.read_parquet(config.PROCESSED / "indicator_catalog.parquet")
code_col = "indicator_code" if "indicator_code" in catalog.columns else catalog.columns[0]
codes = catalog[code_col].tolist()
now = datetime.now(timezone.utc).isoformat(timespec="seconds")
sess = requests.Session()
sess.headers["User-Agent"] = "esg-thesis-metadata-fetch"
rows = []
for i, code in enumerate(codes, 1):
    url = f"https://api.worldbank.org/v2/indicator/{code}?format=json"
    rec = dict(code=code, definition="", source_name="", source_org="", url=url, status="", fetched_at_utc=now)
    try:
        r = sess.get(url, timeout=30)
        data = r.json() if r.ok else None
        if isinstance(data, list) and len(data) > 1 and data[1]:
            d = data[1][0]
            rec.update(definition=(d.get("sourceNote") or "").strip(), source_name=(d.get("source") or {}).get("value", ""),
                       source_org=(d.get("sourceOrganization") or "").strip(),
                       status="ok" if (d.get("sourceNote") or "").strip() else "no_definition_in_api")
        else:
            rec["status"] = "not_in_api"
    except Exception as e:  # recorded, not hidden
        rec["status"] = f"error: {type(e).__name__}"
    rows.append(rec)
    if i % 25 == 0:
        print(i, "/", len(codes), flush=True)
    time.sleep(0.2)

out = pd.DataFrame(rows)
out.to_csv(config.PROCESSED / "indicator_definitions.csv", index=False)
print(out.status.value_counts().to_string())
print("not covered:", out[out.status != "ok"].code.head(40).tolist())
