"""Retrieval documents built from the indicator catalogue.

A document is what a retriever sees for one indicator. The baseline uses ONLY information that is in
the official data: name (which includes the unit), ESG pillar and group, unit, definition if available.
No hand-written aliases are included; if aliases are ever added they must be a separate, versioned file
and the effect must be measured (ablation), not assumed.
"""
from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel

from esg_gpt import config


class IndicatorDoc(BaseModel):
    code: str
    name: str
    pillar: str | None
    group: str | None
    unit: str | None
    definition: str | None
    in_framework: bool

    def text(self, include_meta: bool = True) -> str:
        parts = [self.name]
        if include_meta:
            parts += [p for p in (self.group, self.pillar, self.unit, self.definition) if p]
        return " . ".join(parts)


def load_documents(corpus: Literal["core", "full"] = "core") -> list[IndicatorDoc]:
    """core = the 78 official ESG Framework indicators; full = all 195 portal indicators."""
    cat = pd.read_parquet(config.INDICATOR_CATALOG)
    if corpus == "core":
        cat = cat[cat.in_framework]
    elif corpus != "full":
        raise ValueError("corpus must be 'core' or 'full'")
    nz = lambda v: None if pd.isna(v) else str(v)  # noqa: E731
    return [IndicatorDoc(code=r.indicator_code, name=r.indicator_name, pillar=nz(r.esg_pillar),
                         group=nz(r.esg_group), unit=nz(r.unit), definition=nz(r.definition),
                         in_framework=bool(r.in_framework))
            for r in cat.sort_values("indicator_code").itertuples()]
