"""The agricultural calendar every other module uses.

An agricultural year runs from October to September and carries the number of the
year it ends in: 2025 means October 2024 to September 2025. Winter crops (mostly
wheat and barley) grow from November to May, summer crops from June to September.
Almost no rain falls between June and September, which is what makes summer
greenness such a clean sign of irrigation.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from typing import Literal

MONTHS = ("oct", "nov", "dec", "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep")
WINTER_MONTHS = MONTHS[1:8]
SUMMER_MONTHS = MONTHS[8:]

SeasonKind = Literal["winter", "summer"]
KINDS: tuple[SeasonKind, ...] = ("winter", "summer")


def month_start(year: int, index: int) -> date:
    """First day of month ``index`` of agricultural year ``year`` (0 = October).

    ``index`` may be 12: the first day of the next agricultural year, which is the
    natural exclusive end date.
    """
    if not 0 <= index <= 12:
        raise ValueError(f"month index must be between 0 and 12, got {index}")
    months_since_jan = 9 + index
    return date(year - 1 + months_since_jan // 12, months_since_jan % 12 + 1, 1)


def year_span(year: int) -> tuple[date, date]:
    return month_start(year, 0), month_start(year, 12)


def rain_season(year: int) -> tuple[date, date]:
    """October to May: the months that carry almost all of the year's rain."""
    return month_start(year, 0), month_start(year, 8)


@dataclass(frozen=True, order=True)
class Season:
    year: int
    kind: SeasonKind

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"season kind must be 'winter' or 'summer', got {self.kind!r}")

    @property
    def start(self) -> date:
        return month_start(self.year, 1 if self.kind == "winter" else 8)

    @property
    def end(self) -> date:
        return month_start(self.year, 8 if self.kind == "winter" else 12)

    @property
    def name(self) -> str:
        return f"{self.kind}_{self.year}"

    def __str__(self) -> str:
        return self.name


def seasons(years: Iterable[int], kinds: Iterable[SeasonKind] = KINDS) -> list[Season]:
    kinds = tuple(kinds)
    return [Season(year, kind) for year in years for kind in kinds]
