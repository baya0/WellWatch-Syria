"""What partners actually receive: a ranked list, a Google Earth file and field cards."""

from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd

REASONS = {
    "en": {
        "drought_share": "groundwater irrigation stays high in drought years",
        "summer_share": "irrigated in summer, far from flowing water",
        "persistence": "irrigated almost every season",
        "drought_gain": "irrigation grows when the rain fails",
    },
    "ar": {
        "drought_share": "الري من المياه الجوفية يبقى مرتفعاً في سنوات الجفاف",
        "summer_share": "ري صيفي بعيد عن المياه الجارية",
        "persistence": "الأرض مروية في أغلب المواسم",
        "drought_gain": "الري يزداد عندما يقل المطر",
    },
}
PRIORITY_AR = {"High": "عالية", "Medium": "متوسطة", "Low": "منخفضة"}
FIELD_QUESTIONS_AR = (
    "هل توجد آبار عاملة في هذه المنطقة؟ كم عددها تقريباً؟",
    "هل انخفض مستوى الماء في الآبار خلال السنوات الأخيرة؟",
    "هل تعمل المضخات بالطاقة الشمسية؟",
    "هل جفّت آبار أو تم تعميقها مؤخراً؟",
)

LIST_COLUMNS = [
    "rank",
    "cell_id",
    "district",
    "priority",
    "lat",
    "lon",
    "reason_1",
    "reason_2",
    "drought_share",
    "summer_share",
    "persistence",
    "possible_well_failure",
    "failure_basis",
    "source_to_check",
    "confidence",
    "maps_link",
]


def partner_list(ranked: pd.DataFrame, lang: str = "en") -> pd.DataFrame:
    """The ranked cells in plain words, ready for Excel."""
    out = ranked.reset_index(drop=True).copy()
    out.insert(0, "rank", out.index + 1)
    out["district"] = out["district"].fillna("") if "district" in out else ""
    for col in ("reason_1", "reason_2"):
        out[col] = out[col].map(REASONS[lang])
    for col in ("drought_share", "summer_share", "persistence"):
        out[col] = out[col].round(2)
    out["lat"], out["lon"] = out["lat"].round(5), out["lon"].round(5)
    out["maps_link"] = [
        f"https://www.google.com/maps?q={lat:.5f},{lon:.5f}" for lat, lon in zip(out.lat, out.lon, strict=True)
    ]
    return out[LIST_COLUMNS]


def write_list(ranked: pd.DataFrame, folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    table = partner_list(ranked)
    csv_path, xlsx_path = folder / "hotspots.csv", folder / "hotspots.xlsx"
    table.to_csv(csv_path, index=False)
    table.to_excel(xlsx_path, index=False, sheet_name="places to check")
    return [csv_path, xlsx_path]


def write_kml(ranked: pd.DataFrame, path: Path) -> Path:
    import simplekml

    kml = simplekml.Kml(name="WellWatch: places to check")
    colours = {"High": simplekml.Color.red, "Medium": simplekml.Color.orange}
    for r in partner_list(ranked[ranked["priority"] != "Low"]).itertuples():
        point = kml.newpoint(name=f"#{r.rank} {r.priority}", coords=[(r.lon, r.lat)])
        point.description = f"{r.reason_1}; {r.reason_2}. Model confidence {r.confidence:.0f}%."
        point.style.iconstyle.color = colours[r.priority]
    path.parent.mkdir(parents=True, exist_ok=True)
    kml.save(str(path))
    return path


def field_cards(ranked: pd.DataFrame, path: Path, top: int = 20) -> Path:
    """One printable Arabic card per top cell, for local partners. Print to PDF from a browser."""
    cards = []
    for r in partner_list(ranked.head(top), lang="ar").itertuples():
        questions = "".join(f"<li>{escape(q)}</li>" for q in FIELD_QUESTIONS_AR)
        warning = "<p class='flag'>انخفاض حاد في الري: قد تكون آبار قد جفّت</p>" if r.possible_well_failure else ""
        cards.append(
            f"""<section class="card">
  <h2>المنطقة رقم {r.rank}{" · " + escape(r.district) if r.district else ""}</h2>
  <p><b>الأولوية:</b> {PRIORITY_AR[r.priority]} &nbsp;·&nbsp; <b>ثقة النموذج:</b> {r.confidence:.0f}%</p>
  <p><b>لماذا:</b> {escape(r.reason_1)}؛ {escape(r.reason_2)}</p>
  {warning}
  <p><b>الموقع:</b> <a href="{r.maps_link}" dir="ltr">{r.lat:.4f}, {r.lon:.4f}</a></p>
  <p><b>أسئلة للتحقق الميداني:</b></p><ul>{questions}</ul>
  <p class="note">هذه البطاقة تحدد منطقة للتحقق، وليست قياساً لمستوى المياه الجوفية.</p>
</section>"""
        )
    html = f"""<!doctype html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8"><title>WellWatch — بطاقات ميدانية</title>
<style>
  body {{ font-family: "Noto Naskh Arabic", "Segoe UI", Tahoma, sans-serif; margin: 24px; color: #1b2430; }}
  .card {{ border: 1px solid #b9c2cc; border-radius: 6px; padding: 16px 20px; margin-bottom: 24px; break-after: page; }}
  h2 {{ margin: 0 0 8px; color: #0b4f6c; }}
  .flag {{ color: #a61b1b; font-weight: bold; }}
  .note {{ color: #5b6672; font-size: 0.9em; }}
</style></head>
<body>
{"".join(cards)}
</body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path
