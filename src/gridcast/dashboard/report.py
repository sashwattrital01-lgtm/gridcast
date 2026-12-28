"""Run-bound PDF summary generation."""

from __future__ import annotations

from datetime import UTC, datetime
from io import BytesIO
from typing import Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def build_forecast_pdf(result: dict[str, Any], source_acknowledgment: str) -> bytes:
    """Build a concise PDF from one API forecast response and its source citation."""
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(letter),
        rightMargin=0.45 * inch,
        leftMargin=0.45 * inch,
        topMargin=0.42 * inch,
        bottomMargin=0.48 * inch,
        title=f"GridCast forecast {result['run_id']}",
        author="GridCast",
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="GridCastMeta",
            parent=styles["BodyText"],
            fontSize=8,
            leading=11,
            textColor=colors.HexColor("#475569"),
            alignment=TA_LEFT,
        )
    )
    story = [
        Paragraph("GridCast · PJM load outlook", styles["Title"]),
        Paragraph(
            f"Run {escape(result['run_id'])} · {escape(result['normalized_inputs']['origin_utc'])} "
            f"UTC origin · {len(result['forecast'])} forecast steps · "
            f"Model {escape(result['model_version'])}",
            styles["GridCastMeta"],
        ),
        Spacer(1, 0.16 * inch),
    ]
    peak = result["peak_summary"]
    peak_text = (
        f"Peak estimate: {peak.get('peak_forecast_mw', 0):,.0f} MW at "
        f"{escape(str(peak.get('peak_target_utc', 'not available')))}"
    )
    story.append(Paragraph(peak_text, styles["Heading2"]))
    story.append(
        Paragraph(
            f"Load shift {result['normalized_inputs']['shock_pct']:+.1f}% · "
            f"Scenario peak {peak['peak_scenario_mw']:,.0f} MW. "
            "The load shift represents a user assumption.",
            styles["GridCastMeta"],
        )
    )
    if peak.get("peak_threshold_mw") is not None:
        story.append(
            Paragraph(
                f"Hours at or above {peak['peak_threshold_mw']:,.0f} MW · "
                f"Base {peak['baseline_threshold_exceedance_hours']} · "
                f"Scenario {peak['threshold_exceedance_hours']}",
                styles["GridCastMeta"],
            )
        )
    if result["excluded_steps"]:
        story.append(
            Paragraph(
                f"{len(result['excluded_steps'])} steps excluded due to missing inputs.",
                styles["GridCastMeta"],
            )
        )
    story.append(Spacer(1, 0.12 * inch))

    data = [
        [
            "UTC target",
            "Forecast MW",
            "80% range MW",
            "90% range MW",
            "24 h baseline MW",
            "Scenario MW",
        ]
    ]
    for point in result["forecast"]:
        data.append(
            [
                point["target_utc"].replace("+00:00", "Z"),
                f"{point['forecast_mw']:,.0f}",
                f"{point['lower_80_mw']:,.0f}–{point['upper_80_mw']:,.0f}",
                f"{point['lower_90_mw']:,.0f}–{point['upper_90_mw']:,.0f}",
                f"{point['seasonal_naive_24h_mw']:,.0f}",
                f"{point['scenario_forecast_mw']:,.0f}",
            ]
        )
    table = Table(
        data,
        repeatRows=1,
        colWidths=[1.55 * inch, 1.15 * inch, 1.3 * inch, 1.3 * inch, 1.55 * inch, 1.2 * inch],
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("LEADING", (0, 0), (-1, -1), 9),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    story.extend(
        [
            table,
            Spacer(1, 0.12 * inch),
            Paragraph(
                "Uncertainty ranges are empirical residual intervals. Their realized 2024 "
                "test coverage fell below nominal levels. Evaluation covers hours 1 through 24.",
                styles["GridCastMeta"],
            ),
            Paragraph(escape(source_acknowledgment), styles["GridCastMeta"]),
            Paragraph(
                f"Generated {datetime.now(UTC).isoformat(timespec='minutes')}. "
                "Analytical decision support only; not for dispatch or grid-control decisions.",
                styles["GridCastMeta"],
            ),
        ]
    )
    document.build(story)
    return buffer.getvalue()
