import re
from datetime import datetime
from pathlib import Path

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import (
        HRFlowable,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False


def generate_pdf_report(
    pdf_path,
    title,
    start_time,
    end_time,
    events=None,
    video_path=None,
    sections=None,
):
    pdf_path = Path(pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    events = events or []
    sections = sections or []

    if not HAS_REPORTLAB:
        # Fallback to text file if ReportLab is missing
        txt_path = pdf_path.with_suffix(".txt")
        lines = [title, f"Period: {start_time} - {end_time}", f"Events recorded: {len(events)}"]
        if video_path:
            lines.append(f"Event Video: {video_path}")
        if events:
            lines.extend(["", "Event timeline:"])
            for ev in events:
                lines.append(f"- {ev.get('timestamp', '')} {ev.get('description', '')}")
        txt_path.write_text("\n".join(lines), encoding="utf-8")
        return txt_path

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )

    styles = getSampleStyleSheet()

    header_style = ParagraphStyle(
        "PDFHeader",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        textColor=colors.HexColor("#0d1522"),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "PDFSubHeader",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        textColor=colors.HexColor("#556677"),
        spaceAfter=10,
    )
    meta_label_style = ParagraphStyle(
        "MetaLabel",
        fontName="Helvetica-Bold",
        fontSize=9,
        textColor=colors.HexColor("#24344d"),
    )
    meta_val_style = ParagraphStyle(
        "MetaVal",
        fontName="Helvetica",
        fontSize=9,
        textColor=colors.HexColor("#111827"),
    )
    table_header_style = ParagraphStyle(
        "TableHeader",
        fontName="Helvetica-Bold",
        fontSize=9,
        textColor=colors.white,
    )
    cell_style = ParagraphStyle(
        "TableCell",
        fontName="Helvetica",
        fontSize=8,
        textColor=colors.HexColor("#1f2937"),
        leading=11,
    )
    cell_bold_style = ParagraphStyle(
        "TableCellBold",
        fontName="Helvetica-Bold",
        fontSize=8,
        textColor=colors.HexColor("#111827"),
        leading=11,
    )

    story = []

    # Brand Title
    story.append(
        Paragraph(
            "VISION CCTV AI MONITOR",
            ParagraphStyle(
                "Brand",
                fontName="Helvetica-Bold",
                fontSize=10,
                textColor=colors.HexColor("#3b82f6"),
            ),
        )
    )
    story.append(Spacer(1, 2))
    story.append(Paragraph(title, header_style))
    story.append(
        Paragraph(
            f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            sub_style,
        )
    )
    story.append(
        HRFlowable(
            width="100%",
            thickness=1.5,
            color=colors.HexColor("#3b82f6"),
            spaceAfter=12,
        )
    )

    # Metadata Table
    period_str = f"{start_time}  to  {end_time}"
    video_name = Path(video_path).name if video_path else "None (No video clip)"
    meta_data = [
        [
            Paragraph("Monitoring Period:", meta_label_style),
            Paragraph(period_str, meta_val_style),
        ],
        [
            Paragraph("Events Logged:", meta_label_style),
            Paragraph(str(len(events)), meta_val_style),
        ],
        [
            Paragraph("Associated Video:", meta_label_style),
            Paragraph(video_name, meta_val_style),
        ],
    ]
    meta_table = Table(meta_data, colWidths=[130, 410])
    meta_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
            ("PADDING", (0, 0), (-1, -1), 6),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
        ])
    )
    story.append(meta_table)
    story.append(Spacer(1, 14))

    # Event Timeline Table
    story.append(
        Paragraph(
            "EVENT TIMELINE & SECURITY ALERTS",
            ParagraphStyle(
                "SecHeader",
                fontName="Helvetica-Bold",
                fontSize=11,
                textColor=colors.HexColor("#0d1522"),
                spaceAfter=8,
            ),
        )
    )

    if events:
        table_rows = [
            [
                Paragraph("Timestamp", table_header_style),
                Paragraph("Event Category", table_header_style),
                Paragraph("Description & Details", table_header_style),
            ]
        ]
        for ev in events:
            ts = ev.get("timestamp", "")
            desc = ev.get("description", "")
            cat_name = "SYSTEM EVENT"
            desc_lower = desc.lower()

            if "accident" in desc_lower:
                cat_name = "CRITICAL ACCIDENT"
            elif "illegal parking" in desc_lower or "park" in desc_lower:
                cat_name = "ILLEGAL PARKING"
            elif "zone" in desc_lower or "unauthorized" in desc_lower or "restricted" in desc_lower:
                cat_name = "ZONE INTRUSION"
            elif "group" in desc_lower:
                cat_name = "GROUP GATHERING"
            elif "motion" in desc_lower:
                cat_name = "MOTION DETECTED"

            table_rows.append([
                Paragraph(ts, cell_style),
                Paragraph(cat_name, cell_bold_style),
                Paragraph(desc, cell_style),
            ])

        event_table = Table(table_rows, colWidths=[110, 130, 300])
        event_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0d1522")),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("PADDING", (0, 0), (-1, -1), 5),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e2e8f0")),
            ])
        )
        story.append(event_table)
    elif sections:
        for idx, sec_text in enumerate(sections, 1):
            story.append(
                Paragraph(
                    f"Interval Section #{idx}",
                    ParagraphStyle(
                        "SecSub",
                        fontName="Helvetica-Bold",
                        fontSize=9,
                        textColor=colors.HexColor("#3b82f6"),
                    ),
                )
            )
            clean_sec = sec_text.replace("\n", "<br/>")
            story.append(Paragraph(clean_sec, cell_style))
            story.append(Spacer(1, 6))
    else:
        story.append(
            Paragraph(
                "No motion or alert events were recorded during this monitoring interval.",
                cell_style,
            )
        )

    doc.build(story)
    return pdf_path


def convert_text_summary_to_pdf(txt_path):
    txt_path = Path(txt_path)
    if not txt_path.exists():
        return None

    pdf_path = txt_path.with_suffix(".pdf")
    content = txt_path.read_text(encoding="utf-8")
    lines = [line.strip() for line in content.splitlines() if line.strip()]

    title = "CCTV Security Summary Report"
    start_time = "Unknown"
    end_time = "Unknown"
    video_path = None
    events = []

    for line in lines:
        if line.startswith("Period:"):
            parts = line.replace("Period:", "").strip().split(" - ")
            if len(parts) == 2:
                start_time, end_time = parts[0].strip(), parts[1].strip()
        elif line.startswith("Event video:") or line.startswith("Event Video:"):
            v_val = line.split(":", 1)[1].strip()
            if v_val and "none" not in v_val.lower():
                video_path = v_val
        elif line.startswith("- "):
            ev_text = line.lstrip("- ").strip()
            # Match timestamp prefix if present (e.g., 2026-12-28 09:47:37)
            match = re.match(r"^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\s+(.*)$", ev_text)
            if match:
                events.append({"timestamp": match.group(1), "description": match.group(2)})
            else:
                events.append({"timestamp": "", "description": ev_text})

    return generate_pdf_report(
        pdf_path=pdf_path,
        title=title,
        start_time=start_time,
        end_time=end_time,
        events=events,
        video_path=video_path,
        sections=[content] if not events else None,
    )
