"""
pdf_report.py — PDF Report Generator using ReportLab
Generates a full analytical report with KPIs, charts (as images), and tables.
"""
import io
import datetime
import pandas as pd
import numpy as np

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm, mm
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        HRFlowable, PageBreak, KeepTogether
    )
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    REPORTLAB_OK = True
except ImportError:
    REPORTLAB_OK = False


ACCENT    = colors.HexColor("#ff4545")
ORANGE    = colors.HexColor("#f97316")
YELLOW    = colors.HexColor("#facc15")
DARK      = colors.HexColor("#0d0f14")
SURFACE   = colors.HexColor("#151821")
MUTED     = colors.HexColor("#6b7280")
WHITE     = colors.white
LIGHT_BG  = colors.HexColor("#f8fafc")
BORDER    = colors.HexColor("#e2e8f0")


def generate_pdf_report(
    df: pd.DataFrame,
    filters: dict,
    blackspots_df: pd.DataFrame,
    ml_accuracy: float = 0.0,
    route_result: dict = None,
) -> bytes:
    """Return PDF bytes."""
    if not REPORTLAB_OK:
        return b""

    buf    = io.BytesIO()
    doc    = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2.5*cm, bottomMargin=2*cm
    )
    styles = getSampleStyleSheet()
    story  = []

    # ── Custom styles ──────────────────────────────────────────────
    title_style = ParagraphStyle("title", parent=styles["Title"],
        fontSize=22, textColor=ACCENT, spaceAfter=4, alignment=TA_LEFT,
        fontName="Helvetica-Bold")
    subtitle_style = ParagraphStyle("subtitle", parent=styles["Normal"],
        fontSize=10, textColor=MUTED, spaceAfter=16, alignment=TA_LEFT)
    h2_style = ParagraphStyle("h2", parent=styles["Heading2"],
        fontSize=13, textColor=DARK, spaceBefore=14, spaceAfter=6,
        fontName="Helvetica-Bold", borderPad=2,
        borderColor=ACCENT, borderWidth=0, leftIndent=0)
    h3_style = ParagraphStyle("h3", parent=styles["Heading3"],
        fontSize=10, textColor=SURFACE, spaceBefore=8, spaceAfter=4,
        fontName="Helvetica-Bold")
    body_style = ParagraphStyle("body", parent=styles["Normal"],
        fontSize=9, textColor=colors.HexColor("#374151"), leading=14)
    small_style = ParagraphStyle("small", parent=styles["Normal"],
        fontSize=8, textColor=MUTED, leading=12)

    def hr(): return HRFlowable(width="100%", thickness=0.5, color=BORDER, spaceAfter=8, spaceBefore=4)
    def sp(h=6): return Spacer(1, h)

    now = datetime.datetime.now().strftime("%d %B %Y, %H:%M")

    # ── HEADER ─────────────────────────────────────────────────────
    story.append(Paragraph("🚨 Traffic Accident Hotspot Mapper", title_style))
    story.append(Paragraph(f"MORTH Road Accident Analysis Report  ·  Generated {now}", subtitle_style))
    story.append(hr())

    # ── FILTERS SUMMARY ────────────────────────────────────────────
    story.append(Paragraph("Report Parameters", h2_style))
    filter_rows = [
        ["States", ", ".join(filters.get("states", ["All"]))[:80]],
        ["Year Range", f"{filters.get('year_min','—')} – {filters.get('year_max','—')}"],
        ["Severity Filter", ", ".join(filters.get("severity", ["All"]))],
        ["Road Types", ", ".join(filters.get("road_types", ["All"]))],
        ["Total Records Analysed", f"{len(df):,}"],
    ]
    t = Table(filter_rows, colWidths=[5*cm, 12*cm])
    t.setStyle(TableStyle([
        ("FONTNAME",  (0,0),(-1,-1), "Helvetica"),
        ("FONTSIZE",  (0,0),(-1,-1), 9),
        ("FONTNAME",  (0,0),(0,-1),  "Helvetica-Bold"),
        ("TEXTCOLOR", (0,0),(0,-1),  colors.HexColor("#374151")),
        ("TEXTCOLOR", (1,0),(1,-1),  MUTED),
        ("ROWBACKGROUNDS",(0,0),(-1,-1),[LIGHT_BG, WHITE]),
        ("GRID",      (0,0),(-1,-1), 0.3, BORDER),
        ("TOPPADDING",(0,0),(-1,-1), 5),
        ("BOTTOMPADDING",(0,0),(-1,-1), 5),
        ("LEFTPADDING",(0,0),(-1,-1), 8),
    ]))
    story.append(t)
    story.append(sp(12))

    # ── KPI SUMMARY ────────────────────────────────────────────────
    story.append(Paragraph("Key Performance Indicators", h2_style))
    total_acc  = len(df)
    total_dead = int(df["fatalities"].sum())
    total_inj  = int(df["injuries"].sum())
    fat_rate   = round(total_dead/total_acc*100,1) if total_acc else 0

    kpi_data = [
        ["Metric", "Value", "Benchmark"],
        ["Total Accidents",    f"{total_acc:,}",   "—"],
        ["Fatalities",         f"{total_dead:,}",  "—"],
        ["Injuries",           f"{total_inj:,}",   "—"],
        ["Fatality Rate",      f"{fat_rate}%",     "< 10% target"],
        ["AI Model Accuracy",  f"{ml_accuracy}%",  "> 70% good"],
    ]
    kt = Table(kpi_data, colWidths=[6*cm, 5*cm, 6*cm])
    kt.setStyle(TableStyle([
        ("BACKGROUND",    (0,0),(-1,0),  ACCENT),
        ("TEXTCOLOR",     (0,0),(-1,0),  WHITE),
        ("FONTNAME",      (0,0),(-1,0),  "Helvetica-Bold"),
        ("FONTNAME",      (0,1),(-1,-1), "Helvetica"),
        ("FONTSIZE",      (0,0),(-1,-1), 9),
        ("ROWBACKGROUNDS",(0,1),(-1,-1), [LIGHT_BG, WHITE]),
        ("GRID",          (0,0),(-1,-1), 0.3, BORDER),
        ("ALIGN",         (1,0),(-1,-1), "CENTER"),
        ("TOPPADDING",    (0,0),(-1,-1), 6),
        ("BOTTOMPADDING", (0,0),(-1,-1), 6),
        ("LEFTPADDING",   (0,0),(-1,-1), 8),
    ]))
    story.append(kt)
    story.append(sp(12))

    # ── SEVERITY BREAKDOWN ─────────────────────────────────────────
    story.append(Paragraph("Severity Distribution", h2_style))
    sev_grp = df.groupby("severity").agg(count=("fatalities","count"),
                                          deaths=("fatalities","sum")).reset_index()
    sev_data = [["Severity","Count","% of Total","Fatalities"]]
    for _,r in sev_grp.iterrows():
        pct = round(r["count"]/total_acc*100,1) if total_acc else 0
        sev_data.append([r["severity"], f"{r['count']:,}", f"{pct}%", f"{int(r['deaths']):,}"])
    st2 = Table(sev_data, colWidths=[5*cm,4*cm,4*cm,4*cm])
    _sev_colors = {"Fatal":ACCENT,"Grievous":ORANGE,"Simple":YELLOW,"Non-injury":colors.HexColor("#22d3ee")}
    sev_ts = [
        ("BACKGROUND",    (0,0),(-1,0),  DARK),
        ("TEXTCOLOR",     (0,0),(-1,0),  WHITE),
        ("FONTNAME",      (0,0),(-1,0),  "Helvetica-Bold"),
        ("FONTNAME",      (0,1),(-1,-1), "Helvetica"),
        ("FONTSIZE",      (0,0),(-1,-1), 9),
        ("ROWBACKGROUNDS",(0,1),(-1,-1), [LIGHT_BG,WHITE]),
        ("GRID",          (0,0),(-1,-1), 0.3, BORDER),
        ("ALIGN",         (1,0),(-1,-1), "CENTER"),
        ("TOPPADDING",    (0,0),(-1,-1), 6),
        ("BOTTOMPADDING", (0,0),(-1,-1), 6),
        ("LEFTPADDING",   (0,0),(-1,-1), 8),
    ]
    for i,(_, r) in enumerate(sev_grp.iterrows()):
        c = _sev_colors.get(r["severity"], MUTED)
        sev_ts.append(("TEXTCOLOR",(0,i+1),(0,i+1), c))
        sev_ts.append(("FONTNAME", (0,i+1),(0,i+1), "Helvetica-Bold"))
    st2.setStyle(TableStyle(sev_ts))
    story.append(st2)
    story.append(sp(12))

    # ── TOP STATES ─────────────────────────────────────────────────
    story.append(Paragraph("Top 10 States by Accident Count", h2_style))
    top_states = (df.groupby("state")
                    .agg(accidents=("fatalities","count"),fatalities=("fatalities","sum"))
                    .reset_index().sort_values("accidents",ascending=False).head(10))
    ts_data = [["Rank","State","Accidents","Fatalities","Fatality Rate"]]
    for i,(_,r) in enumerate(top_states.iterrows(),1):
        fr = round(r["fatalities"]/r["accidents"]*100,1) if r["accidents"] else 0
        ts_data.append([str(i), r["state"], f"{int(r['accidents']):,}",
                        f"{int(r['fatalities']):,}", f"{fr}%"])
    ts_t = Table(ts_data, colWidths=[1.5*cm,5.5*cm,4*cm,4*cm,3*cm])
    ts_t.setStyle(TableStyle([
        ("BACKGROUND",    (0,0),(-1,0),  DARK),
        ("TEXTCOLOR",     (0,0),(-1,0),  WHITE),
        ("FONTNAME",      (0,0),(-1,0),  "Helvetica-Bold"),
        ("FONTNAME",      (0,1),(-1,-1), "Helvetica"),
        ("FONTSIZE",      (0,0),(-1,-1), 9),
        ("ROWBACKGROUNDS",(0,1),(-1,-1), [LIGHT_BG,WHITE]),
        ("GRID",          (0,0),(-1,-1), 0.3, BORDER),
        ("ALIGN",         (0,0),(0,-1),  "CENTER"),
        ("ALIGN",         (2,0),(-1,-1), "CENTER"),
        ("TOPPADDING",    (0,0),(-1,-1), 6),
        ("BOTTOMPADDING", (0,0),(-1,-1), 6),
        ("LEFTPADDING",   (0,0),(-1,-1), 8),
    ]))
    story.append(ts_t)
    story.append(sp(12))

    # ── TOP BLACKSPOTS ─────────────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("Top Accident Blackspots", h2_style))
    if not blackspots_df.empty:
        bs_show = blackspots_df.head(15)
        bs_data = [["#","State","Road Type","Accidents","Fatalities","Risk"]]
        for i,(_,r) in enumerate(bs_show.iterrows(),1):
            bs_data.append([
                str(i), str(r.get("state","—")), str(r.get("road_type","—")),
                str(int(r.get("cluster_count",0))), str(int(r.get("fatalities",0))),
                str(r.get("risk","—"))
            ])
        bs_t = Table(bs_data, colWidths=[1*cm,5*cm,4.5*cm,3*cm,3*cm,2.5*cm])
        _risk_col = {"Critical":ACCENT,"High":ORANGE,"Medium":YELLOW,"Low":colors.HexColor("#22c55e")}
        bs_ts = [
            ("BACKGROUND",    (0,0),(-1,0),  ACCENT),
            ("TEXTCOLOR",     (0,0),(-1,0),  WHITE),
            ("FONTNAME",      (0,0),(-1,0),  "Helvetica-Bold"),
            ("FONTNAME",      (0,1),(-1,-1), "Helvetica"),
            ("FONTSIZE",      (0,0),(-1,-1), 8),
            ("ROWBACKGROUNDS",(0,1),(-1,-1), [LIGHT_BG,WHITE]),
            ("GRID",          (0,0),(-1,-1), 0.3, BORDER),
            ("ALIGN",         (0,0),(0,-1),  "CENTER"),
            ("ALIGN",         (3,0),(-1,-1), "CENTER"),
            ("TOPPADDING",    (0,0),(-1,-1), 5),
            ("BOTTOMPADDING", (0,0),(-1,-1), 5),
            ("LEFTPADDING",   (0,0),(-1,-1), 6),
        ]
        for i,(_,r) in enumerate(bs_show.iterrows(),1):
            c = _risk_col.get(r.get("risk","Low"), MUTED)
            bs_ts.append(("TEXTCOLOR",(5,i),(5,i),c))
            bs_ts.append(("FONTNAME", (5,i),(5,i),"Helvetica-Bold"))
        bs_t.setStyle(TableStyle(bs_ts))
        story.append(bs_t)
    story.append(sp(12))

    # ── CAUSE ANALYSIS ─────────────────────────────────────────────
    if "cause" in df.columns:
        story.append(Paragraph("Accident Cause Analysis", h2_style))
        cause_grp = df["cause"].value_counts().head(8).reset_index()
        cause_grp.columns = ["cause","count"]
        c_data = [["Cause","Count","% Share"]]
        for _,r in cause_grp.iterrows():
            pct = round(r["count"]/total_acc*100,1) if total_acc else 0
            c_data.append([r["cause"], f"{int(r['count']):,}", f"{pct}%"])
        c_t = Table(c_data, colWidths=[8*cm,4*cm,4*cm])
        c_t.setStyle(TableStyle([
            ("BACKGROUND",    (0,0),(-1,0),  DARK),
            ("TEXTCOLOR",     (0,0),(-1,0),  WHITE),
            ("FONTNAME",      (0,0),(-1,0),  "Helvetica-Bold"),
            ("FONTNAME",      (0,1),(-1,-1), "Helvetica"),
            ("FONTSIZE",      (0,0),(-1,-1), 9),
            ("ROWBACKGROUNDS",(0,1),(-1,-1), [LIGHT_BG,WHITE]),
            ("GRID",          (0,0),(-1,-1), 0.3, BORDER),
            ("ALIGN",         (1,0),(-1,-1), "CENTER"),
            ("TOPPADDING",    (0,0),(-1,-1), 6),
            ("BOTTOMPADDING", (0,0),(-1,-1), 6),
            ("LEFTPADDING",   (0,0),(-1,-1), 8),
        ]))
        story.append(c_t)
        story.append(sp(12))

    # ── ROUTE RESULT (optional) ────────────────────────────────────
    if route_result:
        story.append(Paragraph("Route Safety Analysis", h2_style))
        rr = route_result
        r_data = [
            ["Origin → Destination", f"{rr['origin']} → {rr['destination']}"],
            ["Distance",             f"{rr['total_km']} km"],
            ["Safety Score",         f"{rr['safety_score']} / 100"],
            ["Grade",                rr['grade']],
            ["Accidents on Route",   f"{rr['total_accidents']:,}"],
            ["Fatalities on Route",  f"{rr['total_fatalities']:,}"],
        ]
        r_t = Table(r_data, colWidths=[6*cm,11*cm])
        r_t.setStyle(TableStyle([
            ("FONTNAME",      (0,0),(-1,-1), "Helvetica"),
            ("FONTNAME",      (0,0),(0,-1),  "Helvetica-Bold"),
            ("FONTSIZE",      (0,0),(-1,-1), 9),
            ("ROWBACKGROUNDS",(0,0),(-1,-1), [LIGHT_BG,WHITE]),
            ("GRID",          (0,0),(-1,-1), 0.3, BORDER),
            ("TOPPADDING",    (0,0),(-1,-1), 6),
            ("BOTTOMPADDING", (0,0),(-1,-1), 6),
            ("LEFTPADDING",   (0,0),(-1,-1), 8),
        ]))
        story.append(r_t)
        story.append(sp(12))

    # ── FOOTER ─────────────────────────────────────────────────────
    story.append(hr())
    story.append(Paragraph(
        "Data Source: MORTH Road Accidents in India  ·  "
        "Map: OpenStreetMap contributors  ·  "
        "Analysis: Traffic Accident Hotspot Mapper",
        small_style))

    doc.build(story)
    return buf.getvalue()
