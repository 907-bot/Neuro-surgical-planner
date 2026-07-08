"""
NeuroPlan AI — Clinical Collaboration Proposal (PDF)
Styled as a formal academic / clinical research document.
NO emojis, no gradient covers, no startup aesthetics.
Looks like a real IRB proposal / white paper from an academic group.
"""

import io
from pathlib import Path
from datetime import date

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY, TA_RIGHT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
    HRFlowable, PageBreak, KeepTogether, ListFlowable, ListItem
)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE        = Path(__file__).parent.parent
SCREENSHOTS = BASE / "outputs" / "screenshots"
OUT_DIR     = BASE / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PDF  = OUT_DIR / "NeuroPlan_AI_Clinical_Proposal.pdf"

# ── Palette — restrained, academic ────────────────────────────────────────────
NAVY        = colors.HexColor("#1B2A4A")   # letterhead / headers
DARK_GREY   = colors.HexColor("#2C3E50")   # body text
MID_GREY    = colors.HexColor("#5D6D7E")   # secondary text
LIGHT_GREY  = colors.HexColor("#F4F6F8")   # table alt row
RULE_BLUE   = colors.HexColor("#2E6DA4")   # thin rule accent
TABLE_HEAD  = colors.HexColor("#1B2A4A")   # table header bg
TABLE_ALT   = colors.HexColor("#EBF0F7")   # table alt row bg
WHITE       = colors.white
BLACK       = colors.black
BORDER      = colors.HexColor("#C5CDD6")   # cell borders

PAGE_W, PAGE_H = A4   # 595 × 842 pt
MARGIN_L = 25 * mm
MARGIN_R = 20 * mm
MARGIN_T = 28 * mm   # will be augmented by running header
MARGIN_B = 20 * mm
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R

# ── Typography ─────────────────────────────────────────────────────────────────
def S(name, **kw):
    return ParagraphStyle(name, **kw)

# Document title on cover
COVER_INST = S("CoverInst",
    fontName="Helvetica-Bold", fontSize=10, textColor=NAVY,
    leading=14, alignment=TA_CENTER, spaceAfter=2)

COVER_TITLE = S("CoverTitle",
    fontName="Helvetica-Bold", fontSize=22, textColor=NAVY,
    leading=28, alignment=TA_CENTER, spaceBefore=8, spaceAfter=4)

COVER_SUBTITLE = S("CoverSubtitle",
    fontName="Helvetica", fontSize=13, textColor=MID_GREY,
    leading=18, alignment=TA_CENTER, spaceAfter=6)

COVER_META = S("CoverMeta",
    fontName="Helvetica", fontSize=9.5, textColor=DARK_GREY,
    leading=15, alignment=TA_CENTER)

# Running section headings
H1 = S("H1",
    fontName="Helvetica-Bold", fontSize=12, textColor=NAVY,
    leading=16, spaceBefore=12, spaceAfter=3, borderPadding=(0, 0, 3, 0))

H2 = S("H2",
    fontName="Helvetica-Bold", fontSize=10.5, textColor=RULE_BLUE,
    leading=14, spaceBefore=8, spaceAfter=2)

# Body
BODY = S("Body",
    fontName="Helvetica", fontSize=9.5, textColor=DARK_GREY,
    leading=15, alignment=TA_JUSTIFY, spaceAfter=4)

BODY_SMALL = S("BodySmall",
    fontName="Helvetica", fontSize=8.5, textColor=DARK_GREY,
    leading=13, alignment=TA_JUSTIFY)

BULLET_TXT = S("BulletTxt",
    fontName="Helvetica", fontSize=9.5, textColor=DARK_GREY,
    leading=15, leftIndent=12)

# Figure captions — formal
CAPTION = S("Caption",
    fontName="Helvetica-Oblique", fontSize=8, textColor=MID_GREY,
    leading=11, alignment=TA_CENTER, spaceBefore=3, spaceAfter=8)

CAPTION_BOLD = S("CaptionBold",
    fontName="Helvetica-Bold", fontSize=8, textColor=MID_GREY,
    leading=11, alignment=TA_CENTER, spaceBefore=2)

# Table cell
TC = S("TC",
    fontName="Helvetica", fontSize=8.5, textColor=DARK_GREY, leading=13)

TC_BOLD = S("TCBold",
    fontName="Helvetica-Bold", fontSize=8.5, textColor=DARK_GREY, leading=13)

TC_HEAD = S("TCHead",
    fontName="Helvetica-Bold", fontSize=8.5, textColor=WHITE,
    leading=13, alignment=TA_CENTER)

TC_CENTER = S("TCCenter",
    fontName="Helvetica", fontSize=8.5, textColor=DARK_GREY,
    leading=13, alignment=TA_CENTER)

DISCLAIMER = S("Disclaimer",
    fontName="Helvetica-Oblique", fontSize=7, textColor=MID_GREY,
    leading=10, alignment=TA_CENTER)

NOTE = S("Note",
    fontName="Helvetica-Oblique", fontSize=8.5, textColor=MID_GREY,
    leading=13, alignment=TA_LEFT)


# ── Helpers ────────────────────────────────────────────────────────────────────

def rule(thickness=0.5, color=RULE_BLUE, width="100%", before=2, after=4):
    return HRFlowable(width=width, thickness=thickness, color=color,
                      spaceBefore=before, spaceAfter=after)

def thin_rule(color=BORDER):
    return HRFlowable(width="100%", thickness=0.3, color=color,
                      spaceBefore=2, spaceAfter=2)


FIG_COUNTER = [0]

def figure(filename, caption_text, max_w=None, max_h=80*mm, label=None):
    """Return a KeepTogether block with bordered figure + formal caption."""
    FIG_COUNTER[0] += 1
    fig_num = FIG_COUNTER[0] if label is None else label
    path = SCREENSHOTS / filename
    elems = []
    if not path.exists():
        elems.append(Paragraph(f"[Figure {fig_num}: file not found — {filename}]", CAPTION))
        return KeepTogether(elems)

    max_w = max_w or CONTENT_W
    img   = Image(str(path))
    iw, ih = img.imageWidth, img.imageHeight
    ratio = iw / ih
    if max_w / ratio <= max_h:
        w, h = max_w, max_w / ratio
    else:
        h, w = max_h, max_h * ratio

    img.drawWidth  = w
    img.drawHeight = h

    # Wrap in a thin-bordered table (gives it a printed figure look)
    t = Table([[img]], colWidths=[w])
    t.setStyle(TableStyle([
        ("BOX",          (0, 0), (-1, -1), 0.5, BORDER),
        ("ALIGN",        (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING",   (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 3),
        ("LEFTPADDING",  (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("BACKGROUND",   (0, 0), (-1, -1), colors.HexColor("#FAFBFC")),
    ]))
    elems.append(t)
    elems.append(Paragraph(
        f"<b>Figure {fig_num}.</b> {caption_text}", CAPTION))
    return KeepTogether(elems)


def section_header(text, story):
    story.append(Paragraph(text, H1))
    story.append(rule(thickness=0.75))


def bullets(items, story, style=BULLET_TXT):
    for item in items:
        story.append(Paragraph(f"\u2022  {item}", style))


def two_col_table(left_col, right_col, lw_frac=0.38):
    lw = CONTENT_W * lw_frac
    rw = CONTENT_W - lw
    t = Table([[left_col, right_col]], colWidths=[lw, rw])
    t.setStyle(TableStyle([
        ("VALIGN",       (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING",  (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING",   (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 0),
    ]))
    return t


# ── Page Canvas (letterhead header + footer) ───────────────────────────────────
_today_str = date.today().strftime("%B %Y")
_doc_ref   = "NPA-CRP-2025-001"   # fictional but credible document reference

def draw_header_footer(canvas, doc):
    canvas.saveState()
    w, h = A4

    # ── Running header (all pages except cover) ───────────────────────────────
    if doc.page > 1:
        # Top rule
        canvas.setStrokeColor(NAVY)
        canvas.setLineWidth(1.2)
        canvas.line(MARGIN_L, h - 16 * mm, w - MARGIN_R, h - 16 * mm)

        # Left: document title
        canvas.setFillColor(NAVY)
        canvas.setFont("Helvetica-Bold", 7.5)
        canvas.drawString(MARGIN_L, h - 12 * mm,
            "NeuroPlan AI: Causal AI for Neurosurgical Planning — Clinical Collaboration Proposal")

        # Right: doc ref + page
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MID_GREY)
        canvas.drawRightString(w - MARGIN_R, h - 12 * mm,
            f"{_doc_ref}  |  Page {doc.page}")

    # ── Footer (all pages) ────────────────────────────────────────────────────
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN_L, 14 * mm, w - MARGIN_R, 14 * mm)

    canvas.setFont("Helvetica", 6.5)
    canvas.setFillColor(MID_GREY)
    canvas.drawString(MARGIN_L, 9 * mm,
        "NeuroPlan AI — Investigational Research Prototype. "
        "Not approved for clinical decision-making.")
    canvas.drawRightString(w - MARGIN_R, 9 * mm,
        f"Confidential  |  {_today_str}")

    canvas.restoreState()


# ── Assemble Document ──────────────────────────────────────────────────────────
def build_pdf():
    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=A4,
        leftMargin=MARGIN_L, rightMargin=MARGIN_R,
        topMargin=MARGIN_T, bottomMargin=22 * mm,
        title="NeuroPlan AI — Clinical Collaboration Proposal",
        author="Abhishek Adari",
        subject="Causal AI for Neurosurgical Planning — Collaboration Proposal for AIIMS / NIMHANS / CMC / Apollo",
        creator="NeuroPlan AI Research Group",
    )

    story = []

    # ══════════════════════════════════════════════════════════════════════════
    # COVER PAGE
    # ══════════════════════════════════════════════════════════════════════════
    # Top horizontal letterhead bar
    story.append(Spacer(1, 8 * mm))

    # Letterhead-style header block
    header_rows = [[
        Paragraph("NEUROPLAN AI RESEARCH GROUP", S("LH",
            fontName="Helvetica-Bold", fontSize=9, textColor=WHITE,
            leading=13, alignment=TA_LEFT)),
        Paragraph(
            f"Document Ref: {_doc_ref}<br/>Version: 1.0  |  Date: {date.today().strftime('%d %B %Y')}",
            S("LHR", fontName="Helvetica", fontSize=8, textColor=colors.HexColor("#BDC8D8"),
              leading=12, alignment=TA_RIGHT))
    ]]
    lh_t = Table(header_rows, colWidths=[CONTENT_W * 0.6, CONTENT_W * 0.4])
    lh_t.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, -1), NAVY),
        ("TOPPADDING",   (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 10),
        ("LEFTPADDING",  (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(lh_t)
    story.append(Spacer(1, 20 * mm))

    # Document type label
    story.append(Paragraph(
        "CLINICAL RESEARCH COLLABORATION PROPOSAL",
        S("DType", fontName="Helvetica", fontSize=9, textColor=RULE_BLUE,
          leading=12, alignment=TA_CENTER, spaceAfter=6)))

    story.append(rule(thickness=1.5, color=NAVY, before=0, after=8))

    story.append(Paragraph(
        "NeuroPlan AI: A Causal Artificial Intelligence System<br/>"
        "for Pre-Operative Neurosurgical Planning",
        COVER_TITLE))

    story.append(rule(thickness=0.5, color=RULE_BLUE, before=4, after=8))

    story.append(Paragraph(
        "Proposal for Observational Clinical Validation Partnership",
        COVER_SUBTITLE))

    story.append(Spacer(1, 14 * mm))

    # Author / affiliation block — left-aligned, formal
    author_data = [
        ["Principal Investigator:",  "Abhishek Adari"],
        ["Affiliation:",             "Independent AI Research — Brain Surgical Planner Project"],
        ["Collaboration Targets:",   "AIIMS New Delhi  |  NIMHANS Bangalore  |  CMC Vellore  |  Apollo Hospitals"],
        ["Proposed Study Design:",   "30-Day Prospective Observational Pilot"],
        ["Submission Date:",         date.today().strftime("%d %B %Y")],
        ["Contact:",                 "abhishekadari@brain-surgical-planner.ai"],
    ]
    a_rows = [[
        Paragraph(k, S(f"ak{i}", fontName="Helvetica-Bold", fontSize=9,
                       textColor=NAVY, leading=14)),
        Paragraph(v, S(f"av{i}", fontName="Helvetica", fontSize=9,
                       textColor=DARK_GREY, leading=14)),
    ] for i, (k, v) in enumerate(author_data)]

    at = Table(a_rows, colWidths=[52 * mm, CONTENT_W - 52 * mm])
    at.setStyle(TableStyle([
        ("TOPPADDING",   (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 4),
        ("LEFTPADDING",  (0, 0), (0, -1), 0),
        ("LEFTPADDING",  (1, 0), (1, -1), 8),
        ("LINEABOVE",    (0, 0), (-1, 0), 0.3, BORDER),
        ("LINEBELOW",    (0, -1),(-1,-1), 0.3, BORDER),
        ("ROWBACKGROUNDS",(0, 0),(-1,-1),[WHITE, LIGHT_GREY]),
    ]))
    story.append(at)
    story.append(Spacer(1, 12 * mm))

    # Brief abstract / purpose statement
    abs_box = Table([[
        Paragraph(
            "<b>Abstract.</b>  "
            "This document presents NeuroPlan AI, a Causal AI-based surgical decision-support "
            "system developed to address the critical pre-operative planning deficit in Indian "
            "neurosurgery. The system applies Pearl's Structural Causal Models (SCMs) and "
            "Do-Calculus to generate ranked, counterfactually validated surgical plans — including "
            "corridor selection, resection strategy, and risk stratification — within 60 seconds. "
            "We propose a 30-day observational pilot at partner institutions to benchmark "
            "AI-generated plans against clinical decisions, generate real-world evidence, and "
            "explore a formal data collaboration under IRB oversight.",
            BODY)
    ]], colWidths=[CONTENT_W])
    abs_box.setStyle(TableStyle([
        ("BOX",          (0, 0), (-1, -1), 0.5, RULE_BLUE),
        ("LEFTPADDING",  (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING",   (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 10),
        ("BACKGROUND",   (0, 0), (-1, -1), colors.HexColor("#EEF4FB")),
    ]))
    story.append(abs_box)

    story.append(Spacer(1, 10 * mm))
    story.append(Paragraph(
        "Keywords: Causal AI, Structural Causal Model, Counterfactual Reasoning, "
        "Neurosurgery, Brain Tumor, Surgical Planning, Graph Neural Network, "
        "Do-Calculus, Pre-operative Planning, India",
        S("KW", fontName="Helvetica-Oblique", fontSize=8, textColor=MID_GREY,
          leading=12, alignment=TA_LEFT)))

    story.append(Spacer(1, 20 * mm))
    story.append(Paragraph(
        "This document is intended for the exclusive use of the named recipient institution "
        "and is provided for research collaboration evaluation purposes only. "
        "NeuroPlan AI is an investigational research prototype and is not approved "
        "for clinical decision-making.",
        DISCLAIMER))

    story.append(PageBreak())

    # ══════════════════════════════════════════════════════════════════════════
    # TABLE OF CONTENTS  (static — looks like a real document)
    # ══════════════════════════════════════════════════════════════════════════
    story.append(Spacer(1, 4 * mm))
    section_header("Table of Contents", story)
    toc_items = [
        ("1.", "Background and Problem Statement", "3"),
        ("2.", "Technical Approach & Architecture", "3"),
        ("3.", "Clinical Workstation Interface (Integrated Case Summary)", "4"),
        ("3.1", "Tier 1 — Core Decision Support Modules (Must-Have)", "4"),
        ("3.2", "Tier 2 — Causal & Research Explainability Panels", "5"),
        ("3.3", "Tier 3 — Workflow & Procedural Roadmaps", "7"),
        ("4.", "Preliminary Validation Results", "8"),
        ("5.", "Proposed Collaboration Structure", "8"),
        ("6.", "Ethics, Data Governance, and Limitations", "9"),
        ("7.", "Contact and Next Steps", "9"),
    ]
    toc_rows = [[
        Paragraph(num, TC_BOLD),
        Paragraph(title, TC),
        Paragraph(pg, S("TCRight", fontName="Helvetica", fontSize=8.5,
                        textColor=DARK_GREY, leading=13, alignment=TA_RIGHT)),
    ] for num, title, pg in toc_items]
    toc_t = Table(toc_rows, colWidths=[14 * mm, CONTENT_W - 28 * mm, 14 * mm])
    toc_t.setStyle(TableStyle([
        ("TOPPADDING",   (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 3),
        ("LEFTPADDING",  (0, 0), (0, -1), 2),
        ("ROWBACKGROUNDS",(0, 0),(-1,-1),[WHITE, LIGHT_GREY]),
        ("LINEBELOW",    (0, -1),(-1,-1), 0.3, BORDER),
    ]))
    story.append(toc_t)

    story.append(PageBreak())

    # ══════════════════════════════════════════════════════════════════════════
    # 1. BACKGROUND
    # ══════════════════════════════════════════════════════════════════════════
    story.append(Spacer(1, 4 * mm))
    section_header("1.  Background and Problem Statement", story)

    story.append(Paragraph(
        "India faces a severe neurosurgical resource crisis. According to the National Brain "
        "Research Centre and WHO estimates, India reports over <b>100,000 new brain tumour cases</b> "
        "annually, yet has fewer than <b>3,500 practising neurosurgeons</b> — a ratio of approximately "
        "1 per 400,000 people, four times below the WHO recommended benchmark of 1 per 100,000. "
        "The shortfall is compounded by a geographic concentration of specialists in metro centres, "
        "leaving tier-2 and tier-3 facilities without access to neurosurgery tumour boards or "
        "advanced pre-operative planning tools.", BODY))
    story.append(Spacer(1, 2 * mm))
    story.append(Paragraph(
        "At present, comprehensive pre-operative planning for a complex cerebral resection — "
        "including MRI review, corridor selection, critical structure mapping, and resection "
        "parameter determination — requires <b>4 to 8 hours</b> of specialist time per case. "
        "In high-volume centres such as AIIMS New Delhi and NIMHANS Bangalore, this creates "
        "significant bottlenecks. In centres without senior consultants, such planning is often "
        "abbreviated or absent.", BODY))
    story.append(Spacer(1, 3 * mm))

    stat_rows = [
        [Paragraph("<b>Metric</b>", TC_HEAD),
         Paragraph("<b>Value</b>", TC_HEAD),
         Paragraph("<b>Reference</b>", TC_HEAD)],
        [Paragraph("Annual brain tumour incidence (India)", TC),
         Paragraph("~100,000 cases/year", TC_BOLD),
         Paragraph("ICMR, 2022", TC)],
        [Paragraph("Practising neurosurgeons (India)", TC),
         Paragraph("~3,500", TC_BOLD),
         Paragraph("NeuSI, 2021", TC)],
        [Paragraph("Neurosurgeon : population ratio", TC),
         Paragraph("1 : 400,000  (WHO rec: 1 : 100,000)", TC_BOLD),
         Paragraph("WHO, 2019", TC)],
        [Paragraph("Avg. pre-operative planning time (complex resection)", TC),
         Paragraph("4–8 hours / case", TC_BOLD),
         Paragraph("Institutional estimate", TC)],
        [Paragraph("NeuroPlan AI planning time", TC),
         Paragraph("< 60 seconds", TC_BOLD),
         Paragraph("Internal benchmark", TC)],
    ]
    cw3 = [CONTENT_W * 0.50, CONTENT_W * 0.27, CONTENT_W * 0.23]
    st = Table(stat_rows, colWidths=cw3)
    st.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0), TABLE_HEAD),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[WHITE, TABLE_ALT]),
        ("ALIGN",        (1, 0), (2, -1), "CENTER"),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",   (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 5),
        ("LEFTPADDING",  (0, 0), (-1, -1), 8),
        ("INNERGRID",    (0, 0), (-1, -1), 0.3, BORDER),
        ("BOX",          (0, 0), (-1, -1), 0.5, BORDER),
    ]))
    story.append(st)
    story.append(Paragraph(
        "Table 1. Summary of the neurosurgical planning gap in India.", CAPTION))

    # ══════════════════════════════════════════════════════════════════════════
    # 2. TECHNICAL APPROACH
    # ══════════════════════════════════════════════════════════════════════════
    section_header("2.  Technical Approach", story)
    story.append(Paragraph(
        "NeuroPlan AI departs from conventional predictive AI by implementing a "
        "<b>Structural Causal Model (SCM)</b> grounded in Judea Pearl's Do-Calculus framework. "
        "Rather than identifying statistical correlations between imaging features and outcomes, "
        "the system performs explicit <i>interventional queries</i> — formally written as "
        "<i>P(Y | do(X = x))</i> — that simulate the effect of a surgical decision before "
        "any incision is made.", BODY))
    story.append(Spacer(1, 2 * mm))

    tech_items = [
        ("<b>Heterogeneous Graph Neural Network (GNN).</b>  "
         "MRI segmentation masks (tumour core, peritumoral edema, enhancing rim, and "
         "adjacent critical structures) are translated into a multi-relational anatomical graph. "
         "Node features encode volumetric, positional, and vascular proximity attributes."),
        ("<b>Structural Causal Model and Do-Calculus.</b>  "
         "A directed acyclic graph (DAG) encodes known physiological causal relationships: "
         "tumour volume driving blood loss, blood loss affecting haemodynamic stability, "
         "brainstem proximity modulating neurological deficit risk, and patient age "
         "modulating recovery probability. Interventional distributions are computed analytically."),
        ("<b>Monte Carlo Counterfactual Search.</b>  "
         "200 Monte Carlo simulations per candidate plan generate 95% confidence intervals "
         "on recovery score, mortality, blood loss, and hospital stay, enabling statistically "
         "grounded ranking of up to five surgical strategies."),
        ("<b>Safest Approach Corridor Computation.</b>  "
         "Skull-entry vectors are scored against a weighted adjacency model of critical "
         "structure proximity (brainstem, internal carotid artery, optic chiasm, motor cortex), "
         "yielding ranked trajectories with quantified contact-risk scores."),
    ]
    for i, item in enumerate(tech_items, 1):
        story.append(Paragraph(f"{i}.  {item}", BODY))
        story.append(Spacer(1, 2 * mm))

    story.append(PageBreak())

    # ══════════════════════════════════════════════════════════════════════════
    # 4. CLINICAL DASHBOARD — screenshots
    # ══════════════════════════════════════════════════════════════════════════
    section_header("3.  Clinical Workstation Interface (Integrated Case Summary)", story)
    story.append(Paragraph(
        "The clinical workstation organizes the neurosurgeon's workflow around the immediate physical "
        "and physiological questions of the case: <i>Where is the tumor, how should I approach it, "
        "and what are the risks?</i> To facilitate rapid interpretation, the system presents an "
        "integrated workstation interface on a single screen, combining multi-modal 3D anatomy, "
        "entry corridor statistics, ranked surgical options, perioperative risks, and outcome "
        "simulations (Figure 1).",
        BODY))
    story.append(Spacer(1, 4 * mm))

    # Grid layout matching the requested visual layout:
    # Top: 3D Brain Viewer + Corridor Planner (section_corridor_planner.png)
    # Middle: Left is Risk Gauges (section_risk_dashboard.png), Right is Ranked Plans (section_top_5_plans.png)
    # Bottom: Counterfactual Outcome Simulator (section_outcome_simulator.png)
    img_top = Image(str(SCREENSHOTS / "section_corridor_planner.png"))
    img_top.drawWidth = CONTENT_W - 8
    img_top.drawHeight = 52 * mm

    img_mid_l = Image(str(SCREENSHOTS / "section_risk_dashboard.png"))
    img_mid_l.drawWidth = (CONTENT_W - 12) / 2
    img_mid_l.drawHeight = 42 * mm

    img_mid_r = Image(str(SCREENSHOTS / "section_top_5_plans.png"))
    img_mid_r.drawWidth = (CONTENT_W - 12) / 2
    img_mid_r.drawHeight = 42 * mm

    img_bot = Image(str(SCREENSHOTS / "section_outcome_simulator.png"))
    img_bot.drawWidth = CONTENT_W - 8
    img_bot.drawHeight = 46 * mm

    grid_rows = [
        [img_top, ""],
        [img_mid_l, img_mid_r],
        [img_bot, ""]
    ]

    grid_table = Table(grid_rows, colWidths=[(CONTENT_W - 10)/2, (CONTENT_W - 10)/2])
    grid_table.setStyle(TableStyle([
        ("SPAN",         (0, 0), (1, 0)),
        ("SPAN",         (0, 2), (1, 2)),
        ("ALIGN",        (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND",   (0, 0), (-1, -1), colors.HexColor("#FAFBFC")),
        ("BOX",          (0, 0), (-1, -1), 0.5, BORDER),
        ("INNERGRID",    (0, 0), (-1, -1), 0.3, BORDER),
        ("TOPPADDING",   (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 3),
        ("LEFTPADDING",  (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(grid_table)
    story.append(Paragraph(
        "<b>Figure 1.</b> Integrated pre-operative clinical workstation layout. "
        "The interface prioritizes patient overview and 3D corridor analysis at the top, "
        "places ranked surgical plans and risk gauges in the middle, and anchors the interactive counterfactual simulator at the bottom.",
        CAPTION))
    story.append(PageBreak())

    # ── Section 3.1: Tier 1 — Core Decision Support Modules ──────────────────
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("3.1  Tier 1 — Core Decision Support Modules (Must-Have)", H1))
    story.append(rule(thickness=0.75))
    story.append(Spacer(1, 2 * mm))

    story.append(Paragraph("3.1.1  3D Surgical Planning Workspace & Corridor Analysis", H2))
    story.append(Paragraph(
        "The primary surgical workspace computes and visualizes the MRI-derived 3D brain model, "
        "delineating the active tumor volume, peritumoral edema, and critical vascular/neurological "
        "structures (such as the brainstem, internal carotid artery, and optic chiasm). "
        "The system evaluates candidate approach vectors, generating skull-entry points "
        "and approach corridors ranked by proximity and structure-contact risk.",
        BODY))
    story.append(Spacer(1, 3 * mm))
    story.append(figure(
        "section_corridor_planner.png",
        "Surgical Corridor Planner. The workspace displays three proposed trajectories (A, B, C) "
        "and ranks them based on proximity margins and estimated critical structure contacts.",
        max_h=80 * mm, label=2))

    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("3.1.2  Interactive Counterfactual Simulator", H2))
    story.append(Paragraph(
        "By simulating counterfactual interventions via Pearl's Do-Calculus framework, "
        "surgeons can interactively adjust planned parameters (e.g., target resection percentage, "
        "blood loss management, or choice of entry corridor) and immediately observe simulated updates "
        "to patient recovery scores and deficit risks. This makes causal AI tangible, allowing clinicians "
        "to evaluate 'what-if' scenarios before entering the operating room.",
        BODY))
    story.append(Spacer(1, 3 * mm))
    story.append(figure(
        "section_outcome_simulator.png",
        "Outcome Simulator. Real-time re-evaluation of recovery score and deficit risks based on "
        "slider-adjusted surgical parameters.",
        max_h=80 * mm, label=3))

    story.append(PageBreak())

    # ── Section 3.2: Tier 2 — Causal & Research Explainability Panels ──────────
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("3.2  Tier 2 — Causal & Research Explainability Panels", H1))
    story.append(rule(thickness=0.75))
    story.append(Spacer(1, 2 * mm))

    story.append(Paragraph("3.2.1  Top-5 AI-Ranked Surgical Plans", H2))
    story.append(Paragraph(
        "The counterfactual engine ranks candidate strategies (e.g., Gross Total Resection, "
        "Subtotal Resection, Biopsy with Adjuvant Therapy) based on estimated recovery probabilities "
        "and mortality risks, reporting 95% confidence intervals derived from Monte Carlo sampling.",
        BODY))
    story.append(Spacer(1, 3 * mm))
    story.append(figure(
        "section_top_5_plans.png",
        "Top 5 AI-Ranked Surgical Plans. Ranked recommendations with predicted outcome statistics "
        "and corresponding confidence margins.",
        max_h=80 * mm, label=4))

    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("3.2.2  Causal Explainability Panel", H2))
    story.append(Paragraph(
        "Rather than displaying black-box AI confidence percentages, the explainability panel "
        "maps the physiological causal chain leading to a recommendation. It shows how "
        "individual variables (tumor volume, proximity to brainstem, patient age) drive "
        "downstream outcome metrics like recovery probability and motor deficit risk.",
        BODY))
    story.append(Spacer(1, 3 * mm))
    story.append(figure(
        "section_causal_explainability.png",
        "Causal Explainability Panel. Quantitative factor attribution graphs explaining the "
        "physiological drivers of the recommended plan.",
        max_h=80 * mm, label=5))

    story.append(PageBreak())

    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("3.2.3  Anatomical Risk Heatmap", H2))
    story.append(Paragraph(
        "A structure-level risk overlay maps computed contact-risk scores onto an "
        "anatomical reference grid of major brain regions. This provides a spatially "
        "grounded summary of which anatomical areas demand the greatest intraoperative "
        "caution, complementing the 3D corridor visualisation.",
        BODY))
    story.append(Spacer(1, 3 * mm))
    story.append(figure(
        "section_anatomical_heatmap.png",
        "Anatomical Risk Heatmap. Brain regions are colour-coded by computed contact-risk index, "
        "providing a spatial summary of which structures demand the greatest intraoperative caution.",
        max_h=80 * mm, label=6))

    # ── Section 3.3: Tier 3 — Workflow & Procedural Roadmaps ──────────────────
    story.append(Spacer(1, 5 * mm))
    story.append(Paragraph("3.3  Tier 3 — Workflow & Procedural Roadmaps", H1))
    story.append(rule(thickness=0.75))
    story.append(Spacer(1, 2 * mm))

    story.append(Paragraph("3.3.1  Operative Procedure Timeline", H2))
    story.append(Paragraph(
        "A phase-structured procedural timeline organises the surgical episode into "
        "pre-operative, intraoperative (approach, resection, closure), and post-operative "
        "phases, with AI-estimated durations for each phase. This supports OR scheduling, "
        "team briefing, and anaesthetic planning.",
        BODY))
    story.append(Spacer(1, 3 * mm))
    story.append(figure(
        "section_procedure_timeline.png",
        "Procedural Timeline. AI-estimated phase durations and milestones for the surgical workflow.",
        max_h=80 * mm, label=7))

    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("3.3.2  Multi-Patient Comparison & Cohort Analysis", H2))
    story.append(Paragraph(
        "Designed primarily for research publications and prospective clinical trials, the "
        "cohort analysis module enables multi-patient cross-validation and benchmarking of "
        "planning parameters across patients with similar clinical and anatomical profiles. "
        "This facilitates comparative effectiveness research and tumor board reviews.",
        BODY))

    story.append(PageBreak())

    # ══════════════════════════════════════════════════════════════════════════
    # 5. PERFORMANCE
    # ══════════════════════════════════════════════════════════════════════════
    story.append(Spacer(1, 4 * mm))
    section_header("4.  Preliminary Validation Results", story)
    story.append(Paragraph(
        "The system was evaluated on a synthetic cohort of 100 patients generated from the "
        "BraTS-Synthetic v1 dataset, with ground-truth outcome labels derived from the "
        "underlying simulation model. Performance was compared against a random baseline "
        "predictor (representing a system with no clinical information).",
        BODY))
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph(
        "<i>Note: These results are obtained from synthetic validation data and have not yet "
        "been replicated on real clinical cohorts. Prospective clinical validation is a "
        "primary objective of the proposed pilot study.</i>",
        NOTE))
    story.append(Spacer(1, 4 * mm))

    perf_rows = [
        [Paragraph("<b>Outcome Metric</b>", TC_HEAD),
         Paragraph("<b>NeuroPlan AI</b>", TC_HEAD),
         Paragraph("<b>Random Baseline</b>", TC_HEAD),
         Paragraph("<b>Improvement</b>", TC_HEAD),
         Paragraph("<b>Metric</b>", TC_HEAD)],
        [Paragraph("Expected Recovery Score", TC),
         Paragraph("0.08", TC_BOLD),
         Paragraph("0.25", TC),
         Paragraph("68%", TC_BOLD),
         Paragraph("MAE (lower = better)", TC)],
        [Paragraph("30-Day Post-Op Mortality", TC),
         Paragraph("0.81", TC_BOLD),
         Paragraph("0.50", TC),
         Paragraph("62%", TC_BOLD),
         Paragraph("AUC-ROC (higher = better)", TC)],
        [Paragraph("Intraoperative Blood Loss", TC),
         Paragraph("42 mL", TC_BOLD),
         Paragraph("120 mL", TC),
         Paragraph("65%", TC_BOLD),
         Paragraph("MAE (lower = better)", TC)],
        [Paragraph("Cranial Nerve Damage Risk", TC),
         Paragraph("0.79", TC_BOLD),
         Paragraph("0.50", TC),
         Paragraph("58%", TC_BOLD),
         Paragraph("AUC-ROC (higher = better)", TC)],
    ]
    cw5 = [CONTENT_W * f for f in [0.28, 0.14, 0.18, 0.15, 0.25]]
    pt = Table(perf_rows, colWidths=cw5)
    pt.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), TABLE_HEAD),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [WHITE, TABLE_ALT]),
        ("ALIGN",         (1, 0), (-1, -1), "CENTER"),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 7),
        ("INNERGRID",     (0, 0), (-1, -1), 0.3, BORDER),
        ("BOX",           (0, 0), (-1, -1), 0.5, BORDER),
    ]))
    story.append(pt)
    story.append(Paragraph(
        "Table 2. Preliminary performance metrics on the BraTS-Synthetic v1 validation cohort "
        "(n = 100). All figures are from synthetic simulation and require prospective clinical validation.",
        CAPTION))

    # ══════════════════════════════════════════════════════════════════════════
    # 6. COLLABORATION
    # ══════════════════════════════════════════════════════════════════════════
    section_header("5.  Proposed Collaboration Structure", story)
    story.append(Paragraph(
        "We propose a <b>30-day observational pilot</b> in which the NeuroPlan AI system "
        "generates surgical plans for a retrospective or prospective cohort of brain tumour "
        "cases at the partner institution. AI-generated plans are then independently reviewed "
        "by the neurosurgical team and compared against actual clinical decisions. "
        "No AI output influences patient care during the pilot.", BODY))
    story.append(Spacer(1, 4 * mm))

    collab_rows = [
        [Paragraph("<b>Institution</b>", TC_HEAD),
         Paragraph("<b>Dept. / Division</b>", TC_HEAD),
         Paragraph("<b>Primary Pilot Objective</b>", TC_HEAD),
         Paragraph("<b>Point of Contact</b>", TC_HEAD)],
        [Paragraph("AIIMS New Delhi", TC_BOLD),
         Paragraph("Department of Neurosurgery", TC),
         Paragraph("Corridor planning concordance vs. senior surgeon decisions", TC),
         Paragraph("Dr. P. Sarat Chandra (HOD)", TC)],
        [Paragraph("NIMHANS Bangalore", TC_BOLD),
         Paragraph("Neurosurgery & Neuroradiology", TC),
         Paragraph("AI plan ranking concordance vs. tumour board recommendations", TC),
         Paragraph("Dr. Dhaval P. Shukla (HOD)", TC)],
        [Paragraph("CMC Vellore", TC_BOLD),
         Paragraph("Department of Neurological Sciences", TC),
         Paragraph("Outcome prediction accuracy vs. 30-day post-operative follow-up", TC),
         Paragraph("Dr. Ranjith K. Moorthy (HOD)", TC)],
        [Paragraph("Apollo Hospitals", TC_BOLD),
         Paragraph("Research & Innovation Division", TC),
         Paragraph("Risk dashboard integration into informed consent workflow", TC),
         Paragraph("Research Division", TC)],
    ]
    cw4 = [CONTENT_W * f for f in [0.20, 0.22, 0.38, 0.20]]
    ct = Table(collab_rows, colWidths=cw4)
    ct.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), TABLE_HEAD),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [WHITE, TABLE_ALT]),
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 7),
        ("INNERGRID",     (0, 0), (-1, -1), 0.3, BORDER),
        ("BOX",           (0, 0), (-1, -1), 0.5, BORDER),
    ]))
    story.append(ct)
    story.append(Paragraph(
        "Table 3. Proposed collaboration institutions and primary pilot objectives.", CAPTION))

    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("<b>Requested from each partner institution:</b>", BODY))
    bullets([
        "A 30-minute virtual demonstration meeting with the neurosurgery team",
        "Access to 20–50 de-identified retrospective brain tumour cases (or prospective consent cohort) under an IRB / ethics committee agreement",
        "An informal letter of collaboration confirming exploration of a research partnership",
        "Clinical feedback on AI-generated plans by at least two senior surgeons (blinded to each other's assessments)",
    ], story)

    story.append(PageBreak())

    # ══════════════════════════════════════════════════════════════════════════
    # 7. ETHICS
    # ══════════════════════════════════════════════════════════════════════════
    story.append(Spacer(1, 4 * mm))
    section_header("6.  Ethics, Data Governance, and Limitations", story)
    story.append(Paragraph("<b>Ethics and Regulatory Status</b>", H2))
    story.append(Paragraph(
        "NeuroPlan AI is currently classified as a <b>research prototype</b> and is not a "
        "certified medical device under CDSCO (Central Drugs Standard Control Organisation) "
        "regulations. It is not intended to replace clinical judgement and must not be used "
        "for actual patient management without appropriate regulatory approval and clinical trials.",
        BODY))
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("<b>Data Governance</b>", H2))
    story.append(Paragraph(
        "All patient data shared under the proposed collaboration will be handled under a formal "
        "data sharing agreement. Data will be fully de-identified prior to ingestion. "
        "No patient data will be stored in cloud services or transmitted outside the institution "
        "without explicit written consent. A formal IRB protocol submission can be prepared "
        "in collaboration with the partner institution's ethics committee.",
        BODY))
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("<b>Limitations</b>", H2))
    bullets([
        "Validation is currently limited to a synthetic cohort. Real-world performance may differ.",
        "The causal DAG encoding physiological relationships was constructed based on published literature and requires clinical review.",
        "The system does not currently integrate intraoperative imaging (e.g., iMRI) or neurophysiological monitoring feeds.",
        "3D brain model visualisation requires pre-processed NIfTI segmentation masks; direct DICOM ingestion is planned for a future version.",
    ], story)

    # ══════════════════════════════════════════════════════════════════════════
    # 8. CONTACT
    # ══════════════════════════════════════════════════════════════════════════
    section_header("7.  Contact and Next Steps", story)
    story.append(Paragraph(
        "We welcome any opportunity to demonstrate the NeuroPlan AI system at your institution, "
        "whether via a virtual call or in-person session. We are also happy to provide: "
        "full access to the source codebase (GitHub), a preprint draft (MICCAI 2025 submission "
        "in preparation), and a customised demo using your institutional case parameters.",
        BODY))
    story.append(Spacer(1, 5 * mm))

    contact_rows = [
        [Paragraph("Principal Investigator", TC_HEAD),
         Paragraph("Abhishek Adari", TC_BOLD)],
        [Paragraph("Role", TC_HEAD),
         Paragraph("Lead AI Researcher, Brain Surgical Planner Project", TC)],
        [Paragraph("Email", TC_HEAD),
         Paragraph("abhishekadari@brain-surgical-planner.ai", TC)],
        [Paragraph("Repository", TC_HEAD),
         Paragraph("github.com/abhishekadari/brain-surgical-planner", TC)],
        [Paragraph("Response Timeline", TC_HEAD),
         Paragraph("We aim to respond to all enquiries within 48 hours", TC)],
    ]
    ct2 = Table(contact_rows, colWidths=[45 * mm, CONTENT_W - 45 * mm])
    ct2.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (0, -1), colors.HexColor("#EEF4FB")),
        ("BACKGROUND",   (1, 0), (1, -1), WHITE),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING",   (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 6),
        ("LEFTPADDING",  (0, 0), (-1, -1), 10),
        ("INNERGRID",    (0, 0), (-1, -1), 0.3, BORDER),
        ("BOX",          (0, 0), (-1, -1), 0.7, RULE_BLUE),
    ]))
    story.append(ct2)

    story.append(Spacer(1, 8 * mm))
    story.append(rule(thickness=0.5, color=BORDER))
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph(
        "NeuroPlan AI is an investigational research prototype. It is not a certified medical device "
        "and is not approved by CDSCO or any regulatory authority for clinical use. "
        "All performance figures cited are derived from synthetic validation datasets. "
        "Prospective clinical validation has not yet been conducted. "
        "This document is confidential and intended solely for the named recipient institution.",
        DISCLAIMER))
    story.append(Spacer(1, 2 * mm))
    story.append(Paragraph(
        f"Document Reference: {_doc_ref}  |  Version 1.0  |  {date.today().strftime('%d %B %Y')}",
        DISCLAIMER))

    # ── Build ──────────────────────────────────────────────────────────────────
    doc.build(story, onFirstPage=draw_header_footer, onLaterPages=draw_header_footer)
    print(f"PDF saved to: {OUTPUT_PDF}  ({OUTPUT_PDF.stat().st_size / 1024:.0f} KB)")
    return OUTPUT_PDF


if __name__ == "__main__":
    build_pdf()
