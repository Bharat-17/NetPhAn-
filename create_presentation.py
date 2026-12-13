"""
PowerPoint Generator for Network Pharmacology Platform (AI Edition)
===================================================================
Produces a comprehensive, professional, 16:9 widescreen presentation
comparing this platform against Cytoscape and SwissTargetPrediction,
and detailing all modules and capabilities.
"""

import os
import pptx
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE


def create_deck(output_pptx_path: str):
    prs = Presentation()
    # 16:9 Widescreen dimensions
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Color Palette Definitions
    BG_DARK = RGBColor(24, 28, 36)         # #181c24
    CARD_BG = RGBColor(34, 40, 52)         # #222834
    ACCENT_BLUE = RGBColor(41, 128, 185)   # #2980b9
    ACCENT_CYAN = RGBColor(0, 206, 201)    # #00cec9
    ACCENT_GREEN = RGBColor(46, 204, 113)  # #2ecc71
    ACCENT_RED = RGBColor(231, 76, 60)     # #e74c3c
    ACCENT_GOLD = RGBColor(241, 196, 15)   # #f1c40f
    ACCENT_PURPLE = RGBColor(142, 68, 173) # #8e44ad
    TEXT_LIGHT = RGBColor(236, 240, 241)   # #ecf0f1
    TEXT_MUTED = RGBColor(189, 195, 199)   # #bdc3c7
    BORDER_COLOR = RGBColor(52, 73, 94)    # #34495e

    blank_layout = prs.slide_layouts[6]

    def _set_slide_background(slide):
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
        bg.fill.solid()
        bg.fill.fore_color.rgb = BG_DARK
        bg.line.fill.background()
        return bg

    def _add_header(slide, title_text: str, category_text: str = "NETWORK PHARMACOLOGY PLATFORM (AI EDITION)"):
        # Category / Tag
        cat_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.7), Inches(0.4))
        tf_cat = cat_box.text_frame
        tf_cat.word_wrap = True
        p_cat = tf_cat.paragraphs[0]
        p_cat.text = category_text.upper()
        p_cat.font.size = Pt(11)
        p_cat.font.bold = True
        p_cat.font.color.rgb = ACCENT_CYAN

        # Title
        title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.7), Inches(11.7), Inches(0.8))
        tf_title = title_box.text_frame
        tf_title.word_wrap = True
        p_title = tf_title.paragraphs[0]
        p_title.text = title_text
        p_title.font.size = Pt(24)
        p_title.font.bold = True
        p_title.font.color.rgb = TEXT_LIGHT

    def _add_card(slide, left, top, width, height, title="", border_color=ACCENT_BLUE):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        card.fill.solid()
        card.fill.fore_color.rgb = CARD_BG
        card.line.color.rgb = border_color
        card.line.width = Pt(1.5)

        if title:
            tb = slide.shapes.add_textbox(left + Inches(0.15), top + Inches(0.12), width - Inches(0.3), Inches(0.4))
            tf = tb.text_frame
            p = tf.paragraphs[0]
            p.text = title
            p.font.size = Pt(14)
            p.font.bold = True
            p.font.color.rgb = border_color
        return card

    # =========================================================================
    # SLIDE 0: TITLE SLIDE
    # =========================================================================
    s0 = prs.slides.add_slide(blank_layout)
    _set_slide_background(s0)

    # Decorative header strip
    strip = s0.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.15))
    strip.fill.solid()
    strip.fill.fore_color.rgb = ACCENT_CYAN
    strip.line.fill.background()

    tb_main = s0.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.3), Inches(3.8))
    tf = tb_main.text_frame
    tf.word_wrap = True

    p0 = tf.paragraphs[0]
    p0.text = "NETWORK PHARMACOLOGY PLATFORM"
    p0.font.size = Pt(38)
    p0.font.bold = True
    p0.font.color.rgb = ACCENT_BLUE

    p1 = tf.add_paragraph()
    p1.text = "AI Edition • Autonomous Target Prediction & Interactive Visual Analytics"
    p1.font.size = Pt(20)
    p1.font.color.rgb = ACCENT_CYAN
    p1.space_before = Pt(10)

    p2 = tf.add_paragraph()
    p2.text = (
        "A Unified Computational Suite Integrating Chemical Language Models (ChemBERTa), "
        "Molecular Graph Neural Networks, Functional Directionality (Agonist vs Antagonist), "
        "Direct STRING PPIs, Native CytoHubba (11 Algorithms), and Cytoscape-Grade NetworkAnalyzer."
    )
    p2.font.size = Pt(14)
    p2.font.color.rgb = TEXT_MUTED
    p2.space_before = Pt(25)

    # Highlight Badges
    badges = [
        ("🧬 Dual AI Embeddings", ACCENT_PURPLE),
        ("⚡ Functional Efficacy (+/-)", ACCENT_GREEN),
        ("🕸️ Native CytoHubba & NetworkAnalyzer", ACCENT_RED),
        ("💎 Zero Cytoscape Dependency", ACCENT_GOLD)
    ]
    for i, (b_text, b_col) in enumerate(badges):
        bx = Inches(1.0 + i * 2.85)
        by = Inches(5.6)
        b_shp = s0.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, bx, by, Inches(2.65), Inches(0.7))
        b_shp.fill.solid()
        b_shp.fill.fore_color.rgb = CARD_BG
        b_shp.line.color.rgb = b_col
        b_shp.line.width = Pt(1.5)
        p = b_shp.text_frame.paragraphs[0]
        p.text = b_text
        p.alignment = PP_ALIGN.CENTER
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = TEXT_LIGHT

    # =========================================================================
    # SLIDE 1: EXECUTIVE SUMMARY
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    _set_slide_background(s1)
    _add_header(s1, "Executive Summary: The Next-Generation Paradigm Shift")

    col_w = Inches(3.7)
    _add_card(s1, Inches(0.8), Inches(1.6), col_w, Inches(5.2), "1. The Classical Dilemma", ACCENT_RED)
    tb = s1.shapes.add_textbox(Inches(0.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    bullets_s1_c1 = [
        "Fragmented Tools: Researchers must manually toggle between SwissTargetPrediction, Excel, Cytoscape, and web servers.",
        "Uncalibrated Connections: Standard platforms treat interactions as static undirected links without efficacy direction.",
        "The 'Giant Hairball': Visualizing 500+ proteins produces an illegible mess with severe node collisions.",
        "Software Fragility: Java runtime version conflicts and broken Cytoscape plugins hinder reproducible science."
    ]
    for b in bullets_s1_c1:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + b
        p.font.size = Pt(12.5)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(12)

    _add_card(s1, Inches(4.8), Inches(1.6), col_w, Inches(5.2), "2. The AI Platform Solution", ACCENT_BLUE)
    tb = s1.shapes.add_textbox(Inches(4.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    bullets_s1_c2 = [
        "End-to-End Automation: SMILES input directly yields target likelihoods, scaffold hops, PPIs, and disease links.",
        "AI Structure Embeddings: ChemBERTa transformers (384-D) and Molecular GNNs (256-D) transcend rigid fingerprints.",
        "Efficacy Directionality: Downstream ML classifies Activation (+) vs. Inhibition (-) with continuous scores (-1 to +1).",
        "Quality Gatekeeper: Programmatic gateways enforce statistical rigor and prevent garbage-in, garbage-out."
    ]
    for b in bullets_s1_c2:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + b
        p.font.size = Pt(12.5)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(12)

    _add_card(s1, Inches(8.8), Inches(1.6), col_w, Inches(5.2), "3. Native Visual Analytics", ACCENT_GREEN)
    tb = s1.shapes.add_textbox(Inches(8.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    bullets_s1_c3 = [
        "Native CytoHubba: Computes all 11 topological algorithms (MCC, Degree, Betweenness, etc.) with consensus ranks.",
        "NetworkAnalyzer: Produces complete degree distributions, shortest paths, and clustering coefficient curves.",
        "Hierarchical Meta-Nodes: Groups 500+ proteins into biological pathway clusters with selective expansion.",
        "Modern Web Stack: Runs anywhere via Streamlit, Pyvis / Vis.js physics, and Plotly without third-party installs."
    ]
    for b in bullets_s1_c3:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + b
        p.font.size = Pt(12.5)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(12)

    # =========================================================================
    # SLIDE 2: THREE-WAY BENCHMARK TABLE
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    _set_slide_background(s2)
    _add_header(s2, "Three-Way Benchmark: This Platform vs. Cytoscape vs. SwissTargetPrediction")

    # Table dimensions
    rows, cols = 9, 4
    left = Inches(0.8)
    top = Inches(1.6)
    width = Inches(11.733)
    height = Inches(5.3)

    table_shape = s2.shapes.add_table(rows, cols, left, top, width, height)
    table = table_shape.table
    table.columns[0].width = Inches(2.5)
    table.columns[1].width = Inches(3.0)
    table.columns[2].width = Inches(3.0)
    table.columns[3].width = Inches(3.233)

    headers = ["Evaluation Feature", "SwissTargetPrediction (STP)", "Cytoscape Desktop", "This Platform (AI Edition)"]
    for c_idx, h in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = ACCENT_BLUE if c_idx == 3 else CARD_BG
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.bold = True
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.alignment = PP_ALIGN.CENTER

    data_matrix = [
        ("Core Function", "Target reverse screening web tool only", "Generic graph visualizer (Java desktop)", "End-to-End Autonomous AI Pharmacology Suite"),
        ("Chemical AI & Embeddings", "None (2D/3D shape fingerprints)", "None (cannot parse chemistry)", "ChemBERTa (384-D) + Molecular GNNs (256-D)"),
        ("Scaffold-Hopping Discovery", "Very Limited (fails on novel scaffolds)", "None", "Native AI Cosine Latent Alignment Detector"),
        ("Functional Efficacy (+ / -)", "None (only static binding probability)", "None (all edges are plain lines)", "Explicit ML Agonist vs. Antagonist Directionality"),
        ("STRING PPI & Network Graph", "None (must export targets elsewhere)", "Requires StringApp plugin & manual setup", "Direct Live STRING API Integration & Sub-scores"),
        ("CytoHubba Hub Screening", "None", "Requires separate cytoHubba plugin", "Built-In Native CytoHubba (All 11 Algorithms)"),
        ("Large Network Abstraction", "None", "Giant hairball; severe node clutter", "Automated Hierarchical Meta-Nodes (GO/Pathways)"),
        ("Deployment & Independence", "Web server with queue timeouts", "Heavy Java runtime & fragile plugins", "Pure Python & Streamlit Web App (Zero Java)")
    ]

    for r_idx, row_data in enumerate(data_matrix, 1):
        for c_idx, val in enumerate(row_data):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            if c_idx == 3:
                cell.fill.fore_color.rgb = RGBColor(28, 48, 64)
            else:
                cell.fill.fore_color.rgb = CARD_BG
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.size = Pt(10.5)
            if c_idx == 0:
                p.font.bold = True
                p.font.color.rgb = ACCENT_CYAN
            elif c_idx == 3:
                p.font.bold = True
                p.font.color.rgb = ACCENT_GREEN
            else:
                p.font.color.rgb = TEXT_LIGHT
            if c_idx > 0:
                p.alignment = PP_ALIGN.CENTER

    # =========================================================================
    # SLIDE 3: WORKFLOW BOTTLENECKS SOLVED
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    _set_slide_background(s3)
    _add_header(s3, "Solving the Traditional Multi-Step Workflow Bottlenecks")

    w_card = Inches(5.6)
    _add_card(s3, Inches(0.8), Inches(1.6), w_card, Inches(5.2), "❌ The Fragile Traditional Workflow", ACCENT_RED)
    tb = s3.shapes.add_textbox(Inches(1.0), Inches(2.2), w_card - Inches(0.4), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    steps_trad = [
        "Step 1: Open SwissTargetPrediction web server, enter SMILES one by one.",
        "Step 2: Wait for queue timeouts, export CSV tables for each molecule.",
        "Step 3: Manually merge and filter spreadsheets in Microsoft Excel.",
        "Step 4: Install Java JRE and Cytoscape desktop software on local PC.",
        "Step 5: Search and install Cytoscape plugins: StringApp, cytoHubba, NetworkAnalyzer.",
        "Step 6: Import network table, run StringApp queries, resolve UniProt IDs.",
        "Step 7: Run cytoHubba, manually copy-paste top-10 scores back to Excel.",
        "Step 8: Spend hours manually tweaking visual styles to avoid overlapping nodes."
    ]
    for s in steps_trad:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = s
        p.font.size = Pt(11.5)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(8)

    _add_card(s3, Inches(6.9), Inches(1.6), w_card, Inches(5.2), "✅ Our Unified Autonomous Pipeline", ACCENT_GREEN)
    tb = s3.shapes.add_textbox(Inches(7.1), Inches(2.2), w_card - Inches(0.4), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    steps_unified = [
        "1. Batch SMILES / Herb Input: Upload multi-compound lists in a single click.",
        "2. Multi-Species Screening: Reverse-screens across Human, Mouse, and Rat proteomes.",
        "3. AI Scaffold-Hopping: ChemBERTa & GNN vectors identify novel chemical scaffolds.",
        "4. Functional Directionality: Calibrated ML determines Activation (+) vs Inhibition (-).",
        "5. Direct STRING DB Integration: Fetches experimental, co-expression, and database PPIs.",
        "6. Native CytoHubba Screening: Computes 11 algorithms & Consensus ranks instantly.",
        "7. NetworkAnalyzer Distributions: Generates degree and path length plots natively.",
        "8. Automated Meta-Nodes: Collapses 500+ targets into clean pathway modules with zero clutter."
    ]
    for s in steps_unified:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = s
        p.font.size = Pt(11.5)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(8)

    # =========================================================================
    # SLIDE 4: MULTI-SPECIES & REVERSE SCREENING
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    _set_slide_background(s4)
    _add_header(s4, "Multi-Species Reverse Screening & Homology Mapping")

    _add_card(s4, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.2), "Vertebrate Proteomes Supported", ACCENT_BLUE)
    tb = s4.shapes.add_textbox(Inches(1.0), Inches(2.2), Inches(5.2), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    species_pts = [
        "Homo sapiens (Human, NCBI TaxID: 9606): Primary clinical and drug development organism.",
        "Mus musculus (Mouse, NCBI TaxID: 10090): Gold standard for preclinical in-vivo efficacy validation.",
        "Rattus norvegicus (Rat, NCBI TaxID: 10116): Essential model for toxicology, neuropharmacology, and metabolism.",
        "Bidirectional Homology Mapping: Maps mouse/rat targets to human orthologs with sequence identity % and Ensembl cross-references.",
        "Overcomes SwissTargetPrediction Restriction: SwissTargetPrediction only provides basic human/mouse options; this platform offers native bidirectional cross-species translation."
    ]
    for pt in species_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    _add_card(s4, Inches(6.9), Inches(1.6), Inches(5.6), Inches(5.2), "Multi-Database Triangulation", ACCENT_CYAN)
    tb = s4.shapes.add_textbox(Inches(7.1), Inches(2.2), Inches(5.2), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    db_pts = [
        "ChEMBL Bioactivities: Retrieves experimental pChEMBL (-log10 IC50/Ki) values directly from EMBL-EBI.",
        "UniProt Interoperability: Direct linking to UniProtKB accession records, catalytic sites, and 3D structures.",
        "Protein Family Classification: Automatically organizes targets into GPCRs, Kinases, Nuclear Receptors, Ion Channels, Proteases, and Transporters.",
        "NCBI & Europe PMC: Automated cross-linking to PubMed literature and gene function records.",
        "Composite Probability Scoring: Seamlessly integrates 2D fingerprint similarity, pChEMBL potencies, and SwissTarget likelihoods."
    ]
    for pt in db_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    # =========================================================================
    # SLIDE 5: AI STRUCTURE EMBEDDINGS & SCAFFOLD HOPPING
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    _set_slide_background(s5)
    _add_header(s5, "AI Structure Embeddings & Scaffold-Hopping Engine")

    col_w = Inches(3.7)
    _add_card(s5, Inches(0.8), Inches(1.6), col_w, Inches(5.2), "ChemBERTa Transformers", ACCENT_PURPLE)
    tb = s5.shapes.add_textbox(Inches(0.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    chemberta_pts = [
        "Pre-trained on 77M SMILES: Chemical RoBERTa architecture pre-trained on massive chemical space.",
        "384-D Latent Semantic Vectors: Captures continuous electronic and functional group relationships beyond 2D bits.",
        "Zero-Shot Generalization: Represents entirely novel chemical structures without bit collisions."
    ]
    for pt in chemberta_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12.5)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(12)

    _add_card(s5, Inches(4.8), Inches(1.6), col_w, Inches(5.2), "Molecular Graph Neural Networks", ACCENT_BLUE)
    tb = s5.shapes.add_textbox(Inches(4.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    gnn_pts = [
        "PyTorch Geometric Engine: Operates on true 2D/3D molecular graphs (atoms as nodes, chemical bonds as edges).",
        "256-D Graph Vectors: Deep message-passing convolutions with dual mean/max readout pooling.",
        "Topological Context: Preserves molecular geometry, aromaticity, and stereochemical relationships."
    ]
    for pt in gnn_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12.5)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(12)

    _add_card(s5, Inches(8.8), Inches(1.6), col_w, Inches(5.2), "Automated Scaffold-Hopping", ACCENT_GOLD)
    tb = s5.shapes.add_textbox(Inches(8.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    hop_pts = [
        "Breaks Fingerprint Limitations: Traditional Morgan/Tanimoto fails when core chemical rings change.",
        "Latent Cosine Alignment: Detects high AI semantic similarity (>= 0.70) despite low 2D fingerprint similarity (< 0.40).",
        "Novel Lead Generation: Unlocks entirely new patentable chemical series against established targets."
    ]
    for pt in hop_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12.5)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(12)

    # =========================================================================
    # SLIDE 6: FUNCTIONAL EFFICACY DIRECTIONALITY
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    _set_slide_background(s6)
    _add_header(s6, "Functional Efficacy: Beyond Binding to Directionality (Agonist vs Antagonist)")

    _add_card(s6, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.2), "The Binding vs. Efficacy Gap", ACCENT_RED)
    tb = s6.shapes.add_textbox(Inches(1.0), Inches(2.2), Inches(5.2), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    gap_pts = [
        "The Fundamental Limitation of STP & Cytoscape: Both tools only consider static binding affinity. They cannot tell whether a molecule activates or shuts down a target.",
        "Clinical Risk of Ambiguity: In cancer, activating an oncogene (e.g. EGFR) promotes tumor growth, whereas inhibiting it induces apoptosis. Treating binding as sufficient is dangerous.",
        "Downstream Calibrated Machine Learning: Our platform trains classifiers on thousands of functional bioactivity assays (EC50 agonist vs. IC50/KB antagonist data) from ChEMBL.",
        "Continuous Efficacy Score: Produces a continuous score from -1.0 (Full Antagonist) to +1.0 (Full Agonist) with Bayesian probabilities."
    ]
    for pt in gap_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    _add_card(s6, Inches(6.9), Inches(1.6), Inches(5.6), Inches(5.2), "Visual Directionality & Interaction Modes", ACCENT_GREEN)
    tb = s6.shapes.add_textbox(Inches(7.1), Inches(2.2), Inches(5.2), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    modes_pts = [
        "Activation (+): Full Agonists, Partial Agonists, and Positive Allosteric Modulators (PAMs). Mapped to Emerald Green edges (#27ae60).",
        "Inhibition (-): Antagonists, Blockers, and Inverse Agonists. Mapped to Crimson Red edges (#c0392b).",
        "Functional Subtype Breakdown: Identifies Partial Agonists, Inverse Agonists, and Allosteric Modulators.",
        "Net Module Efficacy: Aggregates efficacy calls across biological pathways to evaluate whether a herb/drug net-activates or net-suppresses disease cascades.",
        "Ready for Publication: Automatically embeds directional arrows and color coding in all exported figures."
    ]
    for pt in modes_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    # =========================================================================
    # SLIDE 7: DIRECT STRING DB PPI INTEGRATION
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    _set_slide_background(s7)
    _add_header(s7, "Direct Live STRING Database Integration (v11.5 / v12.0)")

    col_w = Inches(3.7)
    _add_card(s7, Inches(0.8), Inches(1.6), col_w, Inches(5.2), "Live API Interaction Query", ACCENT_BLUE)
    tb = s7.shapes.add_textbox(Inches(0.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    string_api_pts = [
        "Direct Programmatic Query: Interrogates STRING DB directly without needing Cytoscape StringApp.",
        "Species Specificity: Queries Human (9606), Mouse (10090), or Rat (10116) interactomes seamlessly.",
        "Configurable Confidence Tiers: Supports Low (150), Medium (400), High (700), and Highest (900) stringency."
    ]
    for pt in string_api_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(12)

    _add_card(s7, Inches(4.8), Inches(1.6), col_w, Inches(5.2), "Evidence Sub-Score Decomposition", ACCENT_CYAN)
    tb = s7.shapes.add_textbox(Inches(4.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    subscore_pts = [
        "Experimental Evidence (escore): Laboratory assays and physical binding data.",
        "Curated Databases (dscore): KEGG, Reactome, BioCyc, and expert pathways.",
        "Co-expression (ascore): Correlated gene expression across RNA-seq datasets.",
        "Text-mining (tscore): Automated scientific literature co-mentions."
    ]
    for pt in subscore_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(12)

    _add_card(s7, Inches(8.8), Inches(1.6), col_w, Inches(5.2), "Dynamic Interactor Expansion", ACCENT_GREEN)
    tb = s7.shapes.add_textbox(Inches(8.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    interactor_pts = [
        "Uncover Secondary Targets: Automatically expands the seed target network to include top high-confidence interactors.",
        "Automated Edge Weighting: Scales edge thickness continuously to STRING combined score.",
        "In-App Live Fetcher: GUI and Streamlit buttons fetch and inject live PPI edges on demand."
    ]
    for pt in interactor_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(12)

    # =========================================================================
    # SLIDE 8: NATIVE CYTOHUBBA ENGINE (11 ALGORITHMS)
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    _set_slide_background(s8)
    _add_header(s8, "Native CytoHubba Engine: 11 Topological Centrality Algorithms")

    _add_card(s8, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.2), "All 11 Algorithms Implemented Natively", ACCENT_RED)
    tb = s8.shapes.add_textbox(Inches(1.0), Inches(2.2), Inches(5.2), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    algs_list = [
        "1. Degree (Deg): Total direct interacting partners.",
        "2. Betweenness Centrality (BC): Bridges spanning all-pairs shortest paths.",
        "3. Closeness Centrality (CC): Reciprocal mean geodesic distance.",
        "4. MCC (Maximal Clique Centrality): High-order clique connectivity (Gold Standard).",
        "5. MNC: Size of maximum connected component in neighbor subgraph.",
        "6. DMNC: Density (|E| / |V|^1.7) of neighbor maximum component.",
        "7. Bottleneck (BN): Nodes containing >= 25% subtree volume in BFS trees.",
        "8. EPC: Component size under Monte Carlo edge percolation (p=0.5).",
        "9. Stress (SC): Total count of shortest paths passing through a node.",
        "10. Radiality (Rad): Reachability normalized by component diameter.",
        "11. EcCentricity (EC): Inverted maximum geodesic distance (1 / max d)."
    ]
    for a in algs_list:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = a
        p.font.size = Pt(10)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(3)

    _add_card(s8, Inches(6.9), Inches(1.6), Inches(5.6), Inches(5.2), "Multi-Algorithm Consensus & Hub Screening", ACCENT_GOLD)
    tb = s8.shapes.add_textbox(Inches(7.1), Inches(2.2), Inches(5.2), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    cyto_feat = [
        "Consensus Rank Aggregation: Calculates individual ranks for each of the 11 algorithms, then computes an integrated Borda Consensus Rank.",
        "Zero Cytoscape/Java Dependency: Runs natively in pure Python within 1 second for hundreds of proteins.",
        "Interactive Hub Screening Panel: GUI and Streamlit tabs allow selecting any algorithm (MCC, Degree, Consensus) to screen Top 10, 15, or 20 core therapeutic targets.",
        "Interactive Horizontal Bar Chart: Color-coded by MCC and degree for immediate visual inspection in presentations and papers.",
        "1-Click CSV Export: Exports full dataset with scores and ranks for all 11 algorithms to CytoHubba_11_Algorithms_Target_Screening.csv."
    ]
    for f in cyto_feat:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + f
        p.font.size = Pt(11.5)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(8)

    # =========================================================================
    # SLIDE 9: NETWORKANALYZER (BASIC NETWORK STATISTICS)
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    _set_slide_background(s9)
    _add_header(s9, "NetworkAnalyzer Engine: Standard Graph Structural Metrics & Distributions")

    col_w = Inches(3.7)
    _add_card(s9, Inches(0.8), Inches(1.6), col_w, Inches(5.2), "Degree Distribution P(k)", ACCENT_BLUE)
    tb = s9.shapes.add_textbox(Inches(0.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    deg_an_pts = [
        "Degree Frequency Table: Analyzes exact node degree counts and probabilities.",
        "Scale-Free Verification: Assesses power-law network topology P(k) ~ k^(-gamma).",
        "Centralization & Heterogeneity: Evaluates variance of degrees and hub dominance.",
        "Interactive Plotly Bar Chart: Interactive hover cards with counts and cumulative probabilities."
    ]
    for pt in deg_an_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    _add_card(s9, Inches(4.8), Inches(1.6), col_w, Inches(5.2), "Shortest Path Lengths", ACCENT_GREEN)
    tb = s9.shapes.add_textbox(Inches(4.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    path_an_pts = [
        "Characteristic Path Length: Computes average geodesic distance between all reachable pairs.",
        "Network Diameter: Maximum shortest path length across the giant component.",
        "Network Radius: Minimum eccentricity across central nodes.",
        "Geodesic Distribution: Full histogram of pair counts versus hop distances."
    ]
    for pt in path_an_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    _add_card(s9, Inches(8.8), Inches(1.6), col_w, Inches(5.2), "Clustering Coefficients C(k)", ACCENT_PURPLE)
    tb = s9.shapes.add_textbox(Inches(8.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    cl_an_pts = [
        "Local Clustering: Measures the ratio of triangles to possible triplets for each node.",
        "Average Clustering Coefficient: Reflects the overall modularity of the interactome.",
        "C(k) vs. Degree Curve: Evaluates hierarchical modular organization across degrees.",
        "Neighborhood Connectivity: Calculates average connectivity of neighboring nodes."
    ]
    for pt in cl_an_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    # =========================================================================
    # SLIDE 10: PUBLICATION-GRADE NETWORK LAYOUTS
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    _set_slide_background(s10)
    _add_header(s10, "Publication-Grade Network Layout Algorithms")

    col_w = Inches(3.7)
    _add_card(s10, Inches(0.8), Inches(1.6), col_w, Inches(5.2), "Prefuse Force-Directed", ACCENT_BLUE)
    tb = s10.shapes.add_textbox(Inches(0.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    prefuse_pts = [
        "The Gold Standard for Pharmacology: Simulates a physical spring-electrical system.",
        "Attraction & Repulsion: Highly connected drug targets pull together into visual clusters, while unrelated elements repel.",
        "Center Gravity: Prevents disconnected components from drifting infinitely into margins.",
        "Implemented in Both: Pure Python (Matplotlib/Plotly) and browser physics (Vis.js ForceAtlas2)."
    ]
    for pt in prefuse_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    _add_card(s10, Inches(4.8), Inches(1.6), col_w, Inches(5.2), "yFiles Organic Layout", ACCENT_GREEN)
    tb = s10.shapes.add_textbox(Inches(4.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    yfiles_pts = [
        "Emulation of yFiles Organic: Widely favored in top publications for smooth aesthetic organization.",
        "Community Cluster Detection: Detects dense topological modules (Louvain/modularity) automatically.",
        "Overlap-Removal Buffer: Accounts for node dimensions and degrees to eliminate node collisions.",
        "Simulated Annealing: Cools node positions gradually for smooth, publication-ready layouts."
    ]
    for pt in yfiles_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    _add_card(s10, Inches(8.8), Inches(1.6), col_w, Inches(5.2), "Circular & Hierarchical Concentric", ACCENT_PURPLE)
    tb = s10.shapes.add_textbox(Inches(8.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    circ_pts = [
        "Categorical Grouping: Cleanly stratifies nodes into concentric functional rings.",
        "Outer Circle (R = 1.0): Herb components and bioactive ligands.",
        "Middle Circle (R = 0.62): Interacting target proteins.",
        "Inner Circle / Center (R = 0.28): Diseases, pathways, and meta-nodes.",
        "Stratified Hierarchical Tiers: Also supports top-to-bottom layered layouts (Herb -> Target -> Disease)."
    ]
    for pt in circ_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    # =========================================================================
    # SLIDE 11: QUANTITATIVE VISUAL MAPPINGS
    # =========================================================================
    s11 = prs.slides.add_slide(blank_layout)
    _set_slide_background(s11)
    _add_header(s11, "Quantitative Visual Styling & Biological Entity Mappings")

    col_w = Inches(3.7)
    _add_card(s11, Inches(0.8), Inches(1.6), col_w, Inches(5.2), "Node Shape by Entity Type", ACCENT_GOLD)
    tb = s11.shapes.add_textbox(Inches(0.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    shape_pts = [
        "⬡ Hexagons for Drug / Herb Components: Immediately identifies small molecules and natural products.",
        "● Circles for Target Proteins: Standard representation for human and vertebrate receptors and enzymes.",
        "◆ Diamonds / Vees for Diseases & Pathways: Distinct geometric identity for biological indications and meta-nodes.",
        "Cross-Platform Consistency: Mapped synchronously across Pyvis (Vis.js), Plotly, and Matplotlib."
    ]
    for pt in shape_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    _add_card(s11, Inches(4.8), Inches(1.6), col_w, Inches(5.2), "Node Size & Color by Degree", ACCENT_RED)
    tb = s11.shapes.add_textbox(Inches(4.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    color_pts = [
        "Continuous Degree Color Gradient: Smooth color interpolation from Cool Blue (#3498db) -> Warm Gold (#f1c40f) -> Bright Red (#e74c3c).",
        "Instant Hub Identification: Core therapeutic targets pop out in bright crimson red automatically.",
        "Dynamic Sizing: Node diameter scales continuously with Degree or Betweenness centrality.",
        "Zero Manual Styling: Eliminates hours spent tweaking Cytoscape style property tables."
    ]
    for pt in color_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    _add_card(s11, Inches(8.8), Inches(1.6), col_w, Inches(5.2), "Edge Thickness by Confidence", ACCENT_CYAN)
    tb = s11.shapes.add_textbox(Inches(8.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    edge_pts = [
        "STRING Confidence Mapping: Edge width scales continuously with interaction score (0.15 to 0.999).",
        "Binding Probability Thickness: Compound-target edges reflect affinity likelihoods.",
        "Prominent Key Interactions: Critical validated interactions appear as bold, prominent lines.",
        "Color-Coded Mechanism: Green for activation (+), Red for inhibition (-), dashed grey for PPIs."
    ]
    for pt in edge_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    # =========================================================================
    # SLIDE 12: HIERARCHICAL META-NODES (SOLVING THE HAIRBALL)
    # =========================================================================
    s12 = prs.slides.add_slide(blank_layout)
    _set_slide_background(s12)
    _add_header(s12, "Hierarchical Meta-Nodes: Solving the 500+ Protein 'Giant Hairball'")

    _add_card(s12, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.2), "The 500+ Protein Visual Problem", ACCENT_RED)
    tb = s12.shapes.add_textbox(Inches(1.0), Inches(2.2), Inches(5.2), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    hairball_pts = [
        "The Traditional Dilemma: In herbal and natural medicine research, multi-herb formulas target 500 to 1,000+ proteins.",
        "Unreadable Chaos in Cytoscape: Rendering 500 nodes and 3,000 edges produces a solid black mass of crisscrossed lines and overlapping labels.",
        "Manual Grouping Takes Days: Cytoscape users must spend days manually creating compound layouts and parent-child clusters.",
        "Loss of Biological Meaning: Researchers cannot see high-level signaling pathway coordination through the visual noise."
    ]
    for pt in hairball_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    _add_card(s12, Inches(6.9), Inches(1.6), Inches(5.6), Inches(5.2), "Automated Biological Abstraction", ACCENT_GREEN)
    tb = s12.shapes.add_textbox(Inches(7.1), Inches(2.2), Inches(5.2), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    meta_pts = [
        "Automated Pathway Clustering: Automatically collapses 500+ proteins into 8 to 15 clean 'Meta-Nodes' based on Gene Ontology and canonical signaling pathways (e.g. PI3K/Akt/mTOR, MAPK/ERK Cascade, GPCR Signaling).",
        "Inter-Pathway Cross-Talk: Edges between meta-nodes quantify biological cross-talk and dominant regulation.",
        "Selective Drill-Down (Expansion): Users can expand individual clusters (e.g. expand Apoptosis while keeping other clusters collapsed).",
        "Hierarchical Sunburst & Treemaps: Plotly multi-tier diagrams display the full functional hierarchy."
    ]
    for pt in meta_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    # =========================================================================
    # SLIDE 13: QUALITY GATEKEEPER & SNR AUDITING
    # =========================================================================
    s13 = prs.slides.add_slide(blank_layout)
    _set_slide_background(s13)
    _add_header(s13, "Automated Quality & Confidence Gatekeeper (Anti-Noise Audit)")

    col_w = Inches(3.7)
    _add_card(s13, Inches(0.8), Inches(1.6), col_w, Inches(5.2), "The 'Garbage In' Hazard", ACCENT_RED)
    tb = s13.shapes.add_textbox(Inches(0.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    noise_pts = [
        "Unfiltered False Positives: Web prediction servers output dozens of low-probability targets (< 0.40) that skew topology.",
        "Noisy PPI Background: Raw STRING data includes low-confidence co-mentions (< 400).",
        "Cytoscape's Blind Rendering: Cytoscape accepts any table without quality verification, leading to false hub conclusions."
    ]
    for pt in noise_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    _add_card(s13, Inches(4.8), Inches(1.6), col_w, Inches(5.2), "Programmatic Gateways", ACCENT_BLUE)
    tb = s13.shapes.add_textbox(Inches(4.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    gate_pts = [
        "Target Probability Threshold: Sliders enforce strict probability cutoffs (0.30 to 0.95, default 0.60).",
        "STRING Confidence Gate: Filters interactions below 150, 400, 700, or 900 score thresholds.",
        "Efficacy Confidence Gate: Filters ambiguous directionality calls (< 0.55 confidence).",
        "Disconnected Isolate Pruning: Eliminates non-interacting singleton nodes automatically."
    ]
    for pt in gate_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    _add_card(s13, Inches(8.8), Inches(1.6), col_w, Inches(5.2), "Live Quality Audit & SNR", ACCENT_GREEN)
    tb = s13.shapes.add_textbox(Inches(8.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    snr_pts = [
        "Quality Score Metric: Generates a 0-100 quality score for the active dataset.",
        "Signal-to-Noise Ratio (SNR): Real-time computation of retained signal versus pruned noise.",
        "Audit Status Badges: Visual feedback: 🟢 High-Quality Gate (Publication Grade), 🟡 Balanced Gate, 🔴 Permissive Gate.",
        "Full Audit Reporting: Auto-exports audit parameters to Excel and HTML reports."
    ]
    for pt in snr_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    # =========================================================================
    # SLIDE 14: CONTEXT ENRICHMENT & UNIFIED LINEAGES
    # =========================================================================
    s14 = prs.slides.add_slide(blank_layout)
    _set_slide_background(s14)
    _add_header(s14, "Context Enrichment: Automated Unified Pharmacological Lineages")

    _add_card(s14, Inches(0.8), Inches(1.6), Inches(11.733), Inches(1.6), "The Unified Pharmacological Lineage Chain", ACCENT_CYAN)
    tb = s14.shapes.add_textbox(Inches(1.0), Inches(2.1), Inches(11.3), Inches(0.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Compound  ➔  Target  ➔  Interaction Score  ➔  Associated Disease"
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = ACCENT_GOLD
    p.alignment = PP_ALIGN.CENTER
    p2 = tf.add_paragraph()
    p2.text = "e.g., Quercetin ➔ PTGS2 ➔ 0.92 ➔ Rheumatoid Arthritis (UMLS: C0003873 | GDA Score: 0.88)"
    p2.font.size = Pt(14)
    p2.font.color.rgb = TEXT_LIGHT
    p2.alignment = PP_ALIGN.CENTER

    _add_card(s14, Inches(0.8), Inches(3.5), Inches(5.6), Inches(3.3), "DisGeNET & Open Targets Integration", ACCENT_BLUE)
    tb = s14.shapes.add_textbox(Inches(1.0), Inches(4.0), Inches(5.2), Inches(2.6))
    tf = tb.text_frame
    tf.word_wrap = True
    dis_pts = [
        "Gene-Disease Associations (GDA): Direct integration of curated GDA scores from DisGeNET and Open Targets.",
        "UMLS Concept IDs: Assigns standardized Unified Medical Language System concept identifiers.",
        "Disease Classification: Categorizes indications into Neoplasms, Inflammatory, Metabolic, Cardiovascular, and Neurological."
    ]
    for pt in dis_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(11.5)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(8)

    _add_card(s14, Inches(6.9), Inches(3.5), Inches(5.6), Inches(3.3), "Searchable Tables & Dual Exports", ACCENT_GREEN)
    tb = s14.shapes.add_textbox(Inches(7.1), Inches(4.0), Inches(5.2), Inches(2.6))
    tf = tb.text_frame
    tf.word_wrap = True
    exp_pts = [
        "Keyword & Score Filtering: Filter lineages by molecule, target, disease name, or GDA score threshold.",
        "Clean Plaintext Export (.txt): Line-by-line summary ready for supplementary materials and presentations.",
        "Full Tabular CSV Export: Complete tabular dataset containing UMLS IDs, disease classes, and evidence scores."
    ]
    for pt in exp_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(11.5)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(8)

    # =========================================================================
    # SLIDE 15: ADMET & SIB COMPANION TOOLS
    # =========================================================================
    s15 = prs.slides.add_slide(blank_layout)
    _set_slide_background(s15)
    _add_header(s15, "In-Silico ADMET & SIB Companion Tools Interoperability")

    _add_card(s15, Inches(0.8), Inches(1.6), Inches(5.6), Inches(5.2), "In-Silico ADMET Calculator", ACCENT_BLUE)
    tb = s15.shapes.add_textbox(Inches(1.0), Inches(2.2), Inches(5.2), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    admet_pts = [
        "Lipinski Rule of Five: Evaluates Molecular Weight (<= 500 Da), LogP (<= 5), Hydrogen Bond Donors (<= 5), and Acceptors (<= 10).",
        "Veber Filter: Calculates Rotatable Bonds (<= 10) and Topological Polar Surface Area (TPSA <= 140 A^2).",
        "Pharmacokinetic Predictions: High vs. Low Gastrointestinal (GI) Absorption and Blood-Brain Barrier (BBB) Permeation.",
        "Drug-Likeness Scoring: Evaluates Abbot Bioavailability score and Synthetic Accessibility (SA) score estimation.",
        "Zero Extra Software Needed: Cytoscape requires complex ChemViz plugins; this platform computes ADMET instantly."
    ]
    for pt in admet_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    _add_card(s15, Inches(6.9), Inches(1.6), Inches(5.6), Inches(5.2), "Direct SIB Companion Tool Forwarding", ACCENT_PURPLE)
    tb = s15.shapes.add_textbox(Inches(7.1), Inches(2.2), Inches(5.2), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    sib_pts = [
        "Swiss Institute of Bioinformatics (SIB) Interoperability: Seamless one-click deep links with pre-filled SMILES structures.",
        "SwissADME: 1-click launch to inspect boiled-egg pharmacokinetic models, CYP450 enzyme inhibition, and bioavailability radars.",
        "SwissSimilarity: 1-click launch to screen commercial chemical libraries (ZINC, ChEMBL) for bioactive analogs.",
        "SwissTargetPrediction: 1-click launch to the official web server for external validation.",
        "Automated URL Encoding: Pre-encodes SMILES structures without requiring copy-pasting."
    ]
    for pt in sib_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)

    # =========================================================================
    # SLIDE 16: CONCLUSION & ROADMAP
    # =========================================================================
    s16 = prs.slides.add_slide(blank_layout)
    _set_slide_background(s16)
    _add_header(s16, "Conclusion: Redefining Computational Network Pharmacology")

    col_w = Inches(3.7)
    _add_card(s16, Inches(0.8), Inches(1.6), col_w, Inches(5.2), "Complete Independence", ACCENT_GREEN)
    tb = s16.shapes.add_textbox(Inches(0.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    c1_pts = [
        "100% Free of Cytoscape & Java: Eliminates fragile plugin installations and runtime errors.",
        "Pure Python & Web Stack: Runs on local workstations, high-performance computing clusters, or cloud web servers.",
        "Single-Click Launchers: Windows batch scripts launch the desktop GUI or modern web visualizer instantly."
    ]
    for pt in c1_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(12)

    _add_card(s16, Inches(4.8), Inches(1.6), col_w, Inches(5.2), "AI-Driven Scientific Rigor", ACCENT_CYAN)
    tb = s16.shapes.add_textbox(Inches(4.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    c2_pts = [
        "Deep Chemical Representations: ChemBERTa transformers and Molecular GNNs transcend rigid 2D fingerprints.",
        "Functional Mechanism Clarity: Agonist vs. Antagonist efficacy scores clarify pharmacological action.",
        "Rigorous Quality Filtering: Pre-render gatekeepers ensure only high-confidence interactions reach publication."
    ]
    for pt in c2_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(12)

    _add_card(s16, Inches(8.8), Inches(1.6), col_w, Inches(5.2), "Publication-Ready Output", ACCENT_GOLD)
    tb = s16.shapes.add_textbox(Inches(8.95), Inches(2.2), col_w - Inches(0.3), Inches(4.4))
    tf = tb.text_frame
    tf.word_wrap = True
    c3_pts = [
        "Publication Visual Layouts: Prefuse force-directed, yFiles organic, and concentric circular layouts.",
        "Comprehensive Multi-Sheet Excel: Automatically generates complete data packages for journals.",
        "Interactive HTML Artifacts: Standalone Pyvis physics canvases and Plotly sunbursts ready for supplementary data."
    ]
    for pt in c3_pts:
        p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
        p.text = "• " + pt
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(12)

    # Save presentation
    os.makedirs(os.path.dirname(os.path.abspath(output_pptx_path)), exist_ok=True)
    prs.save(output_pptx_path)
    print(f"[SUCCESS] Presentation saved successfully at: {output_pptx_path}")

    # Also save copy in Platform_Results
    results_dir = os.path.join(os.path.dirname(os.path.abspath(output_pptx_path)), "Platform_Results")
    if os.path.exists(results_dir):
        copy_path = os.path.join(results_dir, os.path.basename(output_pptx_path))
        prs.save(copy_path)
        print(f"[SUCCESS] Copy also saved to Platform_Results at: {copy_path}")

    return output_pptx_path


if __name__ == "__main__":
    workspace_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(workspace_dir, "Network_Pharmacology_Platform_AI_Edition_Presentation.pptx")
    create_deck(out_path)
