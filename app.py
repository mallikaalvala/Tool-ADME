import streamlit as st
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from io import BytesIO
import base64
import plotly.graph_objects as go
import plotly.express as px
from predictor import ADMEToxPredictor

# ── Safe Draw import (requires libXrender on Linux) ─────────────────────────
try:
    from rdkit.Chem import Draw
    from rdkit.Chem import rdDepictor
    rdDepictor.SetPreferCoordGen(True)
    _DRAW_AVAILABLE = True
except Exception:
    _DRAW_AVAILABLE = False

# ── SVG mol image via rdMolDraw2D (headless-safe alternative) ───────────────
def _mol_svg(mol, width=300, height=200):
    """Render molecule to SVG string — works without X11 / libXrender."""
    try:
        from rdkit.Chem.Draw import rdMolDraw2D
        from rdkit.Chem import rdDepictor
        rdDepictor.Compute2DCoords(mol)
        drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
        drawer.drawOptions().addStereoAnnotation = True
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        return drawer.GetDrawingText()
    except Exception:
        return None

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ADME/Tox Predictor",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #1a73e8, #0d47a1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #5f6368;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        border-left: 4px solid #1a73e8;
        margin-bottom: 0.5rem;
    }
    .pass-badge  { background:#e6f4ea; color:#137333; padding:3px 10px; border-radius:20px; font-weight:600; font-size:0.85rem; }
    .fail-badge  { background:#fce8e6; color:#c5221f; padding:3px 10px; border-radius:20px; font-weight:600; font-size:0.85rem; }
    .warn-badge  { background:#fef7e0; color:#b06000; padding:3px 10px; border-radius:20px; font-weight:600; font-size:0.85rem; }
    .section-title { font-size:1.2rem; font-weight:700; color:#1a73e8; margin-top:1rem; }
    div[data-testid="stHorizontalBlock"] { gap: 0.5rem; }
</style>
""", unsafe_allow_html=True)


# ─── Header ────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">🧬 ADME/Tox Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Predict Absorption · Distribution · Metabolism · Excretion · Toxicity from SMILES</p>', unsafe_allow_html=True)

# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/e/e4/Caffeine_molecule_ball.png/220px-Caffeine_molecule_ball.png", width=120)
    st.markdown("### ⚙️ Settings")
    show_mol_image   = st.checkbox("Show Molecule Image", value=True)
    show_radar       = st.checkbox("Show Radar Chart",    value=True)
    show_raw_descriptors = st.checkbox("Show Raw Descriptors", value=False)

    st.markdown("---")
    st.markdown("### 📋 Example SMILES")
    examples = {
        "Aspirin":      "CC(=O)Oc1ccccc1C(=O)O",
        "Caffeine":     "Cn1cnc2c1c(=O)n(c(=O)n2C)C",
        "Ibuprofen":    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
        "Paclitaxel":   "CC1=C2C(C(=O)C3(C(CC4C(C3C(C(=C2OC1)C(=O)O...)(...",
        "Penicillin G": "CC1(C(N2C(S1)C(C2=O)NC(=O)Cc3ccccc3)C(=O)O)C",
        "Ciprofloxacin":"C1CC1N2C=C(C(=O)c3cc(F)c(N4CCNCC4)cc32)C(=O)O",
    }
    selected = st.selectbox("Load example", ["-- select --"] + list(examples.keys()))

    st.markdown("---")
    st.markdown("**About**")
    st.caption(
        "Uses RDKit descriptors + published QSAR models "
        "(Lipinski, ESOL, BOILED-Egg, Egan, Veber, Muegge) "
        "for rapid in-silico profiling."
    )


# ─── Input ─────────────────────────────────────────────────────────────────────
default_smiles = examples.get(selected, "") if selected != "-- select --" else "CC(=O)Oc1ccccc1C(=O)O"

smiles_input = st.text_input(
    "🔬 Enter SMILES string",
    value=default_smiles,
    placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O  (Aspirin)",
)

col_run, col_clear = st.columns([1, 5])
run_btn   = col_run.button("▶ Predict", type="primary", use_container_width=True)
col_clear.button("🗑 Clear", use_container_width=False)

# Support multi-SMILES batch
st.markdown("**Or batch-predict (one SMILES per line):**")
batch_input = st.text_area("Batch SMILES", height=80, placeholder="SMILES1\nSMILES2\n...")
batch_btn   = st.button("▶ Batch Predict", use_container_width=False)


# ─── Helpers ───────────────────────────────────────────────────────────────────
def badge(val, good="pass"):
    if good == "pass":
        return f'<span class="pass-badge">✔ {val}</span>'
    elif good == "fail":
        return f'<span class="fail-badge">✘ {val}</span>'
    else:
        return f'<span class="warn-badge">⚠ {val}</span>'


def mol_to_image_b64(mol, size=(300, 200)):
    """PNG via Draw (needs libXrender) — only used when available."""
    img = Draw.MolToImage(mol, size=size)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def render_mol_image(mol, size=(300, 200)):
    """Render molecule image; SVG preferred (headless-safe), PNG fallback."""
    svg = _mol_svg(mol, width=size[0], height=size[1])
    if svg:
        # embed SVG inline — no X11 needed
        b64 = base64.b64encode(svg.encode()).decode()
        st.markdown(
            f'<img src="data:image/svg+xml;base64,{b64}" '
            f'style="border-radius:10px;border:1px solid #ddd;width:100%;background:#fff">',
            unsafe_allow_html=True,
        )
    elif _DRAW_AVAILABLE:
        b64 = mol_to_image_b64(mol, size=size)
        st.markdown(
            f'<img src="data:image/png;base64,{b64}" '
            f'style="border-radius:10px;border:1px solid #ddd;width:100%">',
            unsafe_allow_html=True,
        )
    else:
        st.info("🔬 Molecule image unavailable in this environment.")


def render_results(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        st.error("❌ Invalid SMILES. Please check your input.")
        return

    predictor = ADMEToxPredictor(mol)
    results   = predictor.predict_all()

    # ── Molecule image + basic info ──────────────────────────────────────────
    c1, c2 = st.columns([1, 2])
    with c1:
        if show_mol_image:
            render_mol_image(mol)
        st.markdown(f"**Formula:** `{results['formula']}`")
        st.markdown(f"**MW:** `{results['MW']:.2f} g/mol`")
        st.markdown(f"**InChIKey:** `{results['inchikey']}`")

    with c2:
        # Druglikeness badges
        st.markdown('<p class="section-title">🏷 Druglikeness Filters</p>', unsafe_allow_html=True)
        filters = results["filters"]
        cols = st.columns(3)
        for i, (name, val) in enumerate(filters.items()):
            g = "pass" if val else "fail"
            cols[i % 3].markdown(f"{badge(name, g)}", unsafe_allow_html=True)

        st.markdown('<p class="section-title">📊 Physicochemical Properties</p>', unsafe_allow_html=True)
        pc = results["physicochemical"]
        df_pc = pd.DataFrame(pc.items(), columns=["Property", "Value"])
        df_pc["Value"] = df_pc["Value"].apply(lambda x: f"{x:.3f}" if isinstance(x, float) else str(x))
        st.dataframe(df_pc, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── ADME ────────────────────────────────────────────────────────────────
    st.markdown('<p class="section-title">💊 ADME Predictions</p>', unsafe_allow_html=True)
    t1, t2, t3, t4 = st.tabs(["🫁 Absorption", "🩸 Distribution", "⚗️ Metabolism", "🚽 Excretion"])

    with t1:
        abs_res = results["absorption"]
        for k, v in abs_res.items():
            col_a, col_b = st.columns([3, 2])
            col_a.write(f"**{k}**")
            if isinstance(v, bool):
                col_b.markdown(badge(str(v), "pass" if v else "fail"), unsafe_allow_html=True)
            elif isinstance(v, float):
                col_b.write(f"`{v:.3f}`")
            else:
                col_b.write(f"`{v}`")

    with t2:
        dist_res = results["distribution"]
        for k, v in dist_res.items():
            col_a, col_b = st.columns([3, 2])
            col_a.write(f"**{k}**")
            if isinstance(v, bool):
                col_b.markdown(badge(str(v), "pass" if v else "warn"), unsafe_allow_html=True)
            elif isinstance(v, float):
                col_b.write(f"`{v:.3f}`")
            else:
                col_b.write(f"`{v}`")

    with t3:
        met_res = results["metabolism"]
        st.write("**CYP450 Inhibition Predictions:**")
        met_df = pd.DataFrame([
            {"Enzyme": k, "Inhibitor": "Yes" if v else "No",
             "Risk": "⚠️ High" if v else "✅ Low"}
            for k, v in met_res.items()
        ])
        st.dataframe(met_df, use_container_width=True, hide_index=True)

    with t4:
        exc_res = results["excretion"]
        for k, v in exc_res.items():
            col_a, col_b = st.columns([3, 2])
            col_a.write(f"**{k}**")
            if isinstance(v, float):
                col_b.write(f"`{v:.3f}`")
            else:
                col_b.write(f"`{v}`")

    st.markdown("---")

    # ── Toxicity ────────────────────────────────────────────────────────────
    st.markdown('<p class="section-title">☠️ Toxicity Predictions</p>', unsafe_allow_html=True)
    tox = results["toxicity"]

    tox_cols = st.columns(3)
    tox_items = list(tox.items())
    for idx, (k, v) in enumerate(tox_items):
        with tox_cols[idx % 3]:
            is_toxic = v["toxic"] if isinstance(v, dict) else bool(v)
            val_str  = v["value"] if isinstance(v, dict) else str(v)
            color    = "#fce8e6" if is_toxic else "#e6f4ea"
            icon     = "🔴" if is_toxic else "🟢"
            st.markdown(
                f'<div style="background:{color};border-radius:8px;padding:0.7rem;margin-bottom:0.5rem">'
                f'{icon} <b>{k}</b><br>'
                f'<span style="font-size:0.85rem">{val_str}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ── Radar chart ─────────────────────────────────────────────────────────
    if show_radar:
        st.markdown("---")
        st.markdown('<p class="section-title">📡 Pharmacokinetic Radar</p>', unsafe_allow_html=True)
        radar_data  = results["radar"]
        categories  = list(radar_data.keys())
        values      = list(radar_data.values())

        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=values + [values[0]],
            theta=categories + [categories[0]],
            fill="toself",
            fillcolor="rgba(26,115,232,0.2)",
            line=dict(color="#1a73e8", width=2),
            name="Compound",
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            showlegend=False,
            margin=dict(l=40, r=40, t=40, b=40),
            height=380,
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Raw descriptors ─────────────────────────────────────────────────────
    if show_raw_descriptors:
        st.markdown("---")
        st.markdown('<p class="section-title">🔢 Raw RDKit Descriptors</p>', unsafe_allow_html=True)
        raw_df = pd.DataFrame(results["raw_descriptors"].items(), columns=["Descriptor", "Value"])
        raw_df["Value"] = raw_df["Value"].apply(lambda x: f"{x:.4f}" if isinstance(x, float) else str(x))
        st.dataframe(raw_df, use_container_width=True, hide_index=True, height=300)

    # ── Download ─────────────────────────────────────────────────────────────
    st.markdown("---")
    flat = {"SMILES": smiles, "Formula": results["formula"], "MW": results["MW"], "InChIKey": results["inchikey"]}
    flat.update({k: str(v) for k, v in results["physicochemical"].items()})
    flat.update({k: str(v) for k, v in results["absorption"].items()})
    flat.update({k: str(v) for k, v in results["distribution"].items()})
    flat.update({k: str(v) for k, v in results["metabolism"].items()})
    flat.update({k: str(v) for k, v in results["excretion"].items()})
    flat.update({k: str(v["toxic"] if isinstance(v, dict) else v) for k, v in results["toxicity"].items()})
    dl_df = pd.DataFrame([flat])
    csv = dl_df.to_csv(index=False)
    st.download_button("⬇️ Download Results (CSV)", data=csv, file_name="adme_tox_results.csv", mime="text/csv")


# ─── Run single ────────────────────────────────────────────────────────────────
if run_btn and smiles_input.strip():
    with st.spinner("Computing ADME/Tox properties…"):
        render_results(smiles_input.strip())

# ─── Batch ─────────────────────────────────────────────────────────────────────
elif batch_btn and batch_input.strip():
    smiles_list = [s.strip() for s in batch_input.strip().splitlines() if s.strip()]
    rows = []
    predictor_cls = ADMEToxPredictor

    with st.spinner(f"Processing {len(smiles_list)} molecules…"):
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                rows.append({"SMILES": smi, "Status": "Invalid"})
                continue
            p = predictor_cls(mol)
            r = p.predict_all()
            row = {"SMILES": smi, "Status": "OK", "Formula": r["formula"], "MW": f"{r['MW']:.2f}"}
            row.update({k: f"{v:.3f}" if isinstance(v, float) else str(v)
                        for k, v in r["physicochemical"].items()})
            row["GI_Absorption"]   = r["absorption"].get("GI Absorption", "")
            row["BBB_Penetration"] = r["distribution"].get("BBB Penetrant", "")
            row["hERG_Risk"]       = r["toxicity"].get("hERG Cardiotoxicity", {}).get("value", "")
            row["AMES_Mutagenicity"]= r["toxicity"].get("AMES Mutagenicity", {}).get("value", "")
            row["Acute_Oral_Tox"]  = r["toxicity"].get("Acute Oral Toxicity", {}).get("value", "")
            rows.append(row)

    batch_df = pd.DataFrame(rows)
    st.dataframe(batch_df, use_container_width=True, hide_index=True)
    csv = batch_df.to_csv(index=False)
    st.download_button("⬇️ Download Batch Results (CSV)", data=csv,
                       file_name="batch_adme_tox.csv", mime="text/csv")

else:
    if not run_btn and not batch_btn:
        st.info("👆 Enter a SMILES string and click **▶ Predict** to get started.")
