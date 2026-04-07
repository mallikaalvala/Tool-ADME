# 🧬 ADME/Tox Predictor — Streamlit App

Predict **Absorption, Distribution, Metabolism, Excretion, and Toxicity (ADME/Tox)** 
properties for any drug-like molecule directly from its SMILES string.

---

## 📁 Files

| File | Description |
|---|---|
| `app.py` | Main Streamlit UI |
| `predictor.py` | All ADME/Tox prediction logic (RDKit + QSAR models) |
| `requirements.txt` | Python dependencies |

---

## 🚀 Quick Start

### 1. Clone / download the folder
```bash
git clone <your-repo>
cd adme_tox_app
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

The app opens at **http://localhost:8501** by default.

---

## ☁️ Deploy on Streamlit Community Cloud

1. Push the folder contents to a **GitHub repository**.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Point to your repo / branch / `app.py`.
4. Click **Deploy** — done!

> **Note:** `rdkit` is available as `rdkit` on PyPI (≥ 2022.9). 
> Streamlit Cloud automatically installs from `requirements.txt`.

---

## 🔬 Predicted Properties

### Physicochemical
| Property | Description |
|---|---|
| MW | Molecular weight |
| LogP | Lipophilicity (Wildman-Crippen) |
| HBD / HBA | H-bond donors & acceptors |
| TPSA | Topological Polar Surface Area |
| Fsp3 | Fraction of sp3 carbons |
| QED | Quantitative Estimate of Drug-likeness |
| ESOL LogS | Predicted aqueous solubility (Delaney 2004) |

### Druglikeness Filters
- **Lipinski Ro5** — Oral bioavailability filter
- **Veber** — Oral bioavailability (rotatable bonds + TPSA)
- **Egan** — Oral absorption (WLOGP + TPSA)
- **Muegge** — Lead-like filter
- **Ghose** — Drug-like filter
- **Lead-like** — Fragment/lead optimization filter

### ADME
| Category | Properties |
|---|---|
| Absorption | GI Absorption, Oral Bioavailability, P-gp Substrate, Caco-2, BCS Class |
| Distribution | BBB Penetration, VDss, Plasma Protein Binding, CNS MPO Score |
| Metabolism | CYP1A2/2C9/2C19/2D6/3A4 inhibition |
| Excretion | Renal clearance class, Half-life class |

### Toxicity
| Endpoint | Model Basis |
|---|---|
| hERG Cardiotoxicity | Aronov 2008 + physicochemical rules |
| AMES Mutagenicity | Kazius 2005 structural alerts |
| Acute Oral Toxicity (LD50) | Zhu 2009 GHS class predictor |
| Hepatotoxicity | DILIrank-derived SMARTS alerts |
| Skin Sensitization | Enoch 2012 reactive group alerts |
| Carcinogenicity | Benigni/Bossa SMARTS rules |
| Respiratory Toxicity | Reactive group alerts |
| Eye Irritation | Physicochemical / charge-based rules |

---

## 📚 References

- Delaney JS. (2004) *ESOL: Estimating Aqueous Solubility Directly from Molecular Structure*. J Chem Inf Comput Sci.
- Lipinski CA et al. (2001) *Experimental and computational approaches to estimate solubility and permeability*. Adv Drug Deliv Rev.
- Di L et al. (2009) *BOILED-Egg* BBB/GI model. Eur J Med Chem.
- Wager TT et al. (2010) *Moving Beyond Rules: The Development of a Central Nervous System Multiparameter Optimization (CNS MPO) Approach*. ACS Chem Neurosci.
- Kazius J et al. (2005) *Derivation and Validation of Toxicophores for Mutagenicity Prediction*. J Med Chem.
- Aronov AM. (2008) *Predictive in silico modeling for hERG channel blockers*. Drug Discov Today.
- Zhu H et al. (2009) *Classification of Acute Oral Toxicity*. Chem Res Toxicol.

---

## ⚠️ Disclaimer

These predictions are **in-silico estimates** for early-stage drug discovery use only.  
They should **not** replace experimental ADME/Tox assays or clinical assessment.
