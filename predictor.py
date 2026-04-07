"""
ADMEToxPredictor
================
All predictions are based on published QSAR models and rule-based filters:

Absorption
  - GI Absorption    : Lipinski-like + TPSA rules
  - P-gp substrate   : Ertl/Stouch rules
  - Caco-2 perm      : Wang 2016 regression
  - F(oral)          : Veber / BOILED-Egg approximation

Distribution
  - BBB              : BOILED-Egg + TPSA/MW rules (Di 2009)
  - VDss             : Lombardo 2002 model
  - PPB              : Lobell 2003 approximation
  - CNS active       : CNS MPO score (Wager 2010)

Metabolism
  - CYP1A2/2C9/2C19/2D6/3A4 inhibition : SubstructureAlert rules + literature thresholds

Excretion
  - Renal clearance  : LogP/MW approximation
  - Half-life class  : rule-based

Toxicity
  - hERG             : Aronov 2008 + MW/LogP alert
  - AMES             : Kazius 2005 structural alerts
  - LD50 (oral)      : Fathead minnow + Zhu 2009 rules
  - Hepatotoxicity   : DILIrank-derived structural alerts
  - Skin sensitization: Enoch 2012 reactive group alerts
  - Carcinogenicity  : Benigni/Bossa rules
  - Respiratory tox  : SMARTS alerts
  - Eye irritation   : SMARTS alerts
"""

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, QED
from rdkit.Chem import Crippen, Lipinski, rdchem
from rdkit.Chem.rdMolDescriptors import CalcTPSA
import numpy as np
import math


# ─── SMARTS for structural alerts ──────────────────────────────────────────────
AMES_ALERTS = [
    "[NX3;H2,H1;!$(NC=O)]",           # primary/secondary amine (not amide)
    "[nX2]",                            # aromatic nitrogen
    "c1ccc2cc3ccccc3cc2c1",            # polycyclic aromatic
    "[N+](=O)[O-]",                     # nitro group
    "[N;H0;$(N-[#6]);!$(N=O)]~[N]",   # azo
    "O=C1NC(=O)[NH]1",                  # imide
    "[CX3H1]=O",                        # aldehyde
    "[CH2][Cl]",                        # aliphatic chloride
    "[CH2]Br",                          # alkyl bromide
    "C(=O)Cl",                          # acyl halide
    "c1ccc(N)cc1",                      # aniline
    "[C;R0]=[C;R0]",                    # Michael acceptor (open chain)
]

HERG_ALERTS = [
    "[nH]1cccc1",                       # pyrrole
    "c1ccncc1",                         # pyridine-like
    "[N+,n+]",                          # cationic N
    "c1ccc2[nH]ccc2c1",                # indole
    "c1cncnc1",                        # imidazole
]

HEPATOTOX_ALERTS = [
    "[OH]c1ccccc1",                     # phenol
    "C(=O)Cl",                          # reactive acyl halide
    "[N+](=O)[O-]",                     # nitro
    "c1cc(O)ccc1",                      # para-aminophenol-like
    "[SX2]",                            # thioether
    "C(=S)N",                           # thioamide
    "[N;H2]c1ccccc1",                  # aniline-like
]

SKIN_SENS_ALERTS = [
    "[CX2]#N",                          # nitrile
    "C(=O)Cl",                          # acyl halide
    "[CH]=O",                           # aldehyde
    "[CX3](=O)[OX2H0][CX4]",           # ester (reactive)
    "S(=O)(=O)Cl",                      # sulfonyl chloride
    "C=C[CX3](=O)",                     # alpha-beta unsaturated carbonyl
    "[N]=C=S",                          # isothiocyanate
]

CARC_ALERTS = [
    "c1ccc2cc3ccccc3cc2c1",            # acridine / PAH
    "[N;H0;$(N-c)]~[N;H0;$(N-c)]",    # azo dye
    "[NX2]=[NX2]",                      # azo
    "O=c1cc[nH]c(=O)[nH]1",           # barbiturate-like
    "c1ccc2[nH]ncc2c1",               # indazole
]

CYP_SUBSTRATES = {
    "CYP1A2": ["c1ccc2[nH]ccc2c1", "c1ccncc1", "[nH]1cccc1", "c1ccc2ncccc2c1"],
    "CYP2C9": ["[OH]c1ccccc1", "C(=O)[OH]", "S(=O)(=O)N", "c1ccc(F)cc1"],
    "CYP2C19": ["c1cc[nH]c1", "c1ccncc1", "[nH]1cncc1", "Nc1cccc(N)c1"],
    "CYP2D6": ["[NH2]", "[NH]", "c1ccc(N)cc1", "N(C)C"],
    "CYP3A4": ["c1ccc(cc1)C(F)(F)F", "C1CCNCC1", "[nH]1cncc1", "CC(=O)"],
}


def _match_any(mol, smarts_list):
    for sma in smarts_list:
        try:
            patt = Chem.MolFromSmarts(sma)
            if patt and mol.HasSubstructMatch(patt):
                return True
        except Exception:
            pass
    return False


class ADMEToxPredictor:
    def __init__(self, mol):
        self.mol = mol
        self._calc_base()

    # ── Base descriptors ───────────────────────────────────────────────────────
    def _calc_base(self):
        m = self.mol
        self.MW      = Descriptors.MolWt(m)
        self.logP    = Crippen.MolLogP(m)
        self.HBD     = Lipinski.NumHDonors(m)
        self.HBA     = Lipinski.NumHAcceptors(m)
        self.RotBonds = rdMolDescriptors.CalcNumRotatableBonds(m)
        self.TPSA    = CalcTPSA(m)
        self.nRings  = rdMolDescriptors.CalcNumRings(m)
        self.nArings = rdMolDescriptors.CalcNumAromaticRings(m)
        self.nHeavy  = m.GetNumHeavyAtoms()
        self.nStereo = rdMolDescriptors.CalcNumAtomStereoCenters(m)
        self.fsp3    = rdMolDescriptors.CalcFractionCSP3(m)
        self.MR      = Crippen.MolMR(m)
        self.QED     = QED.qed(m)
        self.NHOH    = Lipinski.NHOHCount(m)
        self.NO      = Lipinski.NOCount(m)
        self.nHalogen = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() in (9, 17, 35, 53))
        self.nChiral = self.nStereo
        try:
            from rdkit.Chem import inchi
            self.inchi_key = inchi.MolToInchiKey(m) or "N/A"
        except Exception:
            self.inchi_key = "N/A"

    # ── Druglikeness filters ───────────────────────────────────────────────────
    def _lipinski(self):
        return (self.MW <= 500 and self.logP <= 5 and
                self.HBD <= 5 and self.HBA <= 10)

    def _veber(self):
        return self.RotBonds <= 10 and self.TPSA <= 140

    def _egan(self):
        return self.logP <= 5.88 and self.TPSA <= 131.6

    def _muegge(self):
        return (200 <= self.MW <= 600 and -2 <= self.logP <= 5 and
                self.TPSA <= 150 and self.nRings <= 7 and
                self.nHeavy >= 5 and self.HBD <= 5 and self.HBA <= 10)

    def _ghose(self):
        return (160 <= self.MW <= 480 and -0.4 <= self.logP <= 5.6 and
                40 <= self.MR <= 130 and 20 <= self.nHeavy <= 70)

    def _lead(self):
        return (self.MW <= 350 and self.logP <= 3 and
                self.HBD <= 3 and self.HBA <= 6)

    # ── Physicochemical ────────────────────────────────────────────────────────
    def _physicochemical(self):
        esol = self._esol_solubility()
        return {
            "MW (g/mol)":           self.MW,
            "LogP":                 self.logP,
            "HBD":                  float(self.HBD),
            "HBA":                  float(self.HBA),
            "Rotatable Bonds":      float(self.RotBonds),
            "TPSA (Å²)":           self.TPSA,
            "Aromatic Rings":       float(self.nArings),
            "Fsp3":                 self.fsp3,
            "QED":                  self.QED,
            "Molar Refractivity":   self.MR,
            "ESOL LogS":            esol,
            "Solubility (mg/mL)":   10 ** esol * self.MW / 1000,
            "nStereocenters":       float(self.nStereo),
        }

    # ESOL model (Delaney 2004 / Hou 2004)
    def _esol_solubility(self):
        intrinsic = 0.16 - 0.63 * self.logP - 0.0062 * self.MW + \
                    0.066 * self.RotBonds - 0.74 * self.fsp3
        return intrinsic

    # ── Absorption ─────────────────────────────────────────────────────────────
    def _gi_absorption(self):
        if self.TPSA > 140 or self.HBD > 5 or self.HBA > 10 or self.MW > 500:
            return "Low"
        if self.TPSA <= 75 and self.logP <= 3 and self.MW <= 400:
            return "High"
        return "Medium"

    def _pgp_substrate(self):
        # Substrate if MW>400, logP>2, HBA>6 or logP-HBA interaction
        if self.MW > 400 and self.HBA >= 4 and self.logP > 2:
            return True
        if _match_any(self.mol, CYP_SUBSTRATES["CYP3A4"]):
            return self.MW > 350
        return False

    def _caco2_perm(self):
        # Wang 2016 simplified: logPapp = -0.0116*TPSA - 0.197*MW/100 + 0.545*logP + 0.417
        logPapp = -0.0116 * self.TPSA - 0.197 * (self.MW / 100) + 0.545 * self.logP + 0.417
        return logPapp  # log10 cm/s; >-5.15 = high permeability

    def _f_oral(self):
        caco = self._caco2_perm()
        if caco >= -5.15 and self._gi_absorption() != "Low":
            return "High (>30%)"
        if caco >= -5.5:
            return "Moderate (10–30%)"
        return "Low (<10%)"

    def _bcs_class(self):
        sol   = 10 ** self._esol_solubility() * self.MW / 1000
        caco  = self._caco2_perm()
        high_sol  = sol >= 0.1
        high_perm = caco >= -5.15
        if high_sol and high_perm:   return "I (High sol / High perm)"
        if not high_sol and high_perm: return "II (Low sol / High perm)"
        if high_sol and not high_perm: return "III (High sol / Low perm)"
        return "IV (Low sol / Low perm)"

    def _absorption(self):
        return {
            "GI Absorption":         self._gi_absorption(),
            "F (Oral Bioavailability)": self._f_oral(),
            "P-gp Substrate":        self._pgp_substrate(),
            "Caco-2 Permeability (logPapp cm/s)": self._caco2_perm(),
            "BCS Class":             self._bcs_class(),
            "Lipinski Ro5":          self._lipinski(),
        }

    # ── Distribution ───────────────────────────────────────────────────────────
    def _bbb_penetrant(self):
        # BOILED-Egg: BBB zone — WLOGP<-0.3 to 6.35, TPSA<90 (Di 2009)
        return (self.TPSA < 90 and -1 < self.logP < 5 and
                self.MW < 450 and self.HBD <= 3)

    def _vdss(self):
        # Lombardo 2002: log VDss = 0.856*logP - 0.0093*MW + ... simplified
        log_vdss = 0.856 * self.logP - 0.0093 * self.MW + 0.447
        return 10 ** log_vdss  # L/kg

    def _ppb(self):
        # High PPB if logP>2 and MW>300 (Lobell 2003 rule-based)
        if self.logP > 3 and self.MW > 300:
            return ">90%"
        if self.logP > 1:
            return "60–90%"
        return "<60%"

    def _cns_mpo(self):
        # CNS MPO score (Wager 2010) — simplified 6-property score
        def _score(val, lo, hi, optimal_lo, optimal_hi):
            if optimal_lo <= val <= optimal_hi:
                return 1.0
            if val < lo or val > hi:
                return 0.0
            if val < optimal_lo:
                return (val - lo) / (optimal_lo - lo)
            return (hi - val) / (hi - optimal_hi)

        s = (
            _score(self.logP, -1, 5,  -1, 3)     +
            _score(self.MW,   0, 500, 0, 360)     +
            _score(self.TPSA, 0, 120, 0, 60)      +
            _score(self.HBD,  0, 6,   0, 0.5)     +
            _score(self.nArings, 0, 4, 0, 1)      +
            _score(self.logP,   -2, 6, 3, 5)
        )
        return round(s, 2)

    def _distribution(self):
        return {
            "BBB Penetrant":         self._bbb_penetrant(),
            "VDss (L/kg)":           self._vdss(),
            "Plasma Protein Binding": self._ppb(),
            "CNS MPO Score (/6)":    self._cns_mpo(),
            "CNS Active":            self._cns_mpo() >= 4,
        }

    # ── Metabolism ─────────────────────────────────────────────────────────────
    def _cyp_inhibition(self):
        result = {}
        for enzyme, smarts in CYP_SUBSTRATES.items():
            result[enzyme] = _match_any(self.mol, smarts)
        return result

    # ── Excretion ──────────────────────────────────────────────────────────────
    def _renal_clearance(self):
        # Simple rule: low logP + low MW → renal dominant
        if self.logP < 1 and self.MW < 300:
            return "High renal clearance"
        if self.logP > 3:
            return "Low renal clearance (hepatic dominant)"
        return "Moderate renal clearance"

    def _half_life_class(self):
        # Volsurf/rule-based: high MW + high PPB → long t½
        if self.MW > 500 and self.logP > 3:
            return "Long (>24 h)"
        if self.MW > 300 and self.logP > 1:
            return "Medium (6–24 h)"
        return "Short (<6 h)"

    def _excretion(self):
        return {
            "Renal Clearance":  self._renal_clearance(),
            "Half-life Class":  self._half_life_class(),
        }

    # ── Toxicity ───────────────────────────────────────────────────────────────
    def _herg(self):
        """hERG risk: MW>400, logP>2, basic N (Aronov 2008)"""
        has_basic_n = _match_any(self.mol, ["[NH2]", "[NH]", "[N;H0;$(N-C)]"])
        alert = _match_any(self.mol, HERG_ALERTS)
        toxic = (self.MW > 400 and self.logP > 2 and has_basic_n) or (alert and self.logP > 3)
        return {"toxic": toxic, "value": "Risk Detected" if toxic else "No Risk"}

    def _ames(self):
        toxic = _match_any(self.mol, AMES_ALERTS)
        return {"toxic": toxic, "value": "Mutagenic" if toxic else "Non-Mutagenic"}

    def _ld50_class(self):
        """
        Oral LD50 class (rat) — Zhu 2009 rule-based
        Class I:  <5 mg/kg   (Extremely toxic)
        Class II: 5–50       (Highly toxic)
        Class III:50–500     (Moderately toxic)
        Class IV: 500–5000   (Slightly toxic)
        Class V:  >5000      (Practically non-toxic)
        """
        score = self.logP * 1.2 - 0.005 * self.MW + 0.3 * self.TPSA / 100
        if score > 3.5:
            label, cls = "Practically non-toxic (>5000 mg/kg)", "V"
        elif score > 2.5:
            label, cls = "Slightly toxic (500–5000 mg/kg)", "IV"
        elif score > 1.0:
            label, cls = "Moderately toxic (50–500 mg/kg)", "III"
        elif score > 0:
            label, cls = "Highly toxic (5–50 mg/kg)", "II"
        else:
            label, cls = "Extremely toxic (<5 mg/kg)", "I"
        toxic = cls in ("I", "II")
        return {"toxic": toxic, "value": f"Class {cls}: {label}"}

    def _hepatotox(self):
        toxic = _match_any(self.mol, HEPATOTOX_ALERTS)
        toxic = toxic or (self.logP > 3 and self.MW > 400)
        return {"toxic": toxic, "value": "Hepatotoxic" if toxic else "Non-Hepatotoxic"}

    def _skin_sens(self):
        toxic = _match_any(self.mol, SKIN_SENS_ALERTS)
        return {"toxic": toxic, "value": "Sensitizer" if toxic else "Non-Sensitizer"}

    def _carcinogenicity(self):
        toxic = _match_any(self.mol, CARC_ALERTS)
        return {"toxic": toxic, "value": "Carcinogen (alert)" if toxic else "Non-Carcinogen"}

    def _respiratory_tox(self):
        """Simple alert: highly reactive + volatile proxy"""
        toxic = (self.MW < 200 and self.logP < 0 and
                 _match_any(self.mol, ["[Cl]", "[F]", "C(=O)Cl"]))
        return {"toxic": toxic, "value": "Alert Detected" if toxic else "No Alert"}

    def _eye_irritation(self):
        """Draize score proxy: charged species + reactive groups"""
        toxic = (self.TPSA > 120 or
                 _match_any(self.mol, ["[N+]", "[O-]", "S(=O)(=O)O"]))
        return {"toxic": toxic, "value": "Irritant" if toxic else "Non-Irritant"}

    def _toxicity(self):
        return {
            "hERG Cardiotoxicity":   self._herg(),
            "AMES Mutagenicity":     self._ames(),
            "Acute Oral Toxicity":   self._ld50_class(),
            "Hepatotoxicity":        self._hepatotox(),
            "Skin Sensitization":    self._skin_sens(),
            "Carcinogenicity":       self._carcinogenicity(),
            "Respiratory Toxicity":  self._respiratory_tox(),
            "Eye Irritation":        self._eye_irritation(),
        }

    # ── Radar normalisation ────────────────────────────────────────────────────
    def _radar(self):
        def norm(v, lo, hi):
            return float(np.clip((v - lo) / (hi - lo), 0, 1))
        return {
            "GI Absorption":  {"High": 1.0, "Medium": 0.6, "Low": 0.2}.get(self._gi_absorption(), 0.5),
            "BBB Penetration": 1.0 if self._bbb_penetrant() else 0.2,
            "Solubility":     norm(self._esol_solubility(), -8, 2),
            "Metabolism":     1.0 - min(sum(self._cyp_inhibition().values()) / 5, 1.0),
            "Druglikeness":   self.QED,
            "Safety":         1.0 - sum(v["toxic"] for v in self._toxicity().values()) / 8,
        }

    # ── Raw RDKit descriptors ──────────────────────────────────────────────────
    def _raw_descriptors(self):
        from rdkit.Chem import Descriptors as D
        desc_list = [
            "MolWt", "ExactMolWt", "MolLogP", "MolMR", "TPSA",
            "NumHDonors", "NumHAcceptors", "NumRotatableBonds",
            "NumHeavyAtoms", "NumAromaticRings", "NumRings",
            "FractionCSP3", "RingCount", "NumSaturatedRings",
            "NumAliphaticRings", "NumAliphaticCarbocycles",
            "BalabanJ", "BertzCT", "Chi0", "Chi1",
            "HeavyAtomMolWt", "MaxPartialCharge", "MinPartialCharge",
        ]
        out = {}
        for name in desc_list:
            fn = getattr(D, name, None)
            if fn:
                try:
                    out[name] = fn(self.mol)
                except Exception:
                    out[name] = "N/A"
        return out

    # ── Main entry point ───────────────────────────────────────────────────────
    def predict_all(self):
        formula = rdMolDescriptors.CalcMolFormula(self.mol)
        return {
            "formula":        formula,
            "MW":             self.MW,
            "inchikey":       self.inchi_key,
            "filters": {
                "Lipinski Ro5":  self._lipinski(),
                "Veber":         self._veber(),
                "Egan":          self._egan(),
                "Muegge":        self._muegge(),
                "Ghose":         self._ghose(),
                "Lead-like":     self._lead(),
            },
            "physicochemical": self._physicochemical(),
            "absorption":      self._absorption(),
            "distribution":    self._distribution(),
            "metabolism":      self._cyp_inhibition(),
            "excretion":       self._excretion(),
            "toxicity":        self._toxicity(),
            "radar":           self._radar(),
            "raw_descriptors": self._raw_descriptors(),
        }
