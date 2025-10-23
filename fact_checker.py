# Combined Phase 1 (EDA/setup) + Phase 2 (baseline inference) for utahnlp/x-fact
# Stops at prediction (no files/plots). Run: python xfact_phase1_phase2_combined.py

import re
from typing import Dict, List, Tuple

import pandas as pd
from datasets import load_dataset
from tqdm import tqdm

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ---------------------------------------------------
# CONFIG — tweak these for quick experiments
# ---------------------------------------------------
SUBSET = "all_languages"   # e.g., "all_languages", or "hi", "fr", "pt", "ta", ...
SPLIT = "dev"              # "train" / "dev" / "test" / "ood" / "zeroshot"
MAX_SAMPLES = 500          # set to None to use full split
MODEL_NAME = "joeddav/xlm-roberta-large-xnli"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SHOW_PRED_EXAMPLES = 8     # how many prediction rows to print
TRUNC = 180                # text truncation for display

# ---------------------------------------------------
# Phase 1 — Label normalization helpers
# ---------------------------------------------------
TRUE_PATTERNS = [
    r"\btrue\b", r"\bmostly\s*true\b", r"\bcorrect\b",
    r"\bverdadeir[oa]\b", r"\bciert[oa]\b", r"\bvero\b",
    r"\baccurate\b", r"\bdogr[ua]\b", r"\bправда\b"
]
FALSE_PATTERNS = [
    r"\bfalse\b", r"\bmostly\s*false\b", r"\bincorrect\b",
    r"\bfals[oa]\b", r"\bmentira\b",
    r"\bغلط\b", r"\bложь\b", r"\bневерн[оая]\b"
]

def normalize_label(raw: str) -> str:
    if raw is None:
        return "NEI"
    s = str(raw).strip().lower()
    if any(re.search(p, s) for p in TRUE_PATTERNS):
        return "SUPPORTS"
    if any(re.search(p, s) for p in FALSE_PATTERNS):
        return "REFUTES"
    return "NEI"

# ---------------------------------------------------
# Phase 2 — Multilingual NLI verifier
# ---------------------------------------------------
class XNLIVerifier:
    """
    Multilingual NLI over (claim, evidence) -> {SUPPORTS, REFUTES, NEI} with confidence.
    Uses XNLI head: 0=contradiction, 1=neutral, 2=entailment.
    """
    def _init_(self, model_name: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(DEVICE)
        self.id2label = {0: "contradiction", 1: "neutral", 2: "entailment"}

    @torch.no_grad()
    def predict(self, claim: str, evidence: str) -> Tuple[str, float]:
        if not isinstance(evidence, str) or len(evidence.strip()) == 0:
            return "NEI", 0.0
        inputs = self.tokenizer(claim, evidence, truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
        logits = self.model(**inputs).logits
        probs = F.softmax(logits, dim=-1)[0].detach().cpu().tolist()  # [contradiction, neutral, entailment]
        idx = int(torch.argmax(logits, dim=-1)[0])
        if idx == 2:
            return "SUPPORTS", float(probs[2])
        elif idx == 0:
            return "REFUTES", float(probs[0])
        else:
            return "NEI", float(probs[1])

# ---------------------------------------------------
# Load X-FACT and do a tiny EDA preview
# ---------------------------------------------------
print(f"Loading utahnlp/x-fact subset='{SUBSET}', split='{SPLIT}' ...")
ds = load_dataset("utahnlp/x-fact", SUBSET, split=SPLIT)
if MAX_SAMPLES is not None and len(ds) > MAX_SAMPLES:
    ds = ds.shuffle(seed=42).select(range(MAX_SAMPLES))

def to_row(r) -> Dict:
    evidences = [r.get(f"evidence_{i}") for i in range(1, 5 + 1)]
    evidences = [
        e for e in evidences
        if isinstance(e, str) and len(e.strip()) > 0 and e.strip() != "<DUMMY_EVIDENCE>"
    ]
    if not evidences:
        evidences = [""]  # ensures a graceful NEI when no evidence text
    return {
        "language": r.get("language", ""),
        "claim": r.get("claim", ""),
        "label_raw": r.get("label", ""),
        "label_norm": normalize_label(r.get("label", "")),
        "evidences": evidences
    }

rows = [to_row(r) for r in ds]
df = pd.DataFrame(rows)


# ---- Phase 1: quick EDA (printed only) ----
print("\n=== PHASE 1: QUICK EDA ===")
print(f"Rows loaded: {len(df)}")
print("Top languages (head):")
print(df["language"].value_counts().head(10))
print("\nLabel distribution (normalized):")
print(df["label_norm"].value_counts())

# ---------------------------------------------------
# Phase 2 — Baseline inference (prediction only)
# ---------------------------------------------------
print("\n=== PHASE 2: BASELINE INFERENCE (prediction only) ===")
verifier = XNLIVerifier(MODEL_NAME)

preds: List[str] = []
confidences: List[float] = []
chosen_evidence: List[str] = []

for _, r in tqdm(df.iterrows(), total=len(df), desc="Scoring"):
    claim = r["claim"]
    evs: List[str] = r["evidences"]

    best_label, best_conf, best_ev = "NEI", 0.0, ""
    # score each evidence; choose strongest non-NEI
    for ev in evs:
        label, conf = verifier.predict(claim, ev)
        strength = conf if label in {"SUPPORTS", "REFUTES"} else 0.0
        if strength > best_conf:
            best_label, best_conf, best_ev = label, strength, ev

    preds.append(best_label)
    confidences.append(round(best_conf, 3))
    chosen_evidence.append(best_ev)

# Attach predictions to df (in-memory)
df["pred_label"] = preds
df["pred_conf"] = confidences
df["evidence_used"] = chosen_evidence

# Show a few sample predictions (no files saved)
print("\n=== SAMPLE PREDICTIONS (first {}) ===".format(SHOW_PRED_EXAMPLES))
for i in range(min(SHOW_PRED_EXAMPLES, len(df))):
    row = df.iloc[i]
    claim = (row["claim"][:TRUNC] + ("..." if len(row["claim"]) > TRUNC else ""))
    ev = (row["evidence_used"][:TRUNC] + ("..." if len(row["evidence_used"]) > TRUNC else ""))
    print(f"[{row['language']}] pred={row['pred_label']} conf={row['pred_conf']}")
    print(f"  CLAIM   : {claim}")
    print(f"  EVIDENCE: {ev}")
    print("-" * 80)

print("\nDone. (Stopped at prediction as requested.)")
