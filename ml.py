"""
Machine-learning + NLP core for MedVoice.

- train():   trains Logistic Regression from data/Training.csv (same logic as your Step 3)
- Engine:    loads the saved model, extracts symptoms from free text (English + a few
             Hindi words), predicts diseases, and picks smart follow-up questions.
"""
import json
import re
import difflib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
MODEL_DIR = BASE / "models"
MODEL_FILE = MODEL_DIR / "model_bundle.joblib"
METRICS_FILE = MODEL_DIR / "metrics.json"
MENDELEY_FILE = DATA_DIR / "Disease and symptoms dataset.csv"
MENDELEY_EXTRACTED_FILE = (
    DATA_DIR / "mendeley_dataset" / "Disease and symptoms dataset 2023"
    / "Disease and symptoms dataset.csv"
)


def default_training_path() -> Path:
    """Prefer the larger Mendeley dataset when present; otherwise use the original."""
    for path in (MENDELEY_FILE, MENDELEY_EXTRACTED_FILE, DATA_DIR / "Training.csv"):
        if path.exists():
            return path
    return MENDELEY_FILE


def clean_name(col: str) -> str:
    """'spotting_ urination' -> 'spotting urination', 'fluid_overload.1' -> 'fluid overload'."""
    c = re.sub(r"\.\d+$", "", str(col))
    c = c.replace("_", " ")
    return re.sub(r"\s+", " ", c).strip().lower()


# ----------------------------------------------------------------------------
# TRAINING
# ----------------------------------------------------------------------------
def train(data_path: Path | None = None) -> dict:
    data_path = Path(data_path) if data_path is not None else default_training_path()
    if not data_path.exists():
        raise FileNotFoundError(
            f"{data_path} not found. Put the Mendeley CSV or Training.csv in data/."
        )

    df = pd.read_csv(data_path)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.lower().str.startswith("unnamed")]
    # The original Kaggle file uses `prognosis`; the larger Mendeley file uses
    # `diseases`. Normalize both formats so the rest of the app stays unchanged.
    if "prognosis" not in df.columns and "diseases" in df.columns:
        df = df.rename(columns={"diseases": "prognosis"})
    if "prognosis" not in df.columns:
        raise ValueError("Training data must contain a 'prognosis' or 'diseases' column.")

    df = df.dropna(subset=["prognosis"]).drop_duplicates().reset_index(drop=True)
    y = df["prognosis"].astype(str).str.strip()

    X = df.drop(columns=["prognosis"]).apply(pd.to_numeric, errors="coerce").fillna(0)
    X = (X > 0).astype(int)

    # Drop columns whose cleaned name repeats (e.g. fluid_overload and fluid_overload.1)
    seen, keep = set(), []
    for c in X.columns:
        n = clean_name(c)
        if n not in seen:
            seen.add(n)
            keep.append(c)
    X = X[keep]
    X.columns = [clean_name(c) for c in X.columns]

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # A multinomial Naive Bayes model keeps fitting practical for the expanded
    # dataset (246k rows, 773 classes). It exposes the same predict_proba API
    # used by Engine. Keep Logistic Regression for the original smaller file.
    large_dataset = len(X) > 25000
    model = MultinomialNB(alpha=0.5) if large_dataset else LogisticRegression(
        max_iter=5000, solver="lbfgs"
    )

    # CV is useful on the small original dataset. On the 246k-row dataset it
    # would train the 773-class model five extra times, so skip it by default.
    min_count = int(np.bincount(y_enc).min())
    cv_acc = None
    if min_count >= 2 and not large_dataset:
        cv = StratifiedKFold(n_splits=min(5, min_count), shuffle=True, random_state=42)
        cv_acc = float(cross_val_score(model, X, y_enc, cv=cv).mean())

    model.fit(X, y_enc)

    centroids = (
        pd.DataFrame(X.values, columns=X.columns)
        .groupby(y_enc)
        .mean()
        .reindex(range(len(le.classes_)))
        .values
    )
    bundle = {
        "model": model,
        "classes": list(le.classes_),
        "features": list(X.columns),
        "centroids": centroids,
        "global_freq": X.mean().values,
    }
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_FILE)

    metrics = {
        "samples_after_dedup": int(len(X)),
        "symptoms": int(X.shape[1]),
        "diseases": int(len(le.classes_)),
        "cv_accuracy": cv_acc,
        # Scoring every row against 773 classes is nearly as costly as fitting;
        # the fit score is not meaningful for the generated large dataset anyway.
        "train_accuracy": None if large_dataset else float(model.score(X, y_enc)),
        "training_file": data_path.name,
        "model_type": type(model).__name__,
        "cross_validation_skipped": large_dataset,
    }
    METRICS_FILE.write_text(json.dumps(metrics, indent=2))
    return metrics


# ----------------------------------------------------------------------------
# NLP: symptom extraction
# ----------------------------------------------------------------------------
STOP = {"of", "in", "the", "a", "an", "and", "on", "to", "my", "i", "have", "has", "with"}
NEG = {"no", "not", "without", "never", "dont", "don't", "doesnt", "doesn't", "nahi", "nahin", "नहीं", "none", "isnt", "isn't"}

# everyday phrase -> symptom feature (only used if the feature exists in the dataset)
SYNONYMS = {
    "fever": "high fever",
    "temperature": "high fever",
    "tired": "fatigue",
    "tiredness": "fatigue",
    "exhausted": "fatigue",
    "weak": "fatigue",
    "throwing up": "vomiting",
    "throw up": "vomiting",
    "threw up": "vomiting",
    "vomit": "vomiting",
    "feel sick": "nausea",
    "nauseous": "nausea",
    "loose motion": "diarrhoea",
    "loose motions": "diarrhoea",
    "diarrhea": "diarrhoea",
    "runny nose": "runny nose",
    "stuffy nose": "congestion",
    "blocked nose": "congestion",
    "sneezing": "continuous sneezing",
    "sneeze": "continuous sneezing",
    "stomach pain": "abdominal pain",
    "stomach ache": "abdominal pain",
    "tummy ache": "abdominal pain",
    "belly pain": "abdominal pain",
    "stomach cramps": "belly pain",
    "breathless": "breathlessness",
    "short of breath": "breathlessness",
    "shortness of breath": "breathlessness",
    "difficulty breathing": "breathlessness",
    "cant breathe": "breathlessness",
    "can't breathe": "breathlessness",
    "itchy": "itching",
    "rash": "skin rash",
    "sore throat": "patches in throat",
    "throat pain": "patches in throat",
    "chills": "chills",
    "shivering": "shivering",
    "cold": "chills",
    "sweaty": "sweating",
    "dizzy": "dizziness",
    "giddy": "dizziness",
    "migraine": "headache",
    "head pain": "headache",
    "joint ache": "joint pain",
    "body ache": "muscle pain",
    "body pain": "muscle pain",
    "muscle ache": "muscle pain",
    "yellow eyes": "yellowing of eyes",
    "yellow skin": "yellowish skin",
    "jaundice": "yellowish skin",
    "burning urination": "burning micturition",
    "pain while peeing": "burning micturition",
    "constipated": "constipation",
    "loss of appetite": "loss of appetite",
    "not hungry": "loss of appetite",
    "weight gain": "weight gain",
    "weight loss": "weight loss",
    "blurry vision": "blurred and distorted vision",
    "blurred vision": "blurred and distorted vision",
    "acidity": "acidity",
    "heartburn": "acidity",
    "swollen legs": "swollen legs",
    "palpitations": "palpitations",
    "racing heart": "fast heart rate",
    "neck pain": "neck pain",
    "stiff neck": "stiff neck",
    "anxious": "anxiety",
    "depressed": "depression",
    "irritable": "irritability",
    "cough": "cough",
    "coughing": "cough",
}

# a few Hindi / Hinglish words (Devanagari + romanised)
HINDI = {
    "बुखार": "high fever", "bukhar": "high fever",
    "खांसी": "cough", "खाँसी": "cough", "khansi": "cough",
    "सिर दर्द": "headache", "सरदर्द": "headache", "sar dard": "headache",
    "उल्टी": "vomiting", "ulti": "vomiting",
    "पेट दर्द": "abdominal pain", "pet dard": "abdominal pain",
    "दस्त": "diarrhoea", "dast": "diarrhoea",
    "थकान": "fatigue", "kamzori": "fatigue", "कमजोरी": "fatigue",
    "जी मिचलाना": "nausea",
    "सर्दी": "chills", "ठंड": "chills",
    "खुजली": "itching", "khujli": "itching",
    "चक्कर": "dizziness", "chakkar": "dizziness",
    "जोड़ों में दर्द": "joint pain", "सांस फूलना": "breathlessness", "सीने में दर्द": "chest pain",
    "छींक": "continuous sneezing", "गले में दर्द": "patches in throat",
}

YES = {"yes", "yeah", "yep", "yup", "sure", "correct", "right", "haan", "han", "ha", "हाँ", "हां", "ji", "yes i do", "i do", "i have"}
NO = {"no", "nope", "nah", "nahi", "nahin", "नहीं", "not really", "i dont", "i don't", "no i dont", "no i don't", "none"}
DONE = re.compile(
    r"\b(that'?s all|that is all|thats all|nothing else|no more|done|finish(ed)?|"
    r"give me (the )?result|show (me )?(the )?result|what do i have|diagnos[ie]s?|result)\b",
    re.I,
)

EMERGENCY = [
    (re.compile(r"chest (pain|pressure|tightness)|सीने में दर्द", re.I), "chest pain or pressure"),
    (re.compile(r"(can'?t|cannot|unable to|trouble|difficulty|hard to) breath", re.I), "severe trouble breathing"),
    (re.compile(r"(passed out|unconscious|fainted|not responding)", re.I), "loss of consciousness"),
    (re.compile(r"seizure|convulsion", re.I), "a seizure"),
    (re.compile(r"(face|arm) (is )?(droop|numb)|slurred speech|sudden (weakness|numbness)", re.I), "possible stroke signs"),
    (re.compile(r"(severe|heavy|uncontrol\w*) bleeding|vomiting blood|coughing (up )?blood", re.I), "serious bleeding"),
]
SELF_HARM = re.compile(r"(kill myself|suicid|want to die|end my life|hurt myself)", re.I)


def _stem(w: str) -> str:
    w = w.lower()
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def _tokens(text: str):
    return re.findall(r"[a-z']+|[ऀ-ॿ]+", text.lower().replace("’", "'"))


class Engine:
    def __init__(self):
        if not MODEL_FILE.exists():
            raise FileNotFoundError(
                "Model not trained yet. Put the downloaded Mendeley CSV in data/ "
                "and run: python train.py"
            )
        b = joblib.load(MODEL_FILE)
        self.model = b["model"]
        self.classes = b["classes"]
        self.features = b["features"]
        self.centroids = b["centroids"]
        self.global_freq = b["global_freq"]
        self.index = {f: i for i, f in enumerate(self.features)}
        self.metrics = json.loads(METRICS_FILE.read_text()) if METRICS_FILE.exists() else {}
        self._load_extras()
        self._build_patterns()

    # ---- optional description / precaution files (Kaggle companion CSVs) ----
    def _load_extras(self):
        self.descriptions, self.precautions = {}, {}
        d = DATA_DIR / "symptom_Description.csv"
        p = DATA_DIR / "symptom_precaution.csv"
        try:
            if d.exists():
                for _, r in pd.read_csv(d).iterrows():
                    self.descriptions[str(r.iloc[0]).strip()] = str(r.iloc[1]).strip()
            if p.exists():
                for _, r in pd.read_csv(p).iterrows():
                    self.precautions[str(r.iloc[0]).strip()] = [
                        str(x).strip() for x in r.iloc[1:] if isinstance(x, str) and x.strip()
                    ]
        except Exception:
            pass

    # ---- pattern table: (stemmed words, feature) ----
    def _build_patterns(self):
        self.patterns = []
        for f in self.features:
            self.patterns.append((self._content_stems(f), f, False))
        for phrase, f in {**SYNONYMS, **HINDI}.items():
            if f in self.index:
                self.patterns.append((self._content_stems(phrase), f, True))

    @staticmethod
    def _content_stems(phrase: str):
        words = [w for w in _tokens(phrase) if w not in STOP] or _tokens(phrase)
        return [_stem(w) for w in words]

    def pretty(self, feature: str) -> str:
        return feature

    def extract(self, text: str):
        """Return (present, absent) lists of symptom feature names found in text."""
        toks = _tokens(text)
        stems = [_stem(t) for t in toks]
        present, absent = {}, {}
        explicit_mild = False

        for words, feat, is_syn in self.patterns:
            n = len(words)
            for i in range(len(stems)):
                hit = False
                if n == 1:
                    w = words[0]
                    hit = stems[i] == w or (
                        len(w) >= 6 and len(stems[i]) >= 6
                        and difflib.SequenceMatcher(None, stems[i], w).ratio() >= 0.88
                    )
                else:
                    if stems[i] in words:
                        window = stems[i : i + n + 3]
                        hit = all(w in window for w in words)
                if not hit:
                    continue
                before = toks[max(0, i - 4) : i]
                after = toks[i + n : i + n + 3]
                negated = any(t in NEG for t in before) or any(t in ("नहीं", "nahi") for t in after)
                (absent if negated else present)[feat] = True
                if feat == "mild fever" and not negated and not is_syn:
                    explicit_mild = True
                break

        if explicit_mild and "high fever" in present and not re.search(r"high fever|very high", text.lower()):
            present.pop("high fever", None)
        for f in list(absent):
            present.pop(f, None)
        return list(present), list(absent)

    # ---- understanding yes/no replies to a follow-up question ----
    @staticmethod
    def yes_no(text: str):
        t = re.sub(r"[^\w\s'ऀ-ॿ]", "", text.lower()).strip()
        if not t or len(t.split()) > 5:
            return None
        if t in YES or t.startswith(("yes ", "yeah ", "yep ")):
            return True
        if t in NO or t.startswith(("no ", "nope ", "nah ")):
            return False
        return None

    @staticmethod
    def wants_result(text: str) -> bool:
        return bool(DONE.search(text))

    @staticmethod
    def red_flags(text: str):
        flags = [label for rx, label in EMERGENCY if rx.search(text)]
        return flags, bool(SELF_HARM.search(text))

    # ---- prediction ----
    def predict(self, symptoms, top_k=3):
        x = np.zeros((1, len(self.features)))
        for s in symptoms:
            if s in self.index:
                x[0, self.index[s]] = 1
        proba = self.model.predict_proba(pd.DataFrame(x, columns=self.features))[0]
        order = np.argsort(proba)[::-1][:top_k]
        out = []
        for i in order:
            name = self.classes[i]
            out.append(
                {
                    "disease": name,
                    "probability": round(float(proba[i]), 4),
                    "description": self.descriptions.get(name, ""),
                    "precautions": self.precautions.get(name, []),
                }
            )
        return out, proba

    SKIP_QUESTIONS = {
        "extra marital contacts", "history of alcohol consumption", "receiving blood transfusion",
        "receiving unsterile injections", "family history", "coma", "stomach bleeding",
    }

    def next_question(self, symptoms, denied, proba=None):
        """Ask about the symptom that best splits the leading candidates (p*(1-p) ~ information gain).

        Candidate weighting uses a Bernoulli naive-Bayes style posterior from the class symptom
        profiles: it stays sharp even when only one symptom is known (the logistic model's
        probabilities are very flat then). Final predictions still come from Logistic Regression.
        """
        eps = 0.04
        c = np.clip(self.centroids, eps, 1 - eps)
        ll = np.zeros(len(self.classes))
        for f in symptoms:
            if f in self.index:
                ll += np.log(c[:, self.index[f]])
        for f in denied:
            if f in self.index:
                ll += np.log(1 - c[:, self.index[f]])
        post = np.exp(ll - ll.max())
        post /= post.sum()

        known = set(symptoms) | set(denied) | self.SKIP_QUESTIONS
        top = np.argsort(post)[::-1][:6]
        w = post[top] / max(post[top].sum(), 1e-9)
        p = (w[:, None] * self.centroids[top]).sum(axis=0)
        score = p * (1 - p)
        for f in known:
            if f in self.index:
                score[self.index[f]] = -1
        j = int(np.argmax(score))
        return self.features[j] if score[j] > 0.03 else None
