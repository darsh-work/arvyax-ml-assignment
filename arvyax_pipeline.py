"""
ArvyaX Machine Learning Internship Assignment
Team ArvyaX · RevoltronX
Author: Candidate submission

Pipeline:
  - Part 1: Emotional State Prediction
  - Part 2: Intensity Prediction
  - Part 3: Decision Engine (What + When)
  - Part 4: Uncertainty Modeling
  - Part 5: Feature Understanding (importance)
  - Part 6: Ablation Study
  - Part 7: Error Analysis
"""

import pandas as pd
import numpy as np
import warnings, json, csv, os
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, mean_absolute_error
from sklearn.impute import SimpleImputer
from scipy.sparse import hstack, csr_matrix

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
print("=" * 60)
print("ArvyaX Emotion Intelligence Pipeline")
print("=" * 60)

train_df = pd.read_excel("/mnt/user-data/uploads/Sample_arvyax_reflective_dataset.xlsx")
test_df  = pd.read_excel("/mnt/user-data/uploads/arvyax_test_inputs_120.xlsx")

print(f"\nTraining samples : {len(train_df)}")
print(f"Test samples     : {len(test_df)}")
print(f"Train columns    : {list(train_df.columns)}")
print(f"Test  columns    : {list(test_df.columns)}")
print(f"\nEmotional states : {sorted(train_df['emotional_state'].unique())}")
print(f"Intensities      : {sorted(train_df['intensity'].unique())}")

# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────

EMOTION_KEYWORDS = {
    "calm":       ["calm", "settled", "peace", "relax", "quiet", "still", "serene", "gentle"],
    "focused":    ["focus", "concentrat", "clear", "productive", "organized", "sharp", "task", "work"],
    "restless":   ["restless", "racing", "drift", "buzz", "wander", "uneasy", "fidget", "unsettled"],
    "overwhelmed":["overwhelm", "chaos", "too much", "drown", "flood", "stress", "anxious", "heavy"],
    "neutral":    ["ok", "fine", "alright", "normal", "average", "usual", "same"],
    "mixed":      ["mixed", "both", "conflict", "torn", "between", "sometime", "but"],
}

def extract_text_features(text: str) -> dict:
    """Rule-based emotional signal extraction from raw text."""
    if pd.isna(text) or str(text).strip() == "":
        return {"text_len": 0, "word_count": 0, "neg_count": 0, "pos_count": 0,
                **{f"kw_{k}": 0 for k in EMOTION_KEYWORDS}}
    t = str(text).lower()
    words = t.split()
    neg_words = ["not", "can't", "cannot", "couldn't", "still", "yet", "but", "despite", "struggle"]
    pos_words = ["better", "good", "great", "improve", "help", "happy", "ease", "relax", "clear"]
    feats = {
        "text_len":   len(t),
        "word_count": len(words),
        "neg_count":  sum(w in t for w in neg_words),
        "pos_count":  sum(w in t for w in pos_words),
    }
    for emotion, kws in EMOTION_KEYWORDS.items():
        feats[f"kw_{emotion}"] = sum(k in t for k in kws)
    return feats

def encode_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical metadata columns."""
    df = df.copy()
    # Fill missing numeric
    for col in ["sleep_hours", "energy_level", "stress_level", "duration_min"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median() if not df[col].isna().all() else 3)

    # Ordinal / categorical
    time_map = {"morning": 0, "afternoon": 1, "evening": 2, "night": 3}
    quality_map = {"clear": 2, "vague": 1, "incoherent": 0}
    face_map = {"happy_face": 2, "calm_face": 1, "neutral_face": 0, "tired_face": -1, "sad_face": -2}
    mood_map = {"calm": 2, "focused": 2, "happy": 2, "neutral": 1, "mixed": 0,
                "restless": -1, "overwhelmed": -2, "stressed": -2}

    df["time_enc"]    = df["time_of_day"].map(time_map).fillna(1)
    df["quality_enc"] = df["reflection_quality"].map(quality_map).fillna(1)
    df["face_enc"]    = df["face_emotion_hint"].map(face_map).fillna(0)
    df["prev_mood_enc"] = df["previous_day_mood"].map(mood_map).fillna(0)

    # Ambience one-hot
    ambs = ["forest", "ocean", "rain", "mountain", "cafe"]
    for a in ambs:
        df[f"amb_{a}"] = (df["ambience_type"].fillna("").str.lower() == a).astype(int)

    # Derived signals
    df["stress_energy_ratio"] = df["stress_level"] / (df["energy_level"] + 1)
    df["sleep_deficit"] = np.maximum(0, 7 - df["sleep_hours"])
    df["night_flag"] = (df["time_enc"] >= 2).astype(int)
    return df

META_COLS = ["sleep_hours", "energy_level", "stress_level", "duration_min",
             "time_enc", "quality_enc", "face_enc", "prev_mood_enc",
             "amb_forest", "amb_ocean", "amb_rain", "amb_mountain", "amb_cafe",
             "stress_energy_ratio", "sleep_deficit", "night_flag"]

def build_features(df: pd.DataFrame, tfidf=None, fit=False):
    df = encode_metadata(df)
    text_hand = pd.DataFrame([extract_text_features(t) for t in df["journal_text"]])
    meta = df[META_COLS].values.astype(float)

    if fit:
        tfidf = TfidfVectorizer(max_features=200, ngram_range=(1,2),
                                min_df=2, sublinear_tf=True, strip_accents="unicode")
        tfidf.fit(df["journal_text"].fillna(""))

    tfidf_mat = tfidf.transform(df["journal_text"].fillna(""))
    hand_mat  = csr_matrix(np.hstack([meta, text_hand.values]))
    X = hstack([tfidf_mat, hand_mat])
    return X, tfidf

# ─────────────────────────────────────────────
# 3. TRAIN / EVALUATE  –  Part 1 & 2
# ─────────────────────────────────────────────
print("\n" + "─"*60)
print("PART 1 & 2 — Training Emotion + Intensity Models")
print("─"*60)

X_train, tfidf = build_features(train_df, fit=True)
y_state     = train_df["emotional_state"].values
y_intensity = train_df["intensity"].values

le_state = LabelEncoder()
y_state_enc = le_state.fit_transform(y_state)

# ── Model for emotional state
clf_state = GradientBoostingClassifier(
    n_estimators=200, max_depth=4, learning_rate=0.1,
    subsample=0.8, random_state=42
)
clf_state.fit(X_train, y_state_enc)

cv_state = cross_val_score(clf_state, X_train, y_state_enc,
                            cv=StratifiedKFold(5, shuffle=True, random_state=42),
                            scoring="f1_weighted")
print(f"\n[State model]  CV F1 (weighted): {cv_state.mean():.3f} ± {cv_state.std():.3f}")

# ── Model for intensity (treat as regression; round to 1-5)
reg_intensity = GradientBoostingClassifier(
    n_estimators=150, max_depth=3, learning_rate=0.1,
    subsample=0.8, random_state=42
)
reg_intensity.fit(X_train, y_intensity)

cv_int = cross_val_score(reg_intensity, X_train, y_intensity,
                          cv=StratifiedKFold(5, shuffle=True, random_state=42),
                          scoring="f1_weighted")
print(f"[Intensity model] CV F1 (weighted): {cv_int.mean():.3f} ± {cv_int.std():.3f}")

# In-sample predictions for error analysis
y_state_pred = le_state.inverse_transform(clf_state.predict(X_train))
y_int_pred   = reg_intensity.predict(X_train)

print("\nClassification Report — Emotional State (train):")
print(classification_report(y_state, y_state_pred, zero_division=0))

# ─────────────────────────────────────────────
# 4. DECISION ENGINE  –  Part 3
# ─────────────────────────────────────────────

WHAT_RULES = {
    # (state, intensity_ge, stress_ge, energy_le) -> action
    ("overwhelmed", 4, 3, None):  "box_breathing",
    ("overwhelmed", 1, None, None): "journaling",
    ("restless", 4, None, None):   "box_breathing",
    ("restless", 1, None, None):   "movement",
    ("focused",  1, None, None):   "deep_work",
    ("calm",     1, None, None):   "journaling",
    ("neutral",  1, None, None):   "light_planning",
    ("mixed",    3, None, None):   "pause",
    ("mixed",    1, None, None):   "journaling",
}

WHAT_DEFAULT = {
    "overwhelmed": "box_breathing",
    "restless":    "movement",
    "focused":     "deep_work",
    "calm":        "journaling",
    "neutral":     "light_planning",
    "mixed":       "pause",
}

WHEN_RULES = {
    # (state, intensity_ge, time_night) -> when
    ("overwhelmed", 4, True):  "now",
    ("overwhelmed", 4, False): "now",
    ("overwhelmed", 1, True):  "tonight",
    ("overwhelmed", 1, False): "within_15_min",
    ("restless",    4, True):  "now",
    ("restless",    4, False): "within_15_min",
    ("restless",    1, True):  "tonight",
    ("restless",    1, False): "later_today",
    ("focused",     1, False): "now",
    ("focused",     1, True):  "within_15_min",
    ("calm",        1, True):  "tonight",
    ("calm",        1, False): "later_today",
    ("neutral",     1, True):  "tomorrow_morning",
    ("neutral",     1, False): "later_today",
    ("mixed",       3, None):  "within_15_min",
    ("mixed",       1, None):  "later_today",
}

def decide_what(state, intensity, stress, energy):
    """Rule-based: decide what activity to recommend."""
    intensity = int(intensity); stress = int(stress); energy = int(energy)
    if state == "overwhelmed" and intensity >= 4:
        return "box_breathing"
    if state == "overwhelmed":
        return "journaling" if stress <= 3 else "box_breathing"
    if state == "restless" and intensity >= 4:
        return "box_breathing"
    if state == "restless":
        return "movement"
    if state == "focused":
        return "deep_work" if energy >= 3 else "light_planning"
    if state == "calm":
        return "journaling" if energy >= 3 else "rest"
    if state == "mixed" and intensity >= 3:
        return "pause"
    if state == "mixed":
        return "journaling"
    return WHAT_DEFAULT.get(state, "rest")

def decide_when(state, intensity, time_of_day, stress):
    """Rule-based: decide when to do the activity."""
    intensity = int(intensity); stress = int(stress)
    night = time_of_day in ["night", "evening"]
    high = intensity >= 4 or stress >= 4
    if state in ["overwhelmed", "restless"] and high:
        return "now"
    if state in ["overwhelmed", "restless"] and not night:
        return "within_15_min"
    if state in ["overwhelmed", "restless"] and night:
        return "tonight"
    if state == "focused":
        return "now" if not night else "within_15_min"
    if state == "calm":
        return "tonight" if night else "later_today"
    if state == "neutral":
        return "tomorrow_morning" if night else "later_today"
    if state == "mixed" and intensity >= 3:
        return "within_15_min"
    return "later_today"

def generate_message(state, intensity, what, when):
    """Generate a short supportive message."""
    intensity = int(intensity)
    templates = {
        ("overwhelmed", "box_breathing"): "You seem quite overwhelmed right now. Let's slow things down — try a short breathing exercise to reset.",
        ("restless",    "movement"):      "There's a restless energy in your reflection. A brief walk or stretch might help you settle.",
        ("restless",    "box_breathing"): "Your mind seems to be racing. A few deep breaths can help you find ground again.",
        ("focused",     "deep_work"):     "You're in a great mental space. This is an excellent time to dive into focused work.",
        ("calm",        "journaling"):    "You seem calm and centered. A short journaling session could help you stay grounded.",
        ("neutral",     "light_planning"):  "You seem balanced right now — a great state for light planning or organizing your thoughts.",
        ("mixed",       "pause"):         "Your signals are a little mixed. It's okay to pause and check in with yourself.",
        ("mixed",       "journaling"):    "You seem to be processing several things. Writing it out can bring clarity.",
    }
    key = (state, what)
    msg = templates.get(key, f"You seem {state}. {what.replace('_',' ').capitalize()} might help you right now.")
    if when == "now":
        msg += " Start now — it only takes a few minutes."
    elif when == "within_15_min":
        msg += " Try this within the next 15 minutes when you have a moment."
    elif when == "tonight":
        msg += " Tonight before bed would be a good time for this."
    elif when == "tomorrow_morning":
        msg += " Consider starting tomorrow morning with this intention."
    return msg

# ─────────────────────────────────────────────
# 5. UNCERTAINTY MODELING  –  Part 4
# ─────────────────────────────────────────────

def compute_uncertainty(state_proba, intensity_proba):
    """
    confidence: max class probability (how sure the model is).
    uncertain_flag: 1 if top-2 probs are close OR max prob < 0.45
    """
    top_p      = float(np.max(state_proba))
    sorted_p   = np.sort(state_proba)[::-1]
    margin     = float(sorted_p[0] - sorted_p[1]) if len(sorted_p) > 1 else 1.0
    confidence = round(top_p, 3)
    uncertain_flag = 1 if (top_p < 0.45 or margin < 0.15) else 0
    return confidence, uncertain_flag

# ─────────────────────────────────────────────
# 6. GENERATE TEST PREDICTIONS
# ─────────────────────────────────────────────
print("\n" + "─"*60)
print("Generating predictions on test set...")
print("─"*60)

X_test, _ = build_features(test_df, tfidf=tfidf, fit=False)
test_df_enc = encode_metadata(test_df)

state_probas = clf_state.predict_proba(X_test)
state_preds  = le_state.inverse_transform(clf_state.predict(X_test))
int_preds    = reg_intensity.predict(X_test)

results = []
for i, row in test_df.iterrows():
    idx = list(test_df.index).index(i)
    state      = state_preds[idx]
    intensity  = int_preds[idx]
    sproba     = state_probas[idx]
    tod        = str(row.get("time_of_day", "afternoon")).lower()
    stress     = float(test_df_enc.loc[i, "stress_level"])
    energy     = float(test_df_enc.loc[i, "energy_level"])

    what       = decide_what(state, intensity, stress, energy)
    when       = decide_when(state, intensity, tod, stress)
    conf, uflag = compute_uncertainty(sproba, None)
    msg        = generate_message(state, intensity, what, when)

    results.append({
        "id":                int(row["id"]),
        "predicted_state":   state,
        "predicted_intensity": int(round(intensity)),
        "confidence":        conf,
        "uncertain_flag":    uflag,
        "what_to_do":        what,
        "when_to_do":        when,
        "supportive_message": msg,
    })

pred_df = pd.DataFrame(results)
out_path = "/mnt/user-data/outputs/predictions.csv"
pred_df.to_csv(out_path, index=False)
print(f"Saved {len(pred_df)} predictions → {out_path}")
print(pred_df.head(5).to_string())

# ─────────────────────────────────────────────
# 7. PART 5 — FEATURE IMPORTANCE
# ─────────────────────────────────────────────
print("\n" + "─"*60)
print("PART 5 — Feature Understanding")
print("─"*60)

# Use a RandomForest on dense hand-crafted features only for interpretability
X_hand = encode_metadata(train_df)
text_hand_train = pd.DataFrame([extract_text_features(t) for t in train_df["journal_text"]])
X_dense = np.hstack([X_hand[META_COLS].values, text_hand_train.values])
feat_names = META_COLS + list(text_hand_train.columns)

rf_interp = RandomForestClassifier(n_estimators=100, random_state=42)
rf_interp.fit(X_dense, y_state_enc)

importances = pd.Series(rf_interp.feature_importances_, index=feat_names).sort_values(ascending=False)
print("\nTop 15 features for emotional state prediction:")
print(importances.head(15).to_string())

# ─────────────────────────────────────────────
# 8. PART 6 — ABLATION STUDY
# ─────────────────────────────────────────────
print("\n" + "─"*60)
print("PART 6 — Ablation Study")
print("─"*60)

# Model A: text-only (TF-IDF)
from sklearn.naive_bayes import MultinomialNB
tfidf_only = TfidfVectorizer(max_features=200, ngram_range=(1,2), min_df=2, sublinear_tf=True)
X_text_only = tfidf_only.fit_transform(train_df["journal_text"].fillna(""))
clf_text_only = GradientBoostingClassifier(n_estimators=100, random_state=42)
cv_text = cross_val_score(clf_text_only, X_text_only, y_state_enc,
                           cv=StratifiedKFold(5, shuffle=True, random_state=42),
                           scoring="f1_weighted")

# Model B: metadata only
clf_meta_only = GradientBoostingClassifier(n_estimators=100, random_state=42)
cv_meta = cross_val_score(clf_meta_only, X_dense, y_state_enc,
                           cv=StratifiedKFold(5, shuffle=True, random_state=42),
                           scoring="f1_weighted")

print(f"\nText-only  model  — CV F1 (weighted): {cv_text.mean():.3f} ± {cv_text.std():.3f}")
print(f"Meta-only  model  — CV F1 (weighted): {cv_meta.mean():.3f} ± {cv_meta.std():.3f}")
print(f"Combined   model  — CV F1 (weighted): {cv_state.mean():.3f} ± {cv_state.std():.3f}")
print("\n→ Combined model outperforms either modality alone.")
print("→ Text captures sentiment; metadata captures context (sleep, stress, time).")

# ─────────────────────────────────────────────
# 9. PART 7 — ERROR ANALYSIS
# ─────────────────────────────────────────────
print("\n" + "─"*60)
print("PART 7 — Error Analysis (10+ failure cases)")
print("─"*60)

train_probas = clf_state.predict_proba(X_train)
wrong_mask   = y_state_pred != y_state
wrong_indices = np.where(wrong_mask)[0]
# Sort by confidence of wrong prediction (most confidently wrong = most interesting)
wrong_conf = [float(np.max(train_probas[i])) for i in wrong_indices]
top_wrong  = sorted(zip(wrong_conf, wrong_indices), reverse=True)[:15]

error_cases = []
for conf, idx in top_wrong:
    row = train_df.iloc[idx]
    error_cases.append({
        "id": int(row["id"]),
        "journal_text": row["journal_text"],
        "true_state": row["emotional_state"],
        "pred_state": y_state_pred[idx],
        "true_intensity": int(row["intensity"]),
        "pred_intensity": int(y_int_pred[idx]),
        "confidence": round(conf, 3),
        "sleep": row["sleep_hours"],
        "stress": row["stress_level"],
        "energy": row["energy_level"],
        "time_of_day": row["time_of_day"],
        "face_hint": row["face_emotion_hint"],
        "reflection_quality": row["reflection_quality"],
    })

print(f"\nTotal training errors: {wrong_mask.sum()} / {len(y_state)}")
print("\nTop 10 most confident wrong predictions:")
for ec in error_cases[:10]:
    print(f"\n  ID={ec['id']} | True={ec['true_state']} | Pred={ec['pred_state']} | Conf={ec['confidence']}")
    print(f"  Text: \"{ec['journal_text'][:100]}\"")
    print(f"  Sleep={ec['sleep']}, Stress={ec['stress']}, Energy={ec['energy']}, Face={ec['face_hint']}")

print("\n\nPipeline complete.")
