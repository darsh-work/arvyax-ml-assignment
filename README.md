# ArvyaX Emotion Intelligence Pipeline
**Team ArvyaX · RevoltronX — ML Internship Assignment**

---

## Overview

This system takes a user's post-session journal reflection along with lightweight contextual signals and produces:
- Predicted emotional state
- Predicted intensity (1–5)
- Recommended activity (what to do)
- Timing recommendation (when to do it)
- Confidence score + uncertainty flag
- Supportive human-like message

---

## Setup Instructions

### Requirements
```
Python 3.9+
scikit-learn >= 1.0
pandas >= 1.3
numpy >= 1.21
openpyxl >= 3.0
scipy >= 1.7
```

### Install
```bash
pip install scikit-learn pandas numpy openpyxl scipy
```

### Run
```bash
python arvyax_pipeline.py
```

Output: `predictions.csv` with all 120 test predictions.

---

## Approach

### Problem Framing
This is **not a standard classification problem**. The data is noisy, labels are imperfect, reflections are short and vague, and signals often conflict. We treat this as a multi-signal reasoning task, not just ML classification.

### Data
- **Training**: 1200 samples with labeled `emotional_state` (6 classes) and `intensity` (1–5)
- **Test**: 120 samples, same features minus labels
- **Features**: `journal_text`, `ambience_type`, `duration_min`, `sleep_hours`, `energy_level`, `stress_level`, `time_of_day`, `previous_day_mood`, `face_emotion_hint`, `reflection_quality`

---

## Feature Engineering

### Text Features (Two layers)
1. **TF-IDF** (200 features, 1-2 ngrams, sublinear TF): captures vocabulary patterns
2. **Handcrafted signals**:
   - `text_len`, `word_count`: reflection verbosity
   - `neg_count`, `pos_count`: presence of negation/positive words
   - Emotion keyword counts per class (calm, focused, restless, overwhelmed, etc.)

### Metadata Features
- **Numeric**: sleep_hours, energy_level, stress_level, duration_min
- **Encoded ordinals**: time_of_day (0–3), reflection_quality (0–2), face_emotion_hint (−2 to +2), previous_day_mood (−2 to +2)
- **One-hot**: ambience type (forest/ocean/rain/mountain/café)
- **Derived**:
  - `stress_energy_ratio` = stress / (energy + 1) — high ratio signals overwhelm risk
  - `sleep_deficit` = max(0, 7 − sleep_hours) — sleep debt
  - `night_flag` — whether session happened at night/evening

### Missing Value Handling
- Numeric columns: filled with column median
- Categorical columns: mapped to 0 (neutral)
- Short/empty text: returns zero-vectors from feature extractor

---

## Model Choice

### Emotional State (Part 1)
**GradientBoostingClassifier** (sklearn)
- n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.8
- **Why**: Handles mixed feature types, robust to noise, strong on tabular + sparse hybrid features
- **CV F1 (weighted)**: 0.577 ± 0.014

### Intensity (Part 2)
**GradientBoostingClassifier** (treated as ordinal classification, not regression)
- **Why**: Intensity is ordinal (1–5) and correlated with emotional state features; classification handles label noise better than regression here
- **CV F1 (weighted)**: 0.230 ± 0.015

### Feature Matrix
`hstack([TF-IDF (200), metadata (16), hand-crafted text (11)])`
→ ~227 total features per sample

---

## Decision Engine (Part 3)

### What to Do
Rule-based logic using predicted state + intensity + stress + energy:

| State | Condition | Recommendation |
|-------|-----------|----------------|
| overwhelmed | intensity ≥ 4 | box_breathing |
| overwhelmed | stress ≤ 3 | journaling |
| overwhelmed | stress > 3 | box_breathing |
| restless | intensity ≥ 4 | box_breathing |
| restless | otherwise | movement |
| focused | energy ≥ 3 | deep_work |
| focused | energy < 3 | light_planning |
| calm | energy ≥ 3 | journaling |
| calm | energy < 3 | rest |
| mixed | intensity ≥ 3 | pause |
| neutral | any | light_planning |

### When to Do It
Based on state urgency + time of day:

| State | Urgency | Time | Recommendation |
|-------|---------|------|----------------|
| overwhelmed/restless | high | any | now |
| overwhelmed/restless | low | day | within_15_min |
| overwhelmed/restless | low | night | tonight |
| focused | any | day | now |
| focused | any | night | within_15_min |
| calm | any | night | tonight |
| calm/neutral | any | day | later_today |
| neutral | any | night | tomorrow_morning |

---

## How to Run the Pipeline

```bash
# Place training and test Excel files in same directory or update paths in script
python arvyax_pipeline.py

# Output files:
#   predictions.csv   — main output (120 rows)
#   README.md         — this file
#   ERROR_ANALYSIS.md — failure case analysis
#   EDGE_PLAN.md      — deployment plan
```

---

## Ablation Results Summary

| Model | CV F1 (weighted) |
|-------|-----------------|
| Text-only (TF-IDF + GB) | 0.519 ± 0.026 |
| Metadata-only (GB) | 0.373 ± 0.031 |
| **Combined (full pipeline)** | **0.577 ± 0.014** |

**Finding**: Text is the strongest single modality. Metadata adds ~5.8pp on top. Combined is also more stable (lower std).
