# EDGE_PLAN.md
## ArvyaX — Edge / Offline Deployment Plan

---

## Goal

Run the Emotion Intelligence Pipeline **on mobile, on-device**, with no internet connection required. The system must:
- Predict emotional state + intensity
- Generate activity recommendation
- Work offline
- Respond in < 200ms on mid-range Android / iOS

---

## Architecture for On-Device Deployment

### Proposed Stack

```
[User Input]
     │
     ▼
[Text Preprocessor]   ← runs on-device, pure Python/Swift/Kotlin
     │
     ▼
[Feature Extractor]   ← lightweight (~2KB logic, no model needed)
  - keyword signals
  - metadata encoding
  - text statistics
     │
     ▼
[Compressed ML Model]  ← sklearn model converted to ONNX or PMML
  - GradientBoosting → ONNX (~150–400KB)
     │
     ▼
[Decision Engine]     ← rule table, ~10KB JSON/config
     │
     ▼
[Output]
  predicted_state, intensity, what, when, confidence, message
```

---

## Model Size Analysis

### Current Model (sklearn GradientBoosting)
- **In-memory size**: ~2–5 MB (200 trees × depth 4)
- **Serialized (pickle)**: ~1.5–3 MB
- **After ONNX conversion**: ~800KB–1.5MB

### Smaller Alternatives for Mobile

| Model | Accuracy Trade-off | Size | Latency |
|-------|-------------------|------|---------|
| GradientBoosting (current) | baseline | ~2MB | ~15ms |
| RandomForest (100 trees) | −2–3% F1 | ~1.5MB | ~10ms |
| LogisticRegression + TF-IDF | −8–10% F1 | ~200KB | ~2ms |
| TF-IDF + RandomForest (50 trees) | −4% F1 | ~500KB | ~5ms |
| **TF-IDF + LogReg (recommended for mobile)** | −8% F1 | **~150KB** | **~1ms** |

**Recommended for production mobile**: Logistic Regression with compressed TF-IDF vocabulary (top 100 terms). The decision engine is rule-based and requires no model at all for What/When.

### Why Not a Neural Model (BERT etc.)?
- Even `distilbert-base-uncased` is 250MB — unacceptable for mobile
- `TinyBERT` is ~55MB — borderline, high latency on low-end devices
- Our task doesn't need deep NLU — short reflection texts benefit more from keyword + metadata than from contextual embeddings
- Rule-based decision engine eliminates the "second model" problem entirely

---

## Latency Breakdown (mid-range Android, ARM Cortex-A53)

| Step | Time |
|------|------|
| Text preprocessing + keyword extraction | ~2ms |
| Metadata encoding | ~0.5ms |
| TF-IDF transform (100 features) | ~3ms |
| Model inference (LogReg or ONNX RF) | ~5ms |
| Decision engine lookup | ~0.1ms |
| Message generation (template) | ~0.1ms |
| **Total** | **~11ms** |

This is well under the 200ms budget for real-time UX.

---

## Offline Operation

### What Runs Offline
All components run fully offline:
- Feature extraction (pure Python/native)
- ONNX model (no network needed)
- Decision rule table (bundled JSON)
- Message templates (bundled strings)

### What Requires Online (Optional)
- Model updates (new model weights)
- Logging predictions for retraining
- Personalization server sync

### Update Strategy
- **Model**: Push over-the-air as background download (~500KB). Swap atomically.
- **Decision rules**: JSON config, same OTA mechanism.
- **Fallback**: If model fails to load, use pure rule-based fallback (keyword → state mapping). Accuracy drops ~15% but system never crashes.

---

## Tradeoffs

| Factor | Current (Python sklearn) | Mobile (ONNX/LogReg) |
|--------|--------------------------|----------------------|
| Accuracy (F1) | 0.577 | ~0.52 |
| Model size | ~2MB | ~150KB |
| Inference latency | ~15ms (server) | ~10ms (device) |
| Offline | ✗ (server) | ✓ |
| Battery impact | N/A | Very low (no GPU) |
| Update frequency | Any time | OTA, batched |
| Privacy | Data leaves device | Data stays on device ✓ |

**Privacy is a key advantage of on-device**: user journal reflections never leave the device, which is critical for a mental wellness product.

---

## Recommended Deployment Path

### Phase 1 (MVP)
- Logistic Regression + top-100 TF-IDF + handcrafted features
- Export to ONNX using `sklearn-onnx`
- Bundle in app as `.onnx` file (~150KB)
- All processing in background thread
- Latency: ~10ms

### Phase 2 (Enhanced)
- Upgrade to RandomForest (50 trees) for +4% accuracy
- Implement lightweight personalization: store user's last 10 predictions locally to bias recommendations
- Size: ~500KB

### Phase 3 (Advanced)
- Fine-tuned MobileBERT (25MB) for text encoding — only if accuracy matters more than battery/size
- On-device continual learning: retrain logistic layer from local history every 50 sessions
- Federated learning for model improvement without data leaving device

---

## Robustness on Edge (Part 9 Coverage)

| Edge Case | Handling |
|-----------|----------|
| Very short text ("ok", "fine") | Detected by `word_count < 3`; uncertain_flag=1; rely on metadata |
| Missing values (sleep_hours=None) | SimpleImputer with median; never crashes |
| Contradictory inputs (calm face + stress=5) | Both signals included; model makes best guess; high uncertain_flag if margin < 0.15 |
| No text at all | Zero-vector for text features; metadata-only prediction |
| Unknown ambience type | One-hot → all zeros; no crash |
| Corrupt numeric input | pd.to_numeric with errors="coerce"; fallback to median |
| First-time user (no previous_day_mood) | Default to 0 (neutral encoding) |
