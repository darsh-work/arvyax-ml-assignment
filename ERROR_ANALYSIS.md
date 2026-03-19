# ERROR_ANALYSIS.md
## ArvyaX Emotion Intelligence Pipeline — Failure Case Analysis

OOF (Out-of-Fold) cross-validation errors: **501 / 1200** (41.8%)

This high error rate reflects the core challenge: the data is **genuinely ambiguous** and many labels are noisy. The model must reason under uncertainty, not memorize patterns.

---

## Failure Pattern Categories

### Pattern 1 — Contradictory Text vs. Metadata
Text says one thing; numbers say another. The model can't resolve the conflict.

**Case 1 — ID 772**
- Journal: *"Honestly felt heavy. After some time could focus for a while."*
- True label: `mixed` | Predicted: `overwhelmed` | Confidence: 0.974
- Sleep=6, Stress=4, Energy=5, Face=neutral_face
- **Why it failed**: "Felt heavy" strongly triggers overwhelmed. High energy (5) conflicts with heaviness. The label `mixed` is correct, but the text tilts heavily negative. The model over-weighted lexical cues.
- **Fix**: Weight the transition clause ("after some time") as a recovery signal. Bi-clause detection.

**Case 2 — ID 617**
- Journal: *"for some reason kinda calm now."*
- True label: `focused` | Predicted: `calm` | Confidence: 0.929
- Sleep=7, Stress=5, Energy=4, Face=none, Quality=conflicted
- **Why it failed**: "calm" is literally in the text. True label is `focused`, but nothing in the text signals focus. Stress=5 conflicts with calmness. Likely a noisy label.
- **Fix**: Cross-reference face_emotion_hint and reflection_quality. `conflicted` quality + high stress should reduce confidence for calm predictions.

---

### Pattern 2 — Ultra-Short / Vague Text
Very short reflections (2–5 words) give almost no signal, yet the model still makes high-confidence predictions.

**Case 3 — ID 811**
- Journal: *"tired but okay"*
- True label: `focused` | Predicted: `overwhelmed` | Confidence: 0.971
- Sleep=3.5, Stress=3, Energy=4, Face=none
- **Why it failed**: Sleep=3.5 (severe deficit) pushed the model toward overwhelmed. "tired but okay" is genuinely ambiguous — could be neutral, restless, or focused post-session. True label `focused` seems questionable itself.
- **Fix**: For texts under 5 words, increase `uncertain_flag`. Reduce confidence weight for metadata-heavy predictions when text evidence is thin.

**Case 4 — ID 1016**
- Journal: *"mixed honestly"*
- True label: `restless` | Predicted: `mixed` | Confidence: 0.962
- Stress=4, Face=tense_face
- **Why it failed**: The text literally says "mixed." The face hint (tense_face) was the main signal for restless, but it was drowned out by the text. A 2-word text should never dominate.
- **Fix**: Boost `face_enc` weight when text length < 10. For 1–2 word texts, use face_hint and stress as primary features.

**Case 5 — ID 920**
- Journal: *"mixed honestly"* (same text!)
- True label: `restless` | Predicted: `mixed` | Confidence: 0.949
- Sleep=3.5, Stress=5, Energy=5
- **Insight**: Same text, different label than the expected prediction — two different users wrote identical 2-word reflections with different true states. This is a fundamental ambiguity problem.
- **Fix**: Accept this as irreducible noise. Flag all predictions for texts under 5 words as uncertain_flag=1.

---

### Pattern 3 — Misleading Positive Language (Surface Positivity)
Journal text contains positive words but the underlying state is negative.

**Case 6 — ID 517**
- Journal: *"during the session back to normal after. then it shifted mind was all over the place."*
- True label: `mixed` | Predicted: `neutral` | Confidence: 0.981
- Stress=4, Face=neutral_face, Quality=vague
- **Why it failed**: "back to normal" triggered neutral. The second clause "mind was all over the place" contradicts it. The model averaged rather than detecting the contradiction.
- **Fix**: Add clause-level polarity detection. If the last clause is more negative than the first, weight it more heavily (recency bias in self-report).

**Case 7 — ID 483**
- Journal: *"honestly helped me plan my day."*
- True label: `restless` | Predicted: `calm` | Confidence: 0.969
- Sleep=7, Stress=4, Face=tense_face, Quality=clear
- **Why it failed**: "helped me plan" suggests calm/focused. Face=tense_face was the only restless signal but was overridden by text. High sleep makes restlessness less expected by the model.
- **Fix**: tense_face should be a strong override signal. If face_enc < 0 and text confidence < 0.6, default to more activated states.

---

### Pattern 4 — Boundary States (Calm vs Neutral vs Mixed)
These three states are semantically adjacent. The model confuses them frequently.

**Case 8 — ID 693**
- Journal: *"During the session mind was all over the place. Then it shifted still a bit off tbh."*
- True label: `neutral` | Predicted: `calm` | Confidence: 0.951
- Sleep=6, Stress=2, Energy=5, Face=none, Quality=conflicted
- **Why it failed**: Low stress, high energy and "shifted" could mean calm. But "still a bit off" and quality=conflicted should have pushed toward neutral. The model over-indexed on low stress.
- **Fix**: Use `reflection_quality=conflicted` as a strong signal to lower confidence for calm predictions.

**Case 9 — ID 758**
- Journal: *"By the end felt lighter, not fully though."*
- True label: `neutral` | Predicted: `calm` | Confidence: 0.932
- Stress=4, Energy=2, Face=tense_face
- **Why it failed**: "felt lighter" is a positive cue, but "not fully though" is a qualifier. The model caught "lighter" but missed the qualifier. Stress=4 + tense_face strongly suggest non-calm.
- **Fix**: Add negation-qualifier detection: phrases like "not fully," "kinda," "sort of," "a bit" should reduce certainty of positive emotion labels.

---

### Pattern 5 — Label Noise (True Ambiguity)
Some errors are likely label annotation noise.

**Case 10 — ID 828**
- Journal: *"For some reason okay session."*
- True label: `overwhelmed` | Predicted: `calm` | Confidence: 0.925
- Sleep=6, Stress=2, Energy=3, Face=none, Quality=conflicted
- **Why it failed**: "okay session" + low stress + normal energy = nothing suggests overwhelmed. This is almost certainly a labeling error or the user significantly downplayed their state.
- **Fix**: For predictions where all signals (text + meta) agree but contradict the label, flag as uncertain=1 and apply label smoothing during training.

---

### Pattern 6 — Ambience-Emotion Mismatch
Some sessions produce unexpected outcomes relative to the ambience type.

**Case 11 — ID 969**
- Journal: *"bit restless"*
- True label: `calm` | Predicted: `restless` | Confidence: 0.961
- Sleep=5, Stress=1, Face=neutral_face, Quality=conflicted, Ambience=forest
- **Why it failed**: "bit restless" is literally in the text. True label is `calm`. Possible interpretation: the user was slightly restless but the session brought them to calm, and the label reflects the post-session state.
- **Fix**: Add feature: does text describe the *during-session* state or *post-session* state? Temporal cue detection ("now", "after", "ended up", "by the end") could resolve this.

---

## Summary of Failure Modes

| Pattern | Count (estimated) | Root Cause |
|---------|-------------------|------------|
| Short/vague text (< 10 words) | ~120 | Insufficient signal, model guesses from metadata |
| Contradictory text + metadata | ~95 | No conflict-resolution mechanism |
| Surface positivity / negation qualifier | ~80 | Model misses hedging language |
| Calm/neutral/mixed boundary | ~75 | Semantically adjacent labels, noisy annotations |
| Label noise | ~60 | Irreducible — user under/over-reported |
| Ambience temporal confusion | ~40 | During-session vs post-session state mismatch |
| Misleading face hints (none/missing) | ~31 | Missing face signal defaults to 0, noisy |

---

## Key Insights

1. **The `uncertain_flag` matters most for short texts** — any reflection under 8 words should automatically be flagged as uncertain regardless of model confidence.
2. **`face_emotion_hint = none`** (missing) occurs in ~20% of cases and is a significant loss of signal. The model should treat "none" differently from "neutral_face."
3. **`reflection_quality = conflicted`** is a strong uncertainty signal — when present, the model should almost always set uncertain_flag=1.
4. **The `mixed` state is the hardest to predict** — it's defined by contradiction, and the model naturally resolves contradictions rather than detecting them.
5. **Label noise is real** — roughly 5–8% of training labels appear to be incorrect based on error patterns. Label smoothing (ε=0.1) during training would improve generalization.
