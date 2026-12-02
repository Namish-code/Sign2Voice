# Sign2Voice — QA Scorecard & Demo Verification Report (Anjali)

- **Branch:** `anjali/clips-batch3-and-qa`
- **Role:** Batch C Clips, Multi-PC Automated QA & Live Demo Lead
- **Baseline Model Audited:** `v2.0` (`ConvBiGRUAttention`, `365`-dim features, `41` classes)

---

## 1. Hardware & Automated Suite Baseline (QA Task #1)

- **Python / Runtime Environment (Windows 11):** Python `3.12.10` in `.venv`
  - Verified compatible wheel set: `tensorflow==2.18.1`, `mediapipe==0.10.21`, `numpy==1.26.4`, `scipy==1.14.1`, `matplotlib==3.9.4`, `opencv-python==4.10.0.84`.
  - Fixed `requirements.txt` upper bounds (`opencv-python<4.11`, `mediapipe<0.10.30`, `tensorflow<2.20`, `scipy<1.15`) so fresh installs keep `mediapipe.python.solutions.holistic` and NumPy `1.26.4` C-API compatibility, and fixed the stale `--https` flag in `README.md`.
- **Live Server Smoke Test (`python app.py --port 5055`):**
  - `/health` → `200 OK` (`status="ok"`, `mode="v2"`, `feature_version="2.0"`, `num_classes=41`)
  - `/config` → `200 OK` (`target_fps=30`, `480x360`, `min_conf=0.35`, `hold_seconds=0.45`, `cooldown_seconds=0.8`)
  - `/references` → `200 OK` (`40` core Sign Guide entries loaded, including all `13` Batch C signs)
- **Unit Test Baseline (`python -m unittest discover -s tests -v`):**
  - `23/23` tests expected after adding `scripts/record_batch_c.py` plan verification (`test_features`, `test_inference_and_server`, `test_intent_engine`, `test_audit_webcam_clips`).
- **Pipeline Latency Benchmark (`python scripts/benchmark.py --frames 30`):**

| Stage | Mean (ms) | p50 (ms) | p95 (ms) | Samples (`n`) |
| :--- | ---: | ---: | ---: | ---: |
| `decode` | 1.73 | 1.66 | 2.67 | 30 |
| `clahe` | 0.77 | 0.80 | 1.18 | 30 |
| `mediapipe` | 47.18 | 48.72 | 54.23 | 30 |
| `model` | 13.73 | 13.25 | 16.32 | 24 |
| `intent` | 0.12 | 0.12 | 0.21 | 24 |
| **Total** | **60.80** | **62.50** | **70.83** | **30** |

- **Estimated Sustained Pipeline FPS:** **`16.4 fps`**

---

## 2. Offline Evaluation Baseline (`reports/evaluation_report.json`)

- **Test Set (`n = 133`):** Top-1 `94.74%`, Top-5 `98.50%`, Macro-F1 `95.52%`, Weighted-F1 `94.83%`, ECE `0.0404`, Brier `0.0985`.
- **Temporal Simulation (`15.0 fps`, `1.8s` clips):** Active commit correct rate `93.91%` (`115` clips), wrong commit rate `3.48%`, false triggers `3` (`5.556/min` on `NEUTRAL`: `hello` ×2, `old` ×1).
- **Watchlist Confusions (`reports/confusion_matrix.json`):**
  - `NEUTRAL` → `hello` (2), `old` (1)
  - `he` → `she` (1)
  - `hot` → `school` (1)
  - `i` → `you` (1)
  - `you` → `i` (1)

---

## 3. 40-Word Verification Scorecard

Fill in **`Recognized on Signer 1?`** (`Pass` / `Fail`) and **`Recognized on Signer 2 (Cross-Check)?`** (`Pass` / `Fail`) during live webcam QA (`v2` baseline and post-Colab `v3.0`).

| Word | Batch | Recognized on Signer 1? | Recognized on Signer 2 (Cross-Check)? | Confused With? | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `NEUTRAL` *(resting)* | Shared | Pending live test | Pending live test | `hello` (2), `old` (1) in baseline eval | Baseline F1 `0.9091`; verify no false triggers while idle |
| `alright` | Namish (A) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `bad` | Namish (A) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `biglarge` | Namish (A) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `brother` | Namish (A) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `clean` | Namish (A) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `cold` | Namish (A) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `doctor` | Namish (A) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `family` | Namish (A) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `father` | Namish (A) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `friend` | Namish (A) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `good` | Namish (A) | Pending live test | Pending live test | - | Baseline F1 `1.0000` (3 existing webcam clips) |
| `goodafternoon` | Namish (A) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `goodevening` | Namish (A) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `goodmorning` | Namish (A) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `goodnight` | Rishab (B) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `happy` | Rishab (B) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `he` | Rishab (B) | Pending live test | Pending live test | `she` (1) in baseline eval | Baseline F1 `0.8000` — watch pronoun orientation |
| `hello` | Rishab (B) | Pending live test | Pending live test | Triggered from `NEUTRAL` (2) in eval | Baseline F1 `0.7500` (3 existing webcam clips) |
| `hospital` | Rishab (B) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `hot` | Rishab (B) | Pending live test | Pending live test | `school` (1) in baseline eval | Baseline F1 `0.8000` |
| `house` | Rishab (B) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `howareyou` | Rishab (B) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `i` | Rishab (B) | Pending live test | Pending live test | `you` (1) in baseline eval | Baseline F1 `0.6667` — watch pointing direction |
| `medicine` | Rishab (B) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `mother` | Rishab (B) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `new` | Rishab (B) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `old` | Rishab (B) | Pending live test | Pending live test | Triggered from `NEUTRAL` (1) in eval | Baseline F1 `0.8571` |
| `sad` | Anjali (C) | Pending live test | Pending live test | - | Baseline F1 `1.0000` (`support: 1`) |
| `school` | Anjali (C) | Pending live test | Pending live test | Confused with `hot` (1) in eval | Baseline F1 `0.8571` |
| `she` | Anjali (C) | Pending live test | Pending live test | Confused with `he` (1) in eval | Baseline F1 `0.8571` |
| `sister` | Anjali (C) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `smalllittle` | Anjali (C) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `thankyou` | Anjali (C) | Pending live test | Pending live test | - | Baseline F1 `1.0000` (3 existing webcam clips) |
| `they` | Anjali (C) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `time` | Anjali (C) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `today` | Anjali (C) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `tomorrow` | Anjali (C) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `we` | Anjali (C) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `yesterday` | Anjali (C) | Pending live test | Pending live test | - | Baseline F1 `1.0000` |
| `you` | Anjali (C) | Pending live test | Pending live test | `i` (1) in baseline eval | Baseline F1 `0.6667` — watch pointing direction |

---

## 4. Live Demo Sentences Checklist

Use `configs/sign2voice.yaml` timing (`hold_seconds: 0.45`, `cooldown_seconds: 0.80`, `neutral_reset_seconds: 0.80`). Pause cleanly (~`0.8s` relaxed or `NEUTRAL`) between signs and verify **`Speak Sentence`** reads the full phrase aloud.

| # | Demo Sentence | Words Covered (Batches) | Clean Commit? | Speak Sentence Verified? | Notes |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | `hello howareyou i good` | B, B, B, A | Pending | Pending | Watch `i` vs `you` and `hello` hold stability |
| 2 | `goodmorning friend i happy today` | A, A, B, B, C | Pending | Pending | Mixes all 3 signers' batches |
| 3 | `thankyou doctor family alright` | C, A, A, A | Pending | Pending | Medical / greeting scenario |
| 4 | `we school tomorrow` | C, C, C | Pending | Pending | Watch `school` vs `hot` |

---

## 5. Batch C Recording Verification Gate

Record all missing Batch C clips with the guided runner (skips words already at target):

```powershell
python scripts/record_batch_c.py
```

Or verify manually after recording all 13 Batch C signs (`4` clips × `2.0s`) + `5` `NEUTRAL` clips:

```powershell
python scripts/audit_webcam_clips.py --batch c --strict
```
