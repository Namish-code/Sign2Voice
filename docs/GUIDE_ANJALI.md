# Sign2Voice — Complete Guide for **Anjali** (Batch C Clips, QA Testing & Live Demo Lead)

> **Your Assigned Branch:** `anjali/clips-batch3-and-qa`  
> **Repository:** `https://github.com/Namish-code/Sign2Voice.git`  
> **Golden Git Rule:** Always work and push ONLY on `anjali/clips-batch3-and-qa`. Never commit `.venv/` or push to `main` or anyone else's branch.

---

## Quick Prompt for Your AI Assistant (Antigravity / Cursor / Copilot)

```text
Read docs/GUIDE_ANJALI.md completely. Help me clone Sign2Voice on branch
`anjali/clips-batch3-and-qa`, set up Python `.venv`, run all unit tests + latency benchmark,
record my 13 Batch C signs + NEUTRAL clips cleanly, push my branch, and run the 40-word
cross-signer QA + live demo sentence verification. Never commit `.venv/` or touch `main`.
```

---

## 1. Prerequisites & First-Time Setup From GitHub

### Requirements on Your Laptop
- Windows 10/11 with working webcam & Chrome or Edge browser.
- **Git** installed (`git --version`).
- **Python 3.10, 3.11, or 3.12** installed (`python --version`). *(Avoid Python 3.13+ if MediaPipe/TensorFlow wheels aren't available for it.)*
- Wait until **Namish** confirms he added your GitHub account as a **Collaborator** on `Namish-code/Sign2Voice` (accept the GitHub invite).

### Download & Install Step-by-Step
Open **PowerShell** where you want the project folder and run:

```powershell
# 1. Clone YOUR exact branch directly from GitHub
git clone -b anjali/clips-batch3-and-qa https://github.com/Namish-code/Sign2Voice.git
cd Sign2Voice

# 2. Confirm you are on your branch (* anjali/clips-batch3-and-qa)
git branch

# 3. Create virtual environment & install packages
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Verify baseline tests & speed on YOUR laptop (QA Task #1!)
python -m unittest discover -s tests -v
python scripts/benchmark.py --frames 30
```
*(Save the output FPS and latency from `benchmark.py` — proving Sign2Voice runs smoothly on a second machine is great evidence for your project viva/report!)*

---

## 2. Your Parallel Responsibilities (No Waiting Around!)

You own **three clear deliverables**:
1. **Batch C Webcam Recordings:** `4` clips each for your `13` signs + `5` resting `NEUTRAL` clips.
2. **Multi-PC Automated QA & 40-Word Scorecard:** Verify tests + speed on your hardware, and build the test checklist for all 40 signs.
3. **Cross-Signer & End-to-End Live Demo Verification:** After Colab retraining finishes, test words recorded by **Namish** & **Rishab** to prove multi-person accuracy, and script **3–4 live spoken sentences** for the demo.

---

## 3. Recording Your 13 Core Signs (~15–20 minutes)

### Your Assigned Signs (`4` clips each)
`sad`, `school`, `she`, `sister`, `smalllittle`, `thankyou`, `they`, `time`, `today`, `tomorrow`, `we`, `yesterday`, `you`  
*(Plus `5` resting `NEUTRAL` clips)*

### Step A — Check Exact Gestures Using the Upgraded Sign Guide
1. Run the local web app:
   ```powershell
   .venv\Scripts\activate
   python app.py
   ```
2. Open **`http://127.0.0.1:5000`** in Chrome/Edge.
3. In the **Sign Guide** panel on the right:
   - Type each word into the **Search box** (e.g. `smalllittle`, `yesterday`).
   - Study the **Mirror View** (head/torso/arms) + **3x Zoomed Hand Close-Ups** (yellow = thumb).
   - Use **`Speed: 0.25x`** or drag the frame slider slowly, or open **Watch human ISL video (YouTube)** / **ISLRTC ISL Dictionary** for a real human reference.
4. **IMPORTANT:** Close the browser tab and stop `app.py` with **`Ctrl+C`** before starting `record_webcam_clips.py` so the webcam isn't locked!

### Step B — Record All 13 Words + `NEUTRAL`
Run inside `Sign2Voice` (with `.venv` activated):

```powershell
python scripts/record_webcam_clips.py --label sad --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label school --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label she --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label sister --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label smalllittle --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label thankyou --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label they --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label time --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label today --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label tomorrow --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label we --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label yesterday --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label you --clips 4 --seconds 2.0

# Resting negatives (hands resting down on desk/lap, sitting naturally)
python scripts/record_webcam_clips.py --label NEUTRAL --clips 5 --seconds 2.0
```

#### Exact 4 Camera Angles & Positions for Every Word (`4` clips)
Use these **4 exact variations** when pressing `SPACE` for each clip so the model generalizes across real sitting positions:

| Clip # | Angle / Camera Framing | Distance & Speed |
| :--- | :--- | :--- |
| **Clip 1** | **Straight Front (`0°`)** — centered facing camera directly | Normal arm's-length distance (~60 cm), natural speed |
| **Clip 2** | **Close-Up + Slight Shift** — sit slightly left or right off-center | ~15–20 cm closer (chest/shoulders fill more of frame), normal speed |
| **Clip 3** | **Slight Left Turn (`~10°–15°`)** — chair angled slightly left (both hands still visible) | Normal distance, **slightly slower** + brief ~0.3s hold at end |
| **Clip 4** | **Slight Right Turn (`~10°–15°`) or Wider Back** — chair angled slightly right | ~15 cm farther back (or slightly faster natural speed) |

**Recording checklist per clip (`SPACE` starts each `2.0 s` clip, `Q` quits):**
- Start signing right when red **`RECORDING`** appears after `3... 2... 1...`.
- Keep head, both shoulders, and active hand(s) inside the preview box (good front lighting, no bright window behind your head, and **never turn `45°–90°` sideways** where a hand gets hidden).

### Optional Step C — 5-Minute Anti-Bias Cross-Clips
Pick **8–10 signs from Namish's/Rishab's lists** (e.g., `alright`, `bad`, `good`, `hello`, `happy`, `house`, `howareyou`, `mother`) and record `1–2` clips each so multiple signers appear on difficult signs!

---

## 4. Upload Your Clips to GitHub

```powershell
git status
git add data/webcam_clips/
git commit -m "Anjali: add Batch C webcam clips and NEUTRAL negatives"
git push origin anjali/clips-batch3-and-qa
```
Let **Namish** know your branch is pushed so he can run the Colab GPU training!

---

## 5. Parallel QA & Demo Prep (Do While Colab Runs)

1. **Create the 40-Word Verification Scorecard** (in Google Sheets or a Markdown table in `reports/` on your branch):
   Columns: `Word` | `Recognized on Signer 1?` | `Recognized on Signer 2 (Cross-Check)?` | `Confused With?` | `Notes`.
2. **Prepare 3–4 Reliable Demo Sentences** from our 40-word list:
   - *"hello howareyou i good"*
   - *"goodmorning friend i happy today"*
   - *"thankyou doctor family alright"*
   - *"we school tomorrow"*
   Test performing each sentence cleanly with a short `0.8 s` relaxed pause between words (or faster with `NEUTRAL` reset) and confirm **`Speak Sentence`** reads the whole sentence aloud clearly.

---

## 6. After Namish Pushes the Retrained `3.0` Model
Pull the trained `models/` onto your branch and run the **cross-signer evaluation**:

```powershell
git pull origin namish/v3-model-and-sign-guide
python -m unittest discover -s tests -v
python scripts/benchmark.py --frames 30
python app.py
```
1. Specifically test **Namish's 14 words** (`alright` → `goodmorning`) on your webcam! Testing words that *someone else* recorded is the real test of generalization.
2. Verify all 3–4 demo sentences trigger cleanly without accidental double-triggers or false words when resting.
3. Share your final pass count & laptop FPS with **Rishab** (for the slides) and **Namish** (for final `main` merge)!
