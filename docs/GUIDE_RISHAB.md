# Sign2Voice — Complete Guide for **Rishab** (Batch B Clips, Live UX Tuning & Presentation Lead)

> **Your Assigned Branch:** `rishab/clips-batch2-and-tuning`  
> **Repository:** `https://github.com/Namish-code/Sign2Voice.git`  
> **Golden Git Rule:** Always work and push ONLY on `rishab/clips-batch2-and-tuning`. Never commit `.venv/` or push to `main` or anyone else's branch.

---

## Quick Prompt for Your AI Assistant (Antigravity / Cursor / Copilot)

```text
Read docs/GUIDE_RISHAB.md completely. Help me set up Sign2Voice from GitHub on branch
`rishab/clips-batch2-and-tuning`, verify `python app.py` and the tests run on my Windows PC,
guide me through recording my 13 Batch B signs + NEUTRAL clips, tune IntentEngine live
responsiveness if needed, and gather exact metrics for our team slides/report.
Never commit `.venv/` or touch `main`.
```

---

## 1. Prerequisites & First-Time Setup From GitHub

### Requirements on Your Laptop
- Windows 10/11 with working webcam & Chrome or Edge browser.
- **Git** installed (`git --version`).
- **Python 3.10, 3.11, or 3.12** installed (`python --version`). *(Avoid Python 3.13+ if MediaPipe/TensorFlow wheels aren't available for it.)*
- Wait until **Namish** confirms he added your GitHub account as a **Collaborator** on `Namish-code/Sign2Voice` (accept the GitHub email/notification invite).

### Download & Install Step-by-Step
Open **PowerShell** inside the folder where you want the project (e.g. `Desktop`) and run:

```powershell
# 1. Clone YOUR exact branch directly from GitHub
git clone -b rishab/clips-batch2-and-tuning https://github.com/Namish-code/Sign2Voice.git
cd Sign2Voice

# 2. Verify you are on your branch (should show * rishab/clips-batch2-and-tuning)
git branch

# 3. Create a private Python virtual environment and install dependencies
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Run quick check to confirm everything works
python -m unittest discover -s tests -v
```
*(All unit tests should print `OK` at the end. Note: `.venv/` is automatically ignored by `.gitignore`, so it won't be uploaded to GitHub.)*

---

## 2. Your Parallel Responsibilities (No Waiting Around!)

You own **three clear deliverables**:
1. **Batch B Webcam Recordings:** `4` clips each for your `13` signs + `5` resting `NEUTRAL` clips.
2. **Live Feel & Sensitivity Tuning:** Checking whether real-time word commits feel smooth (not laggy, not spamming false words).
3. **Project Presentation & Report Deck:** Building the slides/write-up comparing our Sign2Voice v3 architecture against open-source baselines using real verified metrics.

---

## 3. Recording Your 13 Core Signs (~15–20 minutes)

### Your Assigned Signs (`4` clips each)
`goodnight`, `happy`, `he`, `hello`, `hospital`, `hot`, `house`, `howareyou`, `i`, `medicine`, `mother`, `new`, `old`  
*(Plus `5` resting `NEUTRAL` clips)*

### Step A — Preview How to Sign Each Word Clearly
1. Start the local dashboard:
   ```powershell
   .venv\Scripts\activate
   python app.py
   ```
2. Open **`http://127.0.0.1:5000`** in Chrome/Edge.
3. Use the **Sign Guide** panel on the right:
   - Type any of your 13 words into the **Search box** (e.g., `goodnight`, `howareyou`).
   - Watch the left **Mirror View** (head/torso/arms) and the right **3x Hand Close-Ups** (yellow = thumb).
   - Drag the slider frame-by-frame or click **Watch human ISL video (YouTube)** / **ISLRTC ISL Dictionary** to see a real person demonstrate it.
4. **IMPORTANT:** Close the browser tab and stop `app.py` (**`Ctrl+C`**) before recording — otherwise the browser keeps the camera locked!

### Step B — Run the Recorder (`4` clips × `2.0 s` per sign)
Run these commands inside `Sign2Voice` (with `.venv` activated):

```powershell
python scripts/record_webcam_clips.py --label goodnight --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label happy --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label he --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label hello --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label hospital --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label hot --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label house --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label howareyou --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label i --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label medicine --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label mother --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label new --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label old --clips 4 --seconds 2.0

# Resting negatives (hands down on lap/desk, sitting still, natural pause)
python scripts/record_webcam_clips.py --label NEUTRAL --clips 5 --seconds 2.0
```

#### Exact 4 Camera Angles & Positions for Every Word (`4` clips)
Use these **4 exact variations** when pressing `SPACE` for each clip so the model handles different seats and camera angles:

| Clip # | Angle / Camera Framing | Distance & Speed |
| :--- | :--- | :--- |
| **Clip 1** | **Straight Front (`0°`)** — centered facing camera directly | Normal arm's-length distance (~60 cm), natural speed |
| **Clip 2** | **Close-Up + Slight Shift** — sit slightly left or right off-center | ~15–20 cm closer (chest/shoulders fill more of frame), normal speed |
| **Clip 3** | **Slight Left Turn (`~10°–15°`)** — chair angled slightly left (both hands still visible) | Normal distance, **slightly slower** + brief ~0.3s hold at end |
| **Clip 4** | **Slight Right Turn (`~10°–15°`) or Wider Back** — chair angled slightly right | ~15 cm farther back (or slightly faster natural speed) |

**How to record cleanly (`SPACE` starts each `2.0 s` clip, `Q` quits early):**
- Wait until **`3... 2... 1...`** finishes and red **`RECORDING`** shows, then sign once cleanly and hold the ending briefly.
- Keep your **head, both shoulders, and active hand(s)** inside the preview box (avoid bright windows directly behind your head, and **never turn `45°–90°` sideways** where a hand gets hidden).

### Optional Step C — 5-Minute Anti-Bias Bonus
If time permits before pushing, pick **8–10 words from Namish's or Anjali's lists** (e.g., `alright`, `doctor`, `family`, `friend`, `thankyou`, `school`, `sad`, `you`) and record `1–2` clips each so multiple signers appear across hard signs!

---

## 4. Parallel Tasks (Do While Others Record / Colab Trains)

### Task 1 — Audit Live UX & `IntentEngine` Feel
While running `python app.py`:
- Test the sentence bar (`Speak Sentence`, `Undo Last`, `Copy`, `Clear`, `Voice: On/Muted`).
- Watch the live **Confidence** and **Hold Progress** bars and test whether `configs/sign2voice.yaml` (`intent_engine` section) feels right:
  - `min_conf` (`0.62`): raise slightly if random gestures trigger false words; lower if valid signs barely miss committing.
  - `hold_seconds` (`0.45`): lower slightly (e.g. `0.38`) if commits feel too slow; raise if passing hands trigger prematurely.
  - `cooldown_seconds` (`0.80`): pause before committing another word.
- Note your recommended values (Wait until after Namish merges the new Colab model before committing final threshold edits, or log them for the team!).

### Task 2 — Build Team Presentation / Report Slides
Pull exact verified data straight from files in this repository:
- **Metrics:** Read `reports/evaluation_report.json` (initial Core-40 baseline: `94.74%` Top-1, `98.5%` Top-5, `95.52%` Macro-F1, `ECE = 0.0404`; update with the final `3.0` Colab report once Namish pushes it!).
- **What makes Sign2Voice unique vs. open-source benchmarks:**
  1. **Vs. AI4Bharat MS Teams Integration:** AI4Bharat writes 5-second `.mp4` batches to disk with raw `1920x1080` coordinates and zero idle rejection; Sign2Voice runs real-time frame streaming with wrist/palm/shoulder + finger-angle invariants, `NEUTRAL` pause rejection, and `IntentEngine` debouncing.
  2. **Vs. Kaggle 1st-Place (`hoyso48` ISLR):** Sign2Voice adopts its `ConvFormer` (`DepthwiseConv1D` + `ECA` + `MultiHeadAttention`), lag-2 acceleration (`dx2`), and temporal/spatial occlusion masking into a real-time webcam pipeline with an interactive Sign Guide trainer.

---

## 5. Upload Your Work to GitHub

```powershell
# Check only your branch and data/webcam_clips (or slides/notes) are modified
git status

git add data/webcam_clips/
git commit -m "Rishab: add Batch B webcam clips and NEUTRAL negatives"
git push origin rishab/clips-batch2-and-tuning
```
Then tell **Namish** your branch is pushed!

---

## 6. After Namish Finishes Colab Retraining (Final Check)
Once Namish updates `namish/v3-model-and-sign-guide` with the new `models/`:
```powershell
git pull origin namish/v3-model-and-sign-guide
python -m unittest discover -s tests -v
python app.py
```
Cross-test **Anjali's 13 signs** (`sad` → `you`) live on your laptop to confirm the model works across different signers, and finalize the accuracy numbers in your slides!
