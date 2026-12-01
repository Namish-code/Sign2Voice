# Sign2Voice — Execution Guide for **Namish** (Team Lead, Training & Integration)

> **Your Active Branch:** `namish/v3-model-and-sign-guide`  
> **Repository:** `https://github.com/Namish-code/Sign2Voice.git`  
> **Golden Git Rule:** Never push unfinished work directly to `main`. Keep `main` clean until the whole team approves the final merged version.

---

## Quick Prompt for Your AI Assistant (Antigravity / Cursor / Copilot)

```text
Read docs/GUIDE_NAMISH.md completely. I am Namish, working on branch `namish/v3-model-and-sign-guide`.
Verify we are on `namish/v3-model-and-sign-guide` (never `main`), help me finish my Batch A recordings,
merge Rishab's and Anjali's branches safely when ready, prepare Google Drive/Colab training, and verify all tests.
```

---

## 1. Current Project Status (From Right Now)
Everything below is already built and verified on `namish/v3-model-and-sign-guide`:
- **Feature Set 3.0 (`486` dims/frame):** Shoulder/palm-normalized hands + body anchors + inter-hand interaction metrics + finger geometry velocities + wrist kinematics + lag-2 acceleration (`dx2`), backwards-compatible with existing `2.0` models.
- **Model Candidates (`src/sign2voice/models.py`):** `ConvBiGRUAttention` and `ConvFormer` (`DepthwiseConv1D` + `ECA` channel attention + `MultiHeadAttention`), trained with `hoyso48`-style temporal/spatial occlusion masking + cosine LR warmup.
- **Live App (`app.py`):** Localhost-only (`127.0.0.1:5000`), active-motion window trimming, `IntentEngine` debouncing, and the upgraded **Sign Guide** (searchable, 3x hand close-ups, forearms + torso/head silhouette, slow-mo, slider, YouTube & ISLRTC links).
- **Already recorded on this branch (`data/webcam_clips/`):** `NEUTRAL` (10 clips), `good` (3), `hello` (3), `thankyou` (3).

---

## 2. Step-by-Step Checklist From This Moment On

### Step A — Unlock Rishab & Anjali on GitHub (2 minutes)
1. Open `https://github.com/Namish-code/Sign2Voice` in your browser.
2. Go to **Settings -> Collaborators -> Add people**.
3. Add **Rishab** and **Anjali** using their GitHub usernames or emails so they can accept the invite and push to their own branches:
   - `rishab/clips-batch2-and-tuning`
   - `anjali/clips-batch3-and-qa`
4. Share `docs/GUIDE_RISHAB.md` and `docs/GUIDE_ANJALI.md` with them (both files are already inside their cloned folders!).

---

### Step B — Check Sign Positions & Finish Your Batch A Recordings (~15 minutes)

#### Your Assigned 14 Core Signs (`4` clips each)
`alright`, `bad`, `biglarge`, `brother`, `clean`, `cold`, `doctor`, `family`, `father`, `friend`, `good` *(record 1+ more to make 4)*, `goodafternoon`, `goodevening`, `goodmorning`

#### How to Learn Any Unfamiliar Sign Before Recording
1. Start the local server:
   ```powershell
   .venv\Scripts\activate
   python app.py
   ```
2. Open `http://127.0.0.1:5000` in Chrome or Edge.
3. In the **Sign Guide** panel on the right, type the word into the **Search box** (e.g. `doctor`, `goodevening`).
4. Watch the left **Mirror View** (head/torso/arms) and the right **3x Hand Close-Ups** (yellow = thumb). Drag the frame slider or click **Watch human ISL video (YouTube)** / **ISLRTC ISL Dictionary** if you want to see a real person demonstrate it.
5. **CRITICAL:** Close the browser tab and stop `app.py` with **`Ctrl+C`** before running the recorder, otherwise Chrome locks your webcam!

#### Record Each Sign (`4` clips × `2.0 s`)
Run one word at a time inside `Sign2Voice`:
```powershell
python scripts/record_webcam_clips.py --label alright --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label bad --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label biglarge --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label brother --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label clean --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label cold --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label doctor --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label family --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label father --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label friend --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label good --clips 1 --seconds 2.0
python scripts/record_webcam_clips.py --label goodafternoon --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label goodevening --clips 4 --seconds 2.0
python scripts/record_webcam_clips.py --label goodmorning --clips 4 --seconds 2.0
```
#### Exact 4 Camera Angles & Positions for Every Word (`4` clips)
Use these **4 exact variations** when pressing `SPACE` for each clip so the model generalizes across real sitting positions:

| Clip # | Angle / Camera Framing | Distance & Speed |
| :--- | :--- | :--- |
| **Clip 1** | **Straight Front (`0°`)** — centered facing camera directly | Normal arm's-length distance (~60 cm), natural speed |
| **Clip 2** | **Close-Up + Slight Shift** — sit slightly left or right off-center | ~15–20 cm closer (chest/shoulders fill more of frame), normal speed |
| **Clip 3** | **Slight Left Turn (`~10°–15°`)** — chair angled slightly left (both hands still visible) | Normal distance, **slightly slower** + brief ~0.3s hold at end |
| **Clip 4** | **Slight Right Turn (`~10°–15°`) or Wider Back** — chair angled slightly right | ~15 cm farther back (or slightly faster natural speed) |

**Two strict rules (`SPACE` starts each `2.0 s` clip, `Q` quits early):**
- Start moving only when red **`RECORDING`** appears after `3... 2... 1...`.
- Always keep your **head, both shoulders, and active hand(s)** inside the box — **never turn sideways (`45°–90°`)** where your hand hides behind your body.

---

### Step C — Quick Anti-Bias Cross-Clips & Push (~5 minutes)
1. Optional but recommended: once Batch A is done, record **1–2 clips each** for 8–10 of Rishab's/Anjali's words (so your model sees multiple people across hard signs).
2. Commit and push your clips onto your branch:
   ```powershell
   git add data/webcam_clips/
   git commit -m "Namish: complete Batch A webcam clips"
   git push origin namish/v3-model-and-sign-guide
   ```

---

### Step D — Merge Team Branches & Run Colab GPU Training
Once Rishab pushes `rishab/clips-batch2-and-tuning` and Anjali pushes `anjali/clips-batch3-and-qa`:

1. **Pull & merge both branches into `namish/v3-model-and-sign-guide`:**
   ```powershell
   git fetch origin
   git merge origin/rishab/clips-batch2-and-tuning
   git merge origin/anjali/clips-batch3-and-qa
   python -m unittest discover -s tests -v
   ```
   *(Because `.npz` files include millisecond timestamps, `data/webcam_clips/` merges without filename conflicts. If Rishab tuned `configs/sign2voice.yaml`, inspect the diff cleanly.)*

2. **Upload updated `Sign2Voice/` folder to Google Drive (`/content/drive/MyDrive/Sign2Voice`)**
   Make sure the Drive copy includes updated `src/`, `configs/`, `notebooks/`, and the merged `data/webcam_clips/`! *(You do NOT need to upload `.venv/` or `.git/` to Drive.)*

3. **Run Colab Training #1 — Production Live Model (`VOCAB_MODE = "core"`, ~10 mins on T4 GPU):**
   - Open `notebooks/train_sign2voice_colab.ipynb` in Colab (`Runtime -> Change runtime type -> T4 GPU`).
   - Confirm `VOCAB_MODE = "core"` (`40` signs + `NEUTRAL`, auto-detects `data/webcam_clips`).
   - Run all cells. Colab trains both `ConvBiGRUAttention` and `ConvFormer`, selects the champion by `val_macro_f1`, calibrates temperature, and downloads `sign2voice_v2_artifacts.zip`.
   - **Save/extract `sign2voice_v2_artifacts.zip` directly into your local `Sign2Voice/` folder** (`models/` and `reports/`).

4. **Optional Colab Training #2 — Full 262-Word Benchmark for Slides/Report (`VOCAB_MODE = "all"`, ~15 mins):**
   - Remember: changing `VOCAB_MODE = "all"` and running again in Colab **overwrites Drive's `models/` and `reports/`**.
   - **ONLY do this AFTER downloading and saving your `Core-40` zip!**
   - In Colab, copy `reports/evaluation_report.json` from Run 2 as `evaluation_report_all262.json` for your PPT/viva comparison table (`Core-40` real-time accuracy vs `All-262` full-dataset accuracy), while keeping the crisp **`Core-40` `models/`** on your PC for live demos!

---

### Step E — Final Verification & Clean Merge to `main`
1. Locally verify the extracted `3.0` model passes everything:
   ```powershell
   python -m unittest discover -s tests -v
   python scripts/benchmark.py --frames 30
   python app.py
   ```
2. Push the final trained `models/` and `reports/` onto `namish/v3-model-and-sign-guide` so Rishab & Anjali can pull and cross-test on their laptops.
3. Once Anjali & Rishab sign off on the 40-word live check, merge `namish/v3-model-and-sign-guide` into `main` via GitHub Pull Request!
