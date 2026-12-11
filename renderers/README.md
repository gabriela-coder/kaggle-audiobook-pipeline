# Kaggle Dual-GPU Audiobook Renderers

Two self-contained **Kaggle GPU T4 × 2** notebooks for turning multi-voice `.txt` book chapters into full audiobooks. Edit **Section 1** for each new book, click **Save & Run All (Commit)**, and let Kaggle render unattended and sync finished audio to Google Drive.

## Repository Contents

```text
.
├── kokoro-82m-audiobook-renderer.ipynb         # Fast stock Kokoro-82M voices & blends
├── all-in-one-hybrid-audiobook-renderer.ipynb  # Qwen3-TTS custom narrator + Kokoro-82M cast
├── TEXT_PREP_GUIDE.md                          # Chapter formatting & text-prep guide (both renderers)
└── README.md
```

## Choosing a Notebook

| Feature | Kokoro-82M (`kokoro-82m-...ipynb`) | Hybrid Qwen3 + Kokoro (`all-in-one-hybrid-...ipynb`) |
| :--- | :--- | :--- |
| **Voices** | Stock Kokoro-82M voices & weighted blends | Zero-shot custom voice clone (Qwen3-TTS) + Kokoro-82M cast |
| **Speed (2× T4)** | Very fast (~20–40× real-time) | Moderate (~2–3× real-time on Qwen3 lines) |
| **Reference Audio** | None required | One clean 10–15s audio clip per cloned voice |
| **Runtime Setup** | ~45 sec (host Python, `transformers==4.49.0`) | ~2 min (isolated Python 3.12 `uv` venv in `/tmp`) |
| **Worker Model** | Isolated dual-GPU subprocesses per chapter | Persistent warm dual-GPU workers across all chapters |
| **Stability Controls** | FP16 with automatic FP32 fallback | `num2words` normalization, `chars/sec` retry guardrail, 50-line checkpoints, `-20 dBFS` loudness matching |
| **Google Drive Sync** | Optional `.txt` input + audio output + `.whl` backup | Optional `.txt` input + audio output |
| **Best For** | High-speed full-book rendering with stock voices | Non-fiction & fiction needing a custom narrator voice |

## Architecture Highlights

- **Single-Cell Configuration:** Every per-book setting (`INPUT_DIR` / `GDRIVE_INPUT_DIR`, `GDRIVE_DEST_DIR`, `VOICE_MAP`, pacing, and resume path) lives in **Section 1**. Nothing below Section 1 needs editing.
- **Zero CUDA Thread Collisions:** Spawns two isolated OS processes (`CUDA_VISIBLE_DEVICES=0` and `1`) instead of multi-threading inside one process. In the hybrid notebook, both workers stay warm in VRAM (`--daemon` mode) so models and voice prompts load only once per book.
- **Seamless Paragraph-Boundary Sharding:** Pre-phonemizes on CPU, interleaves whole paragraphs (`para_idx % 2`) across GPU 0 and GPU 1 for balanced finish times, applies a `4 ms` edge micro-fade to eliminate clicks, and stitches chunks back in order on natural `350 ms` paragraph pauses.
- **Ready-to-Use 5-Voice Cast:** Pre-configured `VOICE_MAP` (`narrator`, `men1`, `woman1`, `men2`, `woman2`) with an optional **Section 5** audition cell to preview every voice before committing.
- **Unattended Commit & 12h Resume:** Built for Kaggle's **Save Version → Save & Run All (Commit)** so GPU quota stops immediately when rendering finishes. Long books can resume cleanly via `PREV_OUTPUT_DIR`.

## Quick Start (Kaggle)

1. **Upload the notebook** you want to Kaggle (**File → Import Notebook**).
2. Open Kaggle's right-hand **Settings** panel and enable:
   - **Accelerator:** `GPU T4 x2` *(or `GPU T4`)*
   - **Internet:** `On`
3. **Provide your `.txt` chapters** *(and a voice clip dataset if using the Hybrid notebook)*:
   - **Kaggle Dataset mode (default, zero setup):** Upload your `.txt` chapter files as a Kaggle Dataset, attach it via **Add Input**, and set `INPUT_DIR` in **Section 1**.
   - **Google Drive mode:** Set up the `RCLONE_CONF` secret below, then set `GDRIVE_INPUT_DIR` and `UPLOAD_TO_GDRIVE = True` in **Section 1**.
4. **Run:** Click **Save Version → Save & Run All (Commit)** to run unattended, or set `RUN_AUDITION = True` in **Section 1** and run **Sections 1–3** + **Section 5 (Audition)** first to preview voices.

> **Quota tip:** On the Kokoro-82M notebook, you can test **Sections 1–3** (including Google Drive sync) and audition voices in **Section 5** with **Accelerator: None (CPU)** before turning on **GPU T4 × 2** for **Section 4**.

## Chapter `.txt` Format & Text Preparation

Put one `.txt` file per chapter in your input folder (sorted alphabetically, e.g., `01_intro.txt`, `02_chapter_one.txt`).

Plain text works with zero markup and defaults to `narrator`. To switch voices, add `[voice:<key>]` tags matching your `VOICE_MAP`:

```text
The morning train pulled out of the station as the fog began to lift. [pause:1.5s]

[voice:woman1] "Are we going to make the connection?" she asked.

[voice:men1] "We have ten minutes to spare," he replied.

[voice:narrator] Neither of them noticed the conductor watching from the doorway.
```

- Voice tags persist across paragraphs until another `[voice:...]` tag appears.
- Mid-paragraph voice switches insert an `80 ms` pause; paragraph breaks insert a `350 ms` pause.
- Insert exact custom silences anywhere with `[pause:1.5s]`, `[pause:500ms]`, or `[pause:2]` (inline or on its own line).
- Unsupported legacy tags like `[emphasis]`, `[slow]`, `[fast]`, and `[spell]` are stripped automatically.

For full formatting rules, spoken-form normalization, pacing limits, and optional Kokoro-only Misaki IPA/stress tags, see **[TEXT\_PREP\_GUIDE.md](https://www.google.com/search?q=.%2FTEXT_PREP_GUIDE.md)**.

## Hybrid Notebook: Reference Clip & Tuning Tips

- **Best reference clip:** One clean, single-speaker **10–15 second** clip (`.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`, or `.opus`) with steady narration tone and no background music or reverb.
- **How `ref_audio` works:** Clips longer than 15 seconds are automatically trimmed to the **first 15 seconds** (`ffmpeg -t 15`) and converted to 24 kHz mono WAV. If `ref_audio` points to a folder, it selects the first file matching `preferred_substring` (or the largest file by size if `preferred_substring = None`).
- **Sampling defaults (`QWEN3_TEMPERATURE = 0.65`, `QWEN3_TOP_P = 0.9`):** Tuned for consistent non-fiction narration with fewer random pitch or timbre shifts. Raise toward `0.85` for more expressive fiction, or lower toward `0.55` for flatter, steadier delivery.
- **2× faster Qwen3 option:** Switch `QWEN3_MODEL_ID` in Section 1 from `Qwen/Qwen3-TTS-12Hz-1.7B-Base` to `Qwen/Qwen3-TTS-12Hz-0.6B-Base`.

## Section 1 Configuration Reference

| Variable | Default | Notebook(s) | Purpose |
| :--- | :--- | :--- | :--- |
| `GDRIVE_INPUT_DIR` | `None` | Both | Google Drive folder containing `.txt` chapters (`None` uses `INPUT_DIR`) |
| `INPUT_DIR` | `"/kaggle/input/chapters"` | Both | Kaggle Dataset path for `.txt` chapters |
| `UPLOAD_TO_GDRIVE` | `False` | Both | Copy finished chapter audio to Google Drive via `rclone` |
| `GDRIVE_DEST_DIR` | `"Audiobooks/Output/My_Book"` | Both | Target Google Drive folder (auto-created) |
| `VOICE_MAP` | 5-voice preset | Both | Maps `[voice:<key>]` tags to Kokoro voices/blends or Qwen3 refs |
| `SPEED` / `KOKORO_SPEED` | `0.95` | Both | Kokoro speech speed (`0.85` slower, `1.0` normal, `1.1` brisk) |
| `OUTPUT_FORMAT` | `"mp3"` | Kokoro *(Sec. 3 in Hybrid)* | `"mp3"`, `"m4a"`, `"flac"`, or `"wav"` |
| `CREATE_ZIP` | `True` | Kokoro *(Sec. 3 in Hybrid)* | Bundles all rendered chapters into a `.zip` in Kaggle Output |
| `PREV_OUTPUT_DIR` | `None` | Both | Previous Commit output path to resume without re-rendering finished chapters |
| `RUN_AUDITION` | `False` | Both | Set `True` to run Section 5 voice preview (kept `False` for unattended Commits) |
| `QWEN3_MODEL_ID` | `"Qwen/Qwen3-TTS-12Hz-1.7B-Base"` | Hybrid | Qwen3-TTS checkpoint (`1.7B-Base` or `0.6B-Base`) |
| `QWEN3_TEMPERATURE` | `0.65` | Hybrid | Sampling temperature for Qwen3-TTS narration |
| `QWEN3_TOP_P` | `0.9` | Hybrid | Nucleus sampling cap for Qwen3-TTS |
| `USE_LOCAL_WHEELS` | `False` | Kokoro | Force installing `kokoro` & `misaki` from `GDRIVE_WHEELS_DIR` |
| `GDRIVE_WHEELS_DIR` | `"Audiobooks/Wheels"` | Kokoro | Google Drive folder with backup `.whl` files (auto-fallback if GitHub fails) |

## Optional Setup Guides

&lt;details&gt;
&lt;summary&gt;&lt;strong&gt;Google Drive Sync Setup (&lt;code&gt;rclone&lt;/code&gt; + Kaggle Secret)&lt;/strong&gt;&lt;/summary&gt;

1. Install [rclone](https://www.google.com/search?q=https%3A%2F%2Frclone.org%2F) locally and run `rclone config` to create a Google Drive remote named `gdrive`.
2. Base64-encode your `rclone.conf` into a single line (avoids newline stripping in Kaggle's Secrets UI):
   - **Linux:** `base64 -w0 ~/.config/rclone/rclone.conf`
   - **macOS:** `base64 -i ~/.config/rclone/rclone.conf | tr -d '\n'`
   - **Windows (PowerShell):** `[Convert]::ToBase64String([IO.File]::ReadAllBytes("$env:APPDATA\rclone\rclone.conf"))`
3. In Kaggle, go to **Add-ons → Secrets → Add a new secret**:
   - **Label:** `RCLONE_CONF`
   - **Value:** paste the Base64 string
   - Toggle the secret **ON** for the notebook.
4. Set `GDRIVE_DEST_DIR` (and optionally `GDRIVE_INPUT_DIR`) and `UPLOAD_TO_GDRIVE = True` in **Section 1**.

&lt;/details&gt;

&lt;details&gt;
&lt;summary&gt;&lt;strong&gt;Offline Wheel Backup for Kokoro &amp;amp; Misaki (Kokoro-82M Notebook)&lt;/strong&gt;&lt;/summary&gt;

Section 2 installs `kokoro` and `misaki` from GitHub by default and automatically falls back to `GDRIVE_WHEELS_DIR` if GitHub is unreachable (or set `USE_LOCAL_WHEELS = True` to pin your backup permanently). Run this once in a scratch cell after Section 3 to build and upload the `.whl` files to Drive:

```python
!pip wheel --no-deps --wheel-dir /tmp/build_wheels \
    git+https://github.com/hexgrad/misaki.git \
    git+https://github.com/hexgrad/kokoro.git

run_with_rclone_config(lambda conf, remote: subprocess.run(
    ["rclone", "--config", str(conf), "copy", "/tmp/build_wheels", f"{remote}:Audiobooks/Wheels", "--include", "*.whl", "-v"],
    check=True, env={**os.environ, "RCLONE_CONFIG": str(conf)},
))
```

&lt;/details&gt;

## Credits

- [hexgrad/Kokoro-82M](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Fhexgrad%2FKokoro-82M) & [hexgrad/kokoro](https://github.com/hexgrad/kokoro)
- [hexgrad/misaki](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fhexgrad%2Fmisaki)
- [Qwen/Qwen3-TTS](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2FQwen%2FQwen3-TTS-12Hz-1.7B-Base)
- [rclone](https://www.google.com/search?q=https%3A%2F%2Frclone.org%2F)
