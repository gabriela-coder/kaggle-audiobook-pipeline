# Book-to-TTS Prep Pipeline (Kokoro-82M / Misaki)

A zero-API, two-stage pipeline that turns raw `.pdf`, `.epub`, `.txt`, or `.md` books into clean, chapter-split `.txt` files tuned for **Kokoro-82M** (and its **Misaki** G2P frontend). Runs locally via CLI or on **Kaggle** with optional Google Drive sync via `rclone`.

## How It Works

1. **Deterministic local cleaning (`prep_book.py`)**
   - Extracts text from PDFs (`pymupdf` by default, or `marker-pdf` for multi-column/scanned layouts), EPUBs (in OPF `<spine>` order), Markdown, or plain text.
   - Auto-detects modal body font/size, strips repeating running headers/footers and edge page numbers, merges drop-caps, rejoins cross-line hyphens (dictionary-aware via `wordfreq`), tags headings with `[pause:1.5s]` / `[pause:0.8s]`, and runs conservative spoken-form normalization (dates, currencies, common abbreviations) while shielding `[pause:...]`/`[voice:...]` and Misaki `[word](/phonemes/)` tags.
   - Splits chapters via PDF TOC bookmarks, EPUB spine, or headings, and chunks long chapters cleanly at paragraph boundaries (`--max-words 4000`).

2. **Surgical blind-spot patching (`apply_patches.py`)**
   - `extract` scans cleaned chapters locally and pulls **only** sentences that hit Kokoro/Misaki blind spots (Roman numerals, slashes, ratios, degree/math symbols, street/academic abbreviations, heteronyms like past-tense `read`, editorial brackets, and drop-cap/OCR glues) into compact `batch_XX.txt` files plus `PROMPT.txt` and `manifest.json`.
   - Paste `PROMPT.txt` + `batch_01.txt` into Gemini web chat (zero API cost) and copy the JSON patch reply.
   - `apply` validates every patch against exact `manifest.json` offsets, anti-drift checks, and the US/GB Misaki phoneme alphabet (auto-normalizing ASCII `g → ɡ` and `r → ɹ` while rejecting non-Misaki IPA diphthongs).

## Repository Contents

| File | Role |
| :--- | :--- |
| `book-to-tts-prep-pipeline.ipynb` | Ready-to-run Kaggle notebook wrapping both scripts with an interactive chapter filter and live Step 3 JSON patch validator. |
| `prep_book.py` | Standalone CLI cleaner and chapter splitter for PDF, EPUB, TXT, and MD. |
| `apply_patches.py` | Standalone CLI extractor and guardrailed JSON patcher for Kokoro-82M / Misaki. |

## Quick Start (Kaggle)

1. Import `book-to-tts-prep-pipeline.ipynb` into Kaggle and turn **Settings → Internet → On** (enable **GPU T4** only if using `BACKEND = "marker"`).
2. *(Optional, for Google Drive)* Add your `rclone.conf` (plain or Base64-encoded) as a Kaggle Secret named `RCLONE_CONF` and toggle it ON under **Add-ons → Secrets**.
3. Place `prep_book.py` and `apply_patches.py` in your `GDRIVE_SCRIPTS_DIR` folder (or attach them as a Kaggle Dataset).
4. Edit **Cell 1** (`BOOK_FILENAME`, `GDRIVE_INPUT_DIR`, `GDRIVE_DEST_DIR`) and run top to bottom:
   - **Step 1a (`--inspect`)** — preview layout, headers/footers, and word retention without writing files.
   - **Step 1b (`prep_book.py`)** — clean, split, and optionally exclude front matter/notes via the checkbox widget.
   - **Step 2 (`extract`)** — generate `review_batches/<book>/` (`PROMPT.txt`, `manifest.json`, `batch_XX.txt`).
   - **Step 3** — paste Gemini's JSON replies into the widget for live validation.
   - **Step 4a / 4b (`apply`)** — preview unified diffs (`--dry-run`), then write final `.txt` chapters to `/kaggle/working/chapters_patched/<book>/` (and upload to Drive if `UPLOAD_TO_GDRIVE = True`).

## Quick Start (Local CLI)

```bash
pip install pymupdf num2words wordfreq
# Optional, for scanned or two-column PDFs:
# pip install marker-pdf

# 1. Inspect layout first
python prep_book.py my-book.pdf --inspect

# 2. Clean and split into chapters
python prep_book.py my-book.pdf -o chapters_clean/ --split-chapters --max-words 4000 --editorial-brackets keep

# 3. Extract Kokoro/Misaki blind spots into review batches
python apply_patches.py extract chapters_clean/ -o review_batches/

# 4. After pasting PROMPT.txt + batch_01.txt into Gemini web chat, dry-run & apply patches
python apply_patches.py apply chapters_clean/ -o chapters_patched/ --manifest review_batches/manifest.json --patches patches/ --dry-run
python apply_patches.py apply chapters_clean/ -o chapters_patched/ --manifest review_batches/manifest.json --patches patches/
```

## Notes

- Temporary work folders (`chapters_clean/`, `chapters_excluded/`, `patches/`) live in `/tmp/tts_prep_work/<book>/` and are namespaced per book, so you can switch books in the same Kaggle session without restarting the kernel.
- Set `SYNC_WORK_TO_GDRIVE = True` only on very long multi-batch books if you want `review_batches/`, `patches/`, and chapter exclusions backed up to Drive across timeouts.
- Once your chapter `.txt` files are ready, head to [../renderers/](https://www.google.com/search?q=..%2Frenderers%2F) to synthesize the audiobook.
