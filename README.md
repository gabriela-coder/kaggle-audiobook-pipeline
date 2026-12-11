# kaggle-audiobook-pipeline

An end-to-end, zero-API workflow for turning raw books (`.pdf`, `.epub`, `.txt`, `.md`) into multi-voice audiobooks on **Kaggle** with optional Google Drive sync via `rclone`.

```text
Raw Book (.pdf / .epub / .txt / .md)
   └─▶ prep-pipeline/   Clean, chapter-split, & surgically patch blind spots
        └─▶ Clean .txt Chapters (Kaggle Dataset or Google Drive)
             └─▶ renderers/   Dual-GPU T4 × 2 synthesis (Kokoro-82M or Hybrid Qwen3 + Kokoro)
                  └─▶ Finished Audiobook (.mp3 / .m4a / .flac / .wav + .zip)
```

## Pipeline Stages

| Stage | Folder | What It Does | Runs On |
| :--- | :--- | :--- | :--- |
| **1. Text Prep** | [prep-pipeline/](https://www.google.com/search?q=.%2Fprep-pipeline%2F) | Extracts, cleans, and splits books into chapters (`prep_book.py`), then extracts and validates Kokoro/Misaki blind-spot patches (`apply_patches.py`). | Local CLI or Kaggle (CPU; GPU optional for `marker-pdf`) |
| **2. Audio Rendering** | [renderers/](https://www.google.com/search?q=.%2Frenderers%2F) | Renders chapter `.txt` files across **2× T4 GPUs** using either fast stock **Kokoro-82M** voices or a **Hybrid Qwen3-TTS + Kokoro-82M** cast. | Kaggle GPU T4 × 2 |

## Repository Structure

```text
kaggle-audiobook-pipeline/
├── README.md
├── LICENSE
├── .gitignore
├── prep-pipeline/
│   ├── README.md
│   ├── book-to-tts-prep-pipeline.ipynb
│   ├── prep_book.py
│   └── apply_patches.py
└── renderers/
    ├── README.md
    ├── kokoro-82m-audiobook-renderer.ipynb
    ├── all-in-one-hybrid-audiobook-renderer.ipynb
    ├── TEXT_PREP_GUIDE_QWEN3.md
    └── TEXT_PREP_GUIDE_KOKORO_MISAKI.md
```

## Choosing Your Path (Stage 1 → Stage 2)

- **Kokoro-82M only:** Run the full [prep-pipeline/](https://www.google.com/search?q=.%2Fprep-pipeline%2F) (`prep_book.py` + `apply_patches.py`, which adds Misaki `[word](/phonemes/)` overrides), then render with [renderers/kokoro-82m-audiobook-renderer.ipynb](https://www.google.com/search?q=.%2Frenderers%2F).
- **Hybrid Qwen3-TTS + Kokoro-82M:** Qwen3-TTS narrator lines expect plain text without Misaki IPA markup. Run `prep_book.py` (skipping Misaki IPA patches on Qwen3 lines) or prep raw text using [renderers/TEXT\_PREP\_GUIDE\_QWEN3.md](https://www.google.com/search?q=.%2Frenderers%2FTEXT_PREP_GUIDE_QWEN3.md), then render with [renderers/all-in-one-hybrid-audiobook-renderer.ipynb](https://www.google.com/search?q=.%2Frenderers%2F).
- **Already have clean `.txt` chapters?** Jump straight to [renderers/](https://www.google.com/search?q=.%2Frenderers%2F).

## Shared Kaggle Setup

- **Google Drive sync (optional):** All three notebooks use the same Kaggle Secret named **`RCLONE_CONF`** (Base64-encoded `rclone.conf`; `prep-pipeline` also falls back to `RCLONE_CONFIG`). Setup instructions are in [renderers/README.md](https://www.google.com/search?q=.%2Frenderers%2FREADME.md).
- **Unattended runs:** Both renderer notebooks default to `RUN_AUDITION = False` so **Save Version → Save & Run All (Commit)** renders your book cleanly and releases GPU quota as soon as it finishes.

## Credits

- [hexgrad/Kokoro-82M](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2Fhexgrad%2FKokoro-82M) & [hexgrad/kokoro](https://github.com/hexgrad/kokoro)
- [hexgrad/misaki](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fhexgrad%2Fmisaki)
- [Qwen/Qwen3-TTS](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2FQwen%2FQwen3-TTS-12Hz-1.7B-Base)
- [PyMuPDF](https://www.google.com/search?q=https%3A%2F%2Fpymupdf.readthedocs.io%2F) & [rclone](https://www.google.com/search?q=https%3A%2F%2Frclone.org%2F)
