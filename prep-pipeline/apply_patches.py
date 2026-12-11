#!/usr/bin/env python3
"""apply_patches.py — Offline Gemini Web-Chat JSON-patch workflow for Kokoro-82M (Misaki).

Designed for zero-API usage with the Gemini web interface across books with dozens
of chapter chunks (e.g. 60 files from `prep_book.py --max-words 4000`):

  1. `extract`: Scans all chapter .txt files locally and pulls ONLY sentences that hit
     Kokoro/Misaki blind spots (Roman numerals, slashes, ratios, temperatures, street
     abbreviations, past-tense `read`, `[editorial]` brackets, OCR/drop-cap glitches)
     into 1-3 compact `batch_XX.txt` files plus a `manifest.json` with exact offsets.
  2. Paste/upload `PROMPT.txt` + `batch_01.txt` into Gemini web chat and copy its JSON.
  3. `apply`: Reads Gemini's JSON (from clipboard or `.json` file/folder), validates
     every patch against strict anti-drift & Misaki phoneme guardrails, and applies
     them surgically back across all chapter files.

Examples:
    # Step 1: Extract only flagged sentences across all 60 files into 1-2 review batches
    python apply_patches.py extract chapters_clean -o review_batches

    # Step 2 (optional): Dry-run Gemini's JSON straight from your clipboard
    python apply_patches.py apply chapters_clean -o chapters_patched --manifest review_batches/manifest.json --from-clipboard --dry-run

    # Step 3: Save clipboard JSON as you go (e.g. batch_01.json, batch_02.json), then apply all at once
    python apply_patches.py apply chapters_clean -o chapters_patched --manifest review_batches/manifest.json --patches patches/ --show-diff

Optional dependencies:
    pip install wordfreq     # improves detection of collapsed compounds (selfesteem) & drop-caps (Ihave)
"""

from __future__ import annotations

import argparse
import ctypes
import difflib
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Guardrail & Misaki phoneme definitions
# ---------------------------------------------------------------------------

TTS_DIRECTIVE_RE = re.compile(r"\[(?:voice|pause):[^\]]+\]", re.IGNORECASE)
MISAKI_PHONEME_RE = re.compile(r"\[([^\]\n]+)\]\(/([^/\n]*)/\)")
MISAKI_STRESS_RE = re.compile(r"\[([^\]\n]+)\]\(([+-]\d+)\)")
ANY_BRACKET_PAREN_RE = re.compile(r"\[[^\]\n]+\]\([^)\n]*\)")
EDITORIAL_BRACKET_RE = re.compile(r"\[(?!voice:|pause:)[^\]\n]{1,80}\](?!\()")
EDITORIAL_BRACKET_STRIP_RE = re.compile(r"\s*\[(?!voice:|pause:)[^\]\n]{1,80}\](?!\()")

MISAKI_US_PHONEMES = frozenset(
    "pbtdkɡfvθðszʃʒhmnŋlɹwjʧʤɾʔ"  # consonants (U+0261 'ɡ', not ASCII 'g')
    "iɪɛæɑɔʊuʌəɜᵊᵻ"               # vowels
    "AIOWY"                        # US diphthongs
    "ˈˌ "                          # stress & multi-word space
)
MISAKI_GB_PHONEMES = MISAKI_US_PHONEMES | frozenset("Qɒaː")
MISAKI_FORBIDDEN_BIGRAMS = ("eɪ", "aɪ", "oʊ", "əʊ", "aʊ", "ɔɪ", "tʃ", "dʒ")

# ---------------------------------------------------------------------------
# Candidate extraction detectors (tuned to Kokoro-82M + Misaki blind spots)
# ---------------------------------------------------------------------------

# Unambiguous multi-character Roman numerals (II..XXXIX)
ROMAN_CLEAR_RE = re.compile(
    r"\b(?:III|II|IV|VIII|VII|VI|IX|XIII|XII|XI|XIV|XVIII|XVII|XVI|XV|XIX|"
    r"XX(?:III|II|IV|VIII|VII|VI|IX|I)?|XXX(?:III|II|IV|VIII|VII|VI|IX|I)?)\b"
)
# Contextual Roman numerals (catches "World War I", "Part I", "Henry V", "Louis XL")
ROMAN_CTX_RE = re.compile(
    r"\b(?:King|Queen|Pope|Emperor|Tsar|Czar|Henry|Louis|Charles|George|Edward|Richard|"
    r"Philip|James|William|Elizabeth|Catherine|Peter|Nicholas|Alexander|Napoleon|Pius|Leo|"
    r"World War|War|Part|Chapter|Book|Volume|Vol\.|Act|Scene|Section|Phase|Stage|Type|"
    r"Class|Grade|Level|Mark|Tier|Article|Amendment|Appendix)\s+"
    r"(?:I|V|X|L|C|D|M|XL|LX|XC|CD|DC|CM|MM)\b"
)

# Numeric or word slashes (1/2, 9/11, 24/7, and/or, km/h) outside Misaki tags
SLASH_RE = re.compile(r"(?<![/\w])[A-Za-z0-9]+/[A-Za-z0-9]+(?![/\w])")

# Ratios & Bible/verse colons (3:1, 16:9, 3:16), skipping obvious clock times (10:00, 9:05 AM)
RATIO_RE = re.compile(r"\b\d+:\d+\b(?!\s*(?:AM|PM|a\.m\.|p\.m\.))")
CLOCK_ZERO_RE = re.compile(r"\b(?:[01]?\d|2[0-3]):00\b")

# Degrees & rare math symbols (Kokoro already handles × and +)
DEGREE_SYMBOL_RE = re.compile(r"°[CFKcfk]?\b|[÷±≈≠≤≥µΩ]")

# Street & academic abbreviations Kokoro misreads (skip plain "Dr. Silva" which Kokoro reads fine)
STREET_ST_RE = re.compile(r"\bSt\.")
STREET_DR_RE = re.compile(r"\b[A-Z][a-z]+\s+Dr\.")
ACAD_ABBR_RE = re.compile(r"\b(?:No|Nos|Fig|Figs|Eq|Vol|Ave|Blvd|Rd|Ln|Ct|Mt|Ft)\.|(?-i:\b(?:pp|p|cf|ibid|et al)\.)")

# Ambiguous hyphenated numeric idioms (50-50, 20-20, 24-7) — avoids flooding on year ranges (1945-1989)
HYPHEN_IDIOM_RE = re.compile(r"\b(\d{1,2})[-–—]\1\b|\b24[-–—]7\b")

# Skipped / complex currency tokens that prep_book.py intentionally left raw (excluding plain -$50)
LEFTOVER_CURRENCY_RE = re.compile(r"(?<![\-–−])(?:[$£€]|R\$)\s*\d|\bR\$\s*\d|\breais\b", re.IGNORECASE)

# Glued trailing footnote digits on lowercase words (e.g. "democracy1", "growth23")
GLUED_FOOTNOTE_RE = re.compile(r"\b[a-z]{3,}\d{1,2}\b")

# Fallback drop-cap glue list when `wordfreq` is not installed
FALLBACK_DROPCAP_RE = re.compile(
    r"\b(?:Ihave|Iwas|Ihad|Iam|Iwill|Iwould|Ican|Icould|Idid|Ido|Itold|Iwent|Isaw|"
    r"Iknew|Ifelt|Ithought|Inever|Istill|Ijust|Iwant|Ineed|Imust|Astudy|Anew|Agreat|"
    r"Asingle|Asimple|Afew|Along|Alarge|Asmall|Agood|Acentury|Adecade|Ayear|Anumber)\b"
)

# Abbreviations that must NOT trigger sentence breaks during sentence slicing
SENTENCE_ABBR_RE = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|vs|Fig|Figs|Vol|No|Nos|Eq|Ch|Inc|Ltd|Co|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|pp|p|cf|al|etc|e\.g|i\.e|U\.S|U\.K)"
    r"|\b[A-Z])\.$"
)

# Default heteronym (confirmed Kokoro failure). Extra ones are opt-in via --extra-heteronyms.
DEFAULT_HETERONYMS = ("read",)
ALL_HETERONYMS = ("read", "live", "lead", "wind", "bow", "tear")

_WORDFREQ_FN: Callable[[str, str], float] | None | bool = None


def _get_zipf_fn() -> Callable[[str, str], float] | None:
    global _WORDFREQ_FN
    if _WORDFREQ_FN is None:
        try:
            from wordfreq import zipf_frequency
            _WORDFREQ_FN = zipf_frequency
        except ImportError:
            _WORDFREQ_FN = False
    return _WORDFREQ_FN if callable(_WORDFREQ_FN) else None


WEB_CHAT_PROMPT = """\
You are an audiobook copy-editor preparing flagged English sentences for the Kokoro-82M TTS engine using the Misaki G2P frontend.

You will receive a batch of numbered excerpts (`[F0001]`, `[F0002]`, ...) extracted from a book because they matched a local heuristic. Many excerpts may be fine as-is — ONLY emit a patch when an excerpt actually needs a fix for Kokoro-82M.

### Output Schema (strict JSON, no prose outside JSON)
{
  "patches": [
    {
      "id": "F0001",
      "find": "exact unique substring inside [F0001] (3-6 words)",
      "replace": "corrected substring",
      "reason": "brief tag"
    }
  ]
}

### Hard Rules
1. ALWAYS include the exact `"id"` (e.g. `"F0001"`) of the excerpt you are patching. You may emit multiple patches for the same `"id"` if needed.
2. NEVER paraphrase, summarize, drop, or add sentences. Preserve all `[pause:...]` and `[voice:...]` tags verbatim.
3. Include 2-4 surrounding words in `"find"` so it matches uniquely inside that excerpt (e.g. `"Yesterday I read a chapter"`, NEVER bare `"read"`).
4. Skip any excerpt that Kokoro already reads cleanly (present/future `"read"`, clock times like `10:00`/`9:05 AM`, years like `1984`, `Dr.` before a person's name, plain numbers like `Room 101`, `-$50`, `10-20%`, `1,000th`, `3×5`, `50+`).
5. If nothing in the batch needs fixing, return `{"patches": []}`.

### What TO Patch
1. **Roman numerals** (Kokoro says "Roman eight"): expand in context (`"Henry VIII"` -> `"Henry the Eighth"`, `"World War II"` -> `"World War Two"`, `"Part IV"` -> `"Part Four"`).
2. **Slashes** (Kokoro says "slash"): convert to spoken English (`"1/2 the power"` -> `"half the power"`, `"24/7"` -> `"twenty-four seven"`, `"9/11"` -> `"nine eleven"`, `"and/or"` -> `"and or"`).
3. **Ratios & temperatures**: `"3:1 ratio"` -> `"three to one ratio"`, `"72°F"` -> `"seventy-two degrees Fahrenheit"`, `"John 3:16"` -> `"John three sixteen"`.
4. **Ambiguous street & academic abbreviations**: `"Oak Dr."` -> `"Oak Drive"`, `"St. James St."` -> `"Saint James Street"`, `"Fig. 3"` -> `"Figure 3"`, `"et al."` -> `"et al"`.
5. **Ambiguous hyphenated numbers**: `"50-50"` -> `"fifty-fifty"`, `"24-7"` -> `"twenty-four seven"`, or unexpanded complex currency expressions (`"$1.5M/year"` -> `"one point five million dollars a year"`).
6. **Past-tense "read" & tricky heteronyms** (use Misaki inline syntax `[word](/phonemes/)` ONLY when context clearly requires it):
   - Past tense `read`: `"Yesterday I read a"` -> `"Yesterday I [read](/ɹˈɛd/) a"`
   - Adjective `live` (rhymes with hive): `"[live](/lˈIv/)"` vs. verb `live`: `"[live](/lˈɪv/)"`
   - Metal `lead` (if ambiguous): `"[lead](/lˈɛd/)"`
   - `wind` (twist): `"[wind](/wˈInd/)"`; `bow` (bend): `"[bow](/bˈW/)"`; `tear` (rip): `"[tear](/tˈɛɹ/)"`
   - Foreign / hard currency words if needed: `"[reais](/hAˈIs/)"`
7. **Extraction / OCR artifacts**:
   - Glued drop-caps (`"Ihave"` -> `"I have"`, `"Astudy"` -> `"A study"`)
   - Collapsed compound hyphens (`"selfesteem"` -> `"self-esteem"`)
   - Glued footnote digits (`"democracy1"` -> `"democracy"`)
   - Editorial brackets: drop `[sic]` / `[emphasis added]`; unwrap `[the president]` -> `"the president"`.

### Strict Misaki Phoneme Alphabet (US English — NEVER use standard IPA diphthongs or ASCII `r`/`g`)
Use ONLY these symbols inside `[word](/phonemes/)` and put primary stress `ˈ` directly before the stressed vowel:
- Consonants: `p b t d k ɡ` (U+0261) `f v θ ð s z ʃ ʒ h m n ŋ l ɹ w j ʧ ʤ ɾ ʔ`
- Short/lax vowels: `ɪ` (bit) `ɛ` (bet) `æ` (bat) `ɑ` (cot) `ʌ` (but) `ʊ` (book) `ə` (sofa) `ᵊ` (syllabic schwa) `ᵻ` (roses)
- Long/tense vowels: `i` (beat) `u` (boot) `ɔ` (caught) `ɜ` (bird)
- Misaki diphthongs (MUST use single uppercase letters, NOT two-char IPA):
  - `A` = /eɪ/ (bay), `I` = /aɪ/ (buy), `O` = /oʊ/ (boat), `W` = /aʊ/ (cow), `Y` = /ɔɪ/ (boy)
- Stress: `ˈ` (primary), `ˌ` (secondary).
- Valid examples: `[read](/ɹˈɛd/)`, `[Kokoro](/kˈOkəɹO/)`, `[reais](/hAˈIs/)`, `[COVID-19](/kˈOvɪd nˈIntˈin/)`.
"""


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class CandidateSpan:
    cid: str
    file: str
    start: int
    end: int
    text: str
    reasons: list[str]


@dataclass
class PatchItem:
    find: str
    replace: str
    reason: str = ""
    cid: str | None = None
    file: str | None = None


@dataclass
class RejectedPatch:
    patch: PatchItem
    code: str
    detail: str


@dataclass
class AppliedPatch:
    patch: PatchItem
    start: int
    end: int


@dataclass
class FilePatchReport:
    source: str
    total_proposed: int = 0
    applied: list[AppliedPatch] = field(default_factory=list)
    rejected: list[RejectedPatch] = field(default_factory=list)

    def print_summary(self, quiet_unchanged: bool = False) -> None:
        if quiet_unchanged and self.total_proposed == 0:
            return
        rej_counts: dict[str, int] = {}
        for r in self.rejected:
            rej_counts[r.code] = rej_counts.get(r.code, 0) + 1
        rej_str = ", ".join(f"{k}={v}" for k, v in sorted(rej_counts.items())) if rej_counts else "none"
        print(
            f"[patch] {self.source} | proposed={self.total_proposed} | "
            f"applied={len(self.applied)} | skipped={len(self.rejected)} ({rej_str})"
        )
        for r in self.rejected:
            id_tag = f"id={r.patch.cid} " if r.patch.cid else ""
            snippet = r.patch.find.replace("\n", "\\n")
            if len(snippet) > 60:
                snippet = snippet[:57] + "..."
            print(f"        SKIP [{r.code}] {id_tag}{r.detail}: {snippet!r}")


# ---------------------------------------------------------------------------
# Sentence slicing & candidate detection (`extract`)
# ---------------------------------------------------------------------------

def _iter_paragraph_spans(text: str) -> list[tuple[int, int]]:
    """Return exact (start, end) character spans of non-empty paragraphs separated by `\\n\\n`."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for m in re.finditer(r"\n\s*\n", text):
        s, e = pos, m.start()
        if text[s:e].strip():
            spans.append((s, e))
        pos = m.end()
    if pos < len(text) and text[pos:].strip():
        spans.append((pos, len(text)))
    return spans


def _split_paragraph_sentences(para: str, base_offset: int) -> list[tuple[int, int]]:
    """Split a paragraph into exact (start, end) sentence offsets without breaking on abbreviations."""
    if len(para.split()) <= 55:
        lead = len(para) - len(para.lstrip())
        trail = len(para) - len(para.rstrip())
        return [(base_offset + lead, base_offset + len(para) - trail)]

    boundaries: list[int] = [0]
    # Look for [.!?] + optional closing quote/paren + whitespace + plausible sentence opener
    for m in re.finditer(r'([.!?])(["\'\u201d\u2019)\]]*)([ \t]+)(?=[A-Z0-9"\'\u201c\u2018(\[])', para):
        punct = m.group(1)
        if punct == ".":
            prefix = para[boundaries[-1]:m.start() + 1]
            # Skip decimal numbers (2.10) or known abbreviations (Dr., St., Fig., U.S., J.)
            if m.start() > 0 and para[m.start() - 1].isdigit():
                continue
            if SENTENCE_ABBR_RE.search(prefix):
                continue
        boundaries.append(m.end())
    boundaries.append(len(para))

    spans: list[tuple[int, int]] = []
    for a, b in zip(boundaries, boundaries[1:]):
        seg = para[a:b]
        lead = len(seg) - len(seg.lstrip())
        trail = len(seg) - len(seg.rstrip())
        s = base_offset + a + lead
        e = base_offset + b - trail
        if e > s:
            spans.append((s, e))
    return spans or [(base_offset, base_offset + len(para))]


def _detect_sentence_reasons(
    sentence: str,
    heteronym_re: re.Pattern[str] | None,
    check_oov: bool = True,
) -> list[str]:
    """Return list of Kokoro/Misaki blind-spot category tags hit by `sentence`."""
    # Strip existing [pause:...]/[voice:...] and Misaki tags before scanning
    probe = TTS_DIRECTIVE_RE.sub("", sentence)
    probe = MISAKI_PHONEME_RE.sub(r"\1", probe)
    probe = MISAKI_STRESS_RE.sub(r"\1", probe)

    reasons: list[str] = []

    if ROMAN_CLEAR_RE.search(probe) or ROMAN_CTX_RE.search(probe):
        reasons.append("roman")

    if SLASH_RE.search(probe):
        reasons.append("slash")

    for rm in RATIO_RE.finditer(probe):
        if not CLOCK_ZERO_RE.fullmatch(rm.group(0)):
            reasons.append("ratio")
            break

    if DEGREE_SYMBOL_RE.search(probe):
        reasons.append("symbol")

    if STREET_ST_RE.search(probe) or STREET_DR_RE.search(probe) or ACAD_ABBR_RE.search(probe):
        reasons.append("abbr")

    if HYPHEN_IDIOM_RE.search(probe):
        reasons.append("hyphen_num")

    if LEFTOVER_CURRENCY_RE.search(probe):
        reasons.append("currency")

    if EDITORIAL_BRACKET_RE.search(probe):
        reasons.append("bracket")

    if heteronym_re is not None and heteronym_re.search(probe):
        reasons.append("heteronym")

    # Extraction / OCR artifacts
    artifact_hit = bool(GLUED_FOOTNOTE_RE.search(probe))
    zipf = _get_zipf_fn() if check_oov else None

    if not artifact_hit:
        if zipf is not None:
            for wm in re.finditer(r"\b([A-Za-z]{4,})\b", probe):
                w = wm.group(1)
                # 1. Glued drop-cap I/A + common lowercase word (Ihave, Astudy, Iwalked)
                if w[0] in ("I", "A") and w[1:].islower():
                    if zipf(w.lower(), "en") == 0.0 and zipf(w[1:], "en") >= 3.0:
                        artifact_hit = True
                        break
                # 2. All-lowercase OOV word >= 7 chars (collapsed compound like selfesteem or OCR typo)
                elif w.islower() and len(w) >= 7 and zipf(w, "en") == 0.0:
                    artifact_hit = True
                    break
        elif FALLBACK_DROPCAP_RE.search(probe):
            artifact_hit = True

    if artifact_hit:
        reasons.append("artifact")

    return reasons


def extract_candidates_from_files(
    files: list[Path],
    heteronyms: tuple[str, ...] = DEFAULT_HETERONYMS,
    check_oov: bool = True,
) -> tuple[list[CandidateSpan], int, Counter[str]]:
    """Scan all chapter files and return strictly disjoint CandidateSpans."""
    het_re = (
        re.compile(r"\b(?:" + "|".join(re.escape(w) for w in heteronyms) + r")\b", re.IGNORECASE)
        if heteronyms
        else None
    )

    candidates: list[CandidateSpan] = []
    total_book_words = 0
    reason_counts: Counter[str] = Counter()
    seq = 1

    for src in files:
        text = src.read_text(encoding="utf-8")
        total_book_words += len(text.split())

        for p_start, p_end in _iter_paragraph_spans(text):
            para = text[p_start:p_end]
            sent_spans = _split_paragraph_sentences(para, p_start)

            flagged_indices: dict[int, list[str]] = {}
            for idx, (s_start, s_end) in enumerate(sent_spans):
                reasons = _detect_sentence_reasons(text[s_start:s_end], het_re, check_oov=check_oov)
                if reasons:
                    flagged_indices[idx] = reasons

            if not flagged_indices:
                continue

            # Expand index ranges: for heteronyms ("read"), include the previous sentence for tense context
            raw_ranges: list[tuple[int, int, list[str]]] = []
            for idx in sorted(flagged_indices.keys()):
                reasons = flagged_indices[idx]
                lo = idx - 1 if ("heteronym" in reasons and idx > 0) else idx
                raw_ranges.append((lo, idx, reasons))

            # Merge overlapping or directly adjacent sentence ranges inside the same paragraph
            merged: list[tuple[int, int, list[str]]] = []
            for lo, hi, reasons in raw_ranges:
                if merged and lo <= merged[-1][1] + 1:
                    prev_lo, prev_hi, prev_r = merged[-1]
                    combined_r = list(dict.fromkeys(prev_r + reasons))
                    merged[-1] = (prev_lo, max(prev_hi, hi), combined_r)
                else:
                    merged.append((lo, hi, list(reasons)))

            for lo, hi, reasons in merged:
                c_start = sent_spans[lo][0]
                c_end = sent_spans[hi][1]
                cid = f"F{seq:04d}"
                seq += 1
                candidates.append(
                    CandidateSpan(
                        cid=cid,
                        file=src.name,
                        start=c_start,
                        end=c_end,
                        text=text[c_start:c_end],
                        reasons=reasons,
                    )
                )
                for r in reasons:
                    reason_counts[r] += 1

    return candidates, total_book_words, reason_counts


def write_review_batches(
    candidates: list[CandidateSpan],
    out_dir: Path,
    max_words_per_batch: int = 6000,
) -> list[Path]:
    """Write PROMPT.txt, manifest.json, and batch_XX.txt files ready for Gemini web chat."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "PROMPT.txt").write_text(WEB_CHAT_PROMPT, encoding="utf-8")

    # Save exact coordinates for deterministic patching back across all chapter files
    manifest_payload = {
        "version": 1,
        "count": len(candidates),
        "items": {
            c.cid: {
                "file": c.file,
                "start": c.start,
                "end": c.end,
                "reasons": c.reasons,
                "text": c.text,
            }
            for c in candidates
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Remove stale batch_*.txt files from previous extract runs in the same folder
    for old in out_dir.glob("batch_*.txt"):
        old.unlink()

    batches: list[list[CandidateSpan]] = []
    cur: list[CandidateSpan] = []
    cur_words = 0

    for c in candidates:
        wc = len(c.text.split())
        if cur and max_words_per_batch > 0 and cur_words + wc > max_words_per_batch:
            batches.append(cur)
            cur = [c]
            cur_words = wc
        else:
            cur.append(c)
            cur_words += wc
    if cur:
        batches.append(cur)

    batch_paths: list[Path] = []
    for b_idx, items in enumerate(batches, start=1):
        lines = [
            f"# Review Batch {b_idx}/{len(batches)} ({len(items)} excerpts)",
            "# Return ONLY the JSON patch object using the exact [Fxxxx] IDs below.",
            "",
        ]
        for c in items:
            tags = ", ".join(c.reasons)
            lines.append(f"[{c.cid}] ({c.file} | {tags})")
            lines.append(c.text)
            lines.append("")
        bp = out_dir / f"batch_{b_idx:02d}.txt"
        bp.write_text("\n".join(lines), encoding="utf-8")
        batch_paths.append(bp)

    return batch_paths


# ---------------------------------------------------------------------------
# Clipboard & robust JSON parsing (`apply`)
# ---------------------------------------------------------------------------

def read_clipboard_text() -> str:
    """Read UTF-8 text from the OS clipboard without corrupting IPA characters."""
    if sys.platform == "win32":
        # Native Win32 UTF-16LE clipboard read preserves IPA (ɹˈɛd, ɡ) regardless of console codepage
        try:
            CF_UNICODETEXT = 13
            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            user32.GetClipboardData.restype = ctypes.c_void_p
            kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
            kernel32.GlobalLock.restype = ctypes.c_void_p
            kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
            if user32.OpenClipboard(0):
                try:
                    handle = user32.GetClipboardData(CF_UNICODETEXT)
                    if handle:
                        ptr = kernel32.GlobalLock(handle)
                        if ptr:
                            try:
                                return ctypes.wstring_at(ptr)
                            finally:
                                kernel32.GlobalUnlock(handle)
                finally:
                    user32.CloseClipboard()
        except Exception:
            pass
        # Fallback to PowerShell with forced UTF-8 stdout
        res = subprocess.run(
            [
                "powershell", "-NoProfile", "-Command",
                "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Get-Clipboard -Raw",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return res.stdout

    if sys.platform == "darwin":
        res = subprocess.run(["pbpaste"], capture_output=True, text=True, encoding="utf-8", check=True)
        return res.stdout

    for cmd in (["wl-paste", "--no-newline"], ["xclip", "-selection", "clipboard", "-o"], ["xsel", "--clipboard", "--output"]):
        if shutil.which(cmd[0]):
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True)
            return res.stdout

    raise RuntimeError("Could not read clipboard on this platform; save Gemini's JSON to a .json file and pass --patches.")


def parse_json_patches(raw_text: str, default_file: str | None = None) -> list[PatchItem]:
    """Extract one or more JSON patch objects from raw text (tolerating markdown fences and surrounding prose)."""
    decoder = json.JSONDecoder()
    items: list[PatchItem] = []
    pos = 0
    found_any = False

    while pos < len(raw_text):
        brace = raw_text.find("{", pos)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(raw_text, brace)
            pos = end
        except json.JSONDecodeError:
            pos = brace + 1
            continue

        if not isinstance(obj, dict):
            continue

        # Format 1: {"patches": [{"id": "F0001", "find": ..., "replace": ...}, ...]}
        if isinstance(obj.get("patches"), list):
            found_any = True
            for raw in obj["patches"]:
                if not isinstance(raw, dict):
                    continue
                cid = raw.get("id")
                if isinstance(cid, str):
                    cid = cid.strip().strip("[]")
                fname = raw.get("file") or default_file
                items.append(
                    PatchItem(
                        find=raw.get("find", ""),
                        replace=raw.get("replace", ""),
                        reason=str(raw.get("reason", "")),
                        cid=cid if cid else None,
                        file=str(fname) if fname else None,
                    )
                )

        # Format 2: {"files": {"02_ch1.txt": [{"find": ..., "replace": ...}], ...}}
        if isinstance(obj.get("files"), dict):
            found_any = True
            for fname, plist in obj["files"].items():
                if not isinstance(plist, list):
                    continue
                for raw in plist:
                    if not isinstance(raw, dict):
                        continue
                    items.append(
                        PatchItem(
                            find=raw.get("find", ""),
                            replace=raw.get("replace", ""),
                            reason=str(raw.get("reason", "")),
                            cid=raw.get("id"),
                            file=str(fname),
                        )
                    )

    if not found_any:
        raise ValueError("No valid JSON object containing a 'patches' list or 'files' map was found.")
    return items


# ---------------------------------------------------------------------------
# Guardrail validation & atomic patch application
# ---------------------------------------------------------------------------

def _normalize_and_validate_misaki(
    find_text: str,
    replace_text: str,
    accent: str = "us",
    validate: bool = True,
) -> tuple[str, str | None]:
    """Normalize ASCII 'g' -> U+0261 'ɡ' and 'r' -> U+0279 'ɹ' in Misaki tags, then validate syntax & phoneme alphabet."""
    allowed = MISAKI_GB_PHONEMES if accent == "gb" else MISAKI_US_PHONEMES
    errors: list[str] = []

    if validate:
        existing_links = set(ANY_BRACKET_PAREN_RE.findall(find_text))
        for tok in ANY_BRACKET_PAREN_RE.findall(replace_text):
            if tok in existing_links:
                continue
            if not (MISAKI_PHONEME_RE.fullmatch(tok) or MISAKI_STRESS_RE.fullmatch(tok)):
                errors.append(f"malformed Misaki tag {tok!r}")
        if errors:
            return replace_text, "; ".join(errors)

    def _check_phoneme(m: re.Match[str]) -> str:
        word, raw_ph = m.group(1), m.group(2)
        ph = raw_ph.replace("g", "ɡ").replace("r", "ɹ")
        if not validate:
            return f"[{word}](/{ph}/)"
        if not ph.strip():
            errors.append(f"empty phoneme tag for [{word}]")
            return m.group(0)
        for bg in MISAKI_FORBIDDEN_BIGRAMS:
            if bg in ph:
                errors.append(f"non-Misaki IPA bigram {bg!r} in [{word}](/{raw_ph}/)")
                return m.group(0)
        bad_chars = sorted({ch for ch in ph if ch not in allowed})
        if bad_chars:
            desc = ", ".join(f"{ch!r} (U+{ord(ch):04X})" for ch in bad_chars)
            errors.append(f"invalid Misaki symbol(s) {desc} in [{word}](/{raw_ph}/)")
            return m.group(0)
        return f"[{word}](/{ph}/)"

    normalized = MISAKI_PHONEME_RE.sub(_check_phoneme, replace_text)
    if errors:
        return replace_text, "; ".join(errors)

    if validate:
        for sm in MISAKI_STRESS_RE.finditer(normalized):
            val = int(sm.group(2))
            if not (-2 <= val <= 2):
                return replace_text, f"out-of-range Misaki stress modifier {sm.group(0)!r}"

    return normalized, None


def validate_and_apply_file_patches(
    text: str,
    patches: list[PatchItem],
    manifest_items: dict[str, dict[str, Any]] | None = None,
    accent: str = "us",
    validate_misaki: bool = True,
    max_length_shrink_ratio: float = 0.45,
) -> tuple[str, FilePatchReport]:
    """Validate and apply all non-overlapping patches for a single chapter file."""
    deduped: list[PatchItem] = []
    seen_keys: set[tuple[str | None, str, str]] = set()
    for p in patches:
        key = (p.cid, p.find, p.replace) if isinstance(p.find, str) and isinstance(p.replace, str) else None
        if key is not None and key in seen_keys:
            continue
        if key is not None:
            seen_keys.add(key)
        deduped.append(p)

    report = FilePatchReport(source="", total_proposed=len(deduped))
    candidates: list[AppliedPatch] = []

    for p in deduped:
        if not isinstance(p.find, str) or not isinstance(p.replace, str):
            report.rejected.append(RejectedPatch(p, "invalid_schema", "find/replace must be strings"))
            continue
        if not p.find:
            report.rejected.append(RejectedPatch(p, "empty_find", "empty find string"))
            continue
        if p.find == p.replace:
            report.rejected.append(RejectedPatch(p, "noop", "find equals replace"))
            continue
        if "\n\n" in p.find or "\n\n" in p.replace:
            report.rejected.append(RejectedPatch(p, "paragraph_break", "patch cannot cross blank-line paragraph break"))
            continue

        if TTS_DIRECTIVE_RE.findall(p.find) != TTS_DIRECTIVE_RE.findall(p.replace):
            report.rejected.append(
                RejectedPatch(p, "directive_mismatch", "patch would add, remove, or alter [pause]/[voice] tag")
            )
            continue

        prose_find = EDITORIAL_BRACKET_STRIP_RE.sub("", p.find).strip()
        if len(prose_find) >= 35 and len(p.replace.strip()) < int(len(prose_find) * max_length_shrink_ratio):
            report.rejected.append(
                RejectedPatch(
                    p,
                    "length_drift",
                    f"replace shrunk prose from {len(prose_find)} to {len(p.replace.strip())} chars",
                )
            )
            continue

        fixed_replace, misaki_err = _normalize_and_validate_misaki(
            p.find, p.replace, accent=accent, validate=validate_misaki
        )
        if misaki_err is not None:
            report.rejected.append(RejectedPatch(p, "invalid_misaki", misaki_err))
            continue

        # Resolve exact offset: either scoped to manifest [Fxxxx] span OR file-wide unique match
        if p.cid and manifest_items is not None:
            entry = manifest_items.get(p.cid)
            if entry is None:
                report.rejected.append(RejectedPatch(p, "unknown_id", f"id {p.cid!r} not in manifest"))
                continue
            s_start, s_end = int(entry["start"]), int(entry["end"])
            expected_span = entry["text"]
            actual_span = text[s_start:s_end]
            if actual_span != expected_span:
                report.rejected.append(
                    RejectedPatch(p, "stale_manifest", f"source file changed since extract for {p.cid}")
                )
                continue
            count = actual_span.count(p.find)
            if count == 0:
                report.rejected.append(RejectedPatch(p, "not_found", f"substring not found inside {p.cid}"))
                continue
            if count > 1:
                report.rejected.append(
                    RejectedPatch(p, "ambiguous", f"matched {count} times inside {p.cid}; add 1-2 words of context")
                )
                continue
            rel = actual_span.index(p.find)
            start = s_start + rel
            end = start + len(p.find)
        else:
            count = text.count(p.find)
            if count == 0:
                report.rejected.append(RejectedPatch(p, "not_found", "exact substring not found in file"))
                continue
            if count > 1:
                report.rejected.append(
                    RejectedPatch(p, "ambiguous", f"matched {count} locations in file; needs more context")
                )
                continue
            start = text.index(p.find)
            end = start + len(p.find)

        candidates.append(AppliedPatch(PatchItem(p.find, fixed_replace, p.reason, p.cid, p.file), start, end))

    # Deterministic overlap resolution: sort by start asc, longer span first
    candidates.sort(key=lambda a: (a.start, -(a.end - a.start)))
    accepted: list[AppliedPatch] = []
    last_end = -1
    for cand in candidates:
        if cand.start < last_end:
            report.rejected.append(
                RejectedPatch(cand.patch, "overlap", f"overlaps an earlier patch ending at offset {last_end}")
            )
            continue
        accepted.append(cand)
        last_end = cand.end

    patched = text
    for item in reversed(accepted):
        patched = patched[:item.start] + item.patch.replace + patched[item.end:]

    report.applied = accepted
    return patched, report


def print_diff_preview(source_name: str, original: str, patched: str, max_lines: int = 120) -> None:
    diff = list(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            patched.splitlines(keepends=True),
            fromfile=f"a/{source_name}",
            tofile=f"b/{source_name}",
            n=1,
        )
    )
    if not diff:
        return
    for line in diff[:max_lines]:
        print("        " + line.rstrip("\n"))
    if len(diff) > max_lines:
        print(f"        ... ({len(diff) - max_lines} more diff lines truncated)")


def iter_txt_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return [p for p in sorted(path.iterdir()) if p.is_file() and p.suffix.lower() == ".txt"]


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------

def cmd_extract(args: argparse.Namespace) -> None:
    files = iter_txt_files(args.input)
    if not files:
        print(f"No .txt files found at {args.input}", file=sys.stderr)
        sys.exit(1)

    heteronyms = ALL_HETERONYMS if args.all_heteronyms else DEFAULT_HETERONYMS
    if args.extra_heteronyms:
        extras = tuple(w.strip().lower() for w in args.extra_heteronyms.split(",") if w.strip())
        heteronyms = tuple(dict.fromkeys(heteronyms + extras))

    candidates, total_words, reason_counts = extract_candidates_from_files(
        files,
        heteronyms=heteronyms,
        check_oov=not args.no_oov,
    )
    batch_paths = write_review_batches(candidates, args.output_dir, max_words_per_batch=args.max_words)

    flagged_words = sum(len(c.text.split()) for c in candidates)
    pct = (flagged_words / total_words * 100.0) if total_words else 0.0
    breakdown = ", ".join(f"{k}={v}" for k, v in reason_counts.most_common()) or "none"

    print(
        f"\n[extract] Scanned {len(files)} file(s) ({total_words:,} words) -> "
        f"flagged {len(candidates)} excerpt(s) ({flagged_words:,} words, {pct:.1f}%)"
    )
    print(f"          categories: {breakdown}")
    if _get_zipf_fn() is None and not args.no_oov:
        print("          note: install `wordfreq` (`pip install wordfreq`) to also detect collapsed compounds & drop-caps.")
    print(f"          wrote {len(batch_paths)} batch file(s) + PROMPT.txt + manifest.json to {args.output_dir}")
    for bp in batch_paths:
        bw = len(bp.read_text(encoding="utf-8").split())
        print(f"            - {bp} (~{bw:,} words)")
    print(
        "\nNext step: Upload PROMPT.txt (or paste into a Gemini Gem) + batch_01.txt into Gemini web chat,\n"
        "           copy the JSON response, and run `apply_patches.py apply ... --from-clipboard`."
    )


def _load_all_patches(
    args: argparse.Namespace,
    file_names: set[str],
    manifest_items: dict[str, dict[str, Any]] | None,
) -> tuple[dict[str, list[PatchItem]], list[RejectedPatch]]:
    """Load patches from clipboard and/or --patches files/folders and route them to target filenames."""
    raw_patches: list[PatchItem] = []

    if args.from_clipboard:
        clip = read_clipboard_text()
        if not clip.strip():
            raise SystemExit("Error: Clipboard is empty.")
        if args.save_json:
            args.save_json.parent.mkdir(parents=True, exist_ok=True)
            args.save_json.write_text(clip.strip() + "\n", encoding="utf-8")
            print(f"[saved]  Wrote clipboard JSON to {args.save_json}")
        raw_patches.extend(parse_json_patches(clip))

    for p_src in args.patches or []:
        if p_src.is_dir():
            json_files = sorted(p_src.glob("*.json"))
            if not json_files:
                print(f"[warn]  No .json files found in {p_src}", file=sys.stderr)
            for jf in json_files:
                if jf.name == "manifest.json":
                    continue
                stem_match = f"{jf.stem}.txt" if f"{jf.stem}.txt" in file_names else None
                raw_patches.extend(parse_json_patches(jf.read_text(encoding="utf-8"), default_file=stem_match))
        elif p_src.is_file():
            stem_match = f"{p_src.stem}.txt" if f"{p_src.stem}.txt" in file_names else None
            raw_patches.extend(parse_json_patches(p_src.read_text(encoding="utf-8"), default_file=stem_match))
        else:
            raise SystemExit(f"Error: Patch path not found: {p_src}")

    routed: dict[str, list[PatchItem]] = {fn: [] for fn in file_names}
    unrouted_rejections: list[RejectedPatch] = []

    for item in raw_patches:
        target_file: str | None = None
        if item.cid and manifest_items is not None:
            entry = manifest_items.get(item.cid)
            if entry is None:
                unrouted_rejections.append(RejectedPatch(item, "unknown_id", f"id {item.cid!r} not in manifest"))
                continue
            target_file = entry["file"]
        elif item.file:
            # Allow matching either exact filename or stem
            if item.file in file_names:
                target_file = item.file
            elif f"{item.file}.txt" in file_names:
                target_file = f"{item.file}.txt"
            else:
                unrouted_rejections.append(RejectedPatch(item, "unknown_file", f"file {item.file!r} not in input"))
                continue
        elif len(file_names) == 1:
            target_file = next(iter(file_names))
        else:
            unrouted_rejections.append(
                RejectedPatch(item, "missing_target", "patch has no 'id' (with --manifest) or 'file' field")
            )
            continue

        if target_file not in routed:
            unrouted_rejections.append(RejectedPatch(item, "unknown_file", f"file {target_file!r} not in input"))
            continue
        routed[target_file].append(item)

    return routed, unrouted_rejections


def cmd_apply(args: argparse.Namespace) -> None:
    if not args.from_clipboard and not args.patches:
        raise SystemExit("Error: Provide --from-clipboard and/or --patches <file_or_dir>.")

    files = iter_txt_files(args.input)
    if not files:
        print(f"No .txt files found at {args.input}", file=sys.stderr)
        sys.exit(1)

    input_dir = args.input if args.input.is_dir() else args.input.parent
    if not args.dry_run and not args.in_place and input_dir.resolve() == args.output_dir.resolve():
        raise SystemExit(
            f"Error: Output dir ({args.output_dir}) equals input dir. "
            "Pass a separate `-o chapters_patched` folder (or `--in-place` to overwrite)."
        )

    manifest_items: dict[str, dict[str, Any]] | None = None
    if args.manifest:
        raw_m = json.loads(args.manifest.read_text(encoding="utf-8"))
        if not isinstance(raw_m, dict) or not isinstance(raw_m.get("items"), dict):
            raise SystemExit(f"Error: Invalid manifest format in {args.manifest}")
        manifest_items = raw_m["items"]

    file_names = {f.name for f in files}
    routed, unrouted_rejections = _load_all_patches(args, file_names, manifest_items)

    if not args.dry_run:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    total_applied = 0
    total_rejected = len(unrouted_rejections)
    files_changed = 0

    for r in unrouted_rejections:
        id_tag = f"id={r.patch.cid} " if r.patch.cid else ""
        print(f"[skip]  UNROUTED [{r.code}] {id_tag}{r.detail}: {r.patch.find[:60]!r}")

    for src in files:
        original = src.read_text(encoding="utf-8")
        file_patches = routed.get(src.name, [])
        patched, report = validate_and_apply_file_patches(
            original,
            file_patches,
            manifest_items=manifest_items,
            accent=args.accent,
            validate_misaki=not args.allow_unvalidated_phonemes,
        )
        report.source = src.name
        report.print_summary(quiet_unchanged=True)

        if args.dry_run or args.show_diff:
            print_diff_preview(src.name, original, patched)

        if not args.dry_run:
            (args.output_dir / src.name).write_text(patched, encoding="utf-8")

        if report.applied:
            files_changed += 1
        total_applied += len(report.applied)
        total_rejected += len(report.rejected)

    action = "Dry-run checked" if args.dry_run else f"Wrote all {len(files)} file(s) to {args.output_dir} |"
    print(
        f"\nDone: {action} modified={files_changed}/{len(files)} | "
        f"applied={total_applied} | skipped={total_rejected}"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Offline Gemini Web-Chat JSON-patch workflow for Kokoro-82M (Misaki)."
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # Subcommand 1: extract
    ex = sub.add_parser(
        "extract",
        help="Scan all chapter .txt files and bundle only flagged sentences into 1-3 review batches for Gemini web chat.",
    )
    ex.add_argument("input", type=Path, help="Cleaned .txt file or folder of chapter .txt files from prep_book.py")
    ex.add_argument("-o", "--output-dir", type=Path, default=Path("review_batches"), help="Output directory for batch_XX.txt, PROMPT.txt, and manifest.json")
    ex.add_argument("--max-words", type=int, default=6000, help="Max words per Gemini web review batch (default: 6000)")
    ex.add_argument("--all-heteronyms", action="store_true", help="Flag read, live, lead, wind, bow, tear (default: only 'read')")
    ex.add_argument("--extra-heteronyms", type=str, default="", help="Comma-separated extra words to flag (e.g. 'live,wind,bow')")
    ex.add_argument("--no-oov", action="store_true", help="Disable wordfreq OOV/drop-cap artifact detection")

    # Subcommand 2: apply
    ap_cmd = sub.add_parser(
        "apply",
        help="Validate Gemini's JSON patches (from clipboard or .json files) and apply them across all chapter files.",
    )
    ap_cmd.add_argument("input", type=Path, help="Cleaned .txt file or folder of chapter .txt files from prep_book.py")
    ap_cmd.add_argument("-o", "--output-dir", type=Path, default=Path("chapters_patched"), help="Output directory for patched .txt files")
    ap_cmd.add_argument("--manifest", type=Path, default=None, help="Path to review_batches/manifest.json (required for [Fxxxx] ID patches)")
    ap_cmd.add_argument("--from-clipboard", action="store_true", help="Read Gemini's JSON patch directly from the clipboard")
    ap_cmd.add_argument("--save-json", type=Path, default=None, help="When using --from-clipboard, also save the raw clipboard JSON to this file")
    ap_cmd.add_argument("--patches", type=Path, nargs="+", default=None, help="One or more .json patch files or folders of .json files")
    ap_cmd.add_argument("--in-place", action="store_true", help="Allow overwriting input files in place")
    ap_cmd.add_argument("--accent", choices=["us", "gb"], default="us", help="Misaki phoneme alphabet to validate against (default: us)")
    ap_cmd.add_argument("--allow-unvalidated-phonemes", action="store_true", help="Disable strict Misaki phoneme alphabet validation")
    ap_cmd.add_argument("--dry-run", action="store_true", help="Print patch summary and unified diff without writing files")
    ap_cmd.add_argument("--show-diff", action="store_true", help="Print unified diff even when writing files")

    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.command == "extract":
        cmd_extract(args)
    elif args.command == "apply":
        cmd_apply(args)


if __name__ == "__main__":
    main()