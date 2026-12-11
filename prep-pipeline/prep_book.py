#!/usr/bin/env python3
"""prep_book.py — Fail-soft PDF / EPUB / TXT cleaner for Kokoro-82M (Misaki) & Qwen3-TTS.

Converts digital or scanned books into clean, TTS-ready chapter .txt files with
zero LLM token truncation, document-adaptive layout detection, Misaki inline tag
shielding, and an optional Marker (`--backend marker`) backend for complex
multi-column or scanned PDFs.

Examples:
    # Fast inspect (layout profile, detected headers/footers, chapters) without writing files
    python prep_book.py book.pdf --inspect

    # Default PyMuPDF backend (conservative normalization tuned for Kokoro/Misaki)
    python prep_book.py book.pdf -o chapters_clean/ --split-chapters

    # Marker backend (CPU ONNX layout model, no Docker/GPU needed for no_ocr/fast)
    python prep_book.py messy_book.pdf -o chapters_clean/ --backend marker --split-chapters

    # With glossary and max-words chunking
    python prep_book.py book.pdf -o chapters_clean/ --split-chapters --max-words 4000 --glossary glossary.json

Optional dependencies:
    pip install pymupdf num2words        # lightweight default backend
    pip install wordfreq                 # optional dictionary-aware PDF de-hyphenation
    pip install marker-pdf               # optional ML layout backend (--backend marker)
"""

from __future__ import annotations

import argparse
import html
import json
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import unquote

# Acronyms to preserve uppercase when --fix-allcaps-openers is enabled.
KEEP_ACRONYMS = {
    "AI", "AM", "API", "AWS", "B2B", "B2C", "CDC", "CEO", "CFO", "CIA", "CPU",
    "CTO", "DIY", "DNA", "DOJ", "EU", "FAQ", "FBI", "FDA", "GDP", "GPU", "HTML",
    "HTTP", "HTTPS", "I", "IMF", "IPO", "IRS", "IT", "KPI", "LLM", "MIT", "NASA",
    "NATO", "NBA", "NFL", "NSA", "NYC", "OECD", "OK", "OS", "PDF", "PHD", "PM",
    "RNA", "ROI", "SAAS", "SEC", "SQL", "TTS", "TV", "UK", "UN", "US", "USA",
    "USSR", "VIP", "VR", "WHO", "WTO", "WWI", "WWII",
}

COMMON_HYPHEN_PREFIXES = {
    "anti", "auto", "co", "counter", "cross", "de", "ex", "extra", "half",
    "high", "inter", "low", "mid", "mini", "multi", "neo", "non", "off",
    "out", "over", "post", "pre", "pro", "pseudo", "quasi", "re", "self",
    "semi", "sub", "super", "trans", "ultra", "un", "under", "well",
}

CHAPTER_HEADING_RE = re.compile(
    r"^(?:chapter|part|prologue|epilogue|introduction|preface|foreword|conclusion|afterword|appendix)\b",
    re.IGNORECASE,
)

STANDALONE_CH_NUM_RE = re.compile(
    r"^(?:\d{1,3}|[IVXLCDM]{1,6}|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|"
    r"twenty[- ]?(?:one|two|three|four|five|six|seven|eight|nine)|thirty|"
    r"thirty[- ]?(?:one|two|three|four|five|six|seven|eight|nine)|forty|fifty)$",
    re.IGNORECASE,
)

TRAILING_DANGLING_WORD_RE = re.compile(
    r"\b(?:the|a|an|of|in|to|for|with|and|or|by|at|on|from|that|which|as|but|so)$",
    re.IGNORECASE,
)

SYMBOL_BULLET_RE = re.compile(r"^\s*[-*•▪◦‣–—]\s+(.*)$")
NUM_LIST_RE = re.compile(r"^\s*(\d{1,2}[.)]\s+.*)$")
URL_RE = re.compile(r"(?:https?://|www\.)\S+?(?=[.,;:!?)>\]]*(?:\s|$))", re.IGNORECASE)
CITATION_RE = re.compile(r"[ \t]*\[\d+(?:\s*[-–‒,]\s*\d+)*\](?!\()")
MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
MARKDOWN_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
PURE_DIVIDER_RE = re.compile(r"^\s*[-_=*~•·]{3,}\s*$")
EDITORIAL_BRACKET_RE = re.compile(r"[ \t]*\[(?!voice:|pause:)([A-Za-z][A-Za-z0-9\s'.,-]{0,35})\](?!\()")

# Shield both [pause:...]/[voice:...] directives AND Misaki [word](/phonemes/) / [word](+1) tags
TTS_TAG_SPLIT_RE = re.compile(
    r"(\[(?:voice|pause):[^\]]+\]|\[[^\]\n]+\]\((?:/[^/\n]+/|[+-]\d+)\))",
    re.IGNORECASE,
)
TTS_DIRECTIVE_RE = re.compile(r"\[(?:voice|pause):[^\]]+\]", re.IGNORECASE)

PAGE_NUM_CHROME_RE = re.compile(
    r"^(?:page\s*)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?$|^[-–—\s]*\d{1,4}[-–—\s]*$",
    re.IGNORECASE,
)

MONTH_MAP: dict[str, str] = {
    "January": "January", "Jan.": "January", "Jan": "January",
    "February": "February", "Feb.": "February", "Feb": "February",
    "March": "March", "Mar.": "March",
    "April": "April", "Apr.": "April",
    "May": "May",
    "June": "June", "Jun.": "June",
    "July": "July", "Jul.": "July",
    "August": "August", "Aug.": "August", "Aug": "August",
    "September": "September", "Sept.": "September", "Sept": "September", "Sep.": "September", "Sep": "September",
    "October": "October", "Oct.": "October", "Oct": "October",
    "November": "November", "Nov.": "November", "Nov": "November",
    "December": "December", "Dec.": "December", "Dec": "December",
}

_MONTH_ALT = "|".join(re.escape(k) for k in sorted(MONTH_MAP.keys(), key=len, reverse=True))
_DAY_NUM = r"(?:3[01]|[12][0-9]|[1-9])"
MONTH_DAY_RANGE_RE = re.compile(
    rf"\b({_MONTH_ALT})[ \t]+({_DAY_NUM})(?:st|nd|rd|th)?[ \t]*[-–‒][ \t]*({_DAY_NUM})(?:st|nd|rd|th)?"
    r"(?![\-–−\d%/°×+]|[.,:][0-9]|[A-Za-z])"
)
MONTH_DAY_RE = re.compile(
    rf"\b({_MONTH_ALT})[ \t]+({_DAY_NUM})(?:st|nd|rd|th)?"
    r"(?![\-–−\d%/°×+]|[.,:][0-9]|[A-Za-z])"
)

ABBR_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\be\.g\.", re.IGNORECASE), "for example"),
    (re.compile(r"\bi\.e\.", re.IGNORECASE), "that is"),
    (re.compile(r"\bvs\.", re.IGNORECASE), "versus"),
    (re.compile(r"\bapprox\.", re.IGNORECASE), "approximately"),
    (re.compile(r"\bw/o\b", re.IGNORECASE), "without"),
    (re.compile(r"\bw/(?=\s)", re.IGNORECASE), "with"),
    (re.compile(r"\bMr\."), "Mister"),
    (re.compile(r"\bMrs\."), "Missus"),
    (re.compile(r"\bMs\."), "Miss"),
    (re.compile(r"\bProf\."), "Professor"),
]

LIGATURES = str.maketrans({
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u00ad": "",
    "\u2012": "-",
    "\u00ae": "",
    "\u2122": "",
    "\u00a9": "",
    "\u2019": "'",
    "\u2018": "'",
    "\u201c": '"',
    "\u201d": '"',
})

_NUM2WORDS_WARNED = False
_WORDFREQ_FN: Callable[[str, str], float] | None | bool = None


def _get_zipf_fn() -> Callable[[str, str], float] | None:
    """Lazily load wordfreq.zipf_frequency if installed (optional dependency)."""
    global _WORDFREQ_FN
    if _WORDFREQ_FN is None:
        try:
            from wordfreq import zipf_frequency
            _WORDFREQ_FN = zipf_frequency
        except ImportError:
            _WORDFREQ_FN = False
    return _WORDFREQ_FN if callable(_WORDFREQ_FN) else None


def _rejoin_cross_line_hyphens(text: str) -> str:
    """Rejoin PDF cross-line hyphenation; if `wordfreq` is installed, preserve real compounds."""
    zipf = _get_zipf_fn()
    if zipf is None:
        return re.sub(r"([A-Za-z])-\n\s*([a-z])", r"\1\2", text)

    def _decide(m: re.Match[str]) -> str:
        left, right = m.group(1), m.group(2)
        joined = left + right
        if zipf(joined.lower(), "en") > 0.0:
            return joined
        if zipf(right.lower(), "en") > 0.0 and (
            left.lower() in COMMON_HYPHEN_PREFIXES or zipf(left.lower(), "en") > 0.0
        ):
            return f"{left}-{right}"
        return joined

    return re.sub(r"([A-Za-z]+)-\n\s*([a-z]+)", _decide, text)


def _import_pymupdf():
    """Import PyMuPDF without triggering the deprecated `fitz` FutureWarning."""
    try:
        import pymupdf
        return pymupdf
    except ImportError:
        import fitz
        return fitz


def _apply_outside_tts_tags(text: str, fn: Callable[[str], str]) -> str:
    """Apply `fn` only to prose segments outside [pause:...]/[voice:...] and Misaki tags."""
    parts = TTS_TAG_SPLIT_RE.split(text)
    for i in range(0, len(parts), 2):
        parts[i] = fn(parts[i])
    return "".join(parts)


@dataclass
class CleanOptions:
    numbers_mode: str = "conservative"  # conservative | full | off
    glossary: dict[str, str] | None = None
    heading_pause: str = "1.5s"
    subheading_pause: str = "0.8s"
    underscores_as_blank: bool = False
    fix_allcaps_openers: bool = False
    close_spaced_hyphens: bool = False
    editorial_brackets: str = "drop"  # drop | strip | keep (preserve raw [...] for Gemini)
    keep_editorial_brackets: bool = False  # legacy alias for editorial_brackets="strip"
    drop_markdown_tables: bool = False


@dataclass
class PdfProfile:
    body_font: str = ""
    body_size: float = 11.0
    repeating_headers: set[str] = field(default_factory=set)
    repeating_footers: set[str] = field(default_factory=set)
    n_pages: int = 0


@dataclass
class RunStats:
    source: str
    backend: str
    chapter_source: str = "single"
    body_font: str = ""
    body_size: float = 0.0
    repeating_chrome_count: int = 0
    toc_bookmarks: int = 0
    pages_read: int = 0
    raw_words: int = 0
    clean_words: int = 0
    total_blocks: int = 0
    heading_blocks: int = 0
    headings_preview: list[str] = field(default_factory=list)
    files_written: int = 0

    def print_report(self) -> None:
        if self.raw_words:
            retention = self.clean_words / self.raw_words * 100.0
        elif self.pages_read > 0:
            retention = 0.0
        else:
            retention = 100.0
        heading_pct = (self.heading_blocks / self.total_blocks * 100.0) if self.total_blocks else 0.0
        print(f"\n[stats] {self.source} | backend={self.backend} | chapters={self.chapter_source}")
        if self.body_font or self.pages_read:
            toc_label = str(self.toc_bookmarks) if self.toc_bookmarks else "none"
            font_label = f"{self.body_font!r} ({self.body_size:.1f}pt)" if self.body_font else "none"
            print(
                f"        body_font={font_label} | "
                f"repeating_chrome={self.repeating_chrome_count} | toc_bookmarks={toc_label}"
            )
        print(
            f"        words: {self.raw_words:,} -> {self.clean_words:,} ({retention:.1f}% retained) | "
            f"headings: {self.heading_blocks}/{self.total_blocks} ({heading_pct:.1f}%)"
        )
        if self.pages_read > 0 and (
            self.raw_words < 50
            or (self.pages_read >= 3 and (self.raw_words / self.pages_read) < 20.0)
        ):
            print(
                f"        WARNING: very low extracted text ({self.raw_words:,} words across "
                f"{self.pages_read} page(s)) — PDF may be scanned/image-only; try --backend marker --marker-mode fast."
            )
        if self.raw_words > 200 and retention < 85.0:
            print("        WARNING: word retention < 85% — check margin/header settings or try --backend marker.")
        if self.total_blocks > 20 and heading_pct > 12.0:
            print("        WARNING: > 12% of blocks tagged as headings — check --heading-scale or body font detection.")


def _normalize_chrome_key(text: str) -> str:
    """Normalize digits/whitespace so 'Chapter 1  14' and 'Chapter 1  16' share a key."""
    key = re.sub(r"\d+", "#", text.strip().lower())
    return re.sub(r"\s+", " ", key)


def _normalize_font_name(font: str) -> str:
    """Strip PDF subset prefixes like 'ABCDEF+Garamond-Regular' -> 'garamond-regular'."""
    if "+" in font:
        font = font.split("+", 1)[1]
    return font.strip().lower()


def _span_is_bold(span: dict, body_font: str) -> bool:
    """Fail-soft bold check: never classify the document's own modal body font as bold."""
    font = _normalize_font_name(str(span.get("font", "")))
    if body_font and font == body_font:
        return False
    flags = int(span.get("flags", 0))
    return bool(flags & 16) or any(k in font for k in ("bold", "heavy", "black", "demi", "semi"))


def _span_is_footnote_marker(span: dict, body_sz: float, line_max_sz: float | None = None) -> bool:
    """Detect superscript footnote markers without erasing numbers in small-font tables/captions."""
    txt = str(span.get("text", "")).strip()
    if not txt or not re.fullmatch(r"[\d,\-–‒*†‡]+", txt):
        return False
    flags = int(span.get("flags", 0))
    sz = float(span.get("size", body_sz))
    ref_sz = min(body_sz, line_max_sz) if line_max_sz is not None else body_sz
    return bool(flags & 1) or sz < ref_sz * 0.78


HEADING_TERMINAL_ENDINGS = (
    "?", "!",
    '."', '?"', '!"',
    ".'", "?'", "!'",
    ".\u201d", "?\u201d", "!\u201d",
    ".\u2019", "?\u2019", "!\u2019",
)


def _format_heading(text: str, pause: str) -> str:
    clean_h = text.strip().rstrip(".:")
    punct = "" if clean_h.endswith(HEADING_TERMINAL_ENDINGS) else "."
    return f"@@HEADING@@ {clean_h}{punct} [pause:{pause}]"


def _analyze_fitz_doc(doc, edge_band_pct: float = 0.14) -> PdfProfile:
    """Measure modal body font/size and repeating top/bottom header/footer text across pages."""
    font_counter: Counter[tuple[str, float]] = Counter()
    header_pages: dict[str, set[int]] = {}
    footer_pages: dict[str, set[int]] = {}
    n_pages = len(doc)

    for p_idx, page in enumerate(doc):
        h = page.rect.height
        top_cut = h * edge_band_pct
        bot_cut = h * (1.0 - edge_band_pct)
        for block in page.get_text("dict", sort=True).get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                bbox = line.get("bbox", (0, 0, 0, 0))
                line_spans = line.get("spans", [])
                spans = [s for s in line_spans if s.get("text", "").strip()]
                if not spans:
                    continue
                line_text = "".join(s.get("text", "") for s in line_spans).strip()
                if bbox[1] <= top_cut:
                    key = _normalize_chrome_key(line_text)
                    if key:
                        header_pages.setdefault(key, set()).add(p_idx)
                elif bbox[3] >= bot_cut:
                    key = _normalize_chrome_key(line_text)
                    if key:
                        footer_pages.setdefault(key, set()).add(p_idx)
                else:
                    for s in spans:
                        txt = s.get("text", "").strip()
                        if len(txt) >= 2:
                            fname = _normalize_font_name(str(s.get("font", "")))
                            fsize = round(float(s.get("size", 11.0)), 1)
                            font_counter[(fname, fsize)] += len(txt)

    if font_counter:
        body_font, body_size = font_counter.most_common(1)[0][0]
    else:
        body_font, body_size = "", 11.0

    # Catch both book-wide and per-chapter running headers/footers (3+ pages in edge band)
    min_repeat = 3 if n_pages >= 4 else max(2, n_pages)
    rep_headers = {k for k, pages in header_pages.items() if len(pages) >= min_repeat and len(k) <= 100}
    rep_footers = {k for k, pages in footer_pages.items() if len(pages) >= min_repeat and len(k) <= 100}

    return PdfProfile(
        body_font=body_font,
        body_size=body_size,
        repeating_headers=rep_headers,
        repeating_footers=rep_footers,
        n_pages=n_pages,
    )


def _extract_fitz_page_range(
    doc,
    start_page: int,
    end_page: int,
    profile: PdfProfile,
    header_pct: float | None = None,
    footer_pct: float | None = None,
    heading_scale: float = 1.22,
    heading_pause: str = "1.5s",
    subheading_pause: str = "0.8s",
    strip_footnotes: bool = False,
) -> tuple[str, int]:
    """Extract fail-soft structured text from pages [start_page, end_page).

    Returns (extracted_text, raw_word_count).
    """
    out_blocks: list[str] = []
    buf: list[str] = []
    pending_ch_num: str | None = None
    pending_dropcap: str | None = None
    pending_heading: tuple[str, list[str]] | None = None  # (kind: 'major'|'sub', lines)
    raw_words = 0

    body_sz = profile.body_size
    body_font = profile.body_font
    edge_band_pct = 0.14
    page_num_band_pct = 0.12

    def flush_buf() -> None:
        if buf:
            out_blocks.append("\n".join(buf))
            buf.clear()

    def flush_pending_ch() -> None:
        nonlocal pending_ch_num
        if pending_ch_num is not None:
            out_blocks.append(f"@@HEADING@@ Chapter {pending_ch_num}. [pause:{heading_pause}]")
            pending_ch_num = None

    def flush_pending_heading() -> None:
        nonlocal pending_heading, pending_ch_num
        if pending_heading is None:
            return
        kind, lines = pending_heading
        pending_heading = None
        joined = " ".join(lines).strip()
        if not joined:
            return
        # Fail-soft: demote sentence fragments / list-like opening lines back to normal prose
        max_len = 130 if kind == "major" else 90
        if (
            len(joined) > max_len
            or joined.endswith((",", ";"))
            or joined.count(",") >= 2
            or TRAILING_DANGLING_WORD_RE.search(joined)
        ):
            flush_pending_ch()
            buf.append(joined)
            return
        flush_buf()
        if kind == "major" and pending_ch_num is not None:
            out_blocks.append(_format_heading(f"Chapter {pending_ch_num}. {joined}", heading_pause))
            pending_ch_num = None
        elif kind == "major":
            out_blocks.append(_format_heading(joined, heading_pause))
        else:
            flush_pending_ch()
            out_blocks.append(_format_heading(joined, subheading_pause))

    for p_idx in range(start_page, end_page):
        page = doc[p_idx]
        h = page.rect.height
        top_edge = h * edge_band_pct
        bot_edge = h * (1.0 - edge_band_pct)
        top_pnum = h * page_num_band_pct
        bot_pnum = h * (1.0 - page_num_band_pct)
        hard_y_min = h * header_pct if header_pct is not None else -1.0
        hard_y_max = h * (1.0 - footer_pct) if footer_pct is not None else h + 1.0

        data = page.get_text("dict", sort=True)
        blocks = data.get("blocks", [])

        # Count unfiltered page words directly from line-joined spans before any crop/chrome filtering
        for block in blocks:
            if block.get("type") != 0:
                continue
            for ln in block.get("lines", []):
                raw_line = "".join(s.get("text", "") for s in ln.get("spans", []))
                raw_words += len(raw_line.split())

        for block in blocks:
            if block.get("type") != 0:
                continue
            block_lines = block.get("lines", [])
            if not block_lines:
                continue

            # Optional footnote body stripping at bottom of page (smaller font starting with digit)
            if strip_footnotes:
                b_bbox = block.get("bbox", (0, 0, 0, 0))
                if b_bbox[1] >= h * 0.65:
                    b_spans = [
                        s for ln in block_lines for s in ln.get("spans", []) if s.get("text", "").strip()
                    ]
                    if b_spans:
                        b_avg_sz = sum(float(s.get("size", body_sz)) for s in b_spans) / len(b_spans)
                        first_txt = b_spans[0].get("text", "").strip()
                        if b_avg_sz < body_sz * 0.88 and re.match(r"^\d{1,3}\b", first_txt):
                            continue

            for line in block_lines:
                bbox = line.get("bbox", (0, 0, 0, 0))
                # Explicit manual crop if user passed --header-pct / --footer-pct
                if bbox[1] < hard_y_min or bbox[3] > hard_y_max:
                    continue

                line_spans = line.get("spans", [])
                nonempty_spans = [s for s in line_spans if s.get("text", "").strip()]
                if not nonempty_spans:
                    continue

                full_line_text = "".join(s.get("text", "") for s in line_spans).strip()
                if not full_line_text:
                    continue

                line_sizes = [float(s.get("size", body_sz)) for s in nonempty_spans]
                line_avg_sz = sum(line_sizes) / len(line_sizes)
                line_max_sz = max(line_sizes)
                line_is_large = line_avg_sz >= body_sz * heading_scale

                # Dynamic repeating header/footer & edge page-number removal.
                # Never strip heading-sized lines ("Chapter 1" or large chapter numbers) as chrome.
                if not line_is_large:
                    chrome_key = _normalize_chrome_key(full_line_text)
                    if header_pct is None and bbox[1] <= top_edge and chrome_key in profile.repeating_headers:
                        continue
                    if footer_pct is None and bbox[3] >= bot_edge and chrome_key in profile.repeating_footers:
                        continue
                    if (bbox[1] <= top_pnum or bbox[3] >= bot_pnum) and PAGE_NUM_CHROME_RE.fullmatch(full_line_text):
                        continue

                # Strip superscript footnote markers relative to both body size and this line's size
                kept_spans = [
                    s for s in line_spans
                    if not _span_is_footnote_marker(s, body_sz, line_max_sz=line_max_sz)
                ]
                style_spans = [s for s in kept_spans if s.get("text", "").strip()]
                if not style_spans:
                    continue

                text = "".join(s.get("text", "") for s in kept_spans).strip()
                if not text:
                    continue

                sizes = [float(s.get("size", body_sz)) for s in style_spans]
                avg_sz = sum(sizes) / len(sizes)
                all_bold = all(_span_is_bold(s, body_font) for s in style_spans)
                is_large = avg_sz >= body_sz * heading_scale

                # Drop-cap detection: single oversized letter attached to next line
                if is_large and len(text) == 1 and text.isalpha() and text.isupper():
                    flush_pending_heading()
                    if pending_dropcap is not None:
                        buf.append(pending_dropcap)
                    flush_buf()
                    pending_dropcap = text
                    continue

                if pending_dropcap is not None:
                    # Merge drop cap with the next text line (e.g. 'T' + 'he quick...' -> 'The quick...')
                    if text[0].islower() or text[0].isupper():
                        text = pending_dropcap + text
                    else:
                        text = f"{pending_dropcap} {text}"
                    pending_dropcap = None

                # Large-font standalone chapter number (e.g. "1", "II", "ONE")
                if is_large and STANDALONE_CH_NUM_RE.fullmatch(text):
                    flush_pending_heading()
                    flush_buf()
                    flush_pending_ch()
                    pending_ch_num = text
                    continue

                is_major_line = is_large or (all_bold and CHAPTER_HEADING_RE.match(text) is not None)
                is_sub_line = (
                    not is_major_line
                    and all_bold
                    and len(text) <= 80
                    and not text.endswith((",", ";", "."))
                )

                if is_major_line:
                    prev_done = (
                        pending_heading is not None
                        and (
                            CHAPTER_HEADING_RE.match(text) is not None
                            or pending_heading[1][-1].rstrip().endswith(("?", "!", '?"', '!"', "?\u201d", "!\u201d"))
                        )
                    )
                    if pending_heading and pending_heading[0] == "major" and not prev_done:
                        pending_heading[1].append(text)
                    else:
                        flush_pending_heading()
                        pending_heading = ("major", [text])
                elif is_sub_line:
                    prev_done = (
                        pending_heading is not None
                        and pending_heading[1][-1].rstrip().endswith(("?", "!", '?"', '!"', "?\u201d", "!\u201d"))
                    )
                    if pending_heading and pending_heading[0] == "sub" and not prev_done:
                        pending_heading[1].append(text)
                    else:
                        flush_pending_heading()
                        pending_heading = ("sub", [text])
                else:
                    flush_pending_heading()
                    flush_pending_ch()
                    buf.append(text)

            if buf and buf[-1].rstrip().endswith((".", "!", "?", '"', "'", "\u201d", "\u2019", ":")):
                flush_buf()

        flush_pending_heading()
        if buf and buf[-1].rstrip().endswith((".", "!", "?", '"', "'", "\u201d", "\u2019", ":")):
            flush_buf()

    if pending_dropcap is not None:
        buf.append(pending_dropcap)
    flush_pending_heading()
    flush_buf()
    flush_pending_ch()
    return "\n\n".join(out_blocks), raw_words


def extract_pdf_toc_ranges(pdf_path: Path) -> list[tuple[str, int, int]] | None:
    """Return [(slug_title, start_page, end_page), ...] from embedded PDF bookmarks."""
    try:
        fitz = _import_pymupdf()
    except ImportError:
        return None

    with fitz.open(str(pdf_path)) as doc:
        toc = doc.get_toc()
        n_pages = len(doc)

    if not toc or n_pages <= 0:
        return None

    levels = sorted({item[0] for item in toc})
    chosen: list[tuple[str, int]] = []
    # If top level has < 3 entries (e.g., Part I & Part II), try the next nested level
    for lvl in levels[:2]:
        entries = [
            (title.strip(), page - 1)
            for lv, title, page in toc
            if lv == lvl and 1 <= page <= n_pages
        ]
        # Fail-soft: reject non-monotonic bookmark levels rather than silently dropping chapters
        is_monotonic = True
        deduped: list[tuple[str, int]] = []
        for title, start_p in entries:
            if deduped:
                if start_p < deduped[-1][1]:
                    is_monotonic = False
                    break
                if deduped[-1][1] == start_p:
                    continue
            deduped.append((title, start_p))
        if is_monotonic and len(deduped) >= 3:
            chosen = deduped
            break

    if len(chosen) < 3:
        return None

    ranges: list[tuple[str, int, int]] = []
    if chosen[0][1] > 0:
        ranges.append(("front_matter", 0, chosen[0][1]))
    for idx, (title, start_p) in enumerate(chosen):
        end_p = chosen[idx + 1][1] if idx + 1 < len(chosen) else n_pages
        if end_p > start_p:
            slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:45] or f"section_{idx + 1:02d}"
            ranges.append((slug, start_p, end_p))
    return ranges if len(ranges) >= 3 else None


def extract_pdf_with_marker(
    pdf_path: Path,
    marker_mode: str = "no_ocr",
    toc_ranges: list[tuple[str, int, int]] | None = None,
    preview_pages: int = 0,
) -> tuple[list[tuple[str, str]], int, int]:
    """Extract PDF using Marker (`marker_single`) in-process on CPU (`no_ocr` / `fast`).

    Runs Marker once with `--paginate_output` so models load only once, then slices
    by embedded PDF TOC page ranges when available.

    Returns (sections, raw_words, pages_read).
    """
    marker_bin = shutil.which("marker_single")
    if not marker_bin:
        raise RuntimeError(
            "Marker backend requires `marker-pdf` (`pip install marker-pdf`) with `marker_single` on PATH."
        )

    with tempfile.TemporaryDirectory(prefix="prep_book_marker_") as tmp:
        cmd = [
            marker_bin,
            str(pdf_path),
            "--output_dir", tmp,
            "--output_format", "markdown",
            "--mode", marker_mode,
            "--disable_image_extraction",
            "--paginate_output",
        ]
        if preview_pages > 0:
            cmd.extend(["--page_range", f"0-{preview_pages - 1}"])

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"marker_single failed (exit {res.returncode}):\n{res.stderr.strip()}")

        md_files = list(Path(tmp).rglob("*.md"))
        if not md_files:
            raise RuntimeError("marker_single completed but produced no .md output.")
        full_md = md_files[0].read_text(encoding="utf-8", errors="replace")

    # Parse Marker's `--paginate_output` markers: \n\n{PAGE_NUM}\n------------------------------------------------\n\n
    page_split_re = re.compile(r"\n*\{(\d+)\}\n-{10,}\n*")
    matches = list(page_split_re.finditer(full_md))
    cleaned_md = page_split_re.sub("\n\n", full_md).strip()
    raw_words = len(cleaned_md.split())
    pages_read = len(matches) if matches else (preview_pages if preview_pages > 0 else 1)

    if toc_ranges and matches:
        page_map: dict[int, str] = {}
        for i, m in enumerate(matches):
            p_num = int(m.group(1))
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(full_md)
            page_map[p_num] = full_md[start:end].strip()

        sections: list[tuple[str, str]] = []
        for slug, sp, ep in toc_ranges:
            chunk = "\n\n".join(page_map[p] for p in range(sp, ep) if p in page_map and page_map[p])
            if chunk.strip():
                sections.append((slug, chunk))
        if sections:
            return sections, raw_words, pages_read

    return [(pdf_path.stem, cleaned_md)], raw_words, pages_read


def extract_epub_sections(epub_path: Path, heading_pause: str = "1.5s") -> tuple[list[tuple[str, str]], int]:
    """Extract EPUB chapters in exact OPF <spine> reading order using only Python stdlib."""
    sections: list[tuple[str, str]] = []
    raw_words = 0

    def _html_to_blocks(raw_html: str) -> str:
        # Strip <head>...</head> so mandatory XHTML <title> never leaks into spoken prose
        raw_html = re.sub(r"(?is)<head\b[^>]*>.*?</head>", "", raw_html)
        # Strip self-closing <script/> / <style/> / <nav/> before paired tags so they can't eat body text
        raw_html = re.sub(r"(?is)<(?:script|style|nav)\b[^>]*/>", "", raw_html)
        raw_html = re.sub(r"(?is)<(script|style|nav)\b(?![^>]*/>)[^>]*>.*?</\1>", "", raw_html)

        def _heading_repl(m: re.Match[str]) -> str:
            inner = re.sub(r"(?i)<br\b[^>]*>", " ", m.group(1))
            inner = re.sub(r"<[^>]+>", "", inner)
            inner = re.sub(r"\s+", " ", inner).strip()
            if not inner:
                return ""
            return f"\n\n{_format_heading(inner, heading_pause)}\n\n"

        raw_html = re.sub(r"(?is)<h[1-3]\b[^>]*>(.*?)</h[1-3]>", _heading_repl, raw_html)
        # Prevent adjacent table cells from gluing together
        raw_html = re.sub(r"(?i)</(?:td|th)\b[^>]*>", " ", raw_html)
        raw_html = re.sub(r"(?i)</?(?:p|div|li|br|tr|section|article)\b[^>]*>", "\n\n", raw_html)
        raw_html = re.sub(r"<[^>]+>", "", raw_html)
        return html.unescape(raw_html).strip()

    with zipfile.ZipFile(epub_path, "r") as zf:
        names_set = set(zf.namelist())
        spine_files: list[str] = []

        # 1. Parse META-INF/container.xml -> OPF -> <manifest> + <spine>
        if "META-INF/container.xml" in names_set:
            try:
                cont = ET.fromstring(zf.read("META-INF/container.xml"))
                rootfile = cont.find(".//{*}rootfile")
                if rootfile is not None and rootfile.attrib.get("full-path"):
                    opf_path = posixpath.normpath(unquote(rootfile.attrib["full-path"])).lstrip("/")
                    opf_dir = posixpath.dirname(opf_path)
                    opf_root = ET.fromstring(zf.read(opf_path))

                    manifest: dict[str, tuple[str, str]] = {}
                    for item in opf_root.findall(".//{*}manifest/{*}item"):
                        iid = item.attrib.get("id", "")
                        href = item.attrib.get("href", "")
                        props = item.attrib.get("properties", "")
                        if iid and href:
                            raw_href = unquote(href.split("#", 1)[0])
                            full = posixpath.normpath(posixpath.join(opf_dir, raw_href)).lstrip("/")
                            manifest[iid] = (full, props)

                    for itemref in opf_root.findall(".//{*}spine/{*}itemref"):
                        if itemref.attrib.get("linear", "yes").lower() == "no":
                            continue
                        idref = itemref.attrib.get("idref", "")
                        if idref in manifest:
                            href, props = manifest[idref]
                            if "nav" in props.split():
                                continue
                            if href in names_set:
                                spine_files.append(href)
            except (ET.ParseError, KeyError):
                spine_files = []

        # 2. Fallback: natural-sorted HTML files (never filtering on substring 'toc')
        if not spine_files:
            def _nat_key(s: str) -> list[int | str]:
                return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]

            spine_files = sorted(
                (n for n in names_set if n.lower().endswith((".xhtml", ".html", ".htm"))),
                key=_nat_key,
            )

        for idx, name in enumerate(spine_files, start=1):
            raw = zf.read(name).decode("utf-8", errors="replace")
            txt = _html_to_blocks(raw)
            if not txt:
                continue
            raw_words += len(txt.split())
            first_line = txt.splitlines()[0]
            if first_line.startswith("@@HEADING@@ "):
                slug_src = first_line[len("@@HEADING@@ "):].split("[pause:")[0]
            else:
                slug_src = Path(name).stem
            slug = re.sub(r"[^a-z0-9]+", "_", slug_src.lower()).strip("_")[:45] or f"section_{idx:02d}"
            sections.append((slug, txt))

    return sections, raw_words


def _compile_glossary(glossary: dict[str, str] | None) -> tuple[re.Pattern[str] | None, dict[str, str]]:
    """Compile glossary into a single longest-match-first, non-cascading regex."""
    if not glossary:
        return None, {}
    cleaned = {k: v for k, v in glossary.items() if k and not k.isspace()}
    if not cleaned:
        return None, {}
    # Sort longest first so 'GPT-4o' matches before 'GPT-4'
    keys = sorted(cleaned.keys(), key=len, reverse=True)
    parts: list[str] = []
    for k in keys:
        esc = re.escape(k)
        prefix = r"\b" if k[0].isalnum() else ("" if k[0].isspace() else r"(?<!\w)")
        suffix = r"\b" if k[-1].isalnum() else ("" if k[-1].isspace() else r"(?!\w)")
        parts.append(f"{prefix}{esc}{suffix}")
    return re.compile("|".join(parts)), cleaned


def _fix_allcaps_opener(para: str) -> str:
    """Lowercase print-book ALL-CAPS chapter openers like 'ALL OF THIS optimism...'."""
    words = para.split(" ")
    caps_run = 0
    for w in words:
        core = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", w)
        if core and core.isupper() and (len(core) >= 2 or core in {"A", "I"}):
            caps_run += 1
        else:
            break
    if caps_run < 2:
        return para
    fixed: list[str] = []
    for idx, w in enumerate(words):
        if idx < caps_run:
            core = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", w)
            if core in KEEP_ACRONYMS:
                fixed.append(w)
            else:
                low = w.lower()
                fixed.append(low.capitalize() if idx == 0 else low)
        else:
            fixed.append(w)
    return " ".join(fixed)


def _normalize_segment(seg: str, mode: str) -> str:
    """Normalize a non-tag text segment according to mode ('conservative' or 'full')."""
    global _NUM2WORDS_WARNED

    for pat, repl in ABBR_RULES:
        seg = pat.sub(repl, seg)

    try:
        from num2words import num2words
    except ImportError:
        if not _NUM2WORDS_WARNED:
            print("Note: `num2words` not installed; skipping numeric expansion.", file=sys.stderr)
            _NUM2WORDS_WARNED = True
        return seg

    # Case-sensitive 12-month calendar dates (May 15–20, May 23, Jan. 5th)
    def _month_day_range(m: re.Match[str]) -> str:
        month = MONTH_MAP[m.group(1)]
        d1 = num2words(int(m.group(2)), to="ordinal")
        d2 = num2words(int(m.group(3)), to="ordinal")
        return f"{month} {d1} to {d2}"

    def _month_day(m: re.Match[str]) -> str:
        month = MONTH_MAP[m.group(1)]
        day = num2words(int(m.group(2)), to="ordinal")
        return f"{month} {day}"

    seg = MONTH_DAY_RANGE_RE.sub(_month_day_range, seg)
    seg = MONTH_DAY_RE.sub(_month_day, seg)

    dollar_prefixes = {
        "US": "US",
        "U.S.": "US",
        "S": "Singapore",
        "A": "Australian",
        "AU": "Australian",
        "C": "Canadian",
        "CA": "Canadian",
        "HK": "Hong Kong",
        "NZ": "New Zealand",
    }

    def _currency_unit(sym: str, prefix: str | None, plural: bool) -> str:
        if sym == "£":
            return "pounds" if plural else "pound"
        if sym == "€":
            return "euros" if plural else "euro"
        if sym == "R$":
            return "Brazilian reais" if plural else "Brazilian real"
        adj = f"{dollar_prefixes[prefix]} " if prefix else ""
        return f"{adj}{'dollars' if plural else 'dollar'}"

    def _subunit(sym: str, count: int) -> str:
        if sym == "£":
            return "penny" if count == 1 else "pence"
        if sym == "R$":
            return "centavo" if count == 1 else "centavos"
        return "cent" if count == 1 else "cents"

    scale_map = {
        "k": "thousand",
        "m": "million",
        "b": "billion",
        "t": "trillion",
        "thousand": "thousand",
        "million": "million",
        "billion": "billion",
        "trillion": "trillion",
    }

    _NUM_GROUP = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
    _CURR_PREFIX = r"(?:(?<![A-Za-z.\-–−\d])(?:(U\.S\.|US|AU|CA|HK|NZ|S|A|C)\$|(R\$)[ \t]*)|(?<![A-Za-z.\-–−\d$£€])([£€$]))"
    _CURR_OPT_RHS = r"(?:(U\.S\.|US|AU|CA|HK|NZ|S|A|C)\$|(R\$)[ \t]*|([£€$]))?"
    _CURR_TAIL_GUARD = r"(?![\-–−\d%/°×+]|[.,:][0-9]|[A-Za-z])"
    _SCALE_WORD = r"(?i:(?:thousand|million|billion|trillion))"

    def _parse_curr_match(p_pref: str | None, p_brl: str | None, p_sym: str | None) -> tuple[str, str | None]:
        if p_pref:
            return "$", p_pref
        if p_brl:
            return "R$", None
        return p_sym or "$", None

    def _rhs_matches(sym: str, prefix: str | None, r_pref: str | None, r_brl: str | None, r_sym: str | None) -> bool:
        if r_pref is None and r_brl is None and r_sym is None:
            return True
        r_s, r_p = _parse_curr_match(r_pref, r_brl, r_sym)
        if r_s != sym:
            return False
        return r_p is None or r_p == prefix

    def _num_val_words(raw: str) -> str:
        clean = raw.replace(",", "")
        return num2words(float(clean)) if "." in clean else num2words(int(clean))

    # 1a. Scaled currency ranges ($1.5–2.5M, $1.5M–$2.5M, R$ 1.5–2.5M, R$ 1.5M–R$ 2.5M, €1.5–2.5M)
    def _scaled_curr_range(m: re.Match[str]) -> str:
        sym, prefix = _parse_curr_match(m.group(1), m.group(2), m.group(3))
        if not _rhs_matches(sym, prefix, m.group(7), m.group(8), m.group(9)):
            return m.group(0)
        v1 = m.group(4)
        s1 = m.group(5) or m.group(6)
        v2 = m.group(10)
        s2 = m.group(11) or m.group(12)
        if s1 and s1.lower() != s2.lower():
            u1 = scale_map[s1.lower()]
            u2 = scale_map[s2.lower()]
            return f"{_num_val_words(v1)} {u1} to {_num_val_words(v2)} {u2} {_currency_unit(sym, prefix, plural=True)}"
        unit = scale_map[s2.lower()]
        return f"{_num_val_words(v1)} to {_num_val_words(v2)} {unit} {_currency_unit(sym, prefix, plural=True)}"

    seg = re.sub(
        _CURR_PREFIX
        + rf"({_NUM_GROUP}(?:\.[0-9]+)?)"
        + rf"(?:([KMBTkmbt])|[ \t]+({_SCALE_WORD}))?"
        + r"[ \t]*[-–‒][ \t]*"
        + _CURR_OPT_RHS
        + rf"({_NUM_GROUP}(?:\.[0-9]+)?)"
        + rf"(?:([KMBTkmbt])|[ \t]+({_SCALE_WORD}))\b"
        + _CURR_TAIL_GUARD,
        _scaled_curr_range,
        seg,
    )

    # 1b. Integer currency ranges ($100–200, $100–$200, £50–100, R$ 100–200, R$ 100–R$ 200)
    def _int_curr_range(m: re.Match[str]) -> str:
        sym, prefix = _parse_curr_match(m.group(1), m.group(2), m.group(3))
        if not _rhs_matches(sym, prefix, m.group(5), m.group(6), m.group(7)):
            return m.group(0)
        v1, v2 = m.group(4), m.group(8)
        return f"{_num_val_words(v1)} to {_num_val_words(v2)} {_currency_unit(sym, prefix, plural=True)}"

    seg = re.sub(
        _CURR_PREFIX
        + rf"({_NUM_GROUP})[ \t]*[-–‒][ \t]*"
        + _CURR_OPT_RHS
        + rf"({_NUM_GROUP})"
        + rf"(?![ \t]+{_SCALE_WORD}\b)"
        + _CURR_TAIL_GUARD,
        _int_curr_range,
        seg,
    )

    # 2. Scaled currencies ($1.5M, U.S.$2.5M, €1.5M, £2.5B, $1,200 million)
    def _abbr_money(m: re.Match[str]) -> str:
        sym, prefix = _parse_curr_match(m.group(1), m.group(2), m.group(3))
        val = m.group(4)
        scale_raw = (m.group(5) or m.group(6)).lower()
        unit = scale_map[scale_raw]
        return f"{_num_val_words(val)} {unit} {_currency_unit(sym, prefix, plural=True)}"

    seg = re.sub(
        _CURR_PREFIX
        + rf"({_NUM_GROUP}(?:\.[0-9]+)?)"
        + rf"(?:([KMBTkmbt])|[ \t]+({_SCALE_WORD}))\b"
        + _CURR_TAIL_GUARD,
        _abbr_money,
        seg,
    )

    # 3. Plain currencies ($49.99, £50, €12.50, S$380); never fall through on skipped scaled tokens ($100M+, $1.5 million+)
    def _plain_money(m: re.Match[str]) -> str:
        sym, prefix = _parse_curr_match(m.group(1), m.group(2), m.group(3))
        raw = m.group(4).replace(",", "")
        if "." in raw:
            d_s, c_s = raw.split(".", 1)
            d_v = int(d_s) if d_s else 0
            c_v = int(c_s[:2].ljust(2, "0"))
            out = f"{num2words(d_v)} {_currency_unit(sym, prefix, plural=(d_v != 1))}"
            return out if c_v == 0 else f"{out} and {num2words(c_v)} {_subunit(sym, c_v)}"
        d_v = int(raw)
        return f"{num2words(d_v)} {_currency_unit(sym, prefix, plural=(d_v != 1))}"

    seg = re.sub(
        _CURR_PREFIX
        + rf"({_NUM_GROUP}(?:\.[0-9]{{1,2}})?)"
        + rf"(?![ \t]+{_SCALE_WORD}\b)"
        + _CURR_TAIL_GUARD,
        _plain_money,
        seg,
    )

    if mode == "conservative":
        return seg

    # --- Full-mode expansions (skipped in 'conservative' because Kokoro/Misaki handles them natively) ---
    decade_plural = {
        0: "hundreds", 10: "tens", 20: "twenties", 30: "thirties", 40: "forties",
        50: "fifties", 60: "sixties", 70: "seventies", 80: "eighties", 90: "nineties",
    }

    def _decade(m: re.Match[str]) -> str:
        yr = int(m.group(1))
        if yr == 2000:
            return "two thousands"
        cent, dec = divmod(yr, 100)
        if dec in decade_plural:
            return f"{num2words(cent)} {decade_plural[dec]}"
        return m.group(0)

    seg = re.sub(r"\b(1[1-9]\d0|20\d0)s\b", _decade, seg)

    # Percentage ranges (10-20%, 10%-20%, 1.5–2.5%) before single percentages
    seg = re.sub(
        rf"(?<!R\$ )(?<![A-Za-z\-–−\d$£€.,:/×+])({_NUM_GROUP}(?:\.[0-9]+)?)%?[ \t]*[-–‒][ \t]*({_NUM_GROUP}(?:\.[0-9]+)?)%(?![\-–−\d])",
        lambda m: f"{_num_val_words(m.group(1))} to {_num_val_words(m.group(2))} percent",
        seg,
    )

    # Single percentages (including comma-grouped 1,500%); leave -10% and x10% intact
    seg = re.sub(
        rf"(?<!R\$ )(?<![A-Za-z\-–−\d$£€.,:/×+])({_NUM_GROUP}(?:\.[0-9]+)?)%(?![\-–−\d])",
        lambda m: f"{_num_val_words(m.group(1))} percent",
        seg,
    )

    # Ordinals (including comma-grouped 1,000th and hyphenated mid-19th; skip F1st/MP3rd)
    seg = re.sub(
        rf"(?<![A-Za-z\d.,:/×+])({_NUM_GROUP})(?:st|nd|rd|th)\b",
        lambda m: num2words(int(m.group(1).replace(",", "")), to="ordinal"),
        seg,
        flags=re.IGNORECASE,
    )

    # Avoid mangling ISO dates (2024-01-15), times (10:00-11:00), fractions (1/2-3/4), phone/ISBN, or grouped/decimal numbers
    def _range(m: re.Match[str]) -> str:
        a_raw, b_raw = m.group(1), m.group(2)
        if len(a_raw) == 3 and len(b_raw) == 4:
            return m.group(0)
        a, b = int(a_raw), int(b_raw)
        a_s = num2words(a, to="year") if 1100 <= a <= 2099 else num2words(a)
        b_s = num2words(b, to="year") if 1100 <= b <= 2099 else num2words(b)
        return f"{a_s} to {b_s}"

    seg = re.sub(
        r"(?<!R\$ )(?<![\-–−\d$£€.,:/×+])\b(\d{1,4})\s*[–‒-]\s*(\d{1,4})\b(?![\-–−\d%/°×+]|[:.,][0-9]|[A-Za-z])",
        _range,
        seg,
    )

    def _num(m: re.Match[str]) -> str:
        raw = m.group(0)
        clean = raw.replace(",", "")
        try:
            if "." in clean:
                int_part, frac_part = clean.split(".", 1)
                # Preserve trailing zeros (e.g. '2.10' -> 'two point one zero')
                frac_words = " ".join(num2words(int(ch)) for ch in frac_part)
                return f"{num2words(int(int_part))} point {frac_words}"
            val = int(clean)
            if len(clean) == 4 and "," not in raw and 1100 <= val <= 2099:
                return num2words(val, to="year")
            return num2words(val)
        except Exception:
            return raw

    # Skip numbers embedded in times, fractions, dates, equations, symbols, or skipped currencies
    seg = re.sub(
        rf"(?<!R\$ )(?<![\-–−\d$£€.,:/×+])\b(?:{_NUM_GROUP}(?:\.[0-9]+)?)\b(?![\-–−\d%/°×+]|[:.,][0-9]|[A-Za-z])",
        _num,
        seg,
    )
    return seg


def normalize_spoken_forms(text: str, mode: str = "conservative") -> str:
    """Shield [pause:...]/[voice:...] and Misaki tags across ALL normalization passes."""
    if mode == "off":
        return text
    return _apply_outside_tts_tags(text, lambda seg: _normalize_segment(seg, mode))


def clean_book_text(
    raw_text: str,
    opts: CleanOptions,
    stats: RunStats | None = None,
    is_markdown: bool = False,
) -> str:
    """Clean raw book text into TTS-ready paragraphs with strict stage ordering."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").translate(LIGATURES)

    # Pure divider lines (e.g. '_______' or '-------') -> paragraph break
    text = re.sub(r"(?m)^\s*[-_=*~•·]{3,}\s*$", "", text)
    if opts.underscores_as_blank:
        text = re.sub(r"_{2,}", "blank", text)

    # Rejoin PDF hyphenation splits across line breaks (dictionary-aware if wordfreq is installed)
    text = _rejoin_cross_line_hyphens(text)
    if opts.close_spaced_hyphens:
        text = re.sub(r"([A-Za-z])-\s+([A-Za-z])", r"\1-\2", text)

    if is_markdown:
        text = MARKDOWN_LINK_RE.sub(r"\1", text)
    if URL_RE.search(text):
        _U = "\x00URL\x00"
        _HS = r"[ \t]*"
        text = URL_RE.sub(_U, text)
        # Drop empty wrapper parens/brackets/angle-brackets that only held URLs (same line only)
        text = re.sub(r"[(\[<]" + _HS + _U + r"(?:" + _HS + r"[,;/]" + _HS + _U + r")*" + _HS + r"[)\]>]", "", text)
        # Collapse separated URL lists (e.g. 'url1, url2, url3') on the same line
        text = re.sub(_U + r"(?:" + _HS + r"[,;/]" + _HS + _U + r")+", _U, text)
        # Clean dangling colon/comma/semicolon debris directly adjacent to stripped URLs (never eating newlines)
        text = re.sub(r":" + _HS + _U + r"(?=" + _HS + r"[,;])", "", text)
        text = re.sub(r":" + _HS + _U + _HS + r"\.?", ". ", text)
        text = re.sub(_HS + r"[,;]" + _HS + _U, "", text)
        text = re.sub(_U + _HS + r"[,;]" + _HS, "", text)
        text = re.sub(_HS + _U + _HS + r"([.!?])", r"\1", text)
        text = re.sub(_HS + _U + _HS, " ", text)

    if is_markdown:
        # Strip Markdown emphasis / code / blockquotes BEFORE # headings so ## **Title.** formats cleanly
        text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
        text = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"\1", text)
        text = text.replace("`", "")
        text = re.sub(r"(?m)^>\s?", "", text)

        # Convert Markdown headings (# .. ######) to @@HEADING@@
        def _md_heading(m: re.Match[str]) -> str:
            level = len(m.group(1))
            title = m.group(2).strip()
            pause = opts.heading_pause if level <= 2 else opts.subheading_pause
            return f"\n\n{_format_heading(title, pause)}\n\n"

        text = re.sub(r"(?m)^(#{1,6})\s+(.+?)\s*$", _md_heading, text)

    # Ensure internal @@HEADING@@ sentinels are always on their own paragraph
    text = re.sub(r"([^\n])[ \t]*(@@HEADING@@ )", r"\1\n\n\2", text)
    raw_blocks = [b for b in re.split(r"\n\s*\n", text) if b.strip()]
    paragraphs: list[str] = []

    for block in raw_blocks:
        lines = [ln.rstrip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue

        # Handle Markdown pipe tables (either drop or flatten cleanly)
        if is_markdown and any(MARKDOWN_TABLE_SEP_RE.match(ln) for ln in lines):
            if opts.drop_markdown_tables:
                continue
            for ln in lines:
                if MARKDOWN_TABLE_SEP_RE.match(ln):
                    continue
                cells = [c.strip() for c in ln.strip().strip("|").split("|") if c.strip()]
                if cells:
                    paragraphs.append(", ".join(cells) + ".")
            continue

        has_symbol_bullets = any(SYMBOL_BULLET_RE.match(ln) for ln in lines)
        num_list_count = sum(1 for ln in lines if NUM_LIST_RE.match(ln))
        split_num_list = num_list_count >= 2

        if has_symbol_bullets or split_num_list:
            cur: list[str] = []
            for ln in lines:
                m_sym = SYMBOL_BULLET_RE.match(ln)
                m_num = NUM_LIST_RE.match(ln) if split_num_list else None
                if m_sym:
                    if cur:
                        paragraphs.append(" ".join(cur))
                        cur = []
                    cur.append(m_sym.group(1).strip())
                elif m_num:
                    if cur:
                        paragraphs.append(" ".join(cur))
                        cur = []
                    # Keep list numbers intact instead of deleting prose numbers
                    cur.append(m_num.group(1).strip())
                else:
                    cur.append(ln.strip())
            if cur:
                paragraphs.append(" ".join(cur))
        else:
            paragraphs.append(" ".join(ln.strip() for ln in lines))

    glossary_re, glossary_map = _compile_glossary(opts.glossary)
    cleaned_paras: list[str] = []
    pre_expansion_words = 0

    for p in paragraphs:
        # Strip citations and editorial brackets per-paragraph so \n\n breaks are never eaten
        # and wrapped citations never leave stray spaces before punctuation.
        p = CITATION_RE.sub("", p)
        eb_mode = "strip" if (opts.keep_editorial_brackets and opts.editorial_brackets == "drop") else opts.editorial_brackets
        if eb_mode == "strip":
            p = EDITORIAL_BRACKET_RE.sub(r" \1", p)
        elif eb_mode == "drop":
            p = EDITORIAL_BRACKET_RE.sub("", p)

        p = re.sub(r"\s{2,}", " ", p).strip()
        if not p or PURE_DIVIDER_RE.match(p):
            continue

        is_marked_heading = p.startswith("@@HEADING@@ ")
        if is_marked_heading:
            p = p[len("@@HEADING@@ "):].strip()
            if stats is not None:
                stats.heading_blocks += 1
                if len(stats.headings_preview) < 15:
                    stats.headings_preview.append(p)
        else:
            if opts.fix_allcaps_openers:
                p = _fix_allcaps_opener(p)
            if p.endswith(":"):
                p = p[:-1] + "."
            elif len(p) <= 80 and CHAPTER_HEADING_RE.match(p) and not p.endswith((".", "!", "?")):
                p = f"{p}. [pause:{opts.heading_pause}]"
                if stats is not None:
                    stats.heading_blocks += 1
                    if len(stats.headings_preview) < 15:
                        stats.headings_preview.append(p)

        # Measure retained prose words before spoken-form expansion and without [pause]/[voice] directives
        if stats is not None:
            pre_expansion_words += len(TTS_DIRECTIVE_RE.sub("", p).split())

        # Stage 3: User glossary BEFORE automatic number normalization (TTS & Misaki tags shielded)
        if glossary_re is not None:
            p = _apply_outside_tts_tags(
                p,
                lambda seg: glossary_re.sub(lambda m: glossary_map[m.group(0)], seg),
            )

        # Stage 4: Spoken-form normalization (TTS & Misaki tags shielded across all passes)
        if opts.numbers_mode != "off":
            p = normalize_spoken_forms(p, mode=opts.numbers_mode)

        cleaned_paras.append(p)

    if stats is not None:
        stats.total_blocks += len(cleaned_paras)
        stats.clean_words += pre_expansion_words

    return ("\n\n".join(cleaned_paras) + "\n") if cleaned_paras else ""


def chunk_chapters_by_words(
    chapters: list[tuple[str, str]],
    max_words: int = 0,
) -> list[tuple[str, str]]:
    """Apply --max-words uniformly to chapters from ANY source (TOC, EPUB, or heading split)."""
    raw_out: list[tuple[str, str]] = []
    for title, text in chapters:
        paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        if not paras:
            continue
        total_w = sum(len(p.split()) for p in paras)
        if max_words > 0 and total_w > max_words:
            buf: list[str] = []
            w_count = 0
            part_idx = 1
            for p in paras:
                wc = len(p.split())
                if buf and w_count + wc > max_words:
                    raw_out.append((f"{title}_part{part_idx}", "\n\n".join(buf) + "\n"))
                    part_idx += 1
                    buf, w_count = [p], wc
                else:
                    buf.append(p)
                    w_count += wc
            if buf:
                raw_out.append((f"{title}_part{part_idx}", "\n\n".join(buf) + "\n"))
        else:
            raw_out.append((title, "\n\n".join(paras) + "\n"))

    width = max(2, len(str(len(raw_out))))
    return [(f"{idx:0{width}d}_{name}", txt) for idx, (name, txt) in enumerate(raw_out, start=1)]


def split_text_into_chapters(clean_text: str) -> list[tuple[str, str]]:
    """Fallback heading-based splitter: splits only on tagged chapter headings."""
    paras = [p.strip() for p in clean_text.split("\n\n") if p.strip()]
    chapters: list[tuple[str, list[str]]] = []
    cur_title = "front_matter"
    cur_paras: list[str] = []

    for p in paras:
        is_real_ch_heading = (
            "[pause:" in p
            and len(p) <= 150
            and CHAPTER_HEADING_RE.match(p) is not None
        )
        if is_real_ch_heading:
            if cur_paras:
                chapters.append((cur_title, cur_paras))
            slug = re.sub(r"[^a-z0-9]+", "_", p.split("[pause:")[0].lower()).strip("_")[:45]
            cur_title = slug or f"chapter_{len(chapters) + 1:02d}"
            cur_paras = [p]
        else:
            cur_paras.append(p)
    if cur_paras:
        chapters.append((cur_title, cur_paras))

    return [(t, "\n\n".join(ps) + "\n") for t, ps in chapters if ps]


def iter_input_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return [
        p for p in sorted(path.iterdir())
        if p.is_file() and p.suffix.lower() in {".pdf", ".epub", ".txt", ".md"}
    ]


def process_file(src: Path, out_dir: Path, args: argparse.Namespace, opts: CleanOptions) -> RunStats:
    ext = src.suffix.lower()
    is_markdown = (ext == ".md") or (ext == ".pdf" and args.backend == "marker")
    stats = RunStats(source=src.name, backend=args.backend if ext == ".pdf" else ext.lstrip("."))
    chapters: list[tuple[str, str]] = []
    preview_pages = args.preview_pages if args.preview_pages > 0 else (15 if args.inspect else 0)

    if ext == ".pdf":
        toc_ranges = extract_pdf_toc_ranges(src) if (args.split_chapters or args.inspect) else None
        stats.toc_bookmarks = len(toc_ranges) if toc_ranges else 0

        if args.backend == "marker":
            raw_sections, raw_w, pages_read = extract_pdf_with_marker(
                src,
                marker_mode=args.marker_mode,
                toc_ranges=toc_ranges if preview_pages == 0 else None,
                preview_pages=preview_pages,
            )
            stats.raw_words = raw_w
            stats.pages_read = pages_read
            if toc_ranges and len(raw_sections) > 1:
                stats.chapter_source = f"pdf_toc ({len(raw_sections)})"
                chapters = [
                    (slug, clean_book_text(txt, opts, stats, is_markdown=is_markdown))
                    for slug, txt in raw_sections
                ]
            else:
                cleaned = clean_book_text(raw_sections[0][1], opts, stats, is_markdown=is_markdown)
                if args.split_chapters:
                    chapters = split_text_into_chapters(cleaned)
                    stats.chapter_source = f"headings ({len(chapters)})"
                else:
                    chapters = [(src.stem, cleaned)]
        else:
            try:
                fitz = _import_pymupdf()
            except ImportError as exc:
                raise RuntimeError(
                    "PyMuPDF backend requires `pip install pymupdf` (or use `--backend marker`)."
                ) from exc

            with fitz.open(str(src)) as doc:
                profile = _analyze_fitz_doc(doc)
                stats.body_font = profile.body_font
                stats.body_size = profile.body_size
                stats.repeating_chrome_count = len(profile.repeating_headers) + len(profile.repeating_footers)
                max_p = min(len(doc), preview_pages) if preview_pages > 0 else len(doc)

                if toc_ranges and preview_pages == 0:
                    stats.chapter_source = f"pdf_toc ({len(toc_ranges)})"
                    for slug, sp, ep in toc_ranges:
                        raw_ch, rw = _extract_fitz_page_range(
                            doc, sp, ep, profile,
                            header_pct=args.header_pct,
                            footer_pct=args.footer_pct,
                            heading_scale=args.heading_scale,
                            heading_pause=args.heading_pause,
                            subheading_pause=args.subheading_pause,
                            strip_footnotes=args.strip_footnotes,
                        )
                        stats.raw_words += rw
                        stats.pages_read += max(0, ep - sp)
                        cleaned_ch = clean_book_text(raw_ch, opts, stats, is_markdown=is_markdown)
                        if cleaned_ch.strip():
                            chapters.append((slug, cleaned_ch))
                else:
                    raw_all, rw = _extract_fitz_page_range(
                        doc, 0, max_p, profile,
                        header_pct=args.header_pct,
                        footer_pct=args.footer_pct,
                        heading_scale=args.heading_scale,
                        heading_pause=args.heading_pause,
                        subheading_pause=args.subheading_pause,
                        strip_footnotes=args.strip_footnotes,
                    )
                    stats.raw_words = rw
                    stats.pages_read = max_p
                    cleaned = clean_book_text(raw_all, opts, stats, is_markdown=is_markdown)
                    if args.split_chapters:
                        chapters = split_text_into_chapters(cleaned)
                        stats.chapter_source = f"headings ({len(chapters)})"
                    else:
                        chapters = [(src.stem, cleaned)]

    elif ext == ".epub":
        raw_sections, rw = extract_epub_sections(src, heading_pause=args.heading_pause)
        stats.raw_words = rw
        if args.split_chapters:
            stats.chapter_source = f"epub_spine ({len(raw_sections)})"
            chapters = [
                (slug, clean_book_text(txt, opts, stats, is_markdown=False))
                for slug, txt in raw_sections
            ]
        else:
            joined = "\n\n".join(txt for _, txt in raw_sections)
            chapters = [(src.stem, clean_book_text(joined, opts, stats, is_markdown=False))]

    else:
        raw_txt = src.read_text(encoding="utf-8", errors="replace")
        stats.raw_words = len(raw_txt.split())
        cleaned = clean_book_text(raw_txt, opts, stats, is_markdown=is_markdown)
        if args.split_chapters:
            chapters = split_text_into_chapters(cleaned)
            stats.chapter_source = f"headings ({len(chapters)})"
        else:
            chapters = [(src.stem, cleaned)]

    stats.print_report()

    if args.inspect:
        if stats.headings_preview:
            print("        sample headings:")
            for h in stats.headings_preview:
                print(f"          - {h}")
        print(f"        (dry run via --inspect; omit --inspect to write files to {out_dir})")
        return stats

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.split_chapters:
        final_chapters = chunk_chapters_by_words(chapters, max_words=args.max_words)
        for ch_name, ch_txt in final_chapters:
            (out_dir / f"{ch_name}.txt").write_text(ch_txt, encoding="utf-8")
            stats.files_written += 1
    else:
        for name, txt in chapters:
            if args.max_words > 0:
                for ch_name, ch_txt in chunk_chapters_by_words([(name, txt)], max_words=args.max_words):
                    (out_dir / f"{ch_name}.txt").write_text(ch_txt, encoding="utf-8")
                    stats.files_written += 1
            else:
                (out_dir / f"{name}.txt").write_text(txt, encoding="utf-8")
                stats.files_written += 1

    return stats


def _validate_pct(val: float | None, name: str) -> None:
    if val is not None and not (0.0 <= val < 0.5):
        raise SystemExit(f"Error: {name} must be a fraction in [0.0, 0.5), got {val!r}.")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Fail-soft PDF/EPUB/TXT cleaner for Kokoro-82M (Misaki) & Qwen3-TTS."
    )
    ap.add_argument("input", type=Path, help="Input .pdf, .epub, .txt/.md file, or folder of files")
    ap.add_argument("-o", "--output-dir", type=Path, default=Path("chapters_clean"), help="Output directory")

    # Backend selection
    ap.add_argument(
        "--backend", choices=["pymupdf", "marker"], default="pymupdf",
        help="PDF extraction backend: 'pymupdf' (fast, zero-ML) or 'marker' (ONNX layout model)",
    )
    ap.add_argument(
        "--marker-mode", choices=["no_ocr", "fast", "balanced", "vllm"], default="no_ocr",
        help="Marker mode when --backend marker is used (default: no_ocr, CPU-only)",
    )

    # Chapter & TTS options
    ap.add_argument("--glossary", type=Path, default=None, help="JSON mapping terms to phonetic/Misaki/spoken forms")
    ap.add_argument("--split-chapters", action="store_true", help="Split into per-chapter .txt files")
    ap.add_argument("--max-words", type=int, default=0, help="Max words per output file (0 = no cap)")
    ap.add_argument(
        "--numbers", choices=["conservative", "full", "off"], default="conservative",
        help="Spoken-form expansion: 'conservative' (default, tuned for Kokoro/Misaki), 'full', or 'off'",
    )
    ap.add_argument("--no-numbers", action="store_true", help="Alias for --numbers off")
    ap.add_argument("--heading-pause", type=str, default="1.5s", help="Pause tag for major headings")
    ap.add_argument("--subheading-pause", type=str, default="0.8s", help="Pause tag for subheadings")

    # PDF layout overrides (optional — auto-detected by default)
    ap.add_argument("--header-pct", type=float, default=None, help="Manual top crop fraction in [0, 0.5) (disables auto header detection)")
    ap.add_argument("--footer-pct", type=float, default=None, help="Manual bottom crop fraction in [0, 0.5) (disables auto footer detection)")
    ap.add_argument("--heading-scale", type=float, default=1.22, help="Font size ratio vs body size for major headings")
    ap.add_argument("--strip-footnotes", action="store_true", help="Drop small-font numbered footnote blocks at page bottom")

    # Opt-in book-specific quirks (off by default to prevent overfitting)
    ap.add_argument("--fix-allcaps-openers", action="store_true", help="Lowercase print-book ALL-CAPS paragraph openers")
    ap.add_argument("--underscores-as-blank", action="store_true", help="Speak fill-in-the-blank '___' as 'blank'")
    ap.add_argument("--close-spaced-hyphens", action="store_true", help="Close broken-kerning 'word- word' gaps")
    ap.add_argument(
        "--editorial-brackets", choices=["drop", "strip", "keep"], default="drop",
        help="How to handle [sic]/[editorial] brackets: 'drop' (default), 'strip' (keep inner words), or 'keep' (leave raw [...] for Gemini)",
    )
    ap.add_argument("--keep-editorial-brackets", action="store_true", help="Alias for --editorial-brackets strip")
    ap.add_argument("--drop-markdown-tables", action="store_true", help="Drop Markdown pipe tables instead of flattening")

    # Diagnostics
    ap.add_argument("--inspect", action="store_true", help="Print layout profile, stats, and sample headings without writing")
    ap.add_argument("--preview-pages", type=int, default=0, help="Process only the first N pages of a PDF")
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    _validate_pct(args.header_pct, "--header-pct")
    _validate_pct(args.footer_pct, "--footer-pct")

    glossary: dict[str, str] | None = None
    if args.glossary:
        raw_g = json.loads(args.glossary.read_text(encoding="utf-8"))
        if not isinstance(raw_g, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in raw_g.items()):
            raise SystemExit("Error: --glossary must be a flat JSON object mapping strings to strings.")
        glossary = raw_g

    numbers_mode = "off" if args.no_numbers else args.numbers
    opts = CleanOptions(
        numbers_mode=numbers_mode,
        glossary=glossary,
        heading_pause=args.heading_pause,
        subheading_pause=args.subheading_pause,
        underscores_as_blank=args.underscores_as_blank,
        fix_allcaps_openers=args.fix_allcaps_openers,
        close_spaced_hyphens=args.close_spaced_hyphens,
        editorial_brackets=("strip" if (args.keep_editorial_brackets and args.editorial_brackets == "drop") else args.editorial_brackets),
        keep_editorial_brackets=args.keep_editorial_brackets,
        drop_markdown_tables=args.drop_markdown_tables,
    )

    files = iter_input_files(args.input)
    if not files:
        print(f"No supported files found at {args.input}", file=sys.stderr)
        sys.exit(1)

    total_written = 0
    multi_book = len(files) > 1
    for src in files:
        # Prevent multi-book folders from overwriting 01_front_matter.txt across books
        target_dir = (args.output_dir / src.stem) if (multi_book and args.split_chapters) else args.output_dir
        st = process_file(src, target_dir, args, opts)
        total_written += st.files_written

    if not args.inspect:
        print(f"\nDone: wrote {total_written} clean .txt file(s) to {args.output_dir}")


if __name__ == "__main__":
    main()
