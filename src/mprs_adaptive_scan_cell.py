"""Two-level adaptive MPRS search with hierarchy-aware PDF boundary refinement.

Designed for the frozen Phi-4 last-token + scikit-learn LR baseline (E2).
Only imported dependencies are PyMuPDF and phi4_embeddings.extract_embeddings.
Importing this module does not load a model or scan a file.

The model detects promising neighborhoods. Layout/heading/list segmentation then
proposes *complete* sections, which are rescored by the same classifier.
Outputs are heuristically inferred candidate spans, NOT guaranteed gold spans.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
import re
import statistics
import warnings

import fitz
import gc
import torch
from phi4_embeddings import extract_embeddings


# Strong structural boundaries. We intentionally do not regard 'Diagnosis',
# 'Age', 'AND ALL', 'a.', 'i.', etc. as section boundaries: these are nested
# criteria in an MPRS, not separate top-level requirements.
_REQUIREMENT_HEADING = re.compile(
    r"\b(?:prior\s*[-–—]?\s*approval\s+(?:renewal\s+)?requirements?|"
    r"(?:re)?authorization\s+(?:renewal\s+)?(?:requirements?|criteria)|"
    r"(?:renewal|continuation|initial\s+(?:therapy|treatment))\s+(?:criteria|requirements)|"
    r"coverage\s+(?:criteria|requirements)|"
    r"medical\s+necessity\s+(?:criteria|requirements)|"
    r"(?:approval|eligibility)\s+criteria)\b",
    re.IGNORECASE,
)
_STOP_HEADING = re.compile(
    r"^(?:policy\s+guidelines?|guidelines?|rationale|references?|"
    r"policy\s+history|keywords?|related\s+policies|"
    r"description|background|regulatory\s+status|limitations\s+of\s+use|"
    r"summary|discussion|definitions?|appendix|"
    r"(?:prior\s*[-–—]?\s*approval\s+)?(?:renewal\s+)?limits|"
    r"pre\s*[-–—]?\s*pa\s+allowance|"
    r"(?:policy|coverage|clinical)\s+information)\s*:?$",
    re.IGNORECASE,
)
_METADATA = re.compile(
    r"^(?:\d+(?:\.\d+){2,}|section:|subsection:|subject:|"
    r"effective\s+date:|original\s+policy\s+date:|page:|"
    r"last\s+review\s+date:|\d+\s+of\s+\d+)$",
    re.IGNORECASE,
)
_LIST_ITEM = re.compile(r"^\s*(?:\d+[.)]|[a-z][.)]|[ivxlcdm]+[.)]|[•●▪◦-])\s+", re.I)
_CONNECTIVE = re.compile(r"^\s*(?:AND|OR|ONE|ALL|EITHER|NONE)\b", re.I)


@dataclass(frozen=True)
class PDFLine:
    text: str
    page: int
    number: int
    start: int
    end: int
    x0: float
    y0: float
    font_size: float
    bold: bool
    removed_header: bool = False


def pdf_to_text_with_lines(pdf_path):
    """Return full PDF text and 1-based page/line character ranges (legacy API)."""
    text, lines = _extract_layout(pdf_path)
    return text, [(x.start, x.end, x.page, x.number) for x in lines]


def pdf_to_text(pdf_path):
    """Return identical text to that used for PDF token indexing."""
    return pdf_to_text_with_lines(pdf_path)[0]


def _extract_layout(pdf_path):
    """Create a single source string and layout records without losing offsets."""
    parts, lines, offset = [], [], 0
    with fitz.open(str(pdf_path)) as doc:
        if len(doc) == 0:
            return "", []
        intermediate = []
        for pi, page in enumerate(doc):
            page_lines = []
            line_no = 0
            for block in page.get_text("dict", sort=True)["blocks"]:
                if "lines" not in block:
                    continue
                for ln in block["lines"]:
                    s = "".join(span.get("text", "") for span in ln["spans"])
                    if not s.strip():
                        continue
                    line_no += 1
                    spans = ln["spans"]
                    size = max(float(v["size"]) for v in spans)
                    bold = any("bold" in v.get("font", "").lower() for v in spans)
                    x, y = float(ln["bbox"][0]), float(ln["bbox"][1])
                    page_lines.append((s, pi + 1, line_no, x, y, size, bold,
                                       float(page.rect.height)))
            intermediate.append(page_lines)

        # Treat repeated top-of-page metadata as a PDF running header. Remove
        # from scoring/returned clean text, but not from the full source string
        # or its coordinate mapping. Avoid treating repeated body headings as
        # headers by restricting to upper page region + metadata-like strings.
        header_counts = Counter(
            re.sub(r"\b\d+\s+of\s+\d+\b", "PAGE", x[0].strip().lower())
            for page_lines in intermediate for x in page_lines
            if x[4] < 0.19 * x[7] and (
                _METADATA.match(x[0].strip()) or x[4] < 0.13 * x[7]
            )
        )
        for pi, page_lines in enumerate(intermediate):
            if pi:
                parts.append("\n\n")
                offset += 2
            for s, p, no, x, y, size, bold, page_h in page_lines:
                canonical = re.sub(r"\b\d+\s+of\s+\d+\b", "PAGE", s.strip().lower())
                repeated = header_counts[canonical] >= 2
                # Metadata lines even on their first appearance; limit this
                # filter to top 19% so ordinary text in body isn't removed.
                meta_at_top = y < 0.19 * page_h and bool(_METADATA.match(s.strip()))
                is_header = (y < 0.19 * page_h and repeated and
                             (_METADATA.match(s.strip()) or y < 0.13 * page_h))
                removed = bool(meta_at_top or is_header)
                start = offset
                parts.append(s)
                offset += len(s)
                lines.append(PDFLine(s, p, no, start, offset, x, y, size, bold,
                                     removed))
                parts.append("\n")
                offset += 1
    return "".join(parts), lines


def window_positions(start, end, width, shift):
    """Overlapping half-open intervals with final right-aligned coverage."""
    if end <= start:
        return []
    if width <= 0 or shift <= 0:
        raise ValueError("Window and shift must be > 0")
    width = min(width, end - start)
    positions = list(range(start, end - width + 1, shift))
    if not positions or positions[-1] != end - width:
        positions.append(end - width)
    return [(s, s + width) for s in positions]


def merge_intervals(intervals):
    """Coalesce touching/overlapping search regions."""
    merged = []
    for s, e in sorted(intervals):
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        else:
            merged[-1][1] = max(e, merged[-1][1])
    return [tuple(v) for v in merged]


class ScanIncompleteError(RuntimeError):
    """At least one span was NOT scored; PDF results must not be treated as complete.

    Exposes a JSON-serializable diagnostics dictionary for failed PDF logs.
    """

    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


def _gpu_memory(model):
    """GPU memory snapshot in GiB; None values when running on CPU."""
    device = model.get_input_embeddings().weight.device
    if device.type != "cuda":
        return {"device": str(device), "free_gib": None, "total_gib": None,
                "allocated_gib": None, "reserved_gib": None, "peak_gib": None}
    idx = device.index if device.index is not None else torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(idx)
    scale = 1024**3
    return {"device": str(device), "free_gib": round(free/scale, 3),
            "total_gib": round(total/scale, 3),
            "allocated_gib": round(torch.cuda.memory_allocated(idx)/scale, 3),
            "reserved_gib": round(torch.cuda.memory_reserved(idx)/scale, 3),
            "peak_gib": round(torch.cuda.max_memory_allocated(idx)/scale, 3)}


def _is_out_of_memory(exc):
    """Recognize PyTorch CUDA/HIP out-of-memory exceptions without swallowing other errors."""
    return isinstance(exc, torch.cuda.OutOfMemoryError) or (
        isinstance(exc, RuntimeError) and
        ("out of memory" in str(exc).lower() or "hip out of memory" in str(exc).lower())
    )


def _get_offsets(tokenizer, text):
    if not getattr(tokenizer, "is_fast", False):
        raise TypeError("A fast tokenizer is required for PDF location mapping")
    # The complete PDF may exceed the model context; here it is tokenized
    # ONLY to build offsets, not passed to Phi-4 as one inference sequence.
    # A tokenizer.model_max_length warning on this whole-document call is
    # therefore misleading. Keep the full mapping; never truncate.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Token indices sequence length is longer.*")
        encoded = tokenizer(text, add_special_tokens=False,
                            truncation=False, return_offsets_mapping=True,
                            verbose=False)
    ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    if not isinstance(ids, list) or (ids and isinstance(ids[0], list)):
        raise TypeError("Expected a single text input, not a batch")
    return ids, offsets


def _line_tokens(lines, offsets):
    """For every PDF line, map character boundaries to token boundaries."""
    token_starts = [a for a, b in offsets]
    token_ends = [b for a, b in offsets]
    with_tokens = []
    for ln in lines:
        # First token whose end is beyond line start, first whose start is
        # beyond/equal to line end. On normal tokens this contains the line.
        ts = bisect_right(token_ends, ln.start)
        te = bisect_left(token_starts, ln.end)
        if te > ts:
            with_tokens.append((ln, ts, te))
    return with_tokens


def _detect_boundaries(line_records):
    """Find strong top-level MPRS and stop headings using text + PDF layout."""
    body = [ln for ln, _, _ in line_records if not ln.removed_header]
    if not body:
        return []
    standard_size = statistics.median(x.font_size for x in body)
    # Use low-percentile indent; diagnostic headings in Iqirvo at x~72,
    # nested criteria at x~108-200. Allow some flexibility for PDFs.
    x_values = sorted(x.x0 for x in body)
    left = x_values[max(0, int(len(x_values) * .10) - 1)]
    boundaries = []
    for idx, (ln, a, b) in enumerate(line_records):
        if ln.removed_header:
            continue
        t = " ".join(ln.text.split()).strip(" :")
        # A heading is not an arbitrary bold sentence or a nested list item.
        # Explicit text matches can overcome font ambiguity; for generic
        # headings require top-level left indent and visual prominence.
        is_requirements = bool(_REQUIREMENT_HEADING.search(t)) and len(t) < 110
        is_stop = bool(_STOP_HEADING.fullmatch(t))
        visual_heading = (ln.x0 <= left + 26 and
                          (ln.font_size >= standard_size + 1.0 or ln.bold) and
                          len(t) < 85 and not _LIST_ITEM.match(t) and
                          not _CONNECTIVE.match(t))
        # Conservative generic headings are useful for separating unrelated
        # non-MPRS sections and preventing runaway region expansion.
        generic_heading = (visual_heading and not is_requirements and not is_stop
                           and (ln.font_size >= standard_size + 1.4 or
                                t.lower() in {"policy", "coverage", "clinical criteria"}))
        if is_requirements and (ln.x0 <= left + 65 or visual_heading):
            kind = "requirements"
        elif is_stop and (ln.x0 <= left + 45 or visual_heading):
            kind = "stop"
        elif generic_heading:
            kind = "other"
        else:
            continue
        boundaries.append({"index": idx, "token": a, "kind": kind,
                           "title": t, "page": ln.page, "line": ln.number})
    return boundaries


def _section_proposals(line_records, boundaries):
    """Produce disjoint, complete sections between strong headings."""
    if not line_records:
        return []
    req_heads = [b for b in boundaries if b["kind"] == "requirements"]
    proposals = []
    for head in req_heads:
        later = [b for b in boundaries if b["index"] > head["index"]]
        # Next strong heading terminates the section, including other reqs.
        end_line = later[0]["index"] if later else len(line_records)
        subset = [(ln, a, b) for ln, a, b in
                  line_records[head["index"]:end_line] if not ln.removed_header]
        if not subset:
            continue
        first, last = subset[0], subset[-1]
        if last[2] <= first[1]:
            continue
        proposals.append({"start_token": first[1], "end_token": last[2],
                          "lines": [row[0] for row in subset],
                          "source": "heading_section", "heading": head["title"]})
    return proposals


def _fallback_proposals(line_records, boundaries, hits, context_lines=3):
    """When no explicit requirements heading is available, propose line blocks.

    Stop at a strong heading when expanding. Favor paragraph/list boundaries
    over arbitrary token cut points. This fallback is heuristic.
    """
    if not hits:
        return []
    blocked = {b["index"] for b in boundaries}
    # Convert the strong boundaries to disjoint segments.
    cuts = sorted({0, len(line_records)} | blocked)
    proposals = []
    for left, right in zip(cuts[:-1], cuts[1:]):
        if right <= left:
            continue
        sub = [(ln, a, b) for ln, a, b in line_records[left:right]
               if not ln.removed_header]
        if not sub:
            continue
        a, b = sub[0][1], sub[-1][2]
        if not any(min(b, e) > max(a, s) for s, e, p in hits):
            continue
        # If section is huge, bound to hit-neighborhood and snap to line
        # boundaries; avoid creating full-document classification windows.
        relevant = [(s, e) for s, e, p in hits if min(b, e) > max(a, s)]
        start = min(s for s, e in relevant)
        end = max(e for s, e in relevant)
        matching = [i for i, row in enumerate(sub)
                    if min(row[2], end) > max(row[1], start)]
        if not matching:
            continue
        i0 = max(0, matching[0] - context_lines)
        i1 = min(len(sub), matching[-1] + 1 + context_lines)
        segment = sub[i0:i1]
        proposals.append({"start_token": segment[0][1],
                          "end_token": segment[-1][2],
                          "lines": [row[0] for row in segment],
                          "source": "layout_fallback", "heading": ""})
    return proposals



# The numeric item is a potential *clinical indication*, not a lettered
# subcriterion. Roman coverage headings (IV., V.) are higher-level separators.
_CLINICAL_NUMBERED = re.compile(r"^\s*(\d{1,2})[.]\s+(.+?)\s*$")
_COVERAGE_ROMAN = re.compile(
    r"^\s*([IVXLCDM]{1,7})[.]\s+(?:Coverage\b|FDA[- ]Approved\b|"
    r"Off[- ]Label\b|Other\s+Uses?\b|Additional\s+Criteria\b)", re.I
)
_CLINICAL_TITLE = re.compile(
    r"\b(?:weight\s+loss|obesity|cardiovascular|adverse\s+cardiovascular|"
    r"sleep\s+apnea|diabetes|asthma|hypertension|"
    r"initial\s+therapy|renewal\s+therapy|continuation\s+therapy|"
    r"maintenance\s+therapy|currently\s+receiving|"
    r"FDA[- ]approved\s+indications?|risk\s+reduction|"
    r"recommended\s+authorization)\b", re.I
)
_CHILD_CRITERION_START = re.compile(
    r"^(?:patient|the\s+patient|the\s+medication|prescriber|"
    r"the\s+prescriber|at\s+baseline|has\s+|have\s+|"
    r"meets?\s+|documentation\s+|according\s+to|"
    r"trial\s+of|the\s+drug)\b", re.I
)


def _hierarchy_marker(line_records, idx, *, left_indent):
    """Recognize peer clinical items vs. nested A/B/i/ii criteria.

    Conservative heuristic: require a top-ish indentation and clinical-title
    evidence. The next two lines support wrapped 'Approve ...' headings.
    This is deliberately NOT a general-purpose list parser.
    """
    ln, a, b = line_records[idx]
    if ln.removed_header:
        return None
    t = " ".join(ln.text.split())
    roman = _COVERAGE_ROMAN.match(t)
    if roman and ln.x0 <= left_indent + 95:
        return {"kind": "coverage_group", "title": t, "number": roman.group(1)}
    m = _CLINICAL_NUMBERED.match(t)
    if not m or ln.x0 > left_indent + 95:
        return None
    number, title = int(m.group(1)), m.group(2).strip()
    if number > 20 or len(title) < 9:
        return None
    if _CHILD_CRITERION_START.match(title):
        return None
    lookahead = " ".join(
        " ".join(r[0].text.split()) for r in line_records[idx:idx+3]
        if not r[0].removed_header and r[0].page in {ln.page, ln.page+1}
    )
    # Require a named clinical indication / therapy category, or a leading
    # heading followed by the policy approval statement. A naked `2. ...`
    # subcriterion is not enough to introduce a split.
    named_title = bool(_CLINICAL_TITLE.search(title))
    approval_title = bool(re.search(r"\bapprove(?:d|s|\s+for)?\b", lookahead, re.I))
    # A clinical keyword by itself is insufficient: numbered references and
    # bibliography entries often mention obesity or cardiovascular outcomes.
    # Require an approval/coverage directive in or immediately after the title.
    if not (named_title and approval_title):
        return None
    return {"kind": "clinical_indication", "title": t, "number": number}


def _hierarchical_subdivide(proposal, line_records):
    """Split a broad candidate at sibling numbered clinical indications.

    All source PDFLine objects and their original token offsets survive; no
    text edits, inferred clauses, or reordered lines. Nested A/B/C and
    i/ii/iii clauses never themselves create boundaries.
    """
    rows = [r for r in line_records
            if r[1] >= proposal["start_token"] and
               r[2] <= proposal["end_token"] and not r[0].removed_header]
    if not rows:
        return [proposal]
    indents = sorted(r[0].x0 for r in rows)
    left_indent = indents[max(0, int(len(indents)*0.10)-1)]
    markers = [(i, _hierarchy_marker(rows, i, left_indent=left_indent))
               for i in range(len(rows))]
    markers = [(i, m) for i, m in markers if m is not None]
    if not markers:
        return [proposal]

    # A numbered indication has to be a peer of other numbered indications.
    # Allow different indents for a major Coverage group and clinical items.
    clinical_xs = [rows[i][0].x0 for i, m in markers
                   if m["kind"] == "clinical_indication"]
    if clinical_xs:
        # Use the leftmost recognized clinical heading as peer anchor; heading
        # levels indented much deeper are likely nested subrequirements.
        anchor = min(clinical_xs)
        markers = [(i, m) for i, m in markers
                   if m["kind"] == "coverage_group" or
                   abs(rows[i][0].x0 - anchor) <= 28]
    if not markers:
        return [proposal]

    marker_by_pos = {i: m for i, m in markers}
    starts = sorted(set([0] + [i for i, m in markers if i > 0]))
    # Keep a short Coverage-of-X group heading attached to its first numbered
    # indication; it is context, not an independently scoreable MPRS.
    group_child = {}
    for idx, (i, marker) in enumerate(markers[:-1]):
        j, nxt = markers[idx+1]
        if (marker["kind"] == "coverage_group" and
            nxt["kind"] == "clinical_indication" and j-i <= 2):
            starts.remove(j)
            group_child[i] = nxt
    spans = []
    for first, last in zip(starts, starts[1:] + [len(rows)]):
        block = rows[first:last]
        if not block:
            continue
        marker = group_child.get(first, marker_by_pos.get(first))
        heading = (marker["title"] if marker else proposal.get("heading", ""))
        spans.append({"start_token": block[0][1],
                      "end_token": block[-1][2],
                      "lines": [r[0] for r in block],
                      "source": "hierarchical_" + proposal["source"],
                      "heading": heading})
    # The introductory prefix (if any) must not be silently lost.
    if spans and spans[0]["start_token"] > rows[0][1]:
        prefix = [r for r in rows if r[1] < spans[0]["start_token"]]
        if prefix:
            spans[0]["start_token"] = prefix[0][1]
            spans[0]["lines"] = [r[0] for r in prefix] + spans[0]["lines"]
    return spans or [proposal]

def _clean_lines(lines):
    """Source-exact line text excluding repeated page headers, no paraphrase."""
    return "\n".join(ln.text for ln in lines if not ln.removed_header).strip()


def _token_to_location(start, end, offsets, lines):
    """Map half-open token range to inclusive 1-based page/line coordinates."""
    valid = [(a, b) for a, b in offsets[start:end] if b > a]
    if not valid:
        raise ValueError("Token range has no character offsets")
    pos_a, pos_b = valid[0][0], valid[-1][1] - 1
    starts = [ln.start for ln in lines]
    i = max(0, bisect_right(starts, pos_a) - 1)
    j = max(0, bisect_right(starts, pos_b) - 1)
    if pos_a >= lines[i].end and i + 1 < len(lines):
        i += 1
    return (lines[i].page, lines[i].number), (lines[j].page, lines[j].number)


def scan_pdf(
    pdf_path, model, tokenizer, classifier, *,
    coarse_width=1024, coarse_shift=256,
    fine_width=768, fine_shift=64,
    refine_context=256, threshold=0.50,
    iou_threshold=0.50,  # retained for call compatibility; no NMS in v2
    return_locations=False, verbose=True,
    return_diagnostics=False,
    min_free_gib=8.0,
    max_inference_tokens=None,
    log_candidates=True,
    log_memory=True,
    allow_incomplete=False,
    hierarchy_segmentation=True,
):
    """Two-stage adaptive discovery followed by layout-aware section scoring.

    Default: [(start_token, end_token, probability), ...] sorted by location.
    return_locations=True: [{start_token,end_token,start,end,probability,text,
                             heading,source}, ...].
    return_diagnostics=True: returns (results, diagnostics) with full raw
      coarse/fine scores and hits; no suppression of the initial window scores.

    The final text is source-exact PDF-extracted lines, with running headers
    omitted. Original PDF page/line coordinates are retained. All offsets refer
    to tokenization of the *full* assembled PDF text, including running headers.
    The PDF must contain a usable text layer (OCR external, if needed).

    Reliability controls:
      min_free_gib: guard before each inference (default 8 GiB free).
      max_inference_tokens: optional explicit cap, None means full Phi-4 context.
      log_candidates: print each structural candidate's length and inference result.
      log_memory: include GPU free/allocated/peak in those messages.
      hierarchy_segmentation: split numbered peer indications, preserving children.
      allow_incomplete: False (default) raises ScanIncompleteError if ANY
        window/section was not scored; batch evaluator will not cache a
        misleading partial PDF as completed. True returns partial results,
        with diagnostics['incomplete']=True and skipped_inferences details.
    """
    if not Path(pdf_path).is_file():
        raise FileNotFoundError(pdf_path)
    if not (0 < coarse_shift <= coarse_width and 0 < fine_shift <= fine_width):
        raise ValueError("Window width/shift must be positive; shift <= width")
    if refine_context < 0:
        raise ValueError("refine_context must be >= 0")
    if not (0 <= threshold <= 1 and 0 <= iou_threshold <= 1):
        raise ValueError("Threshold must be in [0,1]")
    if min_free_gib < 0:
        raise ValueError("min_free_gib must be >= 0")
    if max_inference_tokens is not None and max_inference_tokens < 1:
        raise ValueError("max_inference_tokens must be >= 1 or None")

    source_text, pdf_lines = _extract_layout(pdf_path)
    if not source_text.strip():
        raise ValueError("No extractable PDF text: OCR may be required")
    tokens, offsets = _get_offsets(tokenizer, source_text)
    n = len(tokens)
    limit = int(model.config.max_position_embeddings)
    if max(coarse_width, fine_width) > limit:
        raise ValueError("Scan window exceeds model maximum context")

    line_records = _line_tokens(pdf_lines, offsets)
    boundaries = _detect_boundaries(line_records)
    sections = _section_proposals(line_records, boundaries)
    score_cache = {}
    skipped_inferences = []
    inference_lengths = []
    inference_attempts = 0
    successful_inferences = 0
    peak_before = _gpu_memory(model)
    max_attempted_tokens = 0

    def classify(text, *, stage, span_start=None, span_end=None, heading=""):
        nonlocal inference_attempts, successful_inferences, max_attempted_tokens
        if not text.strip():
            return 0.0

        # Keep full text: count tokens, do not truncate, and explicitly record
        # any span that cannot safely be evaluated. Never label it negative.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"Token indices sequence length is longer.*")
            count = len(tokenizer(text, add_special_tokens=False,
                                  truncation=False, verbose=False)["input_ids"])
        inference_attempts += 1
        max_attempted_tokens = max(max_attempted_tokens, count)
        memory_before = _gpu_memory(model)
        event = {"stage": stage, "start_token": span_start,
                 "end_token": span_end, "heading": heading,
                 "tokens": count, "gpu_before": memory_before}
        inference_lengths.append(event)
        if log_candidates and stage == "section":
            msg = (f"[MPRS section] {heading or '(unheaded)'} "
                   f"tokens={count:,} PDF-offset=[{span_start}:{span_end}]")
            if log_memory and memory_before["free_gib"] is not None:
                msg += (f" GPU free={memory_before['free_gib']:.2f} GiB"
                        f" allocated={memory_before['allocated_gib']:.2f} GiB"
                        f" peak={memory_before['peak_gib']:.2f} GiB")
            print(msg, flush=True)

        reason = None
        if count > limit:
            reason = f"context_limit: {count} > {limit}"
        elif max_inference_tokens is not None and count > max_inference_tokens:
            reason = f"configured_guard: {count} > {max_inference_tokens}"
        elif (memory_before["free_gib"] is not None and
              memory_before["free_gib"] < min_free_gib):
            reason = (f"insufficient_free_vram: {memory_before['free_gib']:.2f} "
                      f"GiB < {min_free_gib:.2f} GiB")
        if reason is not None:
            event["status"] = "skipped"
            event["reason"] = reason
            skipped_inferences.append(dict(event))
            if log_candidates:
                print(f"[MPRS SKIP] {stage}: {reason}", flush=True)
            return None

        try:
            embedding = extract_embeddings(
                [text], model, tokenizer, max_length=limit,
                normalize=True, pooling="last_token", append_eos=False,
            ).numpy()
            prob = float(classifier.predict_proba(embedding)[0, 1])
            event["status"] = "scored"
            event["probability"] = prob
            successful_inferences += 1
            if log_candidates and stage == "section":
                after = _gpu_memory(model)
                msg = f"[MPRS section] score={prob:.4f}"
                if log_memory and after["peak_gib"] is not None:
                    msg += f" GPU peak={after['peak_gib']:.2f} GiB free={after['free_gib']:.2f} GiB"
                print(msg, flush=True)
            return prob
        except Exception as exc:
            if not _is_out_of_memory(exc):
                raise
            event["status"] = "skipped"
            event["reason"] = f"gpu_oom: {str(exc)[:700]}"
            skipped_inferences.append(dict(event))
            if log_candidates:
                print(f"[MPRS OOM] {stage}: {count:,} tokens; "
                      f"PDF-offset=[{span_start}:{span_end}]", flush=True)
            # Python references created in extract_embeddings are released by
            # stack unwinding. Clearing cached blocks may help the next call;
            # it cannot reclaim memory held by other live models/tensors.
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return None

    def score_window(start, end):
        key = (start, end)
        if key not in score_cache:
            overlapping = [ln for ln, a, b in line_records
                           if min(end, b) > max(start, a) and not ln.removed_header]
            # Prefer slicing exact text offsets rather than tokenizer.decode.
            # Windows may start/end inside a line; trim at token bounds.
            valid = [(a, b) for a, b in offsets[start:end] if b > a]
            if not valid:
                score_cache[key] = 0.0
            else:
                ca, cb = valid[0][0], valid[-1][1]
                chunks = [source_text[max(ln.start, ca):min(ln.end, cb)]
                          for ln in overlapping
                          if min(ln.end, cb) > max(ln.start, ca)]
                score_cache[key] = classify("\n".join(chunks), stage="window",
                                            span_start=start, span_end=end) if chunks else 0.0
        return score_cache[key]

    # LEVEL 0: exhaustive coarse discovery. Keep EVERY scored window.
    coarse_scores = [(s, e, score_window(s, e)) for s, e in
                     window_positions(0, n, coarse_width, coarse_shift)]
    coarse_hits = [v for v in coarse_scores if v[2] is not None and v[2] >= threshold]
    queued_regions = merge_intervals([
        (max(0, s - refine_context), min(n, e + refine_context))
        for s, e, _ in coarse_hits
    ])

    # LEVEL 1: fine scan of queued regions, without NMS.
    queue = deque(queued_regions)
    fine_scores = []
    seen_fine = set()
    while queue:
        a, b = queue.popleft()
        for s, e in window_positions(a, b, fine_width, fine_shift):
            if (s, e) in seen_fine:
                continue
            seen_fine.add((s, e))
            fine_scores.append((s, e, score_window(s, e)))
    fine_hits = [v for v in fine_scores if v[2] is not None and v[2] >= threshold]
    all_hits = coarse_hits + fine_hits

    # PROPOSE: all explicit requirements sections that overlap a positive
    # discovery window. The *entire* section is used, even if it crosses pages.
    proposals = [s for s in sections if any(
        min(s["end_token"], e) > max(s["start_token"], a)
        for a, e, p in all_hits
    )]
    # FALLBACK: if a detected region lacks a requirements heading, create a
    # line/heading-bounded candidate instead of a raw fixed-size window.
    accounted = [(p["start_token"], p["end_token"]) for p in proposals]
    unaccounted = [(a, b, p) for a, b, p in all_hits if not any(
        min(b, e) > max(a, s) for s, e in accounted)]
    proposals.extend(_fallback_proposals(line_records, boundaries, unaccounted))

    # HIERARCHY: split broad proposed sections at peer clinical indications,
    # without splitting child criteria (A/B/C, i/ii/iii, a/b/c). Importantly,
    # do this AFTER discovery but BEFORE final Phi-4 rescoring. Retain only
    # segments intersecting a positive discovery window, as before.
    pre_hierarchy_count = len(proposals)
    if hierarchy_segmentation:
        subdivided = []
        for entry in proposals:
            subdivided.extend(_hierarchical_subdivide(entry, line_records))
        proposals = [entry for entry in subdivided if any(
            min(entry["end_token"], end) > max(entry["start_token"], start)
            for start, end, _ in all_hits
        )]

    # De-duplicate by exact token interval only; no overlap-based suppression.
    by_span = {}
    for entry in proposals:
        key = (entry["start_token"], entry["end_token"])
        if key not in by_span or entry["source"] == "heading_section":
            by_span[key] = entry

    final_candidates = []
    for (s, e), entry in sorted(by_span.items()):
        cleaned_text = _clean_lines(entry["lines"])
        if not cleaned_text:
            continue
        p = classify(cleaned_text, stage="section", span_start=s,
                     span_end=e, heading=entry["heading"])
        if p is None or p < threshold:
            continue
        candidate = dict(start_token=s, end_token=e, probability=p,
                         text=cleaned_text, heading=entry["heading"],
                         source=entry["source"])
        if return_locations:
            # Coordinates should refer to the source lines included, and not
            # earlier/later PDF running headers inside the token interval.
            included = [x for x in entry["lines"] if not x.removed_header]
            candidate["start"] = (included[0].page, included[0].number)
            candidate["end"] = (included[-1].page, included[-1].number)
        final_candidates.append(candidate)

    diagnostics = {
        "pdf_tokens": n,
        "coarse_scores": coarse_scores,
        "coarse_hits": coarse_hits,
        "refinement_regions": queued_regions,
        "fine_scores": fine_scores,
        "fine_hits": fine_hits,
        "structural_boundaries": boundaries,
        "hierarchy_segmentation": hierarchy_segmentation,
        "pre_hierarchy_proposals": pre_hierarchy_count,
        "post_hierarchy_proposals": len(proposals),
        "proposed_sections": [
            {k: v for k, v in p.items() if k != "lines"} for p in proposals
        ],
        "inference_calls": inference_attempts,
        "successful_inferences": successful_inferences,
        "skipped_inferences": skipped_inferences,
        "inference_lengths": inference_lengths,
        "max_inference_tokens_attempted": max_attempted_tokens,
        "gpu_initial": peak_before,
        "gpu_final": _gpu_memory(model),
        "incomplete": bool(skipped_inferences),
    }
    if verbose:
        print(f"PDF tokens: {n:,}")
        print(f"Coarse: {len(coarse_scores)} windows, {len(coarse_hits)} hits")
        print(f"Refinement regions: {len(queued_regions)}")
        print(f"Fine: {len(fine_scores)} windows, {len(fine_hits)} hits")
        print(f"Strong document boundaries: {len(boundaries)}")
        print(f"Hierarchical proposals: {pre_hierarchy_count} -> {len(proposals)}")
        print(f"Structural candidates rescored: {len(by_span)}")
        print(f"Model inference calls: {diagnostics['inference_calls']}")
        print(f"Returned MPRS candidates: {len(final_candidates)}")
        print(f"Unscored intervals: {len(skipped_inferences)}")
    # Incomplete PDFs must not be persisted as fully scanned by the batch
    # runner. By default raise, so its per-PDF checkpoint is not written and
    # the PDF can be retried after fixing memory (resume=True remains safe).
    if skipped_inferences and not allow_incomplete:
        raise ScanIncompleteError(
            f"PDF scan incomplete: {len(skipped_inferences)} interval(s) "
            "not scored (OOM, free-VRAM guard, or context limit). "
            "No text was truncated. See exception.diagnostics for details.",
            diagnostics,
        )
    result = final_candidates if return_locations else [
        (x["start_token"], x["end_token"], x["probability"])
        for x in final_candidates
    ]
    return (result, diagnostics) if return_diagnostics else result
