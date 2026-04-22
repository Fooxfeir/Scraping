#!/usr/bin/env python3
"""Build a combined PDF for selected ICRA 2025 sessions using arXiv PDFs."""

from __future__ import annotations

import argparse
import csv
import io
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable

from pypdf import PdfWriter


CSV_URL = (
    "https://raw.githubusercontent.com/DoongLi/ICRA2025-Paper-List/main/"
    "ICRA2025_Paper_List_with_Abstract.csv"
)

DEFAULT_OUTPUT_DIR = Path("output")
DEFAULT_DOWNLOADS_DIR = DEFAULT_OUTPUT_DIR / "downloads"
DEFAULT_MERGED_PDF = DEFAULT_OUTPUT_DIR / "icra2025_selected_sessions_arxiv_only.pdf"
DEFAULT_MATCHES_CSV = DEFAULT_OUTPUT_DIR / "matched_papers.csv"
DEFAULT_MISSING_CSV = DEFAULT_OUTPUT_DIR / "missing_papers.csv"

DEFAULT_SESSION_REQUESTS = [
    "Learning for Manipulation",
    "Manipulation",
    "Transfer Learning",
    "Bimanual Manipulation",
    "Deformable Object Manipulation",
]

SESSION_ALIASES: dict[str, tuple[str, ...]] = {
    "Learning for Manipulation": ("Learning for Manipulation",),
    "Manipulation": ("Manipulation 1", "Manipulation 2", "Manipulation 3", "Manipulation 4"),
    "Transfer Learning": ("Transfer and Continual Learning",),
    "Bimanual Manipulation": ("Bimanual Manipulation 1", "Bimanual Manipulation 2"),
    "Deformable Object Manipulation": ("Deformable Object Manipulation",),
}

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
USER_AGENT = "ICRA2025SessionPDFBuilder/1.0 (arXiv scraper for research use)"


@dataclass
class Paper:
    requested_session: str
    csv_session: str
    title: str
    authors: str


@dataclass
class ArxivMatch:
    paper: Paper
    matched_title: str
    pdf_url: str
    pdf_path: Path
    score: float


@dataclass
class MissingPaper:
    paper: Paper
    reason: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download ICRA 2025 papers from selected sessions, search arXiv for PDFs, "
            "and merge the matches into one PDF."
        )
    )
    parser.add_argument(
        "--session",
        action="append",
        dest="sessions",
        help="Requested session family. Repeat to override the default list.",
    )
    parser.add_argument(
        "--downloads-dir",
        type=Path,
        default=DEFAULT_DOWNLOADS_DIR,
        help=f"Where to store the downloaded PDF files. Default: {DEFAULT_DOWNLOADS_DIR}",
    )
    parser.add_argument(
        "--output-pdf",
        type=Path,
        default=DEFAULT_MERGED_PDF,
        help=f"Where to write the merged PDF. Default: {DEFAULT_MERGED_PDF}",
    )
    parser.add_argument(
        "--matches-csv",
        type=Path,
        default=DEFAULT_MATCHES_CSV,
        help=f"Where to write the matched-paper manifest. Default: {DEFAULT_MATCHES_CSV}",
    )
    parser.add_argument(
        "--missing-csv",
        type=Path,
        default=DEFAULT_MISSING_CSV,
        help=f"Where to write the unmatched-paper report. Default: {DEFAULT_MISSING_CSV}",
    )
    parser.add_argument(
        "--per-paper-delay",
        type=float,
        default=4.0,
        help="Delay in seconds between paper searches. Default: 4.0",
    )
    parser.add_argument(
        "--max-arxiv-results",
        type=int,
        default=8,
        help="How many arXiv search results to inspect per paper. Default: 8",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.86,
        help="Minimum normalized title similarity to accept an arXiv match. Default: 0.86",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=60.0,
        help="Timeout in seconds for individual HTTP requests. Default: 60",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="How many times to retry transient HTTP failures. Default: 5",
    )
    parser.add_argument(
        "--retry-backoff",
        type=float,
        default=8.0,
        help="Base backoff in seconds after rate limiting or transient failures. Default: 8.0",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Search arXiv and write reports, but do not download or merge PDFs.",
    )
    parser.add_argument(
        "--list-sessions",
        action="store_true",
        help="Print the supported session aliases and exit.",
    )
    return parser.parse_args()


def normalize_title(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def slugify(text: str) -> str:
    normalized = normalize_title(text)
    return normalized.replace(" ", "_")[:120] or "paper"


def sequence_score(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize_title(a), normalize_title(b)).ratio()


def token_overlap_score(a: str, b: str) -> float:
    a_tokens = set(normalize_title(a).split())
    b_tokens = set(normalize_title(b).split())
    if not a_tokens or not b_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / len(a_tokens | b_tokens)


def combined_score(a: str, b: str) -> float:
    seq = sequence_score(a, b)
    overlap = token_overlap_score(a, b)
    return 0.7 * seq + 0.3 * overlap


def compute_retry_delay(exc: Exception, attempt: int, retry_backoff: float) -> float:
    if isinstance(exc, urllib.error.HTTPError):
        retry_after = exc.headers.get("Retry-After")
        if retry_after:
            try:
                return max(float(retry_after), retry_backoff)
            except ValueError:
                pass
    return retry_backoff * (2 ** (attempt - 1))


def fetch_bytes(url: str, timeout: float, max_retries: int, retry_backoff: float) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    attempt = 0
    while True:
        attempt += 1
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            retriable = exc.code == 429 or 500 <= exc.code < 600
            if attempt > max_retries or not retriable:
                raise
            delay = compute_retry_delay(exc, attempt, retry_backoff)
            print(
                f"    HTTP {exc.code} for {url}. Retrying in {delay:.1f}s "
                f"({attempt}/{max_retries})...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
        except urllib.error.URLError as exc:
            if attempt > max_retries:
                raise
            delay = compute_retry_delay(exc, attempt, retry_backoff)
            print(
                f"    Network error for {url}: {exc}. Retrying in {delay:.1f}s "
                f"({attempt}/{max_retries})...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)


def fetch_text(url: str, timeout: float, max_retries: int, retry_backoff: float) -> str:
    return fetch_bytes(url, timeout=timeout, max_retries=max_retries, retry_backoff=retry_backoff).decode(
        "utf-8", "replace"
    )


def fetch_csv_rows(timeout: float, max_retries: int, retry_backoff: float) -> list[dict[str, str]]:
    text = fetch_text(CSV_URL, timeout=timeout, max_retries=max_retries, retry_backoff=retry_backoff)
    reader = csv.DictReader(io.StringIO(text))
    return list(reader)


def resolve_requested_sessions(requested_sessions: Iterable[str]) -> dict[str, tuple[str, ...]]:
    resolved: dict[str, tuple[str, ...]] = {}
    for requested in requested_sessions:
        if requested in SESSION_ALIASES:
            resolved[requested] = SESSION_ALIASES[requested]
        else:
            resolved[requested] = (requested,)
    return resolved


def select_papers(rows: list[dict[str, str]], requested_sessions: Iterable[str]) -> list[Paper]:
    resolved = resolve_requested_sessions(requested_sessions)
    selected: list[Paper] = []

    for requested_session, csv_sessions in resolved.items():
        for row in rows:
            session = (row.get("Session") or "").strip()
            title = (row.get("Paper Title") or "").strip()
            authors = (row.get("Author List") or "").strip()
            if not title:
                continue
            if session in csv_sessions:
                selected.append(
                    Paper(
                        requested_session=requested_session,
                        csv_session=session,
                        title=title,
                        authors=authors,
                    )
                )
    return selected


def build_arxiv_query(title: str) -> str:
    normalized = normalize_title(title)
    words = normalized.split()[:14]
    joined = " ".join(words)
    return f'ti:"{joined}" OR all:"{joined}"'


def search_arxiv(
    title: str,
    max_results: int,
    timeout: float,
    max_retries: int,
    retry_backoff: float,
) -> list[tuple[str, str]]:
    query = build_arxiv_query(title)
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)
    xml_text = fetch_text(url, timeout=timeout, max_retries=max_retries, retry_backoff=retry_backoff)
    root = ET.fromstring(xml_text)
    results: list[tuple[str, str]] = []

    for entry in root.findall("atom:entry", ATOM_NS):
        entry_title = (entry.findtext("atom:title", default="", namespaces=ATOM_NS) or "").strip()
        pdf_url = ""
        for link in entry.findall("atom:link", ATOM_NS):
            if link.attrib.get("title") == "pdf":
                pdf_url = link.attrib.get("href", "").strip()
                break
        if not pdf_url:
            entry_id = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
            if entry_id:
                pdf_url = entry_id.replace("/abs/", "/pdf/") + ".pdf"
        if entry_title and pdf_url:
            results.append((entry_title, pdf_url))
    return results


def best_arxiv_match(
    paper: Paper,
    max_results: int,
    min_score: float,
    timeout: float,
    max_retries: int,
    retry_backoff: float,
) -> tuple[str, str, float] | None:
    best: tuple[str, str, float] | None = None

    for candidate_title, candidate_pdf_url in search_arxiv(
        paper.title,
        max_results=max_results,
        timeout=timeout,
        max_retries=max_retries,
        retry_backoff=retry_backoff,
    ):
        score = combined_score(paper.title, candidate_title)
        if best is None or score > best[2]:
            best = (candidate_title, candidate_pdf_url, score)

    if best is None or best[2] < min_score:
        return None
    return best


def download_file(url: str, destination: Path, timeout: float, max_retries: int, retry_backoff: float) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = fetch_bytes(url, timeout=timeout, max_retries=max_retries, retry_backoff=retry_backoff)
    destination.write_bytes(data)


def process_papers(
    papers: list[Paper],
    downloads_dir: Path,
    max_results: int,
    min_score: float,
    per_paper_delay: float,
    timeout: float,
    max_retries: int,
    retry_backoff: float,
    download_pdfs: bool,
) -> tuple[list[ArxivMatch], list[MissingPaper]]:
    matches: list[ArxivMatch] = []
    missing: list[MissingPaper] = []

    for index, paper in enumerate(papers, start=1):
        print(f"[{index}/{len(papers)}] Searching arXiv for: {paper.title}", flush=True)
        try:
            matched = best_arxiv_match(
                paper,
                max_results=max_results,
                min_score=min_score,
                timeout=timeout,
                max_retries=max_retries,
                retry_backoff=retry_backoff,
            )
            if matched is None:
                reason = "No confident arXiv match found"
                print(f"    {reason}.", flush=True)
                missing.append(MissingPaper(paper=paper, reason=reason))
            else:
                matched_title, pdf_url, score = matched
                pdf_name = f"{index:03d}_{slugify(paper.title)}.pdf"
                pdf_path = downloads_dir / pdf_name
                if download_pdfs:
                    download_file(
                        pdf_url,
                        pdf_path,
                        timeout=timeout,
                        max_retries=max_retries,
                        retry_backoff=retry_backoff,
                    )
                    print(f"    Downloaded: {matched_title} (score={score:.3f})", flush=True)
                else:
                    print(f"    Match found: {matched_title} (score={score:.3f})", flush=True)
                matches.append(
                    ArxivMatch(
                        paper=paper,
                        matched_title=matched_title,
                        pdf_url=pdf_url,
                        pdf_path=pdf_path,
                        score=score,
                    )
                )
        except Exception as exc:  # noqa: BLE001
            reason = str(exc)
            print(f"    Failed: {reason}", flush=True)
            missing.append(MissingPaper(paper=paper, reason=reason))

        if index != len(papers) and per_paper_delay > 0:
            time.sleep(per_paper_delay)

    return matches, missing


def merge_pdfs(matches: list[ArxivMatch], output_pdf: Path) -> None:
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()

    for match in matches:
        writer.append(str(match.pdf_path))

    with output_pdf.open("wb") as handle:
        writer.write(handle)


def write_matches_csv(matches: list[ArxivMatch], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "requested_session",
                "csv_session",
                "paper_title",
                "matched_arxiv_title",
                "score",
                "pdf_url",
                "pdf_path",
            ]
        )
        for match in matches:
            writer.writerow(
                [
                    match.paper.requested_session,
                    match.paper.csv_session,
                    match.paper.title,
                    match.matched_title,
                    f"{match.score:.4f}",
                    match.pdf_url,
                    str(match.pdf_path),
                ]
            )


def write_missing_csv(missing: list[MissingPaper], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["requested_session", "csv_session", "paper_title", "authors", "reason"])
        for item in missing:
            writer.writerow(
                [
                    item.paper.requested_session,
                    item.paper.csv_session,
                    item.paper.title,
                    item.paper.authors,
                    item.reason,
                ]
            )


def print_supported_sessions() -> None:
    print("Supported session aliases:")
    for requested, csv_sessions in SESSION_ALIASES.items():
        joined = ", ".join(csv_sessions)
        print(f"- {requested}: {joined}")


def print_preflight_summary(matches: list[ArxivMatch], missing: list[MissingPaper]) -> None:
    print()
    print(f"Matched papers: {len(matches)}")
    print(f"Missing papers: {len(missing)}")
    if matches:
        low_mb = len(matches) * 2.0
        likely_mb = len(matches) * 3.2
        high_mb = len(matches) * 5.0
        print("Estimated merged PDF size:")
        print(f"- Low: {low_mb:.0f} MB")
        print(f"- Likely: {likely_mb:.0f} MB")
        print(f"- High: {high_mb:.0f} MB")


def main() -> int:
    args = parse_args()
    if args.list_sessions:
        print_supported_sessions()
        return 0

    requested_sessions = args.sessions or DEFAULT_SESSION_REQUESTS
    print("Fetching ICRA 2025 paper list...", flush=True)
    rows = fetch_csv_rows(
        timeout=args.request_timeout,
        max_retries=args.max_retries,
        retry_backoff=args.retry_backoff,
    )
    papers = select_papers(rows, requested_sessions)

    if not papers:
        print("No papers found for the requested sessions.", file=sys.stderr)
        return 1

    print(f"Selected {len(papers)} papers from the CSV.", flush=True)
    matches, missing = process_papers(
        papers=papers,
        downloads_dir=args.downloads_dir,
        max_results=args.max_arxiv_results,
        min_score=args.min_score,
        per_paper_delay=args.per_paper_delay,
        timeout=args.request_timeout,
        max_retries=args.max_retries,
        retry_backoff=args.retry_backoff,
        download_pdfs=not args.preflight,
    )

    write_matches_csv(matches, args.matches_csv)
    write_missing_csv(missing, args.missing_csv)

    if args.preflight:
        print_preflight_summary(matches, missing)
        print(f"Match report: {args.matches_csv}")
        print(f"Missing report: {args.missing_csv}")
        return 0

    if not matches:
        print("No PDFs were downloaded, so no merged PDF was created.", file=sys.stderr)
        return 2

    merge_pdfs(matches, args.output_pdf)
    print()
    print(f"Merged PDF: {args.output_pdf}")
    print(f"Matched papers: {len(matches)}")
    print(f"Missing papers: {len(missing)}")
    print(f"Match report: {args.matches_csv}")
    print(f"Missing report: {args.missing_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
