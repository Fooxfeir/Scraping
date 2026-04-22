# ICRA 2025 Session PDF Builder

This script downloads the paper list from the public `DoongLi/ICRA2025-Paper-List` repository, filters it to the requested session families, searches arXiv for matching PDFs, and merges the PDFs it finds into a single file.

## Default session families

- `Learning for Manipulation`
- `Manipulation` -> maps to `Manipulation 1-4`
- `Transfer Learning` -> maps to `Transfer and Continual Learning`
- `Bimanual Manipulation` -> maps to `Bimanual Manipulation 1-2`
- `Deformable Object Manipulation`

## Setup

```bash
python3 -m pip install -r requirements.txt
```

## Run

```bash
python3 icra_session_pdf_builder.py
```

Outputs are written under `output/`:

- `output/icra2025_selected_sessions_arxiv_only.pdf`
- `output/matched_papers.csv`
- `output/missing_papers.csv`

## Useful options

List the supported session aliases:

```bash
python3 icra_session_pdf_builder.py --list-sessions
```

Override the session list:

```bash
python3 icra_session_pdf_builder.py \
  --session "Learning for Manipulation" \
  --session "Manipulation" \
  --session "Transfer Learning"
```

Tune matching sensitivity:

```bash
python3 icra_session_pdf_builder.py --min-score 0.9 --max-arxiv-results 12
```

## Notes

- The script only searches arXiv, so papers that are not on arXiv will appear in `output/missing_papers.csv`.
- Matching is title-based and conservative on purpose to reduce false positives.
