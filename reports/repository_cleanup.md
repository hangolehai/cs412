# Cleanup verification record

Audit date: 2026-11-30. Cleanup branch: `cleanup/final-submission`, based on `analysis` at `dcfa5c1`.

## Branch and ownership audit

The working tree and index were clean before changes. Live remote heads matched local refs: main `4bd3a4b`, validation `8206c9f`, analysis `dcfa5c1`. Main contains only the preliminary experiment. Analysis already descends from validation: six validation commits plus six analysis commits are absent from main and included in this cleanup branch. No merge conflict or integration merge was necessary.

Existing authors are `AlgoriThai07` (validation/integration) and `hangolehai` (preliminary/analysis). No Han-authored commit or final report/slides was found among the available branches. Team contributions in README distinguish the user-reported writing contribution from deliverables available in Git. No history, author identity, branch or remote was rewritten or deleted.

## Retention and redundancy decisions

- Preserve `airbnb_experiment/`, `analysis/`, `tests/`, both notebooks, all saved results, figures, methodology and contribution notes. They support submission, reproducibility or historical interpretation. No source interfaces or paths moved.
- SHA-256 identified `results/filtering_log.csv` and `results/final_experiment/filtering_log.csv` as identical. The preliminary notebook owns the first path; the runner/verifier and final notebook use the second. Neither supersedes the other; deletion could break a workflow. Both retained.
- `reports/.gitkeep` and `results/.gitkeep` are identical empty placeholders. No runtime content or authoritative research data; redundant in populated directories but retained to avoid unnecessary changes. No reproducibility impact.
- No ZIP archives, tracked checkpoints, tracked caches, tracked environments, tracked logs or tracked temporary scripts were found. No uncertain figures were deleted: preliminary and analysis figures have distinct purposes.
- Local `.venv/`, `.venv-experiment/`, Python/test caches and the 26,937,026-byte raw CSV are not submission artifacts. They were left intact. Ignore rules now cover `.venv-*/`, `.pytest_cache/`, `.env.*` and logs, in addition to existing caches/checkpoints/data exclusions.
- Largest tracked file before cleanup was the preliminary notebook, 720,937 bytes. No oversized tracked artifact justified removal.
- `README_reproducibility.md` keeps its path for existing references but now contains only artifact/provenance notes. Repeated setup instructions and obsolete pending-analysis statements were consolidated into the main README.

No files were moved or deleted. Added deliverable-status notes identify missing files without pretending to supply them.

## Validation

- Full suite: `python -m pytest tests -q` — **13 passed** (28.99 seconds).
- `python -m airbnb_experiment --stage verify` — passed; recomputed MAE 77.31576556135593, RMSE 131.62172773890998, R² 0.6264175152842215 (within existing serialization tolerance).
- `python -m airbnb_experiment --stage compare` — passed; generated comparison files remained byte-identical.
- Final notebook: all **24 cells** executed, zero error outputs; no fitting/tuning. All six figures visually inspected. Added saved audit and robustness displays.
- SHA-256 before/after: all **78 protected files** (77 files under results plus the original preliminary notebook) unchanged.
- Source imports, analysis input paths, 7,373 cleaned rows, feature sizes 10/14/18/22, installed dependency pins, and documentation relative file links checked successfully. Existing verifier checked the unchanged 5,898/1,475 split and saved folds/CV/selection.
- `git diff --check` passed. No source code or original experiment environment snapshot changed.

Full training, analysis refits and a fresh package installation were not run. Validation used the existing Python 3.12.13 Windows environment. Jupyter UI installation is optional and was not tested; notebook execution used nbclient and the installed kernel. Windows kernel startup emitted a selector-thread fallback warning but execution succeeded.

## Outstanding delivery

The final report, standalone literature review and slides are absent from the audited branches. See [report status](submission_status.md) and [presentation status](../presentation/STATUS.md). Supply these with genuine author history, update README links and check the deliverables before submission. Main and all remote branches remain unchanged; merging/publishing requires explicit approval.
