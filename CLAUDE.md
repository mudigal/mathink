# Project Instructions

## Git & GitHub
- Never add "Co-Authored-By" lines to commit messages.
- Never add Claude attribution to PR descriptions or merge commits.
- Update README.md with each commit when the changes warrant it.

## Results management
- `results/` is git-ignored by default.
- Only commit official runs (the ones cited in the README baseline tables).
- For official runs, commit all three files (predictions.jsonl, summary.json, table.md) using `git add -f`.
- Never commit debug runs (--limit 20, smoke tests) or superseded runs.
- Link each README table row to its run folder so reviewers can trace numbers to predictions.

## Writing Style
- Everything written must be crisp, clear, and to the point — no filler, no jargon walls, no over-explanation.
- This applies to: commit messages, PR descriptions, code comments, README, and any other docs.
