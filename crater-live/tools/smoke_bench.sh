#!/usr/bin/env bash
# smoke_bench.sh: ONE smoke + micro-benchmark for the rented GPU box. NOT RUN by its author. Needs the author's explicit go (--go).
#   bash smoke_bench.sh --dry-run                      # list stages, commands, expected minutes and USD; touches nothing
#   bash smoke_bench.sh --phase local --go             # L0: CPU tests (free)
#   bash smoke_bench.sh --phase rented --go [--max-usd 25] [--max-minutes 180] [--machine-gpus 2]
#   touch ~/smoke-bench/STOP                           # stop cleanly between polls (stage is terminated, rerun resumes at the stage)
#   python3 rescale_launch_sheet.py --smoke-root ~/smoke-bench      # afterwards: crater_launch_sheet_measured.md/.html
# Resumable by stage (PASS stages are skipped; --redo S3). Full options: python3 smoke_bench.py --help
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$HERE/smoke_bench.py" "$@"
