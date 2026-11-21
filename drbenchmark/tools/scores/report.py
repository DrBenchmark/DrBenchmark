"""Collect the scores of the runs, list the scores that do not have their runs, and build the table of the benchmark.

One command for what three tools do in turn: `collect-and-average-scores`, `check-number-of-runs`
and `build-excel-table-of-scores`. Its options are the ones of these tools.

    python -m drbenchmark.tools.cli report
    python -m drbenchmark.tools.cli report --nb-run 2 --csv > table.csv

With `--csv`, the standard output only has the table: what the first two tools say is written on
the standard error.
"""

import argparse
import contextlib
import io
import sys

from ...protocol import NB_RUNS
from . import build_excel_table_of_scores, check_number_of_runs, collect_and_average_scores


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nb-run", type=int, required=False, default=NB_RUNS,
                        help=f"Number of runs expected for each task and each model, and averaged in the table (default: {NB_RUNS}).")
    parser.add_argument("--ignore", type=str, nargs='+', default=[], metavar="NAME",
                        help="Hyper-parameters on which the runs of a task may differ: see collect-and-average-scores.")
    parser.add_argument("--csv", action="store_true",
                        help="Print the table in CSV, instead of writing the Excel file.")
    parser.add_argument("--std", action="store_true",
                        help="With --csv, write the standard deviation of the runs in a column after the average of each model.")
    return parser.parse_args()


def run(tool, *options):
    """Run a tool with options, as when its command is typed."""
    command = sys.argv
    sys.argv = [command[0], *options]
    try:
        tool.main()
    finally:
        sys.argv = command


def main():
    args = arguments()
    # What is said before the table: not on the standard output when the table is printed there
    said = sys.stderr if args.csv else sys.stdout

    with contextlib.redirect_stdout(said):
        print("== The scores of the runs")
        run(collect_and_average_scores, *(["--ignore", *args.ignore] if args.ignore else []))

        print(f"\n== The scores that do not come from {args.nb_run} runs")
        listed = io.StringIO()
        with contextlib.redirect_stdout(listed):
            run(check_number_of_runs, "--nb-run", str(args.nb_run))
        print(listed.getvalue().rstrip("\n") or f"Every score comes from {args.nb_run} runs.")

        print("\n== The table of the benchmark")
    run(build_excel_table_of_scores, "--nb-run", str(args.nb_run), *(["--csv"] if args.csv else []), *(["--std"] if args.std else []))


if __name__ == '__main__':
    main()
