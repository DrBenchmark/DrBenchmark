"""Run a tool of the benchmark.

    python -m drbenchmark.tools.cli
    python -m drbenchmark.tools.cli report
    python -m drbenchmark.tools.cli show-prediction-errors --help

Without a tool, the tools are listed. What follows the name of a tool is given to it.
"""

import importlib
import sys

from .. import dependencies

# The name of each tool for the command, and its module in `drbenchmark.tools`
TOOLS = {
    "report": "scores.report",
    "collect-and-average-scores": "scores.collect_and_average_scores",
    "check-number-of-runs": "scores.check_number_of_runs",
    "build-excel-table-of-scores": "scores.build_excel_table_of_scores",
    "build-latex-table-of-scores": "scores.build_latex_table_of_scores",
    "plot-train-ratio-scores": "scores.plot_train_ratio_scores",
    "estimate-confidence-intervals": "scores.estimate_confidence_intervals",
    "show-prediction-errors": "runs.show_prediction_errors",
    "migrate-layout": "runs.migrate_layout",
    "probe-biases-with-mask-filling": "analysis.probe_biases_with_mask_filling",
    "measure-vocabulary-overlap": "analysis.measure_vocabulary_overlap",
    "count-subwords-per-word": "analysis.count_subwords_per_word",
    "tokenize-biomedical-terms": "analysis.tokenize_biomedical_terms",
    "count-classes-of-datasets": "analysis.count_classes_of_datasets",
}
# The earlier name of a tool that was renamed, {earlier name: name}: the tool is still run under it, and a line says its name of today
EARLIER_NAMES = {"plot-few-shot-scores": "plot-train-ratio-scores"}


def module_of(name):
    """The module of a tool. It is only imported when it is asked for: some tools load heavy libraries."""
    return importlib.import_module(f"drbenchmark.tools.{TOOLS[name]}")


def usage():
    """The tools, by family, with the first line of what each of them says of itself."""
    lines = ["usage: python -m drbenchmark.tools.cli TOOL [options of the tool]", "", "Each tool describes itself and its options with --help."]
    family = None
    for name, module in TOOLS.items():
        if module.split(".")[0] != family:
            family = module.split(".")[0]
            lines += ["", f"{family}:"]
        lines.append(f"  {name}")
    return "\n".join(lines)


@dependencies.said
def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(usage())
        return
    name, options = argv[0], argv[1:]
    if name in EARLIER_NAMES:
        print(f"`{name}` is now named `{EARLIER_NAMES[name]}`: it is still run under its earlier name.", file=sys.stderr)
        name = EARLIER_NAMES[name]
    if name not in TOOLS:
        sys.exit(f"{name} is not a tool.\n\n{usage()}")
    # The tool reads its options on the command line, and names itself in its messages
    sys.argv = [f"python -m drbenchmark.tools.cli {name}", *options]
    module_of(name).main()


if __name__ == '__main__':
    main()
