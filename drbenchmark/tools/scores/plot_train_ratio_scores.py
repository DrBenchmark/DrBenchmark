"""Draw the score of the models on each task, for the proportions of the training set they were trained on.

The scores are read in `reports/results.json`, which `collect_and_average_scores.py` writes, and
averaged over the runs. One figure per task is written in `reports/train_ratio/`, with one
line per model of `models.yaml`, under its short name. The proportions are 0.25, 0.5, 0.75 and 1.0.
The score of a figure is the main score of its task: the first one of the table of the benchmark
for its kind, or the one that a file gives to the task (`main_metric`).

With more models than a figure has colours, two lines of one colour have two styles, and the
legend is written next to the figure.
"""

import os
import sys
import json
import argparse

import matplotlib.pyplot as plt

from ... import paths
from ...metrics import registry
from ...model.store import short_names
from .collect_and_average_scores import main_metrics, score_to_collect

# The directory of the figures, in `reports/`
DIRECTORY = "train_ratio"

# The style of the line of a model, by its short name
mapping_line = {
    "CamemBERTa": "-",
    "CamemBERT": "--",
    "CamemBERT-BIO": "-.",
    "DrBERT-FS": ":",
    "DrBERT-CP": "-.",
    "PubMedBERT": "-",
    "FlauBERT": "--",
    "XLM-RoBERTa": "-",
}


# The styles of a line, for a model that has none above
STYLES = ["-", "--", "-.", ":"]
# A figure has room for the names of this number of models: with more of them, the legend is next to it
MODELS_OF_A_LEGEND = 10


def styles_of(names, colours):
    """The style of the line of each model of a figure, in the order of the lines: {name: style}.

    matplotlib gives its colours to the lines in turn, and starts again after the last one: with
    more models than `colours`, two lines have the same colour, and only their styles tell them
    apart. A model of the paper keeps the style that it has above. Another one gets the first
    style that no line of its colour has: a solid line, unless the figure has many models.
    """
    names = list(names)
    taken = {}
    for index, name in enumerate(names):
        if name in mapping_line:
            taken.setdefault(index % colours, set()).add(mapping_line[name])
    styles = {}
    for index, name in enumerate(names):
        if name in mapping_line:
            styles[name] = mapping_line[name]
            continue
        used = taken.setdefault(index % colours, set())
        styles[name] = next((style for style in STYLES if style not in used), STYLES[0])
        used.add(styles[name])
    return styles


def score_of_the_figure(task, chosen=None):
    """The score that the figure of a task draws: the main score that a file gives to the task, or the first one of the table of the benchmark for its kind.

    The F1 of the entities, the weighted F1, the Hamming score, the accuracy of the questions that
    have one right answer or the EDRM. A task whose name does not say its kind is drawn as a
    classification, as it always was.
    """
    scores = registry.main_scores_of(task, chosen)
    return scores[0] if scores else registry.CLASSIFICATION.table[0]


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=str, required=False, default=os.path.join(paths.REPORTS_DIR, "results.json"),
                        help="Path to the scores of the runs (default: reports/results.json).")
    return parser.parse_args()


def main():
    args = arguments()

    with open(args.results) as f:
        results = json.load(f)
    drawn = short_names()

    avg_results = {}

    for model in results:

        # print(model)

        if model not in avg_results:
            avg_results[model] = {}

        for task in results[model]:

            if task not in avg_results[model]:
                avg_results[model][task] = {}

            # print(task)

            for metric in results[model][task].keys():

                avg = sum(results[model][task][metric]) / len(results[model][task][metric])
                # print(">> ", metric , "-", avg)

                if metric not in avg_results[model][task]:
                    avg_results[model][task][metric] = -1

                avg_results[model][task][metric] = avg

    bottom = [0.25, 0.50, 0.75, 1.0]
    # bottom = [0.0, 0.25, 0.50, 0.75, 1.0]

    scores_of_tasks = {}
    # The score that the figure of each task draws, by the key of the task
    of_the_figures = {}

    for model in avg_results:

        for taskf in avg_results[model]:

            corpus, task, train_ratio = taskf.split("|")
            idx_ratio = bottom.index(float(train_ratio))

            key = f"{corpus}|{task}"

            if key not in scores_of_tasks:
                scores_of_tasks[key] = {}

            if model not in scores_of_tasks[key]:
                scores_of_tasks[key][model] = [0.0] * len(bottom)
                # scores_of_tasks[key][model] = [0.0] * len(bottom)

            if key not in of_the_figures:
                given = main_metrics([f"{corpus}-{task}"])
                of_the_figures[key] = score_of_the_figure(f"{corpus}-{task}", given.get(f"{corpus}-{task}"))
                # A score that was collected under another name, or not at all, before it was the one of the task
                to_collect, why = score_to_collect(f"{corpus}-{task}", given)
                if to_collect is not None and to_collect not in avg_results[model][taskf]:
                    sys.exit(f"{args.results} has no {to_collect} for {corpus}-{task}, {why}: "
                             "`python -m drbenchmark.tools.cli collect-and-average-scores` collects it.")
            scores_of_tasks[key][model][idx_ratio] = float(f"{round(avg_results[model][taskf][of_the_figures[key]] * 100, 2)}")

    os.makedirs(os.path.join(paths.REPORTS_DIR, DIRECTORY), exist_ok=True)

    for key in scores_of_tasks:

        corpus, task = key.split("|")

        min_val = 100
        max_val = 0

        # The models that are drawn are the ones of models.yaml, under their short names
        models = [model for model in scores_of_tasks[key] if model in drawn]
        styles = styles_of([drawn[model] for model in models], len(plt.rcParams["axes.prop_cycle"]))

        for model in models:
            values = [float(v) for v in scores_of_tasks[key][model]]
            model_name = drawn[model]
            model_linestyle = styles[model_name]

            if min(values) < min_val:
                min_val = min(values)

            if max(values) > max_val:
                max_val = max(values)

            plt.plot(bottom, values, label=model_name, linestyle=model_linestyle)

        next_to_the_figure = len(models) > MODELS_OF_A_LEGEND
        if next_to_the_figure:
            # The names of many models would hide the lines: they are written next to the figure
            plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), prop={'size': 9}, ncol=1 + (len(models) - 1) // 20)
        else:
            plt.legend(loc="lower right", prop={'size': 15})

        if max_val + 5 > 100:
            max_val = 100
        else:
            max_val = max_val + 5

        plt.ylim(min_val - 5, max_val)
        plt.xticks(bottom, [0.25, 0.50, 0.75, 1.0])

        if not next_to_the_figure:
            # With its legend next to it, the figure would shrink to leave it its place: the file that is saved has both
            plt.tight_layout()

        output_name = os.path.join(paths.REPORTS_DIR, DIRECTORY, f"{corpus}@{task}.pdf")
        print(output_name)
        plt.savefig(output_name, bbox_inches='tight', pad_inches=0)
        plt.clf()


if __name__ == '__main__':
    main()
