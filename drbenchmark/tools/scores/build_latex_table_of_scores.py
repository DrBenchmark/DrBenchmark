"""Print the LaTeX table of the scores of the models on every task.

The scores are the averages over the runs, read in `reports/overall_averaged_metrics.json`,
which `collect-and-average-scores` writes: the ones of the runs on the whole training set.

- One column per model that has scores: the models of `--models`, or else the ones of
  `models.yaml`, in their order. The runs of a decoder are gathered by what they did with it:
  one column for each, `model [zero_shot]`.
- One row per task that has a score for one of these models. The tasks of a dataset follow each
  other, in the order of the table of the benchmark (`build-excel-table-of-scores`), then the
  tasks that this table does not have. A task in another language than the one of its corpus, `e3c-ner_clinical@en`,
  is after the task of the table of the tasks, with its language: `NER Clinical (en)`.
- The scores of a row are the main scores of its task: the ones that the table of the benchmark
  shows for its kind of task (`drbenchmark.metrics.registry`), or the one that a file gives to the
  task (`main_metric`, in its YAML file or in `config.yaml`), which `collect-and-average-scores`
  collected. They are out of 100 with two decimals, and the scores of a similarity stay between 0
  and 1, as in the paper. A row whose score is not the one that the caption says for its kind
  names it after its task.
- In a row, the best score is in bold and the second one is underlined, when several models
  have a score: they are compared as they are written.

With `--std`, each score is followed by the standard deviation of the runs.

The table is all that is printed: what is said about it is written on the standard error. It
needs the package `multirow`.
"""

import os
import sys
import json
import argparse
import itertools

from ...metrics import registry
from ...model.store import ModelsFileError, model_of_short_name, models_to_evaluate, short_name
from ...task.registry import IN, by_language
from ... import paths
from .build_excel_table_of_scores import dataset2pretty, order, pretty_task
from .collect_and_average_scores import main_metrics, of_an_evaluation, of_another_optimizer, score_to_collect


# The characters that LaTeX reads as commands, and what writes them in a text
SPECIAL = {
    "\\": "\\textbackslash{}", "&": "\\&", "%": "\\%", "$": "\\$", "#": "\\#", "_": "\\_", "{": "\\{", "}": "\\}",
    "~": "\\textasciitilde{}", "^": "\\textasciicircum{}",
}

# What a model has in the row of a task that it has no score for
MISSING = "-"

# The scores that are written as they are, between 0 and 1: the other ones are out of 100
BETWEEN_0_AND_1 = registry.SIMILARITY.table

# The table of the benchmark names `mcls` the classification of a dataset whose examples have several labels
SEVERAL_LABELS = "mcls"

# The kinds of tasks, as the caption names their tasks, and the scores, as the table names them. The questions are two kinds
# by their scores, which the table names as its rows do: the ones of one's own are counted with the ones that have several
# right answers, as they are scored
IN_THE_CAPTION = (
    (registry.TOKEN_CLASSIFICATION, "POS and NER"),
    (registry.CLASSIFICATION, "CLS"),
    (registry.MULTIPLE_CHOICE, "MCQA, several answers"),
    (registry.ONE_RIGHT_ANSWER, "MCQA, one answer"),
    (registry.SIMILARITY, "STS"),
)
IN_WORDS = {
    "overall_f1": "F1", "overall_accuracy": "accuracy", "overall_precision": "precision", "overall_recall": "recall",
    "macro_f1": "macro F1", "weighted_f1": "weighted F1", "accuracy": "accuracy",
    "hamming_score": "Hamming score", "exact_match": "exact match ratio",
    "edrm": "EDRM", "spearman_correlation_coef": "Spearman correlation",
}


class TableError(Exception):
    """The table cannot be built: the message says why."""


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=str, nargs='+', required=False, default=None,
                        help="Models of the table, in the order of its columns: short names of models.yaml or names of the HuggingFace Hub, "
                             "\"model [method]\" for one of the columns of a decoder, and \"model [muon]\" for the runs that another optimizer than AdamW trained "
                             "(default: the models of models.yaml that have scores).")
    parser.add_argument("--results", type=str, required=False, default=os.path.join(paths.REPORTS_DIR, "overall_averaged_metrics.json"),
                        help="Path to the averaged scores (default: reports/overall_averaged_metrics.json).")
    parser.add_argument("--std", type=str, nargs='?', required=False, default=None, metavar="PATH",
                        const=os.path.join(paths.REPORTS_DIR, "overall_std_metrics.json"),
                        help="Write the standard deviation of the runs after each score. It is read in PATH "
                             "(default: reports/overall_std_metrics.json).")
    return parser.parse_args()


def escaped(text):
    """A text as LaTeX writes it: the characters that it reads as commands are written for what they are."""
    return "".join(SPECIAL.get(character, character) for character in text)


def shown(path):
    """A path as a message writes it: from the root of the repository for one of its files, as `reports/overall_averaged_metrics.json`."""
    path = os.path.abspath(path)
    return os.path.relpath(path, paths.REPO_DIR) if path.startswith(paths.REPO_DIR + os.sep) else path


def read(path):
    """The scores of a file that `collect-and-average-scores` writes: {name of the model: {task: {score: value}}}."""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise TableError(f"{shown(path)} is not there: `python -m drbenchmark.tools.cli collect-and-average-scores` writes it from the results of the runs.")


def model_of(name):
    """The model of a name of the scores: the runs of a decoder are gathered under `model [what they did with it]`."""
    return name.partition(" [")[0]


def columns_of(data, asked):
    """The names of the scores that are the columns of the table, for the models that are asked for, and the ones of these models that have no score.

    A model is given by its short name of `models.yaml` or by its own name, whatever its case. The
    name of a decoder gives one column for each thing that its runs did with it, in the order of
    the scores, and `model [zero_shot]` gives this one. The evaluations of a model on the test set
    of another task than its own are a column that is asked for whole, `model [trained on cas-pos]`:
    the name of the model alone does not give it. Neither does it give the runs that another
    optimizer than AdamW trained, `model [muon]`: the table of a model is the one of its runs with
    AdamW, unless these columns are asked for.
    """
    names, without = [], []
    for given in asked:
        model, bracket, what = given.partition(" [")
        model = model_of_short_name(model.strip())
        found = [name for name in data if model_of(name).lower() == model.lower()
                 and (name.partition(" [")[2] == what if bracket else not of_an_evaluation(name) and not of_another_optimizer(name))]
        if not found:
            without.append(given)
        names += [name for name in found if name not in names]
    return names, without


def having(data):
    """The names that have scores, as a message lists them."""
    return ", ".join(f'"{name}"' if " [" in name else name for name in data) or "none"


def chosen_columns(data, asked, results):
    """The columns of the table: the models that are asked for, which all have scores, or else the models of `models.yaml` that have some."""
    if asked is not None:
        names, without = columns_of(data, asked)
        if without:
            raise TableError(f"No score for {', '.join(without)} in {shown(results)}. The models that have scores: {having(data)}.")
        return names
    try:
        models = models_to_evaluate()
    except FileNotFoundError:
        # Without the file of the models, the ones of the scores
        return list(data)
    names, without = columns_of(data, models)
    if not names:
        raise TableError(f"No model of models.yaml has a score in {shown(results)}: `--models` gives the models of the table. "
                         f"The models that have scores: {having(data)}.")
    if without:
        print(f"Not in the table, without a score in {shown(results)}: {', '.join(short_name(model) for model in without)}.", file=sys.stderr)
    return names


def ordered(tasks):
    """Tasks, each a dataset and what is done with it, in the order of the rows of the table.

    The datasets are in the order of the table of the benchmark, then the other ones of the
    benchmark in the order of its tasks, then the ones of the corpora of the other languages,
    in the order of the table of the tasks, then the ones that it does not have. The tasks of a
    dataset follow each other, in the same order: a task in another language than the one of
    its corpus, `ner_clinical@en`, is after the task of the table, in the order of the codes of
    its languages.
    """
    known = list(dict.fromkeys((dataset, "cls" if task == SEVERAL_LABELS else task) for dataset, task, _ in order))
    known += [task for task in (tuple(name.split("-", 1)) for tasks in by_language().values() for name in tasks) if task not in known]
    datasets = list(dict.fromkeys(dataset for dataset, _ in known))

    def place(task):
        of_the_benchmark = (task[0], task[1].partition(IN)[0])
        return (datasets.index(task[0]) if task[0] in datasets else len(datasets), task[0], known.index(of_the_benchmark) if of_the_benchmark in known else len(known), task[1])
    return sorted(tasks, key=place)


def rows_of(data, columns):
    """The rows of the table: {(dataset, task): key of its scores}, for the tasks that one of the columns has a score for.

    A key is `dataset|task|proportion of the training set`: the averaged scores are the ones of
    the runs on the whole training set, and every key has `1.0` for it.
    """
    rows = {}
    for name in columns:
        for key in data[name]:
            dataset, task, _ = key.split("|")
            rows[dataset, task] = key
    return {task: rows[task] for task in ordered(rows)}


def label_of_dataset(dataset):
    return escaped(dataset2pretty.get(dataset, dataset.replace("_", "-").upper()))


def label_of_task(dataset, task):
    """The name of a task in the table: the one of the table of the benchmark, or else its own in capital letters. A task in another language than the one of its corpus is followed by its language: `NER Clinical (en)`."""
    task, _, language = task.partition(IN)
    several_labels = task == "cls" and (dataset, SEVERAL_LABELS) in [(row[0], row[1]) for row in order]
    return escaped((pretty_task(dataset, SEVERAL_LABELS if several_labels else task) or task.upper()) + (f" ({language})" if language else ""))


def title_of(name):
    """The title of a column: the short name of the model, then what the runs of a decoder did with it."""
    model, bracket, what = name.partition(" [")
    return escaped(short_name(model) + bracket + what)


def scores_of_a_row(dataset, task, key, data, columns, main=None):
    """The names of the scores that a row shows: the main scores of its task, or else every score that its models have.

    `main` has the main score that a file gives to a task, by the name of the task: the other tasks
    have the scores of the table of the benchmark for their kind.
    """
    of_the_row = f"{dataset}-{task}"
    if registry.kind_of(of_the_row) is not None:
        return registry.main_scores_of(of_the_row, (main or {}).get(of_the_row))
    return tuple(dict.fromkeys(score for name in columns for score in data[name].get(key, {})))


def in_words(scores):
    """Scores as the table names them: `Hamming score / exact match ratio`."""
    return " / ".join(IN_WORDS.get(score, score.replace("_", " ")) for score in scores)


def scores_of_the_kinds(rows, main=None):
    """The scores that the caption says for each kind of task that the table has: {kind: names}.

    The ones that every row of the kind shows, when they all show the same ones, or else the ones of
    the table of the benchmark for the kind, when a row shows them: a row that shows other ones names
    them. A kind whose rows each name their own scores has none here.
    """
    shown = {}
    for dataset, task in rows:
        kind = registry.scored_as(f"{dataset}-{task}")
        if kind is not None:
            shown.setdefault(kind, set()).add(registry.main_scores_of(f"{dataset}-{task}", (main or {}).get(f"{dataset}-{task}")))
    said = {kind: next(iter(of_the_rows)) if len(of_the_rows) == 1 else kind.table for kind, of_the_rows in shown.items()}
    return {kind: scores for kind, scores in said.items() if scores in shown[kind]}


def written(value, score):
    """A score as the table writes it: out of 100, or between 0 and 1 for the ones of a similarity, with two decimals."""
    return f"{value * (1 if score in BETWEEN_0_AND_1 else 100):.2f}"


def marked(texts):
    """The scores of the models for a row, as they are written, with the best one in bold and the second one underlined: {column: text}.

    Nothing is marked for a score that one model alone has. The models that have the same
    score, as it is written, are marked in the same way.
    """
    values = sorted({float(text) for text in texts.values()}, reverse=True)
    if len(texts) < 2:
        return dict(texts)
    best, second = values[0], values[1] if len(values) > 1 else None
    return {
        column: "\\textbf{" + text + "}" if float(text) == best else "\\underline{" + text + "}" if float(text) == second else text
        for column, text in texts.items()
    }


def cells_of(key, scores, data, deviations, columns):
    """The cells of the models for a row: the scores of each of them, with a slash between two scores."""
    parts = {column: [] for column in columns if key in data[column]}
    for score in scores:
        texts = marked({column: written(data[column][key][score], score) for column in parts if data[column][key].get(score) is not None})
        for column in parts:
            text = texts.get(column, MISSING)
            deviation = (deviations or {}).get(column, {}).get(key, {}).get(score)
            # There is no standard deviation for a task that has one run
            if column in texts and deviation is not None:
                text += " {\\scriptsize $\\pm$ " + written(deviation, score) + "}"
            parts[column].append(text)
    return [" / ".join(parts[column]) if column in parts else MISSING for column in columns]


def caption_of(rows, columns, deviations, main=None):
    """The caption of the table: what its scores are, and what is done to them."""
    of_the_kinds = scores_of_the_kinds(rows, main)
    said = ["Performance of the baselines on the set of biomedical tasks in French."]
    if any(IN in task for _, task in rows):
        said.append("A task that is followed by the code of a language is this task in another language of its corpus.")
    if len(columns) > 1:
        said.append("Best model in bold and second is underlined.")
    scores = [f"{in_words(of_the_kinds[kind])} for {tasks}" + (", between 0 and 1" if kind is registry.SIMILARITY else "") for kind, tasks in IN_THE_CAPTION if kind in of_the_kinds]
    if scores:
        said.append(f"Scores, out of 100 unless said otherwise: {'; '.join(scores)}.")
    if deviations is not None:
        said.append("Each score is followed by the standard deviation of its runs.")
    return " ".join(said)


def table(data, deviations, columns, rows, main=None):
    """The lines of the LaTeX table. `main` has the main score that a file gives to a task, by the name of the task."""
    of_the_kinds = scores_of_the_kinds(rows, main)
    lines = [
        "% This table needs \\usepackage{multirow} in the preamble of its document.",
        "\\begin{table*}[t!]",
        "\\tiny",
        "\\centering",
        # Two columns for the dataset and the task, and one per model
        "\\begin{tabular}{|l|l|" + "c|" * len(columns) + "}",
        "\\hline",
        "\\textbf{Dataset} & \\textbf{Task} & " + " & ".join("\\textbf{" + title_of(name) + "}" for name in columns) + " \\\\",
    ]
    # The rows are in their order, in which the tasks of a dataset follow each other: see `ordered`
    for dataset, of_dataset in itertools.groupby(rows, key=lambda row: row[0]):
        tasks = [task for _, task in of_dataset]
        lines.append("\\hline")
        for index, task in enumerate(tasks):
            key = rows[dataset, task]
            # The name of a dataset is written once, in front of all its tasks
            first = "" if index else label_of_dataset(dataset) if len(tasks) == 1 else "\\multirow{" + str(len(tasks)) + "}{*}{" + label_of_dataset(dataset) + "}"
            scores = scores_of_a_row(dataset, task, key, data, columns, main)
            cells = cells_of(key, scores, data, deviations, columns)
            # A row whose scores are not the ones that the caption says for its kind of task names them
            kind = registry.scored_as(f"{dataset}-{task}")
            named = f" ({escaped(in_words(scores))})" if kind is not None and scores != of_the_kinds.get(kind) else ""
            lines.append(f"{first} & {label_of_task(dataset, task)}{named} & " + " & ".join(cells) + " \\\\")
    return lines + [
        "\\hline",
        "\\end{tabular}",
        "\\caption{" + caption_of(rows, columns, deviations, main) + "}",
        "\\label{table:results}",
        "\\end{table*}",
    ]


def lines_of(args):
    """The lines of the table that the options ask for."""
    data = read(args.results)
    deviations = read(args.std) if args.std is not None else None
    columns = chosen_columns(data, args.models, args.results)
    rows = rows_of(data, columns)
    # The main score that a file gives to a task of the table: the tool that collected the scores read the same files
    main = main_metrics(f"{dataset}-{task}" for dataset, task in rows)
    for (dataset, task), key in rows.items():
        score, why = score_to_collect(f"{dataset}-{task}", main)
        if score is not None and not any(data[column].get(key, {}).get(score) is not None for column in columns):
            print(f"{shown(args.results)} has no {score} for {dataset}-{task}, {why}: "
                  "`python -m drbenchmark.tools.cli collect-and-average-scores` collects it.", file=sys.stderr)
    return table(data, deviations, columns, rows, main)


def main():
    args = arguments()
    try:
        lines = lines_of(args)
    except (TableError, ModelsFileError) as error:
        # A file of the models that cannot be read says what is wrong with it, whether it gives the models of the table or their short names
        sys.exit(str(error))
    print("\n".join(lines))


if __name__ == '__main__':
    main()
