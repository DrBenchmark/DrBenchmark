"""Give the confidence intervals of the scores of the models on a task, and test the difference between two models.

    python -m drbenchmark.tools.cli estimate-confidence-intervals --task cas-pos
    python -m drbenchmark.tools.cli estimate-confidence-intervals --task cas-pos --models DrBERT-FS CamemBERT

Nothing is trained again: the results of a run (`runs/<task>/*.json`) have what it predicted for
each example of the test set, and its scores are computed again from them.

The test set is one sample of the texts that a model may read, and the runs of a model are a few
of the runs that it may have: another sample, or other seeds, would give other scores. The examples
of the test set are drawn again with replacement, as many times as `--samples`, and so are the runs
of a model that has several. The score of a model for a draw is the average of the scores of its
runs on the examples that are drawn, as the score of the tables is the average of its runs. The
interval of a score is the one that has 95% of the scores of the draws (`--confidence`): a
bootstrap, by percentiles.

With `--models`, the first model is compared with each of the other ones, on the same draws of the
examples: the test is paired. For each of them the tool gives the difference between the two scores,
its interval, and `p`: how often a draw is as far from this difference as the difference is from
zero. A small `p` says that the test set, with these runs, tells the two models apart.

The runs are the ones on the whole sets of the corpus: neither a part of the training set
(`--train_ratio`), nor a number of examples. The runs of a model were trained in the same way, as
the ones that `collect-and-average-scores` averages: the tool stops when they were not, unless
`--ignore` names what they may differ on. The scores are the main scores of the task, the ones of
the table of the benchmark or the one that a file gives to the task (`main_metric`, in its YAML
file or in `config.yaml`), or the ones of `--score`.
"""

import argparse
import json
import sys
import warnings
import zlib

import numpy as np

from ...metrics import registry, similarity, stored
from ...model.store import model_of_short_name, short_name
from ...task.registry import is_task, its_tasks
from ...train.runs import on_the_whole_corpus, read_runs
from .collect_and_average_scores import (
    configuration, differences, main_metrics, name_of_model, name_of_the_runs, names_on_the_hub, of_an_evaluation, of_another_optimizer, report)

# The label of a word that is in no entity: the one of every word of a sentence that has no prediction
OUTSIDE = "O"
# What is drawn when nothing else is asked: the number of draws, the seed of the draws, and how much of the scores of the draws an interval has
SAMPLES, SEED, CONFIDENCE = 1000, 0, 95.0
# Two scores are the same one when they are closer than this: a score that is computed in two ways. The numbers of a
# similarity have 32 bits, and a run adds them with these bits
CLOSE = 1e-6


class IntervalError(Exception):
    """What is asked for cannot be done: the message says why."""


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", type=str, required=True,
                        help="Task of the runs: one of the names of `python -m drbenchmark.train.cli --help`.")
    parser.add_argument("--models", type=str, nargs='+', required=False, default=None,
                        help="Models whose scores are given, by their short names of models.yaml or by their names: the first one is compared with "
                             "each of the other ones. A decoder is named with what its runs did, as in the tables, \"name [zero_shot]\", and the runs that another "
                             "optimizer than AdamW trained with it: \"name [muon]\" "
                             "(default: every model that has runs of the task, without a comparison).")
    parser.add_argument("--score", type=str, nargs='+', required=False, default=None, metavar="NAME",
                        help="Scores of the task that are given (default: the main scores of the task, the ones of the table of the benchmark "
                             "or the one that a file gives to it).")
    parser.add_argument("--samples", type=int, required=False, default=SAMPLES,
                        help=f"Number of times the examples of the test set are drawn again (default: {SAMPLES}).")
    parser.add_argument("--confidence", type=float, required=False, default=CONFIDENCE,
                        help=f"Percentage of the scores of the draws that an interval has (default: {CONFIDENCE:g}).")
    parser.add_argument("--seed", type=int, required=False, default=SEED,
                        help=f"Seed of the draws: the same seed gives the same intervals (default: {SEED}).")
    parser.add_argument("--ignore", type=str, nargs='+', default=[], metavar="NAME",
                        help="Hyper-parameters on which the runs of a model may differ: without it, the tool stops when the runs of a model were "
                             "not trained in the same way, as `collect-and-average-scores` does.")
    parser.add_argument("--json", type=str, required=False, default=None, metavar="FILE",
                        help="Also write the scores, the intervals and the differences in this file.")
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error(f"--samples {args.samples}: the examples are drawn at least once")
    if not 0 < args.confidence < 100:
        parser.error(f"--confidence {args.confidence:g}: a percentage, between 0 and 100")
    if args.seed < 0:
        parser.error(f"--seed {args.seed}: a seed is at least 0")
    return args


# ---------------------------------------------------------------------------------------------
# The runs of a task, by the names of the tables
# ---------------------------------------------------------------------------------------------

def runs_of(task):
    """The runs of a task on the whole sets of its corpus, gathered as the tables gather them: {name: [run]}, in the order of the names.

    The runs of an encoder have the name of their model, and the ones of a decoder its name and
    what they did with it: see `collect_and_average_scores.name_of_the_runs`. The evaluations of
    the models that were trained for another task are gathered under names of their own.
    """
    runs = [run for run in read_runs(task, evaluations=True) if on_the_whole_corpus(run)]
    hub_names = names_on_the_hub(run.hyperparameters for run in runs)
    gathered = {}
    for run in runs:
        name = name_of_the_runs(run.hyperparameters, name_of_model(run.hyperparameters, hub_names))
        gathered.setdefault(name, []).append(run)
    return dict(sorted(gathered.items()))


def shown(name):
    """The name of the runs of a model as the tool writes it: the short name of the model, then what the runs of a decoder did with it."""
    model, bracket, what = name.partition(" [")
    return short_name(model) + bracket + what


def chosen(asked, gathered, task):
    """The names, among the ones of the runs of a task, that the names of a command line give: in their order."""
    names = []
    for given in asked:
        model, bracket, what = given.partition(" [")
        model = model_of_short_name(model.strip())
        of_the_model = [name for name in gathered if name.partition(" [")[0].lower() == model.lower()]
        # The name of a model alone is the one of its runs of the task, when it has some under this name, or the one thing that
        # the runs of a decoder did with it: what else is gathered under its name, as its evaluations after a training for
        # another task or its runs with another optimizer than AdamW, is asked for whole
        of_its_task = [name for name in of_the_model if not of_an_evaluation(name) and not of_another_optimizer(name)]
        alone = [name for name in of_the_model if " [" not in name] or of_its_task or of_the_model
        found = [name for name in of_the_model if name.partition(" [")[2] == what] if bracket else alone
        if len(found) != 1:
            have = ", ".join(f'"{name}"' if " [" in name else name for name in gathered) or "none"
            reason = f"No run of {task} for {given}" if not found else f"The runs of {given} for {task} did several things with it: name one of them"
            raise IntervalError(f"{reason}. The models that have runs of this task on the whole sets of its corpus: {have}.")
        if found[0] in names:
            raise IntervalError(f"{given} is given twice: a model is compared with another one.")
        names.append(found[0])
    return names


def trained_in_the_same_way(task, names, gathered, ignored):
    """Stop when the runs of a model were not trained in the same way: the tables do not average such runs, and they are not one score to draw again.

    What the runs have to share is what `collect-and-average-scores` compares, and the message is its own.
    """
    dataset, what = task.split("-", 1)
    problems = {}
    for name in names:
        configurations = []
        for run in gathered[name]:
            with open(run.path, encoding="utf-8") as f:
                configurations.append((run.path, configuration(json.load(f))))
        different = differences(configurations, ignored)
        if different:
            problems[name, dataset, what, 1.0] = different
    if problems:
        raise IntervalError(report(problems))


def predictions_of(run):
    """What a run wrote of its predictions on the test set: the identifiers of the examples, what was expected and what it predicted."""
    with open(run.path, encoding="utf-8") as f:
        written = json.load(f).get("predictions") or {}
    try:
        return list(written["identifiers"]), written["real_labels"], written["system_predictions"]
    except KeyError as missing:
        raise IntervalError(f"{run.path} does not have the predictions of its run ({missing.args[0]}): its scores cannot be computed again.")


# ---------------------------------------------------------------------------------------------
# The score of a run on a draw of the examples
# ---------------------------------------------------------------------------------------------

def counts_of_sentences(references, predictions):
    """What each sentence counts for in the scores of the labels of words: an array with one row per sentence.

    Its entities that are found, the ones that are predicted, the ones that are expected, its
    labels that are right and its labels. The scores of several sentences are the ones of the sums
    of these numbers: an entity is in one sentence, and `seqeval` counts the entities of each type
    in this way.
    """
    from seqeval.metrics.sequence_labeling import get_entities

    rows = []
    with warnings.catch_warnings():
        # The library warns for each label that is not written as `B-...`: the scores of the run were computed with these labels
        warnings.simplefilter("ignore")
        for reference, prediction in zip(references, predictions):
            expected, predicted = set(get_entities(list(reference))), set(get_entities(list(prediction)))
            right = sum(one == other for one, other in zip(reference, prediction))
            rows.append((len(expected & predicted), len(predicted), len(expected), right, len(reference)))
    return np.asarray(rows, dtype=np.int64).reshape(len(rows), 5)


def f1_of(found, predicted, expected):
    """The F1 of entities, from their numbers: 0 when it is not defined, as the scores of a run."""
    precision = found / predicted if predicted else 0.0
    recall = found / expected if expected else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def score_of_a_draw(task, score, references, predictions):
    """The function that gives a score of a run for a draw of the examples of its test set: `indices`, the positions of the examples that are drawn.

    A score that is a sum over the examples is computed from what each example counts for: the F1
    of the entities and the accuracy of the labels of words, the scores of the questions, the EDRM.
    Another score is computed again from the predictions of the examples that are drawn, as a run
    computes it: `metrics.stored`.
    """
    kind = registry.kind_of(task)
    if kind is registry.TOKEN_CLASSIFICATION and score in ("overall_f1", "overall_accuracy", "overall_precision", "overall_recall"):
        counts = counts_of_sentences(references, [[OUTSIDE] * len(reference) if prediction is None else prediction for reference, prediction in zip(references, predictions)])
        if score == "overall_f1":
            return lambda indices: f1_of(*(int(count) for count in counts[indices, :3].sum(axis=0)))
        if score in ("overall_precision", "overall_recall"):
            # The entities that are found, among the ones that are predicted or among the ones that are expected: 0 when there is none
            among = 1 if score == "overall_precision" else 2
            return lambda indices: float(counts[indices, 0].sum() / counts[indices, among].sum()) if counts[indices, among].sum() else 0.0
        return lambda indices: float(counts[indices, 3].sum() / counts[indices, 4].sum()) if counts[indices, 4].sum() else 0.0
    if kind is registry.MULTIPLE_CHOICE:
        # What its task gives to each question alone: the scores of several questions are their averages
        values = np.asarray([stored.every_score(task, None, [reference], [prediction])[score] for reference, prediction in zip(references, predictions)], dtype=float)
        return lambda indices: float(values[indices].mean())
    if kind is registry.SIMILARITY and score == "edrm":
        expected = np.asarray(references, dtype=np.float32)
        predicted = np.asarray([np.nan if prediction is None else prediction for prediction in predictions], dtype=np.float32)
        values = np.asarray([similarity.edrm({0: one}, {0: other}) for one, other in zip(expected, predicted)], dtype=float)
        return lambda indices: float(values[indices].mean())

    def computed_again(indices):
        # The examples of a draw are named by their places in it: an example that is drawn twice is two examples
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(stored.every_score(task, range(len(indices)), [references[index] for index in indices], [predictions[index] for index in indices])[score])
    return computed_again


class Model:
    """The runs of a model for a task, with what gives their scores on a draw of the examples."""

    def __init__(self, task, name, runs, scores):
        self.name, self.runs = name, sorted(runs, key=lambda run: run.seed)
        self.identifiers = None
        # For each score, the function of each run, and the score of each run on the whole test set
        self.functions, self.whole = {score: [] for score in scores}, {score: [] for score in scores}
        for run in self.runs:
            identifiers, references, predictions = predictions_of(run)
            if not references:
                raise IntervalError(f"{run.path} has no prediction.")
            if self.identifiers is None:
                self.identifiers = identifiers
            elif identifiers != self.identifiers:
                raise IntervalError(f"The runs of {shown(name)} did not predict the same examples: {self.runs[0].path} and {run.path}. They are not runs on one test set.")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                computed = stored.every_score(task, identifiers, references, predictions)
            everything = np.arange(len(references))
            for score in scores:
                function = score_of_a_draw(task, score, references, predictions)
                # What is counted example by example gives the score of the run when every example is drawn once
                if not abs(function(everything) - computed[score]) <= CLOSE:
                    raise IntervalError(f"{run.path}: the {score} of its predictions is {computed[score]!r}, and {function(everything)!r} when it is counted example by example.")
                self.functions[score].append(function)
                self.whole[score].append(float(computed[score]))

    def score(self, score):
        """The score of the model: the average of its runs on the whole test set, as in the tables."""
        return float(np.mean(self.whole[score]))


def draws_of_the_examples(examples, samples, seed):
    """The positions of the examples of each draw: as many as the test set has, with replacement. One draw at a time, the same ones for every model."""
    for number in range(samples):
        yield np.random.default_rng([seed, number]).integers(0, examples, size=examples)


def draws_of_the_runs(model, samples, seed):
    """The runs of a model that each draw averages: as many as the model has, with replacement. They do not depend on the other models."""
    random = np.random.default_rng([seed, zlib.crc32(model.name.encode("utf-8"))])
    return random.integers(0, len(model.runs), size=(samples, len(model.runs)))


def scores_of_the_draws(models, scores, samples, seed):
    """The score of each model for each draw: {score: {name: array of `samples` scores}}."""
    examples = len(models[0].identifiers)
    # The score of each run of each model on each draw of the examples
    of_runs = {score: {model.name: np.empty((samples, len(model.runs))) for model in models} for score in scores}
    for number, indices in enumerate(draws_of_the_examples(examples, samples, seed)):
        for score in scores:
            for model in models:
                of_runs[score][model.name][number] = [function(indices) for function in model.functions[score]]
    drawn = {}
    for score in scores:
        drawn[score] = {}
        for model in models:
            runs = draws_of_the_runs(model, samples, seed)
            drawn[score][model.name] = np.take_along_axis(of_runs[score][model.name], runs, axis=1).mean(axis=1)
    return drawn


def interval(values, confidence):
    """The interval that has `confidence` percent of values, with as many of the other ones below it as above it."""
    low, high = np.percentile(values, [(100 - confidence) / 2, 100 - (100 - confidence) / 2])
    return float(low), float(high)


def p_value(differences, observed):
    """How often a draw is as far from the difference that is observed as this difference is from zero: between 0 and 1.

    The draws say how much the difference changes from one sample to another. Were the two models
    the same, a difference as large as the one that is observed would be drawn this often.
    """
    as_far = int(np.sum(np.abs(differences - observed) >= abs(observed) - 1e-12))
    return (1 + as_far) / (1 + len(differences))


# ---------------------------------------------------------------------------------------------
# What is written
# ---------------------------------------------------------------------------------------------

def columns(rows):
    """Rows of cells, as lines whose columns are aligned."""
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    return ["    " + "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows]


def number(value, signed=False):
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def described(task, models, scores, drawn, confidence, compared):
    """What the tool found, for a file: the score of each model with its interval, and the differences with the first one."""
    found = {"task": task, "examples": len(models[0].identifiers), "confidence": confidence, "scores": {}}
    first = models[0]
    for score in scores:
        of_models = {}
        for model in models:
            low, high = interval(drawn[score][model.name], confidence)
            of_models[model.name] = {"runs": len(model.runs), "score": model.score(score), "interval": [low, high]}
        differences = {}
        for model in models[1:] if compared else []:
            observed = first.score(score) - model.score(score)
            of_draws = drawn[score][first.name] - drawn[score][model.name]
            low, high = interval(of_draws, confidence)
            differences[model.name] = {"difference": observed, "interval": [low, high], "p": p_value(of_draws, observed)}
        found["scores"][score] = {"models": of_models, **({"differences_with": first.name, "differences": differences} if compared else {})}
    return found


def lines_of(found, samples, seed):
    """What the tool prints of what it found."""
    several = any(model["runs"] > 1 for of_score in found["scores"].values() for model in of_score["models"].values())
    lines = [f"Task {found['task']}: {found['examples']} examples of the test set, drawn again {samples} times"
             + (", with the runs of each model that has several" if several else "") + f" (seed {seed})"]
    for score, of_score in found["scores"].items():
        lines += ["", f"{score}, with the interval that has {found['confidence']:g}% of the draws"]
        rows = [["model", "runs", "score", "interval"]]
        for name, model in of_score["models"].items():
            low, high = model["interval"]
            rows.append([shown(name), str(model["runs"]), number(model["score"]), f"[{number(low)}, {number(high)}]"])
        lines += columns(rows)
        if of_score.get("differences"):
            lines.append(f"  {shown(of_score['differences_with'])} against each other model, on the same draws of the examples")
            rows = [["model", "difference", "interval", "p"]]
            for name, difference in of_score["differences"].items():
                low, high = difference["interval"]
                rows.append([shown(name), number(difference["difference"], signed=True), f"[{number(low, signed=True)}, {number(high, signed=True)}]", f"{difference['p']:.3f}"])
            lines += columns(rows)
    return lines


def main(argv=None):
    args = arguments(argv)
    try:
        if not is_task(args.task):
            raise IntervalError(f"{args.task} is not a task of the benchmark. {its_tasks([args.task])}")
        kept = list(registry.may_be_main(args.task))
        scores = list(dict.fromkeys(args.score)) if args.score else list(registry.main_scores_of(args.task, main_metrics([args.task]).get(args.task)))
        unknown = [score for score in scores if score not in kept]
        if unknown:
            raise IntervalError(f"{', '.join(unknown)}: not a score of {args.task}. Its scores are: {', '.join(kept)}")

        gathered = runs_of(args.task)
        if not gathered:
            raise IntervalError(f"No run of {args.task} on the whole sets of its corpus: nothing to draw again.")
        names = chosen(args.models, gathered, args.task) if args.models else list(gathered)
        trained_in_the_same_way(args.task, names, gathered, args.ignore)
        models = [Model(args.task, name, gathered[name], scores) for name in names]
        for model in models[1:]:
            if model.identifiers != models[0].identifiers:
                raise IntervalError(
                    f"The runs of {shown(model.name)} and the ones of {shown(models[0].name)} did not predict the same examples: "
                    f"{model.runs[0].path} and {models[0].runs[0].path}. Their scores are not the ones of one test set.")

        drawn = scores_of_the_draws(models, scores, args.samples, args.seed)
        found = described(args.task, models, scores, drawn, args.confidence, compared=args.models is not None and len(models) > 1)
    except IntervalError as error:
        sys.exit(str(error))

    print("\n".join(lines_of(found, args.samples, args.seed)))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({**found, "samples": args.samples, "seed": args.seed}, f, indent=4)


if __name__ == '__main__':
    main()
