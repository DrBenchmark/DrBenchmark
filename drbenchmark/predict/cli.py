"""Predict with a model that a run of the benchmark kept: on a sentence, on a file, or on annotated data.

    python -m drbenchmark.predict.cli --list
    python -m drbenchmark.predict.cli --task cas-pos --model Dr-BERT/DrBERT-7GB "Le patient présente une toux sèche."
    python -m drbenchmark.predict.cli --task cas-pos --model Dr-BERT/DrBERT-7GB
    python -m drbenchmark.predict.cli --task cas-pos --model Dr-BERT/DrBERT-7GB --input sentences.txt --output labels.conll
    python -m drbenchmark.predict.cli --task cas-pos --model Dr-BERT/DrBERT-7GB --evaluate corpus.conll
    python -m drbenchmark.predict.cli --task cas-pos --model Dr-BERT/DrBERT-7GB --evaluate essai-pos
    python -m drbenchmark.predict.cli --model-dir models/fine_tuned/cas-pos/<run> "Le patient présente une toux sèche."

A run keeps its best model in `models/fine_tuned/<task>/` and writes its results in
`runs/<task>/`. The model is the one of a task (`--task`, a name of `python -m
drbenchmark.train.cli --help`) for a model that was fine-tuned (`--model`, as it was given to
train it). When several runs kept their model, the one with the best score on the validation
set is taken, or the one of `--seed`. `--list` shows the runs, their scores and the one that is
taken. `--model-dir` gives the directory of a kept model instead, wherever it is.

What the model reads is built by the script of the task, as when the model was trained.

Without a text, `--input` or `--evaluate`, the texts are asked for, until an empty line.

`--input` and `--evaluate` read:
- a text file: one example per line, with a tabulation between the texts of a task that reads several;
- a CoNLL file (`.conll`, or `--format conll`), for the tasks that label words: one word per
  line, an empty line after each sentence. `--evaluate` reads the label of a word at the end of its line;
- a CSV or TSV file (`.csv`, `.tsv`, or `--format`), for the other tasks: its first line names its
  columns, which are the ones of the dataset of the task. `--evaluate` reads the column of the answer;
- a directory: a corpus that is saved, `corpora/<corpus>/<subset>/`, or a dataset saved by
  `datasets`, with the columns of the dataset of the task.

The predictions of `--input` are written on the standard output, or in the file of `--output`:
in the CoNLL format for the tasks that label words, in CSV for the other ones. `--evaluate`
prints the scores of the task, the ones a run computes on its test set; with `--output`, it
also writes its predictions, next to what was expected.

`--evaluate` also takes the names of other tasks of the benchmark, of the kind of the one of
the model: the model of each run that kept one, or the one of `--seed`, is evaluated on the
test set of each of them, and the results of each evaluation are written with the runs of the
task that is tested, as the command that trains writes them with `--test`.
"""

import argparse
import os
import re
import sys

from .display import shown
from .. import dependencies, paths
from ..metrics import as_text as scores_as_text
from . import evaluation
from .files import FORMATS, read_examples, references_of, write_predictions
from .predictor import PredictError, chosen_run, list_runs, load, what_is_loaded
from ..train.runs import of_a_decoder, read_runs
from ..task.registry import about_languages, is_task


# ---------------------------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------------------------

def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("texts", nargs="*", metavar="TEXT",
                        help="Texts of the examples to predict: one text per example, or as many as the task reads.")
    parser.add_argument("--list", action="store_true",
                        help="List the runs, their scores and the models that they kept. With --task or --model: only their runs.")
    parser.add_argument("--task", type=str, default=None,
                        help="Task of the model: one of the names of `python -m drbenchmark.train.cli --help`.")
    parser.add_argument("--model", type=str, default=None,
                        help="Model that was fine-tuned: its name on the HuggingFace Hub, or its path.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed of the run whose model is used (default: the run with the best score on the validation set).")
    parser.add_argument("--model-dir", type=str, default=None, metavar="DIR",
                        help="Directory of a model that a run kept, instead of --task and --model.")
    parser.add_argument("--input", type=str, default=None, metavar="PATH",
                        help="File, or saved corpus, of the examples to predict.")
    parser.add_argument("--evaluate", type=str, nargs="+", default=None, metavar="PATH",
                        help="File, or saved corpus, of annotated examples: the predictions are scored with the metrics of the task. "
                             "Or the names of other tasks of the benchmark: the models of the runs are evaluated on the test set of each "
                             "of them, and the results of these evaluations are written with the runs of the task that is tested.")
    parser.add_argument("--output", type=str, default=None, metavar="FILE",
                        help="File where the predictions are written (default: the standard output for --input, and no "
                             "file for --evaluate, which prints the scores).")
    parser.add_argument("--format", type=str, default=None, choices=FORMATS,
                        help="Format of the file of --input or --evaluate (default: from the end of its name).")
    parser.add_argument("--split", type=str, default=None,
                        help="Split of a saved corpus that is read (default: test).")
    parser.add_argument("--words", action="store_true",
                        help="The sentences are already split into words, at their spaces: they are not split again.")
    args = parser.parse_args()

    if args.list:
        if args.texts or args.input or args.evaluate or args.model_dir:
            parser.error("--list only goes with --task and --model")
        return args
    if args.model_dir is None and (args.task is None or args.model is None):
        parser.error("give the model: --task and --model, or --model-dir (the runs are listed by --list)")
    if args.model_dir is not None and (args.model is not None or args.seed is not None):
        parser.error("--model-dir is the directory of one model: --model and --seed choose one among runs")
    if sum(bool(source) for source in (args.texts, args.input, args.evaluate)) > 1:
        parser.error("give texts, or --input, or --evaluate")
    # What is evaluated on: a file or a saved corpus, or the test sets of tasks that are named
    args.tasks = None
    if args.evaluate is not None and all(is_task(name) for name in args.evaluate):
        if args.model_dir is not None:
            parser.error("--evaluate with the names of tasks writes results next to the ones of the runs of the model: give it by --task and --model")
        if args.output or args.format or args.words or args.split:
            parser.error("--evaluate with the names of tasks evaluates on their test sets, and writes the results of each evaluation where the runs are: "
                         "--output, --format, --words and --split go with a file or a saved corpus")
        args.tasks, args.evaluate = args.evaluate, None
    elif args.evaluate is not None:
        unknown = [name for name in args.evaluate if not is_task(name)]
        if len(args.evaluate) > 1:
            parser.error("--evaluate takes one file or saved corpus, or the names of tasks of the benchmark: "
                         + ", ".join(unknown) + " is not the name of one" + about_languages(unknown))
        args.evaluate = args.evaluate[0]
        # A task of the benchmark that is named in a language that its corpus does not have is not a file that is missing
        if about_languages(unknown) and not os.path.exists(args.evaluate):
            parser.error(f"--evaluate: {args.evaluate} is neither a file, nor a saved corpus, nor a task of the benchmark" + about_languages(unknown))
    # The split of a saved corpus that is read, when none is named
    args.split = args.split or "test"
    return args


def asked_examples(model, words):
    """The examples that are typed, until an empty line or the end of the input."""
    columns = list(model.task.inputs)
    interactive = sys.stdin.isatty()
    if interactive:
        print(f"{model.name}: type {'a text' if len(columns) == 1 else 'the texts of an example'}, an empty line to stop.", file=sys.stderr)
    while True:
        texts = []
        for column in columns:
            try:
                texts.append(input((f"{column}> " if len(columns) > 1 else "> ") if interactive else ""))
            except EOFError:
                return
        if not any(text.strip() for text in texts):
            return
        yield model.example(*texts, words=words)


def typed_examples(model, args):
    """The examples of the texts of the command line, or else the ones that are asked for."""
    if not args.texts:
        return asked_examples(model, args.words)
    size = len(model.task.inputs)
    if len(args.texts) % size:
        raise PredictError(f"{model.name} reads {size} texts for an example ({', '.join(model.task.inputs)}): {len(args.texts)} given")
    return [model.example(*args.texts[first:first + size], words=args.words) for first in range(0, len(args.texts), size)]


def predict_file(model, args):
    """Write the predictions for the examples of a file."""
    read = read_examples(args.input, model, words=args.words, split=args.split, file_format=args.format)
    if not read.examples:
        raise PredictError(f"{args.input} has no example")
    predictions = model.predict(read.examples)
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="") as f:
            write_predictions(f, model, read, predictions)
    else:
        write_predictions(sys.stdout, model, read, predictions)


def evaluate_file(model, args):
    """Print the scores of the task for the annotated examples of a file, and write the predictions in the file that is given for them."""
    read = read_examples(args.evaluate, model, annotated=True, words=args.words, split=args.split, file_format=args.format)
    if not read.examples:
        raise PredictError(f"{args.evaluate} has no example")
    references, identifiers = references_of(model, read)
    predictions = model.predict(read.examples)
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="") as f:
            write_predictions(f, model, read, predictions, references)
    metrics = model.task.metrics(references, predictions, model.labels, identifiers)
    print(f"{len(predictions)} examples of {args.evaluate}")
    print(scores_as_text(metrics, model.labels))


def corpora_of(hyperparameters):
    """The directory of the corpora that a run read, from the hyper-parameters of its results: the corpus of a task that its model is tested on is read there too.

    The results of a run have this directory from the root of the repository, or whole when it is
    not in it. None for a run that does not say it: the corpora are then the ones of the repository.
    """
    written = hyperparameters.get("data_dir")
    return os.path.normpath(os.path.join(paths.REPO_DIR, written)) if written else None


def evaluate_on_tasks(args):
    """Evaluate the models that the runs of a task kept on the test set of other tasks, and write the results of each evaluation where the runs are.

    The model of every run of the task for the model that was fine-tuned, on its whole corpus, or
    the one of the run of `--seed`. A run that kept no model is said, and is not evaluated.
    """
    try:
        names = evaluation.tested(args.tasks, args.task)
    except evaluation.NotTested as error:
        raise PredictError(str(error))
    if not names:
        raise PredictError(f"{args.task} is the task of the model: its test set is the one that its runs are evaluated on. --list shows their scores.")
    of_the_model = read_runs(args.task, args.model)
    if of_the_model and all(of_a_decoder(run) for run in of_the_model):
        # What a decoder is tested with is what its run asks with: the command that trains has it, and computes nothing again
        raise PredictError(
            f"The runs of {args.task} for {args.model} are the ones of a decoder, which this command does not load. A decoder is tested on another task by the "
            f"command that trains, which does not compute again a run that is computed: `python -m drbenchmark.train.cli --tasks {args.task} --models {args.model} "
            f"--test {' '.join(names)}`, with the options of its runs.")
    run, runs = chosen_run(args.task, args.model, args.seed)
    runs = [run] if args.seed is not None else sorted(runs, key=lambda run: run.seed)
    for run in runs:
        print()
        if run.model_dir is None:
            print(f"Seed {run.seed}: the model of this run is {run.missing}, and is not evaluated ({run.path})")
            continue
        print(f"Seed {run.seed}: {run.model} fine-tuned on {run.task}")
        try:
            evaluation.of_a_run(run.path, names, lambda: load(task=run.task, model_dir=run.model_dir).predictor, corpora_of(run.hyperparameters), write_line=print)
        except evaluation.NotTested as error:
            raise PredictError(str(error))


@dependencies.said
def main():
    args = arguments()
    if args.list:
        print(list_runs(args.task, args.model))
        return
    if args.tasks:
        evaluate_on_tasks(args)
        return

    model = load(args.task, args.model, args.seed, args.model_dir)
    # On the standard error: the standard output only has the predictions
    print(what_is_loaded(model), file=sys.stderr)
    unnamed = len(model.labels) > 1 and all(re.fullmatch(r"LABEL_\d+", label) for label in model.labels)
    if unnamed:
        print("The names of the classes were not saved with this model, which an earlier version of the scripts kept: "
              "a class is shown as LABEL_<its number>.", file=sys.stderr)

    if args.input:
        predict_file(model, args)
        return
    if args.evaluate:
        evaluate_file(model, args)
        return
    for example in typed_examples(model, args):
        print(shown(model, example, model.predict([example])[0]), flush=True)


if __name__ == '__main__':
    try:
        main()
    except PredictError as error:
        sys.exit(str(error))
