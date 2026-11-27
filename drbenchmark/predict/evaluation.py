"""The model of a run on the test set of another task: what it predicts there, its scores, and the file of these results.

A run trains a model for a task, and evaluates it on the test set of the corpus of this task. Its
model can be evaluated on the test set of another task of the same kind, another corpus, which the
script of that task reads: `--test` for the command that trains, and `--evaluate` for the command
that predicts with a model that a run kept.

The results of such an evaluation are written as the ones of a run, with the runs of the task
that is tested. They have the hyper-parameters of the run that trained the model, the task that is
tested as their task, and the task that the model was trained for: `trained_on`. The tools read
them as the runs of a column of their own.

The names of the classes are what a model and a corpus have in common. A model has the classes of
the corpus that it was trained on: a class of the corpus that is tested which the model does not
have is never predicted, and a class that the model predicts and this corpus does not have is
never right. Both are errors, and nothing is renamed: two corpora that give one name to two
things are scored as if it were one.

The results of an evaluation say which results of the run they were computed from, by the digest
of this file. A run that is computed again trains another model: what was evaluated with the one
of before is computed again, and not taken for the evaluation of the new one.

The model of the run of a decoder is what the run asks with: its prompt, the classes of its task,
the examples that it shows and the weights that it trained. The examples of the task that is
tested are asked with them, and the answers are read as the ones of the run are: their
predictions are scored in the same way, by the names of the classes. The other task has to give
the columns that the prompt reads. See `drbenchmark.model.decoders.elsewhere`.

Whether a task is one for a model is told by what the model reads a test set with: the task of
its run and the names of its classes, a `Reader`. A run that knows them without its model says and
leaves a task that is not one for it before it loads anything.

The libraries that predict are loaded by what needs them: the name and the path of the results of
an evaluation are known without them.
"""

import dataclasses
import functools
import hashlib
import json
import os

from ..model.methods import WITHOUT_TRAINING
from ..model.store import DECODER
from ..task import registry
from ..train.run import DESCRIPTION, create_run_name


# What the results of an evaluation say among their hyper-parameters: the task that their model was trained for, and the subset
# of its corpus, which the name of a task does not always say
TRAINED_ON, TRAINED_ON_SUBSET = "trained_on", "trained_on_subset"
# The split of a corpus that a model is evaluated on
SPLIT = "test"
# The label of a word that is in no entity: a model and a corpus that only share it have nothing in common
OUTSIDE = "O"


class NotTested(Exception):
    """A task whose test set the model of a run is not evaluated on: the message says why."""


class Unsuited(NotTested):
    """A task that the model of a run is not evaluated on, although nothing is wrong with its corpus: it is not one for this model.

    A run that is given the list of several runs says so and leaves it: it is a task of another run.
    """


class NothingInCommon(Unsuited):
    """A task whose corpus has no class of the model: there is nothing to evaluate."""


class OtherColumns(Unsuited):
    """A task whose examples do not give what the prompt of a decoder reads: the model cannot be asked about them."""


def corpus_of(name):
    """The dataset and the subset of a task of the table of the tasks: the ones of its YAML file, or the subset that the table names for it."""
    import yaml

    with open(registry.config_of(name), encoding="utf-8") as f:
        values = yaml.safe_load(f) or {}
    subset = registry.started_for(name).subset
    return values.get("dataset"), values.get("subset") if subset is None else subset


def tested(names, trained_on):
    """The tasks, among the ones that a run is asked to test its model on, that it tests it on: the ones of the table of the tasks, but its own.

    The test set of the task of a run is the one that the run is evaluated on: it is not tested
    twice. `NotTested` for a name that is not one of a task.
    """
    unknown = [name for name in names if not registry.is_task(name)]
    if unknown:
        raise NotTested(f"{', '.join(unknown)}: not a task of the benchmark. {registry.its_tasks(unknown)}")
    return [name for name in dict.fromkeys(names) if name != trained_on]


def hyperparameters_of(of_the_run, name):
    """The hyper-parameters that the results of an evaluation have: the ones of the run that trained the model, for the task that is tested.

    `of_the_run` are the hyper-parameters as the results of the run have them. The task, its dataset
    and its subset are the ones of the task that is tested, and `trained_on` the task of the run, with
    the subset of its corpus: two runs that were started by hand for two subsets may have one name of
    task. The tasks that the run tests its model on are not said: an evaluation is the one of its task.
    """
    dataset, subset = corpus_of(name)
    return {**of_the_run, "task": name, "dataset": dataset, "subset": subset, TRAINED_ON: of_the_run["task"], TRAINED_ON_SUBSET: of_the_run.get("subset"), "test": None}


def path_of(results_of_the_run, of_the_run, name):
    """The file of the results of an evaluation, from the one of the run that trained the model: with the runs of the task that is tested.

    The results of the runs of a task are in a directory that has its name, `runs/<task>/`: the
    ones of an evaluation are in the directory of the task that is tested, next to it. Results
    that are elsewhere, as the ones of a directory that a command names, stay together.
    """
    directory = os.path.dirname(os.path.abspath(results_of_the_run))
    if os.path.basename(directory) == of_the_run["task"]:
        directory = os.path.join(os.path.dirname(directory), name)
    return os.path.join(directory, f"{create_run_name(hyperparameters_of(of_the_run, name))}.json")


def same_kind(one, other):
    """Whether two tasks are of one kind: a model that was trained for the first one reads the examples of the other one, and predicts what they have."""
    return one.kind == other.kind


@dataclasses.dataclass
class TestSet:
    """The test set of a task, as a model of another task of its kind reads it."""
    name: str
    task: object
    examples: object
    # The classes of the model, and the ones of the corpus, by their names: none for a task that has no class
    of_the_model: list
    of_the_corpus: list
    # What the manifest of the corpus says of where it comes from
    corpus: dict


@dataclasses.dataclass
class Reader:
    """What a model reads a test set with, which is known without the model: the task of its run, and the names of its classes.

    `columns` are the ones that the prompt of a decoder reads, {column: what it has}: None for an
    encoder, which reads what the script of the task that is tested gives it.
    """
    task: object
    labels: list
    columns: dict = None


def read_by(columns):
    """The columns that a task gives to read, as a message names them."""
    return ", ".join(f"`{column}`" for column in columns) or "nothing"


def same_columns(one, other):
    """Whether two tasks give the same columns to read, with the same thing in each: {column: what it has}, in their order."""
    return list(dict(one).items()) == list(dict(other).items())


@functools.lru_cache(maxsize=None)
def columns_of(name):
    """The columns that a task of the table of the tasks gives to read, from its script: None when the script does not say them.

    The script of a task loads the libraries that score, and not the ones that train: what writes
    the jobs of a job array reads it.
    """
    try:
        return tuple(dict(registry.load(name).inputs).items())
    except (KeyError, OSError, AttributeError, TypeError, ValueError, ImportError, SyntaxError):
        return None


@dataclasses.dataclass
class Evaluation:
    """What a model predicted for the test set of a task, and its scores."""
    task: str
    metrics: dict
    identifiers: list
    # What was expected and what was predicted, as the results of a run have them
    references: list
    predictions: list
    # The names that the scores are computed with, in the order that numbers them, the classes of the corpus that the model
    # does not have, and the ones of the model that the corpus does not have
    classes: list
    unknown: list
    elsewhere: list
    corpus: dict
    # What the results of the evaluation have besides, by its name: for a decoder, its prompt, its answers and the examples that it was shown
    more: dict = dataclasses.field(default_factory=dict)


def test_set(name, task_of_the_model, labels_of_the_model, trained_on, data_dir=None, offline=True, max_test_samples=None, columns=None):
    """The test set of a task for a model that was trained for another one: `NotTested` when the model cannot be evaluated on it.

    The task is one of the kind of the task of the model, its corpus is read and has a test set,
    and its classes have names in common with the ones of the model: `NothingInCommon` when they
    have none. The examples are read by the script of the task that is tested.

    `columns` are the ones that the prompt of a decoder reads, {column: what it has}: the task
    gives the same ones to read, or `OtherColumns` says that it does not.
    """
    from ..corpus import store as corpus_store

    task = registry.load(name)
    if not same_kind(task_of_the_model, task):
        raise NotTested(f"{name} is not tested with a model of {trained_on}: its task is {task.kind}, and the one of the model is {task_of_the_model.kind}.")
    if columns is not None and not same_columns(task.inputs, columns):
        raise OtherColumns(f"{name} is not tested with a decoder of {trained_on}: the prompt of its run reads {read_by(columns)}, and the examples of {name} "
                           f"give {read_by(task.inputs)} to read.")
    dataset_name, subset = corpus_of(name)
    try:
        dataset = corpus_store.load(dataset_name, subset, data_dir, offline)
    except corpus_store.CorpusError as error:
        raise NotTested(str(error))
    if SPLIT not in dataset:
        raise NotTested(f"The corpus of {name} has no {SPLIT} set: its splits are {', '.join(dataset.keys())}.")
    examples = dataset[SPLIT]
    if max_test_samples:
        examples = examples.select(range(min(len(examples), max_test_samples)))

    of_the_model, of_the_corpus = list(labels_of_the_model or []), list(task.label_names(dataset) or [])
    if of_the_corpus and not in_common(of_the_corpus, of_the_model):
        raise NothingInCommon(f"{name} is not tested with a model of {trained_on}: the classes of its corpus ({', '.join(of_the_corpus)}) and the ones of the model "
                              f"({', '.join(of_the_model)}) have no name in common.")
    manifest = corpus_store.manifest_of(corpus_store.directory(dataset_name, subset, data_dir)) or {}
    return TestSet(name=name, task=task, examples=examples, of_the_model=of_the_model, of_the_corpus=of_the_corpus,
                   corpus=corpus_store.named_in_results(manifest))


def in_common(one, other):
    """The names that the classes of a corpus and the ones of a model share, but the one of the words that are in no entity."""
    return (set(one) & set(other)) - {OUTSIDE}


def in_results(task, value, labels):
    """What was expected for an example, or what was predicted, as the results of a run have it: a class by its name, as the run of a decoder writes it."""
    if task.decoder is None:
        return value
    from ..model import decoders

    return decoders.in_results(task, value, labels)


def named(predictions):
    """The names of classes that predictions have: the class of an example, or its several labels."""
    names = set()
    for prediction in predictions:
        names.update([prediction] if isinstance(prediction, str) else [name for name in prediction if isinstance(name, str)] if isinstance(prediction, (list, tuple)) else [])
    return names


def evaluate(loaded, read):
    """What a model predicts for a test set, and its scores. `loaded` is the model with what it predicts with, and `read` the test set.

    The model of an encoder is a `predictor.Predictor`. The one of a decoder is what its run asks
    with, which says what it predicts for the examples: `answered`, and what the results of the
    evaluation have of it (`drbenchmark.model.decoders.elsewhere`).

    The names that the scores are computed with are the classes of the model that the corpus has,
    or that the model predicted, then the ones of the corpus that the model does not have. A class
    that neither the corpus has nor the model predicted is in no score: several labels are scored
    one by one, and a label that nothing has would be one whose score is zero.
    """
    from . import predictor

    task, examples = read.task, list(read.examples)
    if hasattr(loaded, "answered"):
        predictions, more = loaded.answered(read)
    else:
        predictions, more = predictor.predictions_of(loaded.model, loaded.tokenizer, task, loaded.labels, examples, loaded.max_length, loaded.model_name), {}
    unknown = [label for label in read.of_the_corpus if label not in read.of_the_model]
    elsewhere = [label for label in read.of_the_model if label not in read.of_the_corpus] if read.of_the_corpus else []
    predicted = named(predictions)
    labels = [label for label in read.of_the_model if label not in elsewhere or label in predicted] + unknown
    references = [task.reference(example, labels, read.examples.features) for example in examples]
    identifiers = [example.get(task.id_column, index) for index, example in enumerate(examples)]
    return Evaluation(
        task=read.name,
        metrics=task.metrics(references, predictions, labels, identifiers),
        identifiers=identifiers,
        references=[in_results(task, reference, labels) for reference in references],
        predictions=[in_results(task, prediction, labels) for prediction in predictions],
        classes=labels if read.of_the_corpus else [], unknown=unknown, elsewhere=elsewhere, corpus=read.corpus, more=more)


def write(path, evaluation, of_the_run, run, digest):
    """Write the results of an evaluation, as the ones of a run are written: its scores, what was expected and what was predicted.

    `of_the_run` are the hyper-parameters of the run that trained the model, as its results have
    them, and `run` what its results say of itself, by its name: the score of its validation set that
    chose the model, what it was computed from, and its file. `digest` is the one of these results.
    The file is written next to its place, which then gets it at once: results that are there are whole.
    """
    from ..train.run import environment
    from ..train.trainer import np_encoder

    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    results = run.get("results")
    written = json.dumps({
        # An evaluation keeps no model: the one that it read is the one of its run
        "model_name": None,
        "evaluation": {
            TRAINED_ON: of_the_run["task"],
            "run": os.path.relpath(results, directory).replace(os.sep, "/") if results else None,
            "results_sha256": digest,
            "classes": evaluation.classes,
            "classes_that_the_model_does_not_have": evaluation.unknown,
            "classes_that_the_corpus_does_not_have": evaluation.elsewhere,
        },
        "metrics": evaluation.metrics,
        "hyperparameters": hyperparameters_of(of_the_run, evaluation.task),
        "validation": run.get("validation"),
        "environment": environment(),
        "hardware": run.get("hardware"),
        "sources": {"model": (run.get("sources") or {}).get("model"), "corpus": evaluation.corpus},
        "predictions": {
            "identifiers": evaluation.identifiers,
            "real_labels": evaluation.references,
            "system_predictions": evaluation.predictions,
        },
        **evaluation.more,
    }, ensure_ascii=False, indent=4, default=np_encoder)
    being_written = f"{path}.{os.getpid()}.tmp"
    with open(being_written, "w", encoding="utf-8") as f:
        f.write(written)
    os.replace(being_written, path)


def show(path, name, trained_on, write_line):
    """Write the scores of an evaluation whose results are written, as a run shows the ones of its own test set."""
    from ..train import display
    from ..train.runs import shown_scores

    with open(path, encoding="utf-8") as f:
        results = json.load(f)
    examples = len(results["predictions"]["real_labels"])
    display.scores_under(f"Test set of {name}: {examples} examples, with the model of {trained_on}", shown_scores(name, results["metrics"]), write_line)
    unread = (results.get("answers") or {}).get("unread")
    if unread is not None:
        # The answers of a decoder that could not be read as predictions, which are wrong ones: as its run says them of its own test set
        write_line(f"Answers that could not be read: {unread} of {examples}")
    said = results.get("evaluation") or {}
    if said.get("classes_that_the_model_does_not_have"):
        write_line(f"Classes of {name} that the model does not have, and never predicts: {', '.join(said['classes_that_the_model_does_not_have'])}")
    if said.get("classes_that_the_corpus_does_not_have"):
        write_line(f"Classes of the model that {name} does not have, and that are never right: {', '.join(said['classes_that_the_corpus_does_not_have'])}")
    write_line(f"Results: {display.shown_path(path)}")


def results_of(results_of_the_run, written=None):
    """What the results of a run have, and their digest: the ones of its file, or the text that a run is about to write there, `written`."""
    if written is None:
        with open(results_of_the_run, "rb") as f:
            content = f.read()
    else:
        content = written.encode("utf-8")
    return json.loads(content), hashlib.sha256(content).hexdigest()


def is_current(path, digest):
    """Whether the results of an evaluation are written, and are the ones of these results of a run: not the ones of a model that was trained before."""
    try:
        with open(path, encoding="utf-8") as f:
            return (json.load(f).get("evaluation") or {}).get("results_sha256") == digest
    except (OSError, ValueError, AttributeError):
        return False


def of_a_run(results_of_the_run, names, load, data_dir=None, offline=True, write_line=None, written=None, lenient=False, reads=None):
    """Evaluate the model of a run on the test set of each task that is named, and write the results of each evaluation: {task: file of its results}.

    An evaluation that is written for these results of the run is not computed again. `load` gives
    the model with what it predicts with, a `predictor.Predictor`: it is only called when an
    evaluation is to compute. `written` is the text of the results of a run that is about to write
    them: its evaluations are written first, so that a run whose results are there is tested.

    `NotTested` for a task that the model cannot be evaluated on. When the names are the ones of a
    list that several runs are given, `lenient`, a task that is not one for this model, `Unsuited`,
    is said and left: it is one of another run. Its corpus has no class of the model, or its
    examples do not give what the prompt of a decoder reads.

    `reads` gives what the model reads a test set with, a `Reader`, when it is known without the
    model: the model is then only loaded for a task that it is evaluated on, and a task that is not
    one for it is left before anything is loaded. A computed run that is given the list of several
    runs is started again with a task that it left: it leaves it again, at once. Without `reads`,
    the model says what it reads with, once it is loaded.
    """
    from ..train import display

    write_line = display.write if write_line is None else write_line
    run, digest = results_of(results_of_the_run, written)
    of_the_run, reader, loaded, done = run["hyperparameters"], None, None, {}
    for name in names:
        path = path_of(results_of_the_run, of_the_run, name)
        if not is_current(path, digest):
            if reader is None and reads is None:
                loaded = load()
            reader = (loaded if reads is None else reads()) if reader is None else reader
            try:
                read = test_set(name, reader.task, reader.labels, of_the_run["task"], data_dir, offline, of_the_run.get("max_test_samples"),
                                columns=getattr(reader, "columns", None))
            except Unsuited as unsuited:
                if not lenient:
                    raise
                write_line(str(unsuited))
                continue
            loaded = load() if loaded is None else loaded
            write(path, evaluate(loaded, read), of_the_run, {**run, "results": results_of_the_run}, digest)
        show(path, name, of_the_run["task"], write_line)
        done[name] = path
    return done


def suited(names, reader, trained_on, data_dir=None, offline=True):
    """The tasks, among the ones that are named, that are ones for what reads their test set: the ones that a run which is given a list says and leaves are not."""
    tasks = []
    for name in names:
        try:
            test_set(name, reader.task, reader.labels, trained_on, data_dir, offline, max_test_samples=1, columns=getattr(reader, "columns", None))
            tasks.append(name)
        except Unsuited:
            continue
    return tasks


def missing(results_of_the_run, names):
    """The tasks, among the ones that are named, that the model of a run was not evaluated on yet: its results are the ones of its file."""
    run, digest = results_of(results_of_the_run)
    return [name for name in names if not is_current(path_of(results_of_the_run, run["hyperparameters"], name), digest)]


def never_tested(results_of_the_run, name, data_dir=None):
    """Why the model of a computed run is surely not evaluated on a task, from what is read at once: None when it may be.

    The run kept no model, or the classes that its model has, in the configuration that is kept
    with it, share no name with any column of classes of the corpus of the task, as its manifest
    lists them. What only the libraries can tell is told by what evaluates: see `test_set`.

    The run of a decoder asks with its prompt: a task whose script gives other columns to read
    than the one of the run is not one for it. One that trained nothing kept nothing, and needs
    nothing: its model is asked again, after the examples that the run shows, with the classes of
    its corpus, which its manifest lists. The one of a decoder that was trained needs what it kept
    of its training, which names the classes of its task.
    """
    from ..corpus import store as corpus_store

    def classes_of(dataset, subset):
        """The columns of classes of a corpus that is saved, as its manifest lists them: the names of each."""
        manifest = corpus_store.manifest_of(corpus_store.directory(dataset, subset, data_dir)) if dataset else None
        return [names for names in ((manifest or {}).get("classes") or {}).values() if names]

    run, _ = results_of(results_of_the_run)
    of_the_run = run.get("hyperparameters") or {}
    of_a_decoder = of_the_run.get("architecture") == DECODER
    if of_a_decoder:
        read, given = columns_of(of_the_run.get("task")), columns_of(name)
        if read is not None and given is not None and not same_columns(read, given):
            return "its examples do not give what the prompt of the run reads"
    if of_a_decoder and of_the_run.get("method") in WITHOUT_TRAINING:
        of_the_model = classes_of(of_the_run.get("dataset"), of_the_run.get("subset"))
    elif run.get("model_name") is None:
        return "its run kept nothing of what it trained" if of_a_decoder else "its run kept no model"
    else:
        kept = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(results_of_the_run)), run["model_name"]))
        try:
            if of_a_decoder:
                with open(os.path.join(kept, DESCRIPTION), encoding="utf-8") as f:
                    labels = list(json.load(f).get("labels") or [])
            else:
                with open(os.path.join(kept, "config.json"), encoding="utf-8") as f:
                    labels = list((json.load(f).get("id2label") or {}).values())
        except (OSError, ValueError):
            return "what its run kept of its training is not there" if of_a_decoder else "the model that its run kept is not there"
        of_the_model = [labels] if labels else []
    columns = classes_of(*corpus_of(name))
    if columns and of_the_model and not any(in_common(names, labels) for names in columns for labels in of_the_model):
        return "the classes of its corpus and the ones of the model have no name in common"
    return None
