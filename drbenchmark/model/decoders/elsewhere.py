"""The model of the run of a decoder on the test set of another task: what the run asks with, for the examples of that task.

A run of a decoder has no model of its own as the one that an encoder is fine-tuned into. What it
has is what it asks with: its prompt, the names of the classes of its task, the examples of its
training set that it shows before each question (`one_shot`, `few_shot`), and the weights that it
trained (`full_finetuning`, `lora`, `qlora`, `dora`). The examples of the test set of another task
are asked with all of it, and the answers are read as the ones of the run are, with the classes of
its task: `predict.evaluation` scores them by the names of the classes, as the predictions of an
encoder, and writes the results of the evaluation. They also have the prompt, the answers as the
model wrote them and the examples that it was shown.

- The prompt of the run reads columns of an example: the other task has to give the same ones to
  read. A task that gives other ones is not one for this run, which says so and leaves it.
- A `semantic` run shows, before each example of the other task, the examples of its own training
  set that are the closest to it.
- A `zero_shot` run has nothing of its own: asked about the examples of another task, its model
  is the one of every run. It is given no task to test (`train.arguments`).

A run asks while it has its model in memory: `during`. A run that is computed asks again, with
the examples that it showed, which are chosen again in the same way, or with what it kept of its
training: `computed`. What it reads a test set with is known without its model, its task and the
names of its classes: a task that is not one for the run is left before anything is loaded. What
it asks with has to be what the run asked with: the corpus that gave its examples, by its
fingerprint, the examples themselves, the encoder that chose them, and the revision of its model.
"""

import dataclasses
import json
import os
import sys

from . import generation, in_context, prompts
from .. import methods, store as model_store
from ...corpus import store as corpus_store
from ...predict import evaluation
from ...task import registry
from ...train import display, trainer as training
from ...train.run import DESCRIPTION


@dataclasses.dataclass
class Semantic:
    """What a `semantic` run shows before each example of the test set of other tasks: {task: the examples of each of its examples}, and what describes its encoder."""
    of_each: dict
    encoder: dict


@dataclasses.dataclass
class Asked:
    """What the run of a decoder asks with: its model, as what evaluates reads it (`predict.evaluation.evaluate`)."""
    #: The task of the run, and the names of its classes: the ones that its answers are read with
    task: object
    labels: list
    model: object
    tokenizer: object
    prompt: object
    #: The examples that the run shows before every example, as `in_context.shown_to_the_model` gives them
    shown: list = dataclasses.field(default_factory=list)
    #: The ones of a run that shows the closest examples to each example
    semantic: Semantic = None
    #: The tokens that the model is given to think with before each answer, for a run that gives it some
    thinking: int = None
    #: What the model is on, for a run that is asked again: None for a run that asks while it is computed, on what its results say
    hardware: dict = None

    @property
    def columns(self):
        """The columns that the prompt of the run reads, {column: what it has}: a task that is tested gives the same ones to read."""
        return dict(self.task.inputs)

    def answered(self, read):
        """What the model predicts for the examples of a test set, and what the results of the evaluation have of it: its answers, its prompt and the examples that it was shown.

        The examples are asked as the ones of the run are, and their answers are read with the
        classes of its task: a prediction is what the run of the other task would write, by the
        names of these classes.
        """
        of_each, written = None, {}
        if self.semantic is not None:
            of_each = self.semantic.of_each[read.name]
            written = {"shots": {"encoder": self.semantic.encoder, "identifiers": [[example["identifier"] for example in of_one] for of_one in of_each]}}
        elif self.shown:
            written = {"shots": {"identifiers": [example["identifier"] for example in self.shown], "answers": [example["answer"] for example in self.shown]}}
        try:
            predictions, answers = in_context.read_answers(
                self.model, self.tokenizer, self.prompt, self.task, read.examples, self.labels, self.shown, of_each, self.thinking, f"Test set of {read.name}")
        except prompts.PromptError as error:
            raise evaluation.NotTested(str(error))
        described = {**self.prompt.described(), "chat_template": self.tokenizer.chat_template is not None}
        # A run that is asked again may be on another device than the one of its results, with weights in another precision
        on = {} if self.hardware is None else {"hardware": self.hardware}
        return predictions, {**on, "answers": answers, "prompt": described, **written}


def examples_of(args, task, labels, names=None):
    """The examples of the test set of each task that a run is asked to test its model on: {task: examples}.

    The tasks of the run, `--test`, or the ones that are named. A run that looks for the examples
    of its training set that are the closest to each of them reads them before its model is loaded.
    A task that is not one for this run is left: what evaluates says it.
    """
    read = {}
    for name in (getattr(args, "test", None) or ()) if names is None else names:
        try:
            read[name] = evaluation.test_set(name, task, labels, args.task, args.data_dir, args.offline, args.max_test_samples, columns=task.inputs).examples
        except evaluation.Unsuited:
            continue
    return read


def shown_to_each_of(task, prompt, train, tests, number, labels, args):
    """What a `semantic` run shows before each example of several test sets, and what describes its encoder: ({name of the set: the examples of each of its examples}, encoder).

    The encoder is loaded once, and reads each test set by itself: what one is shown does not
    depend on the other ones. See `in_context.shown_to_each_of`.
    """
    of_each, encoder = in_context.shown_to_each_of(task, prompt, train, list(tests.values()), number, labels, args)
    return dict(zip(tests, of_each)), encoder


def during(run, task, model, tokenizer, prompt, labels, shown=(), semantic=None, write_line=None):
    """What evaluates the model of a run on the test set of the tasks that it names, `--test`, once the text of its results is built: None for a run that names none.

    The model is the one that the run has in memory, with what it asked its own test set with.
    The evaluations are the ones of the results that the run is about to write: see `predict.evaluation.of_a_run`.
    """
    names = getattr(run.args, "test", None)
    if not names or task is None:
        return None
    asked = Asked(task, labels, model, tokenizer, prompt, list(shown), semantic, getattr(run.args, "thinking", None))

    def test(written):
        try:
            evaluation.of_a_run(run.path, names, lambda: asked, run.args.data_dir, run.args.offline, write_line, written=written, lenient=True)
        except evaluation.NotTested as error:
            sys.exit(str(error))

    return test


def changed(read, now):
    """Whether what a run read is known to be another thing than what is read now: two values that are both known, and differ."""
    return read is not None and now is not None and read != now


def named_at(described):
    """A model as a message names it with its revision, from what describes it in the results of a run: `name at the revision 0a1b`, or `name without a revision` for a directory."""
    revision = described.get("revision")
    return f"{described.get('name')} {'without a revision' if revision is None else f'at the revision {revision}'}"


def computed_again(path):
    """What ends the message of a run that cannot be asked again as it was: what computes it again."""
    return f"The run is computed again, and tested, once its results are removed: {display.shown_path(path)}"


def kept_directory(results, path):
    """The directory where a run kept what it trained, from its results and their file: None for a run that kept nothing."""
    kept = results.get("model_name")
    return None if kept is None else os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), kept))


def corpus_of(args, task, results, path):
    """The corpus of a computed run, which gives the examples that it shows and the names of its classes: `NotTested` when it is not the one that the run read.

    The results of a run have the fingerprint of the examples of its corpus, and the manifest of
    the corpus the one of its examples now.
    """
    try:
        dataset = corpus_store.load(task.dataset, args.subset, args.data_dir, args.offline)
    except corpus_store.CorpusError as error:
        raise evaluation.NotTested(str(error))
    manifest = corpus_store.manifest_of(corpus_store.directory(task.dataset, args.subset, args.data_dir)) or {}
    if changed(((results.get("sources") or {}).get("corpus") or {}).get("fingerprint"), manifest.get("fingerprint")):
        raise evaluation.NotTested(f"The corpus of {args.task} is not the one that the run read: its examples changed since the run. {computed_again(path)}")
    return dataset


def check_revision(args, results, loaded, path):
    """`NotTested` when the model that a computed run is asked again with is known not to be the one that the run read: the revision of its repository is another one."""
    read = ((results.get("sources") or {}).get("model") or {}).get("revision")
    now = model_store.revision_of(model_store.Model(args.model, args.model_name, args.hub_model_name), loaded)
    if changed(read, now):
        raise evaluation.NotTested(f"The model of the run, {args.model}, is not the one that the run read: its revision was {read}, and it is {now} now. {computed_again(path)}")


@dataclasses.dataclass
class Computed:
    """A computed run of a decoder, which is asked about the test set of other tasks: what it reads a test set with, and what gives what it asked with.

    The task, its columns and the names of the classes are known without the model of the run: it
    is a `predict.evaluation.Reader`. `asked` loads the rest, when a task is to evaluate.
    """
    args: object
    #: The file of the results of the run, and what it has
    path: str
    results: dict
    task: object
    labels: list
    prompt: object
    #: The corpus of the run: None for a run that kept the names of its classes with what it trained, and does not read it again
    dataset: object = None

    @property
    def columns(self):
        """The columns that the prompt of the run reads, {column: what it has}."""
        return dict(self.task.inputs)

    def asked(self, names):
        """What the run asked with, to ask it about the test set of the tasks that are named: an `Asked`. `NotTested` says why it cannot be asked.

        The examples that the run showed are chosen again, as the run chose them: they are the ones
        of its results, with their answers and the encoder that chose them, or the run is not
        tested. The model is the one of the run, as it is, or with what the run kept of its
        training: a run that kept nothing of it is not tested.
        """
        from . import fine_tuning

        args, results, task, labels, prompt = self.args, self.results, self.task, self.labels, self.prompt
        shown, semantic = [], None
        selection = getattr(args, "shot_selection", None)
        try:
            if args.shots and selection == methods.SEMANTIC:
                # The encoder reads the sets before the model is loaded, as in the run
                tests = examples_of(args, task, labels, names)
                semantic = Semantic(*(shown_to_each_of(task, prompt, self.dataset["train"], tests, args.shots, labels, args) if tests else ({}, None)))
            elif args.shots:
                shown = in_context.shown_to_the_model(task, prompt, self.dataset["train"], args.shots, args.seed, labels, selection)
        except prompts.PromptError as error:
            raise evaluation.NotTested(str(error))
        before = results.get("shots") or {}
        again = {"identifiers": [example["identifier"] for example in shown], "answers": [example["answer"] for example in shown]}
        if shown and any(changed(before.get(name), again[name]) for name in again):
            raise evaluation.NotTested(
                f"The examples that the run showed to its model are not the ones that its training set gives now: the corpus of {args.task} changed since the run. "
                f"{computed_again(self.path)}")
        if semantic is not None and changed(before.get("encoder"), semantic.encoder):
            raise evaluation.NotTested(
                f"The encoder that chose the examples of the run is not the one that the run read: {named_at(before['encoder'])} for the run, and "
                f"{named_at(semantic.encoder)} now. {computed_again(self.path)}")

        if args.method in methods.WITHOUT_TRAINING:
            training.check_copies(args, task.dataset)
            tokenizer, model, hardware = generation.load(args)
            check_revision(args, results, model, self.path)
        else:
            directory = kept_directory(results, self.path)
            if directory is None:
                raise evaluation.NotTested(
                    f"The run kept nothing of what it trained, which cannot be asked about {', '.join(names)}: `--keep_model true` keeps it. {computed_again(self.path)}")
            if not os.path.isfile(os.path.join(directory, DESCRIPTION)):
                raise evaluation.NotTested(f"What the run kept of its training is not in {display.shown_path(directory)} any more: its model cannot be asked about {', '.join(names)}.")
            matrices = os.path.isfile(os.path.join(directory, fine_tuning.OF_ADAPTERS))
            if matrices:
                # The model that the small matrices are added to is read again: the directory has all the weights otherwise
                training.check_copies(args, task.dataset, of_the_corpus=False)
            try:
                tokenizer, model, hardware = fine_tuning.kept_by(args, directory)
            except (OSError, ValueError) as error:
                raise evaluation.NotTested(
                    f"What the run kept of its training cannot be loaded from {display.shown_path(directory)}, and its model cannot be asked about {', '.join(names)}: {error}")
            if matrices:
                check_revision(args, results, model, self.path)
        return Asked(task, labels, model, tokenizer, prompt, shown, semantic, getattr(args, "thinking", None), hardware)


def computed(args, path):
    """A computed run of a decoder, from its arguments and the file of its results: a `Computed`. `NotTested` when what the run read cannot be read again.

    The task is the one of the script of the run, and the prompt the one of its arguments. The
    names of the classes are the ones that the run wrote with what it kept of its training, or
    the ones of its corpus, which is then the one that the run read: a run that shows examples
    reads them there again. Nothing of the model is loaded.
    """
    with open(path, encoding="utf-8") as f:
        results = json.load(f)
    task = registry.load_script(os.path.realpath(sys.argv[0]))
    try:
        prompt = prompts.of_a_run(args)
    except prompts.PromptError as error:
        raise evaluation.NotTested(str(error))
    description = None
    if args.method not in methods.WITHOUT_TRAINING and results.get("model_name") is not None:
        try:
            with open(os.path.join(kept_directory(results, path), DESCRIPTION), encoding="utf-8") as f:
                description = json.load(f)
        except (OSError, ValueError):
            # What is not there is said when the model is to load: the classes of the corpus tell first whether a task is one for the run
            pass
    if isinstance(description, dict) and "labels" in description:
        return Computed(args, path, results, task, description["labels"], prompt)
    dataset = corpus_of(args, task, results, path)
    return Computed(args, path, results, task, task.label_names(dataset), prompt, dataset)
