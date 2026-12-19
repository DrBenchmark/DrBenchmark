#!/usr/bin/env python3

# Copyright  2023 Yanis Labrak (Avignon University - LIA)
#            2023 Mickael Rouvier (Avignon University - LIA)
# Apache 2.0

"""Steps shared by the runs of every kind of task: the ones of a fine-tuning, and the ones of every run, which are its start and its results."""

import os
import sys
import json
import shutil
import hashlib
import logging
import warnings
import dataclasses

import numpy as np
from transformers import set_seed
from packaging.version import parse as parse_version
from transformers import __version__ as transformers_version

from . import arguments, display, distributed, optimizers, progress
from .. import paths
from ..corpus import registry as corpus_registry, sources as corpus_sources, store as corpus_store
from ..metrics import registry as scores_registry
from ..model import methods, store as model_store
from ..task import registry as task_registry
from ..task.base import model_of
from .run import COMPUTED, DESCRIPTION, Run, create_run_name, environment, get_model_path, get_run_path, report_status
from .runs import described_limits, limits_of, main_scores, shown_scores


# `transformers` loads the library `peft` with its Trainer, when it is installed. The last versions of `peft` before 1.0 warn,
# each time they are loaded, that 1.0 will need transformers 5: `requirements.txt` bounds the two libraries together, and
# a run does not have to say it
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Support for Transformers", category=FutureWarning)
    from transformers import Trainer as TrainerOfTheLibrary, TrainingArguments

transformers_version = parse_version(transformers_version)


def order_seed(seed):
    """The seed of what draws the order of the examples of each epoch, for the seed of a run: a digest of it, which does not depend on the machine.

    The library draws the order of an epoch with a seed plus the number of the epoch. With the seed of
    the run itself, the second epoch of a run would have the order of the first epoch of the run of
    the next seed, and the seeds of the runs of a task follow each other: 0, 1, 2, 3. The digests of
    two seeds are as far from each other as two numbers that are drawn.
    """
    return int.from_bytes(hashlib.sha256(f"order of the examples|{seed}".encode()).digest()[:4], "big")


class Trainer(TrainerOfTheLibrary):
    """The Trainer of the library, whose examples are in the order of `data_seed` with every version of the libraries.

    The recent versions of the libraries give `data_seed` to what draws the order of the examples of
    each epoch. The earlier ones do not read it: what draws the order takes, when it is created, the
    seed that torch was given last, which is the seed of the run. It is created here while this seed
    is the one of the order. What torch draws next, as what a training drops, is left as it was: it is
    still drawn with the seed of the run.

    Its optimizer is the one that its run asks for, `--optimizer`, when the run asks for one: the
    arguments of the Trainer have its name, see `arguments_of_the_trainer`. The library builds its
    AdamW for the run that asks for none.
    """

    def get_train_dataloader(self):
        import torch

        if self.args.data_seed is None:
            return super().get_train_dataloader()
        state = torch.get_rng_state()
        torch.default_generator.manual_seed(self.args.data_seed)
        try:
            return super().get_train_dataloader()
        finally:
            torch.set_rng_state(state)

    def create_optimizer(self):
        # The library calls this when the training starts, once the model is on what it is trained on, and builds
        # an optimizer when the Trainer has none
        asked = getattr(self.args, optimizers.OF_THE_RUN, None)
        if self.optimizer is None and asked in optimizers.BUILT:
            self.optimizer = optimizers.create(asked, self)
        return super().create_optimizer()


def check_copies(args, dataset=None, of_the_corpus=True):
    """Stop the script when the corpus or the model of its run cannot be read, and say what to do.

    A corpus of the HuggingFace Hub that is not saved is downloaded and saved, and a model
    without a copy is read from the Hub: in offline mode they have to be there already.
    Otherwise `load_from_disk` and `from_pretrained` fail on a directory that they do not
    find, without a word about the commands that save them. The copy of a model that lost
    one of its files stops the script too, as a model that the libraries which are installed
    are too old to load and a model whose own code may not be executed. A copy that an earlier
    version saved is said.

    The model alone is looked at without `of_the_corpus`: a computed run that is asked again with
    what it kept of its training does not read its corpus.
    """
    dataset = dataset or args.dataset
    missing, downloaded = [], []
    corpus = corpus_registry.find(dataset)
    on_the_hub = corpus is not None and corpus.source is not None
    if of_the_corpus and corpus_store.saved_directory(dataset, args.subset, args.data_dir) is None and (args.offline or not on_the_hub):
        missing.append(corpus_store.not_saved(dataset, args.subset, args.data_dir))
        if on_the_hub:
            downloaded.append("the corpus")
    model = model_store.Model(args.model, args.model_name, args.hub_model_name)
    if model_store.missing(model, args.offline) is not None:
        missing.append(model_store.missing(model, args.offline))
        downloaded.append("the model")
    elif model_store.damaged(model) is not None:
        # A copy is read whenever it is there, with or without the network
        missing.append(model_store.damaged(model))
    elif model_store.too_recent(model) is not None:
        # The tokenizer of such a model, or its configuration, fails with an error that does not say so
        missing.append(model_store.too_recent(model))
    elif model_store.untrusted_code(model) is not None:
        # The library would ask whether to execute the code of the model, and wait for an answer
        missing.append(model_store.untrusted_code(model))
    elif model_store.earlier(model) is not None:
        logging.warning(model_store.earlier(model))
    if not missing:
        return
    if downloaded:
        missing.append(f"To download {' and '.join(downloaded)} instead, give `--offline false` or set `offline: False` in {paths.CONFIG_FILE}.")
    sys.exit("\n\n".join(missing))


def code_options(args):
    """What `from_pretrained` is given about the code of the model of a run: see `model.store.code_options`."""
    return model_store.code_options(model_store.Model(args.model, args.model_name, args.hub_model_name))


def start(dataset_name, task=None, args=None):
    """Parse the command line, fix the seed and load the corpus, for the run of a `task`.

    The corpus is read where it is saved, `<data_dir>/<corpus>/<subset>/`: it is first downloaded
    there when it is not, unless the run is in offline mode. The script stops, and says which
    command saves them, when the corpus or the model cannot be read. It stops too, before it reads
    them, when the run asks for an optimizer that the torch which is installed does not have.
    `args` are the arguments of the run, when what starts it read them already.
    """
    if args is None:
        args = arguments.arguments_of_the_run()
    # The names are computed now: they depend on the arguments, which a script may change later
    name = create_run_name(args)
    path = get_run_path(args)
    model_path = get_model_path(args)

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO
    )
    logging.info(f"Working directory: {os.getcwd()}")

    set_seed(args.seed)
    optimizers.stop_if_not_installed(getattr(args, "optimizer", None))
    check_copies(args, dataset_name)
    try:
        dataset = corpus_store.load(dataset_name, args.subset, args.data_dir, args.offline)
    except corpus_store.CorpusError as error:
        sys.exit(str(error))
    manifest = corpus_store.manifest_of(corpus_store.directory(dataset_name, args.subset, args.data_dir)) or {}
    corpus = corpus_store.named_in_results(manifest)
    check_tests(args, task, dataset)

    return Run(args=args, dataset=dataset, name=name, path=path, model_path=model_path, task=task, corpus=corpus)


def check_tests(args, task, dataset):
    """Stop a run whose model cannot be evaluated on a task that it is asked to test it on, `--test`, before it trains anything.

    The corpus of each of these tasks is read and has a test set: what is wrong is said now, and
    not once the model is trained. A task whose corpus has no class of the corpus of the run is not
    one that this model is tested on: it is said, and left. A command gives one list of tasks to
    the runs of several tasks of one kind, and each of them tests its model on the ones that it can.
    The run of a decoder asks with its prompt: a task that does not give the columns that this
    prompt reads is said and left too.
    """
    names = getattr(args, "test", None)
    if not names or task is None:
        return
    from ..predict import evaluation

    tested = []
    columns = task.inputs if getattr(args, "architecture", None) == methods.DECODER else None
    try:
        for name in names:
            try:
                evaluation.test_set(name, task, task.label_names(dataset), args.task, args.data_dir, args.offline, max_test_samples=1, columns=columns)
                tested.append(name)
            except evaluation.Unsuited as unsuited:
                # The processes that share a training are this script too: the run says it once, and not each of them
                if not distributed.is_worker():
                    display.write(str(unsuited))
    except evaluation.NotTested as error:
        sys.exit(str(error))
    args.test = tested or None


def at_most(split, number, option, name):
    """The first `number` examples of a split: all of them when it has fewer, and a line that says so.

    `--max_*_samples` give a maximum. One value is given to every task, whose splits have
    from tens to thousands of examples.
    """
    if number > len(split):
        logging.info(f"`--{option} {number}`: the {name} set has {len(split)} examples, all of them are used.")
    return split.select(range(min(len(split), number)))


def has_validation(run):
    """Whether the corpus of a run has a validation set. The model that the run keeps is chosen on it: without one, it is the model of its last epoch."""
    return "validation" in run.dataset


def as_tensors(splits, removed):
    """The splits of a run as a model reads them: without the columns that it does not read, in the tensors of the library that trains.

    The validation set of a corpus that has none stays None.
    """
    kept = [None if split is None else split.remove_columns(removed) for split in splits]
    for split in kept:
        if split is not None:
            split.set_format("torch")
    return kept


def prepare_splits(run, function, scored=None, **map_kwargs):
    """Apply `function` to the splits and select the examples that are used.

    `scored` is the function of the validation and test sets, when what a model is scored on is
    not built as what it learns: `function` is applied to every split without it.

    The training set is shuffled, always in the same way, then cut according to
    `--train_ratio` and `--max_train_samples`: its first examples are kept. The validation
    and test sets are cut by `--max_val_samples` and `--max_test_samples`, in their order.
    The run stops when `--train_ratio` keeps no example of the training set. The validation
    set is None for a corpus that has none.
    """
    args, dataset = run.args, run.dataset

    train = dataset["train"].map(function, **map_kwargs).shuffle(seed=42).shuffle(seed=42).shuffle(seed=42)
    if args.train_ratio != 1.0:
        kept = int(len(train) * args.train_ratio)
        if kept < 1:
            sys.exit(
                f"`--train_ratio {args.train_ratio}` keeps no example of the training set, which has {len(train)} examples: "
                "give a larger proportion, or a number of examples with `--max_train_samples`.")
        train = train.select(range(kept))
    if args.max_train_samples:
        train = at_most(train, args.max_train_samples, "max_train_samples", "training")

    validation = None
    if has_validation(run):
        validation = dataset["validation"].map(scored or function, **map_kwargs)
        if args.max_val_samples:
            validation = at_most(validation, args.max_val_samples, "max_val_samples", "validation")

    test = dataset["test"].map(scored or function, **map_kwargs)
    if args.max_test_samples:
        test = at_most(test, args.max_test_samples, "max_test_samples", "test")

    return train, validation, test


def half_precision(args):
    """What the Trainer is told of a run that asks for half precision: the run stops, and says why, where it is not computed on a GPU.

    The numbers of 16 bits are the ones of the computations that do not need more (`fp16`, automatic
    mixed precision): the weights stay in single precision, and so does the model that the run keeps.
    """
    import torch

    # The processes of a shared training that is tried on the CPU train there: the run that starts them stops before it does
    on_cpu = args.devices == "cpu" or (distributed.processes(args) > 1 and distributed.on_cpu())
    if on_cpu or not (torch.cuda.is_available() or torch.backends.mps.is_available()):
        sys.exit("`--half_precision true` computes with numbers of 16 bits on a GPU, and this run is computed on the CPU: "
                 "without the option, the run is the one in single precision.")
    return {"fp16": True}


def training_arguments(run, metric_for_best_model, **kwargs):
    """Arguments of the Trainer: one evaluation per epoch, and the best checkpoint is kept.

    A corpus may have no validation set: nothing is then evaluated while the model is trained, no
    checkpoint is written, and the model that the run keeps is the one of its last epoch.

    The best checkpoint is the one of the highest score of the validation set, unless the lowest
    value of this score is the best one: an error, as the RMSE that the script of a task may name.
    The library takes every score for one whose highest value is the best, but a loss: it is told otherwise.

    `metric_for_best_model` is the score of the task. A run that is given another one, `--selection_metric`,
    chooses its checkpoint on it: what the task says of its own score, as that its highest value is
    the best one, is not said of this one. See `stop_if_named_as_the_run_of_the_task` for the run of
    a task of one's own that could not be told from the run of its task.

    The batch size is the one of the task on one device. The processes of a distributed
    training share each batch: each of them reads its part of it.
    """
    args = run.args
    os.makedirs(args.output_dir, exist_ok=True)
    if getattr(args, "selection_metric", None) is not None:
        stop_if_named_as_the_run_of_the_task(args, metric_for_best_model, getattr(getattr(run, "task", None), "one_answer", False))
        metric_for_best_model = args.selection_metric
        kwargs = {name: value for name, value in kwargs.items() if name != "greater_is_better"}
    if scores_registry.lower_is_better(metric_for_best_model):
        kwargs = {"greater_is_better": False, **kwargs}
    train_batch_size = args.batch_size
    if distributed.is_worker():
        distributed.check_devices(args)
        train_batch_size = args.batch_size // distributed.processes(args)
    if args.devices == "cpu" or (distributed.is_worker() and distributed.on_cpu()):
        # Neither a GPU nor the one of a Mac, which hiding the GPUs does not hide
        kwargs = {"use_cpu": True, **kwargs}
    if getattr(args, "half_precision", None):
        kwargs = {**half_precision(args), **kwargs}
        try:
            return arguments_of_the_trainer(run, args, metric_for_best_model, train_batch_size, kwargs)
        except ValueError as error:
            # The earlier versions of the library only compute in half precision on a GPU of NVIDIA, and say so in an error
            if "fp16" not in str(error).lower():
                raise
            sys.exit(f"`--half_precision true`: transformers {transformers_version} only computes with numbers of 16 bits on a GPU of NVIDIA, "
                     "which this machine does not have. Without the option, the run is the one in single precision.")
    return arguments_of_the_trainer(run, args, metric_for_best_model, train_batch_size, kwargs)


def stop_if_named_as_the_run_of_the_task(args, of_the_script, one_answer=False):
    """Stop a run that is given a score for its model and has the name of the run of its task, when the task chooses its model on another score.

    The epoch that a run keeps is in its name. What reads the arguments of a run decides it before the
    script of the task is loaded, from the name of the task: a run that is given the score of the
    kind of its task says what the run of the task says, and has its name. `of_the_script` is the
    score that the script of the task names, which may be another one for a task of one's own: the
    two runs then keep two epochs under one name, and the second one would be taken for the first.

    `one_answer`: the task is questions of one's own that have one right answer. Their script
    chooses on their accuracy, and the score of their kind is the Hamming score, which is the same
    number: the run that is given it is the run of the task, and keeps its epoch.
    """
    task = getattr(args, "task", None) or ""
    # Without a task, there is no run of the task to be taken for
    if (not task or scores_registry.same_score(args.selection_metric, of_the_script, one_answer)
            or getattr(args, "kept_epoch", None) != scores_registry.kept_epoch_of(task)):
        return
    sys.exit(
        f"`selection_metric`: the script of {task} chooses its checkpoint on `{of_the_script}`, and a run that is given `{args.selection_metric}` has the name of "
        "the run of the task, which keeps another epoch: its results would be taken for the ones of that run. Remove this score from the script, and give "
        f"it to the task in its YAML file, `selection_metric: {of_the_script}`: its runs then say which epoch they keep.")


def stop_if_not_computed(run, trainer, error):
    """Stop a run whose training does not compute the score that chooses its model, and say the ones that it computes.

    The library looks for this score once the first epoch is evaluated, and fails on its name
    (`error`): the one of a task of one's own, whose name does not say everything that its training
    computes, or of a script that names a score that its validation does not have.
    """
    chosen = trainer.args.metric_for_best_model
    # The name of the score, between quotes, as the library writes the one that it does not find
    if not chosen or f"'eval_{chosen.removeprefix('eval_')}'" not in str(error):
        return
    evaluations = [entry for entry in trainer.state.log_history if "eval_loss" in entry]
    computed = [name[len("eval_"):] for name in (evaluations[-1] if evaluations else {}) if name.startswith("eval_") and name not in progress.NOT_SCORES]
    sys.exit(f"`{chosen}` is not a score that the training of {run.args.task} computes on its validation set: it computes "
             f"{', '.join(computed + [scores_registry.LOSS])}. The model of a run is chosen on one of them.")


def arguments_of_the_trainer(run, args, metric_for_best_model, train_batch_size, kwargs):
    """The arguments of the Trainer of a run, with the ones of its kind of run.

    The seed of the run is the one of its training: the Trainer seeds again what draws random numbers
    when it is created, with its own seed, which is 42 unless it is given one. A run that only seeds
    what it draws before, as the weights that are added to its model, is trained with the order of the
    examples and the dropout of this seed, whatever its own: every run of a task then reads its
    examples in the same order. The order of the examples is drawn with another seed, see `order_seed`.

    This seed is given to the arguments once they are created. The library refuses it among them with
    an accelerate that does not read it, before 1.1, and the Trainer of a run does not need accelerate
    to read it: see `Trainer`.

    The optimizer that the run asks for is named to the Trainer in the same way, by an attribute of
    its arguments that the library does not have: the Trainer builds it when its training starts.
    """
    evaluated = has_validation(run)
    # Each epoch is evaluated and saved, or none is: the model of the last epoch is the one that the run has when its training ends
    each = "epoch" if evaluated else "no"
    arguments = TrainingArguments(
        run.checkpoints,
        seed=args.seed,
        **{'eval_strategy' if transformers_version >= parse_version('4.41') else 'evaluation_strategy': each},
        save_strategy=each,
        # The loss of the training is logged with each evaluation: a line of what the run shows, see `progress`
        logging_strategy="epoch",
        learning_rate=args.learning_rate,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=args.batch_size,
        # The weights are updated every `gradient_accumulation_steps` batches:
        # the effective batch size is `batch_size * gradient_accumulation_steps`
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        load_best_model_at_end=evaluated,
        metric_for_best_model=metric_for_best_model if evaluated else None,
        push_to_hub=False,
        save_only_model=True,
        save_total_limit=1,
        report_to='none',
        **kwargs,
    )
    arguments.data_seed = order_seed(args.seed)
    setattr(arguments, optimizers.OF_THE_RUN, getattr(args, "optimizer", None))
    return arguments


# What the libraries say of a half precision that they do not compute on a device, in the error of a Trainer that is created
ABOUT_HALF_PRECISION = ("fp16", "mixed precision", "grad scaler", "autocast")


def create_trainer(model, training_args, train_dataset, eval_dataset, tokenizer, compute_metrics, **kwargs):
    """The Trainer of a run.

    A run in half precision that is not on a GPU of NVIDIA is computed by what accelerate and torch
    know of its device, the GPU of a Mac: they say so in an error when they do not, and the run
    stops with it.
    """
    try:
        return Trainer(
            model,
            training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            **{'processing_class' if transformers_version >= parse_version('4.46') else 'tokenizer': tokenizer},
            compute_metrics=compute_metrics,
            **kwargs,
        )
    except ValueError as error:
        said = str(error)
        if not training_args.fp16 or training_args.device.type == "cuda" or not any(words in said.lower() for words in ABOUT_HALF_PRECISION):
            raise
        sys.exit(f"`--half_precision true`: the libraries that are installed do not compute with numbers of 16 bits on this machine ({said.rstrip('.')}). "
                 "Without the option, the run is the one in single precision.")


def hardware(run, trainer):
    """What a run is trained on: the device, its GPUs and how many processes share the training.

    Two runs that have the same arguments are not computed in the same way on every machine: a
    training does not give the same numbers on a CPU, on a GPU and on several of them.
    """
    import torch

    device = trainer.args.device.type
    gpus = torch.cuda.device_count() if device == "cuda" else 0
    return {
        "device": device,
        "gpus": [torch.cuda.get_device_name(index) for index in range(gpus)],
        "processes": distributed.processes(run.args),
        "strategy": run.args.strategy,
    }


# What the config of a model says of its special tokens: the id of its padding token, and the ones of the first and of the last token of a text
SPECIAL_IDS = ("pad_token_id", "bos_token_id", "eos_token_id")


def special_ids(model):
    """The ids that the config of a model gives to its special tokens: {name: id}, and nothing for what has no config.

    Read before a training, they are the ones that the model was built with.
    """
    config = getattr(model, "config", None)
    return {} if config is None else {name: getattr(config, name, None) for name in SPECIAL_IDS}


def keep_special_ids(model, built_with):
    """Give the config of a model the ids of its special tokens that the model was built with, where its training changed them: {name: (id that the training gave, id of the model)}.

    When a training starts, the library gives the config of the model the ids of its tokenizer where
    they differ, and says so (`The tokenizer has new PAD/BOS/EOS tokens`). The config alone changes. A
    model of the kind of RoBERTa counts the positions of its tokens from the id of its padding token,
    which it read in its config when it was built: the run trains and tests it with this id, and a
    model that is kept with the one of the tokenizer counts from it once it is loaded again. Every
    token then has another position: the kept model does not predict what its run predicted, and a
    text as long as the run cuts it has positions that the model does not have. AliBERT is such a
    model, whose config says 1 and whose tokenizer 4. The model that a run keeps is the one that it
    tested: its config says what it was built with.
    """
    config = getattr(model, "config", None)
    changed = {name: (getattr(config, name, None), of_the_model) for name, of_the_model in built_with.items() if getattr(config, name, None) != of_the_model}
    for name, (_, of_the_model) in changed.items():
        setattr(config, name, of_the_model)
    return changed


def train(run, trainer, saved=True):
    """Train, then replace the checkpoints by the best model.

    A run that is shared between several GPUs is trained by processes that it starts: see
    `distributed`. This function is then what each of them does, and what the run does with
    what they leave. `saved` is whether the best model is written where a run keeps its model: a
    run that keeps none evaluates the model that it has in memory, which is given the weights
    that its processes trained when it has some.

    The model of an encoder keeps, in its config, the ids of the special tokens that it was built
    with: see `keep_special_ids`. A decoder is left the ones of its tokenizer, which the library
    gives it: it writes with them, and counts no position from them.
    """
    kind = scores_registry.scored_as(run.args.task or "")
    progress.follow(trainer, kind.validation if kind is not None else ())
    if distributed.processes(run.args) > 1 and not distributed.is_worker():
        # The GPU of the run is left to the processes while they train
        device = trainer.model.device
        trainer.model.to("cpu")
        distributed.release()
        distributed.train(run)
        trainer.model.to(device)
        run.hardware = distributed.take(run, trainer, saved)
    else:
        # A run that keeps no model is left the weights that its processes train. They are named before the training:
        # what they are does not depend on what the libraries do with a model once they have loaded its best weights
        left = distributed.trained(trainer.model) if distributed.is_worker() and not saved else None
        # What the config of the model says of its special tokens, before the library gives it the ids of the tokenizer
        built_with = {} if getattr(run.args, "architecture", None) == methods.DECODER else special_ids(trainer.model)
        try:
            trainer.train()
        except KeyError as error:
            stop_if_not_computed(run, trainer, error)
            raise
        given_back = keep_special_ids(trainer.model, built_with)
        # The processes that share a training are this script too: the run says it once, and not each of them
        if given_back and not distributed.is_worker():
            logging.info("The model keeps the ids of the special tokens that it was built with, and not the ones of its tokenizer, which the library gave to its config: "
                         + ", ".join(f"{name} {of_the_model} (tokenizer: {given})" for name, (given, of_the_model) in given_back.items()))
        if has_validation(run):
            # The model that is kept, on the validation set that chose it
            trainer.evaluate()

        if saved:
            trainer.save_model(run.model_path)
        run.hardware = hardware(run, trainer)
        if distributed.is_worker():
            # The processes of a distributed training only train: the run that started them evaluates and writes
            distributed.leave(run, trainer, run.hardware, left)
            sys.exit(0)
    # A run that evaluated nothing wrote no checkpoint: its directory is only there when the library made it
    if os.path.isdir(run.checkpoints):
        shutil.rmtree(run.checkpoints)


def np_encoder(object):
    if isinstance(object, np.generic):
        return object.item()


def validation_score(trainer):
    """The score that chose the checkpoint which is kept: it is computed on the validation set. None for a run whose corpus has none, which keeps the model of its last epoch."""
    if trainer.args.metric_for_best_model is None:
        return None
    return {"metric": trainer.args.metric_for_best_model, "score": trainer.state.best_metric}


def sources(run, loaded=None):
    """What the run was computed from: the revision of its model, and the corpus that it read.

    Two runs that have the same arguments may not have read the same model, or the same
    examples: a model and a corpus of the HuggingFace Hub change with their repositories. The
    revision of the model is the commit of its repository, None for a model that is a directory;
    the corpus has its source, with its revision, and the fingerprint of its examples. `loaded`
    is the model as the run loaded it.
    """
    args = run.args
    model = model_store.Model(args.model, args.model_name, args.hub_model_name)
    return {
        "model": {"name": args.model, "revision": model_store.revision_of(model, loaded)},
        "corpus": run.corpus,
    }


def language_of_the_card(run):
    """The lines of the card of a kept model that say its language: the one of the corpus of the run, when the corpus says it.

    A code that YAML does not read as a text, as `no` for Norwegian, is quoted.
    """
    import yaml

    language = (getattr(run, "corpus", None) or {}).get("language")
    if not language:
        return []
    return [f"language: {language}" if yaml.safe_load(language) == language else f'language: "{language}"']


def in_another_language(task):
    """What the card of a kept model says of a task in another language than the one of its corpus, after what it says of the task: a sentence, or nothing for another task."""
    of_the_table, language = task_registry.of_the_benchmark(task or ""), task_registry.language_of(task or "")
    # A task of one's own is named as its author likes: nothing is said of what follows `@` in its name
    if task == of_the_table or not task_registry.is_task(task or ""):
        return ""
    whose = "of the benchmark" if task_registry.language_of(of_the_table) == task_registry.FRENCH else f"of a corpus in `{task_registry.language_of(of_the_table)}`"
    return f" `{task}` is the task `{of_the_table}` {whose} in another language of its corpus: `{language}`."


def whose_task(task):
    """What the card of a kept model says a task is a task of: the benchmark, which is in French, or the toolkit of the benchmark for a corpus in another language."""
    repository = "[DrBenchmark](https://github.com/DrBenchmark/DrBenchmark),\na benchmark of French biomedical language understanding"
    language = task_registry.language_of(task_registry.of_the_benchmark(task or ""))
    return f"of {repository}" if language == task_registry.FRENCH else f"of the toolkit of {repository}, for a corpus in `{language}`"


def optimizer_of(args):
    """What the description of a kept model says of the optimizer of its run, among its hyper-parameters: nothing for the AdamW of the library, which a run has no value for.

    `args` are the arguments of the run: a run of before had no such argument.
    """
    asked = getattr(args, "optimizer", None)
    return {} if asked is None else {"optimizer": asked}


def describe_model(run, trainer, metrics, directory):
    """Write, next to the model that the run keeps, what it is: for `drbenchmark.predict` and for the reader.

    - `drbenchmark.json`: the task, the script that builds what the model reads, the names of
      its outputs and the scores of the run. With it the directory is enough to predict.
    - `README.md`: the same as a model card, which the HuggingFace Hub shows when the
      directory is published there.
    """
    args, task = run.args, run.task
    script = os.path.realpath(sys.argv[0])
    if arguments.is_in_repository(script):
        script = os.path.relpath(script, paths.REPO_DIR)
    model = model_of(args)
    # A model that is not one of the HuggingFace Hub is a directory: its name is enough for a reader
    shown_model = args.hub_model_name or os.path.basename(os.path.normpath(args.model_name))
    validation = validation_score(trainer)
    # The numbers of examples that a try was given: what reads the model has to know that it is the one of a try
    limits = limits_of(vars(args))
    description = {
        "task": args.task,
        "kind": task.kind,
        "dataset": args.dataset,
        "subset": args.subset,
        "model": model,
        "seed": args.seed,
        "script": script,
        "inputs": task.inputs,
        "labels": run.labels,
        "max_length": args.max_position_embeddings,
        "hyperparameters": {
            **{name: getattr(args, name) for name in ("epochs", "batch_size", "gradient_accumulation_steps", "learning_rate", "weight_decay", "train_ratio")},
            # A model whose weights were not updated by the AdamW of the library alone says what updated them
            **optimizer_of(args),
            # A model that was fine-tuned with numbers of 16 bits says so, from what its Trainer computed: the other ones were in single precision
            **({"half_precision": True} if trainer.args.fp16 else {}),
            **limits,
        },
        "validation": validation,
        "metrics": metrics,
        "environment": environment(),
        "hardware": run.hardware,
        "sources": sources(run, getattr(trainer, "model", None)),
    }
    with open(os.path.join(directory, DESCRIPTION), "w", encoding="utf-8") as f:
        json.dump(description, f, ensure_ascii=False, indent=4, default=np_encoder)

    header = [*language_of_the_card(run), "library_name: transformers", "tags:", "- drbenchmark", "- biomedical"]
    tagging = task.model_class.__name__.endswith("TokenClassification")
    header.append(f"pipeline_tag: {'token-classification' if tagging else 'text-classification'}")
    if args.hub_model_name:
        header.append(f"base_model: {args.hub_model_name}")
    corpus = corpus_registry.find(args.dataset)
    if corpus is not None and isinstance(corpus.source, corpus_sources.Hub):
        # A dataset of the HuggingFace Hub
        header += ["datasets:", f"- {corpus.source.repository}"]
    scores = "\n".join(f"| {name} | {score:.4f} |" for name, score in main_scores(metrics).items())
    hyperparameters = "\n".join(f"- {name}: {value}" for name, value in description["hyperparameters"].items())
    inputs = ", ".join(f"`{name}` ({'the words of a sentence' if kind == 'words' else 'a text'})" for name, kind in task.inputs.items())
    a_try = ""
    if limits:
        a_try = (f"\n**This run is a try**: it was given a number of examples of its corpus ({described_limits(limits)}), "
                 "and its scores are not the ones of the task.\n")
    newline = "\n"
    if validation is None:
        chosen = (f"It is the model that one run kept, with the seed {args.seed}: the one of its last epoch, since its corpus has no validation set\n"
                  "to choose a checkpoint on.")
    else:
        chosen = (f"It is the checkpoint that one run kept, with the seed {args.seed}: the one that has the best `{validation['metric']}`\n"
                  f"on the validation set ({validation['score']:.4f}).")
    card = f"""---
{newline.join(header)}
---

# {shown_model} fine-tuned on {args.task}

This model is `{shown_model}` fine-tuned on the task `{args.task}` {whose_task(args.task)}: {task.kind}, on the dataset `{args.dataset}`{f" (subset `{args.subset}`)" if args.subset else ""}.{in_another_language(args.task)}

{chosen}
{a_try}
## Scores on the test set

| Metric | Score |
|:-------|------:|
{scores}

## Training

{hyperparameters}
- at most {args.max_position_embeddings} sub-word tokens per example

## What the model reads

The model reads {inputs}. The script that says how they are given to it is `{script}`:
another tool, such as a `pipeline` of `transformers` or the widget of the HuggingFace Hub, gives
the model the text as it is typed. `{DESCRIPTION}` has what is written here for programs.

## Predicting

With the repository of DrBenchmark, which builds what the model reads as when it was trained:

```bash
python -m drbenchmark.predict.cli --model-dir <this directory> "..."
```
"""
    with open(os.path.join(directory, "README.md"), "w", encoding="utf-8") as f:
        f.write(card)


# What the run of a decoder keeps of its training: the small matrices that its method added to the model, or the model whole
ADAPTER, WHOLE = "adapter", "model"


def describe_decoder(run, model, prompt, metrics, directory, validation=None, answers=None):
    """Write, next to what the run of a decoder kept of its training, what it is: for a program and for the reader.

    - `drbenchmark.json`: the task, the model that was trained and how, the prompt that it learnt
      to answer, with its texts, and the scores of the run.
    - `README.md`: the same as a model card, which the HuggingFace Hub shows when the directory
      is published there, with how the weights are loaded.

    `prompt` is the prompt of the run as its results have it, and `answers` the number of the
    examples of the test set and of the answers that could not be read.
    """
    args, task = run.args, run.task
    script = os.path.realpath(sys.argv[0])
    if arguments.is_in_repository(script):
        script = os.path.relpath(script, paths.REPO_DIR)
    kept = ADAPTER if args.method in methods.WITH_ADAPTERS else WHOLE
    # A model that is not one of the HuggingFace Hub is a directory: its name is enough for a reader
    shown_model = args.hub_model_name or os.path.basename(os.path.normpath(args.model_name))
    limits = limits_of(vars(args))
    names = ("epochs", "batch_size", "gradient_accumulation_steps", "learning_rate", "weight_decay", "train_ratio") + (tuple(methods.ADAPTERS) if kept == ADAPTER else ())
    description = {
        "task": args.task,
        "kind": task.kind if task is not None else None,
        "dataset": args.dataset,
        "subset": args.subset,
        "model": model_of(args),
        "architecture": args.architecture,
        "method": args.method,
        "kept": kept,
        "seed": args.seed,
        "script": script,
        "labels": run.labels,
        "prompt": prompt,
        "hyperparameters": {**{name: getattr(args, name) for name in names}, **optimizer_of(args), **limits},
        "validation": validation,
        "metrics": metrics,
        "answers": answers,
        "environment": environment(),
        "hardware": run.hardware,
        "sources": sources(run, model),
    }
    with open(os.path.join(directory, DESCRIPTION), "w", encoding="utf-8") as f:
        json.dump(description, f, ensure_ascii=False, indent=4, default=np_encoder)

    header = [*language_of_the_card(run), f"library_name: {'peft' if kept == ADAPTER else 'transformers'}", "tags:", "- drbenchmark", "- biomedical"]
    header += [f"- {args.method}"] if kept == ADAPTER else []
    header.append("pipeline_tag: text-generation")
    if args.hub_model_name:
        header.append(f"base_model: {args.hub_model_name}")
    corpus = corpus_registry.find(args.dataset)
    if corpus is not None and isinstance(corpus.source, corpus_sources.Hub):
        header += ["datasets:", f"- {corpus.source.repository}"]
    scores = "\n".join(f"| {name} | {score:.4f} |" for name, score in main_scores(metrics).items())
    hyperparameters = "\n".join(f"- {name}: {value}" for name, value in description["hyperparameters"].items())
    unread = ""
    if answers:
        unread = f"\nAnswers that could not be read as predictions, which are wrong ones: {answers['unread']} of {answers['examples']}.\n"
    best = ""
    if validation is None:
        # A corpus that has no validation set: nothing chose an epoch
        best = ": the ones of its last epoch, since its corpus has no validation set to choose another one on"
    elif validation.get("score") is not None:
        best = f": the ones of the epoch whose {validation['metric']} on the validation set is the lowest ({validation['score']:.4f})"
    a_try = ""
    if limits:
        a_try = (f"\n**This run is a try**: it was given a number of examples of its corpus ({described_limits(limits)}), "
                 "and its scores are not the ones of the task.\n")
    if kept == ADAPTER:
        what = (f"the small matrices that `{args.method}` added to the layers of `{shown_model}` and trained, without the weights of this model")
        loading = f"""```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained("{args.hub_model_name or shown_model}"), "<this directory>")
tokenizer = AutoTokenizer.from_pretrained("<this directory>")
```

`adapter_config.json` names the model that the matrices were added to as the run read it, which may be a directory of the machine of the run."""
    else:
        what = f"all the weights of `{shown_model}`, as the run trained them"
        loading = """```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("<this directory>")
tokenizer = AutoTokenizer.from_pretrained("<this directory>")
```"""
    newline = "\n"
    card = f"""---
{newline.join(header)}
---

# {shown_model} trained on {args.task} ({args.method})

This directory has what one run of [DrBenchmark](https://github.com/DrBenchmark/DrBenchmark), a benchmark of French biomedical
language understanding, kept of its training: {what}.

The model learnt to write the answer of each example of the training set of `{args.task}` after the prompt `{prompt['name']}` of the task
({task.kind if task is not None else 'a task'}, on the dataset `{args.dataset}`{f" (subset `{args.subset}`)" if args.subset else ""}), with the seed {args.seed}.{in_another_language(args.task)}
These weights are the ones that the run answered its test set with{best}.
{a_try}
## Scores on the test set

| Metric | Score |
|:-------|------:|
{scores}
{unread}
## Training

- method: {args.method}
{hyperparameters}

## Loading

{loading}

The model answers the prompt that it learnt: `{DESCRIPTION}` has its texts (`prompt`), with what is written here for programs.
An answer is read as a prediction by the task of the repository of DrBenchmark, `{script}`.
"""
    with open(os.path.join(directory, "README.md"), "w", encoding="utf-8") as f:
        f.write(card)


def as_written(args):
    """The arguments of a run as its results have them: a path of the repository is written from its root.

    The results of a run do not depend on where the repository is.
    """
    written = dict(vars(args))
    for name in ("config", "output_dir", "run_dir", "data_dir", "model_name", "prompt_file"):
        if isinstance(written.get(name), str) and (os.path.exists(written[name]) or os.path.isabs(written[name])):
            written[name] = model_store.in_repository(written[name])
    return written


def save_results(run, trainer, metrics, identifiers, real_labels, system_predictions):
    """Write the results of a run that trained a model: they are read by the tools that collect the scores.

    The best model is kept with what describes it, or removed when the run was asked not to keep it.
    The results name its directory from their own one: they can be moved together.
    """
    best_model = run.model_path
    if not run.args.keep_model:
        shutil.rmtree(best_model, ignore_errors=True)
    elif run.task is not None:
        describe_model(run, trainer, metrics, best_model)
    # The model is evaluated on the test set of the other tasks before the results of the run are written: a run whose
    # results are there is tested, and one that stops before is computed again. What these evaluations show comes after
    # the scores of the run
    shown = []
    write_results(
        run, metrics, identifiers, real_labels, system_predictions,
        kept=best_model if run.args.keep_model else None, validation=validation_score(trainer), loaded=getattr(trainer, "model", None),
        before=lambda written: test_elsewhere(run, trainer, written, shown.append),
        trainer_state=dataclasses.asdict(trainer.state))
    for line in shown:
        display.write(line)


def tokenizer_of(trainer):
    """The tokenizer that a Trainer was created with, under the name that its version of the library has for it."""
    return getattr(trainer, "processing_class", None) or getattr(trainer, "tokenizer", None)


def test_elsewhere(run, trainer, written, write_line):
    """Evaluate the model that a run has just trained on the test set of the other tasks that it is asked for, `--test`: each evaluation has its results.

    The model is the one that the run has in memory, the best one of its training: a run that
    keeps no model is evaluated too. `written` is the text of the results that the run is about to
    write: the evaluations are the ones of these results, and take the place of the ones of a
    model that was trained before. See `predict.evaluation`.
    """
    names = getattr(run.args, "test", None)
    if not names or run.task is None:
        return
    from ..predict import evaluation, predictor

    def loaded():
        return predictor.Predictor.of(run.task, trainer.model, tokenizer_of(trainer), predictor.labels_of(trainer.model, run.task),
                                      run.args.max_position_embeddings, model_of(run.args))

    try:
        evaluation.of_a_run(run.path, names, loaded, run.args.data_dir, run.args.offline, write_line, written=written, lenient=True)
    except evaluation.NotTested as error:
        sys.exit(str(error))


def write_results(run, metrics, identifiers, real_labels, system_predictions, kept=None, validation=None, loaded=None, before=None, **more):
    """Write the results of a run, whatever it did with its model, and show the scores of its test set.

    `kept` is the directory of the model that the run keeps, `validation` the score that chose it,
    and `loaded` the model as the run loaded it. `more` is what a run has of its own, by its name:
    the state of its training, or its prompt and the answers of its model, `answers`, with the
    number of the ones that could not be read. `before` is what is done with the text of the
    results once it is built, before the file is written: the file of a run is the last thing that
    the run writes.
    """
    directory = os.path.dirname(os.path.abspath(run.path))
    os.makedirs(directory, exist_ok=True)
    written = json.dumps({
        "model_name": os.path.relpath(kept, directory).replace(os.sep, "/") if kept is not None else None,
        "metrics": metrics,
        "hyperparameters": as_written(run.args),
        "validation": validation,
        "environment": environment(),
        "hardware": run.hardware,
        "sources": sources(run, loaded),
        "predictions": {
            "identifiers": identifiers,
            "real_labels": real_labels,
            "system_predictions": system_predictions,
        },
        **more,
    }, ensure_ascii=False, indent=4, default=np_encoder)
    if before is not None:
        before(written)
    with open(run.path, 'w', encoding='utf-8') as f:
        f.write(written)
    main = getattr(run.args, "main_metric", None)
    display.test_scores(shown_scores(run.args.task, metrics, main), len(real_labels), display.shown_path(run.path), unread=(more.get("answers") or {}).get("unread"))
    report_status(COMPUTED, run.path)
