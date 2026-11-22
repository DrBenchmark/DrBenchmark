"""What a run shows when it starts, while it trains and when it ends: where its values come from, one line for each epoch, then the scores of the test set.

The Trainer of transformers prints what it logs as it is: a dictionary for each evaluation, with
the durations of the evaluation among its scores, and another one for the loss of the training.
A run shows a table instead, with one line for each epoch:

     epoch  train loss  valid. loss  hamming score  exact match
         1      3.1269       2.6726         0.2990       0.1314  *
         2      2.9431       2.6581         0.3012       0.1378  *
         3      2.8012       2.6776         0.2954       0.1282

A star marks an epoch whose model is the one that the run keeps so far: the one that the score of
`metric_for_best_model` chooses, as the Trainer does. The scores are the ones that the training
computes on the validation set: the ones of the kind of the task when it names some
(`metrics.registry`), or all of them.

Nothing that is computed changes: the lines are written from what the Trainer logs. Where no
progress bar is drawn, in the log of a job, the step of the training is written from time to time.
"""

import sys

from transformers import TrainerCallback
from transformers.trainer_callback import PrinterCallback, ProgressCallback

# What an evaluation logs that is neither a score nor its loss
NOT_SCORES = ("eval_loss", "eval_runtime", "eval_samples_per_second", "eval_steps_per_second", "eval_model_preparation_time", "epoch", "step")
# The star of the model that is kept so far
KEPT = "*"
# Where no progress bar is drawn, the step of a training is written every so many steps: a long epoch is not silent
STEPS = 500


def write(line):
    """Print a line on the standard output, at once: a progress bar that is being drawn is kept below it."""
    from tqdm.auto import tqdm

    tqdm.write(line)
    sys.stdout.flush()


def number(value):
    """A loss, a score or a number of examples, as a table has it."""
    if value is None:
        return "-"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return f"{value:.4f}"


def epoch_number(value):
    """The number of an epoch: `3`, or `3.68` for an evaluation that is not at the end of an epoch."""
    if value is None:
        return "-"
    return str(int(round(value))) if abs(value - round(value)) < 1e-6 else f"{value:.2f}"


def title(name):
    """The title of the column of a score: `exact match` for `exact_match`."""
    return name.replace("_", " ")


def row(cells, widths):
    """A line of a table: each cell on the right of its column."""
    return "  ".join(cell.rjust(width) for cell, width in zip(cells, widths)).rstrip()


class Bars(ProgressCallback):
    """The progress bars of the Trainer, without the dictionaries that it writes above them."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        pass


class Epochs(TrainerCallback):
    """Writes one line for each evaluation of a training: its epoch, the losses and the scores of the validation set.

    Args:
        shown: the names of the scores to show, in their order: every score that the training computes when none is named.
        write: what prints a line.
        steps: the step of the training is written every `steps` steps, between the lines of two epochs: never when it is 0.
    """

    def __init__(self, shown=(), write=write, steps=0):
        self.shown = tuple(shown)
        self.write = write
        self.steps = steps
        # The loss of the training that was logged last: the one of the epoch that ends, with `logging_strategy="epoch"`
        self.loss = None
        # The names of the scores of the table and the widths of its columns, once the first evaluation gave them
        self.names = None
        self.widths = None
        # The score and the epoch of the model that is kept so far
        self.kept = None
        self.kept_epoch = None
        # An evaluation that follows the training is the one of the model that is kept: it is not an epoch
        self.trained = False

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        self.trained = False
        examples = None
        try:
            examples = len(kwargs["train_dataloader"].dataset)
        except (KeyError, AttributeError, TypeError):
            pass
        of_examples = f"{examples} examples, " if examples is not None else ""
        self.write(f"Training: {of_examples}{epoch_number(state.num_train_epochs)} epochs, {state.max_steps} steps")

    def on_step_end(self, args, state, control, **kwargs):
        if self.steps and state.is_world_process_zero and state.global_step % self.steps == 0 and state.global_step < state.max_steps:
            self.write(f"        step {state.global_step} of {state.max_steps}")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and logs and "loss" in logs:
            self.loss = logs["loss"]

    def is_kept(self, args, metrics):
        """Whether the model of an evaluation takes the place of the one that is kept: as the Trainer decides it."""
        chosen_by = args.metric_for_best_model
        if not chosen_by:
            return False
        score = metrics.get(chosen_by if chosen_by.startswith("eval_") else f"eval_{chosen_by}")
        if score is None:
            return False
        if self.kept is None or (score > self.kept if args.greater_is_better else score < self.kept):
            self.kept = score
            return True
        return False

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not state.is_world_process_zero or self.trained or not metrics:
            return
        if self.names is None:
            computed = [name[len("eval_"):] for name in metrics if name.startswith("eval_") and name not in NOT_SCORES]
            self.names = [name for name in self.shown if name in computed] or computed
            titles = ["epoch", "train loss", "valid. loss"] + [title(name) for name in self.names]
            self.widths = [max(len(text), 6) for text in titles]
            self.write("")
            self.write(row(titles, self.widths))
        epoch = metrics.get("epoch", state.epoch)
        cells = [epoch_number(epoch), number(self.loss), number(metrics.get("eval_loss"))] + [number(metrics.get(f"eval_{name}")) for name in self.names]
        line = row(cells, self.widths)
        if self.is_kept(args, metrics):
            self.kept_epoch = epoch
            line += f"  {KEPT}"
        self.write(line)

    def on_train_end(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        self.trained = True
        if self.kept_epoch is not None:
            chosen_by = args.metric_for_best_model
            self.write("")
            self.write(f"{KEPT} The model of epoch {epoch_number(self.kept_epoch)} is kept: {title(chosen_by)} {number(self.kept)} on the validation set.")


def follow(trainer, shown=()):
    """Make a Trainer show its epochs as the lines of a table, instead of the dictionaries that it logs.

    The progress bars are only drawn on a terminal: in a file, as the log of a job, each of their
    states would be a line. The step of the training is written there instead, every `STEPS` steps.
    """
    for printer in (ProgressCallback, PrinterCallback):
        trainer.remove_callback(printer)
    on_a_terminal = sys.stderr.isatty()
    if on_a_terminal:
        trainer.add_callback(Bars())
    trainer.add_callback(Epochs(shown, steps=0 if on_a_terminal else STEPS))


def configuration(files, options=(), write=write):
    """Write where the values of a run come from: the files that it reads, then the options of its command line.

    `files` are the YAML file of its task, then the file of the values of every task, and `options`
    the options as they are typed: each one takes the place of the values that are before it.
    """
    typed = f", then the command line ({' '.join(options)})" if options else ""
    write(f"Configuration: {', then '.join(files)}{typed}")


def scores_of_types(metrics, write=write):
    """Write the scores of each type of entity, or of each part of speech, that a run computed on the test set: one line for each type.

    `metrics` has what `metrics.seqeval.scores` gives: the precision, the recall, the F1 and the
    number of entities of each type, by its name, among the scores of all the entities.
    """
    types = {name: scores for name, scores in metrics.items() if isinstance(scores, dict) and "f1" in scores}
    if not types:
        return
    columns = ("precision", "recall", "f1", "number")
    widths = [max(len(name) for name in types)] + [max(len(column), 6) for column in columns]
    write("")
    write(row([""] + list(columns), widths))
    for name, scores in types.items():
        cells = [number(scores.get(column)) if column != "number" else str(int(scores.get(column, 0))) for column in columns]
        write(name.ljust(widths[0]) + "  " + row(cells, widths[1:]))


def test_scores(scores, examples, path=None, write=write):
    """Write the scores that a run computed on the test set, and where its results are.

    `scores` has each score by its name: {name: score}.
    """
    width = max((len(title(name)) for name in scores), default=0)
    write("")
    write(f"Test set: {examples} examples")
    for name, score in scores.items():
        write(f"    {title(name).ljust(width)}  {number(score)}")
    if path is not None:
        write(f"Results: {path}")
