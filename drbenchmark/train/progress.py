"""What a run shows while it trains: one line for each epoch, and the progress bars of the Trainer.

The Trainer of transformers prints what it logs as it is: a dictionary for each evaluation, with
the durations of the evaluation among its scores, and another one for the loss of the training.
A run shows a table instead, with one line for each epoch:

                        validation set (312 examples)
     epoch  train loss    loss  hamming score  exact match
         1      3.1269  2.6726         0.2990       0.1314  *
         2      2.9431  2.6581         0.3012       0.1378  *
         3      2.8012  2.6776         0.2954       0.1282

The loss of the training is the one of the epoch. What follows it is computed on the validation
set, at the end of the epoch, which the title above these columns says: its loss, then its scores.
The scores are the ones of the kind of the task when it names some (`metrics.registry`), or all the
ones that the training computes. A star marks an epoch whose model is the one that the run keeps so
far: the one that the score of `metric_for_best_model` chooses, as the Trainer does. This score is
shown with the ones that a kind names, when a run is given another one than them to choose its model.

A corpus may have no validation set: a line is then the loss of the training of its epoch, and the
run says at the end that it keeps the model of the last one.

Nothing that is computed changes: the lines are written from what the Trainer logs. Where no
progress bar is drawn, in the log of a job, the step of the training is written from time to time.
"""

import sys

from transformers import TrainerCallback
from transformers.trainer_callback import PrinterCallback, ProgressCallback

from .display import epoch_number, number, row, title, write

# What an evaluation logs that is neither a score nor its loss
NOT_SCORES = ("eval_loss", "eval_runtime", "eval_samples_per_second", "eval_steps_per_second", "eval_model_preparation_time", "epoch", "step")
# The star of the model that is kept so far
KEPT = "*"
# Where no progress bar is drawn, the step of a training is written every so many steps: a long epoch is not silent
STEPS = 500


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
        validation: the number of examples of the validation set, which the table says when it is known.
        evaluated: whether the training evaluates each epoch. It does not for a corpus that has no validation set: a line
            then has the loss of the training alone, and the model that is kept is the one of the last epoch.
    """

    def __init__(self, shown=(), write=write, steps=0, validation=None, evaluated=True):
        self.shown = tuple(shown)
        self.write = write
        self.steps = steps
        self.validation = validation
        self.evaluated = evaluated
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
            if not self.evaluated and not self.trained:
                # No evaluation follows the epoch: its line is the loss of the training
                if self.widths is None:
                    titles = ["epoch", "train loss"]
                    self.widths = [max(len(text), 6) for text in titles]
                    self.write("")
                    self.write(row(titles, self.widths))
                self.write(row([epoch_number(logs.get("epoch", state.epoch)), number(self.loss)], self.widths))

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
            # The score that chooses the model, when a run is given one that the kind of its task does not show: the loss has its column
            chosen_by = (args.metric_for_best_model or "").removeprefix("eval_")
            if chosen_by in computed and chosen_by not in self.names:
                self.names.append(chosen_by)
            titles = ["epoch", "train loss", "loss"] + [title(name) for name in self.names]
            self.widths = [max(len(text), 6) for text in titles]
            self.write("")
            # What follows the loss of the training is computed on the validation set: a title says it above these columns
            examples = f" ({self.validation} examples)" if self.validation is not None else ""
            self.write(" " * (sum(self.widths[:2]) + 4) + f"validation set{examples}")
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
        elif not self.evaluated:
            self.write("")
            self.write(f"{KEPT} The model of the last epoch is kept: the corpus has no validation set to choose another one on.")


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
    try:
        validation = len(trainer.eval_dataset)
    except TypeError:
        # A training that is given no validation set, or one whose size is not known
        validation = None
    trainer.add_callback(Epochs(shown, steps=0 if on_a_terminal else STEPS, validation=validation, evaluated=trainer.eval_dataset is not None))
