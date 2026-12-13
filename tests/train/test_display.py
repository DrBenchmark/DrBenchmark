"""Tests of what a run shows when it starts, while it trains and when it ends: `drbenchmark.train.display` and `drbenchmark.train.progress`."""

import re
import sys
import types

import pytest

from drbenchmark.metrics import registry
from drbenchmark.train import display, progress


def arguments(chosen_by="accuracy", greater_is_better=True):
    """What the lines read of the arguments of a Trainer."""
    return types.SimpleNamespace(metric_for_best_model=chosen_by, greater_is_better=greater_is_better)


def state_of(first_process=True, epochs=3, steps=6, epoch=None):
    """What the lines read of the state of a Trainer."""
    return types.SimpleNamespace(is_world_process_zero=first_process, num_train_epochs=epochs, max_steps=steps, epoch=epoch)


def evaluation(epoch, loss, **scores):
    """What the Trainer logs of an evaluation: its scores, among its durations."""
    return {"eval_loss": loss, **{f"eval_{name}": score for name, score in scores.items()},
            "eval_runtime": 0.7132, "eval_samples_per_second": 437.477, "eval_steps_per_second": 28.043, "epoch": float(epoch)}


def epochs_of(shown=(), **kwargs):
    """The lines of a training, and what they are written in."""
    written = []
    return progress.Epochs(shown, write=written.append, **kwargs), written


def test_numbers_are_written_as_a_table_has_them():
    assert [display.number(value) for value in (0.13141025641025642, 2.997, 1, 12, None, 0)] == ["0.1314", "2.9970", "1", "12", "-", "0"]
    # An epoch is a whole number, but for an evaluation that is not at its end
    assert [display.epoch_number(value) for value in (1.0, 20.0, 3.68, 2, None)] == ["1", "20", "3.68", "2", "-"]
    assert display.title("exact_match") == "exact match" and display.title("f1") == "f1"
    assert display.row(["1", "2.5000", "*"], [6, 10, 1]) == "     1      2.5000  *"
    # A line does not end with the spaces of an empty cell
    assert display.row(["epoch", ""], [6, 4]) == " epoch"


def test_each_epoch_is_a_line_with_its_losses_and_its_scores():
    """What the Trainer logs for an epoch, the loss of the training then the evaluation, is one line of the table."""
    epochs, written = epochs_of(validation=6)
    args, state = arguments(), state_of()
    epochs.on_train_begin(args, state, None, train_dataloader=types.SimpleNamespace(dataset=list(range(12))))
    assert written == ["Training: 12 examples, 3 epochs, 6 steps"]

    epochs.on_log(args, state, None, logs={"loss": 2.997, "grad_norm": 8.2, "learning_rate": 1.6e-05, "epoch": 1.0})
    epochs.on_log(args, state, None, logs=evaluation(1, 2.6726362705230713, accuracy=0.13141025641025642, f1=0.07437968585328798))
    epochs.on_evaluate(args, state, None, metrics=evaluation(1, 2.6726362705230713, accuracy=0.13141025641025642, f1=0.07437968585328798))
    # The table begins with the first evaluation, which says the scores that it has: the durations are not scores.
    # What follows the loss of the training is computed on the validation set: a title says it above these columns
    assert written[1:] == [
        "",
        "                    validation set (6 examples)",
        " epoch  train loss    loss  accuracy      f1",
        "     1      2.9970  2.6726    0.1314  0.0744  *",
    ]
    assert written[2].index("validation set") == written[3].index("  loss")

    epochs.on_log(args, state, None, logs={"loss": 2.3701, "epoch": 2.0})
    epochs.on_evaluate(args, state, None, metrics=evaluation(2, 2.61, accuracy=0.125, f1=0.2))
    epochs.on_log(args, state, None, logs={"loss": 1.3295, "epoch": 3.0})
    epochs.on_evaluate(args, state, None, metrics=evaluation(3, 3.2, accuracy=0.1923076923076923, f1=0.19))
    assert written[5:] == [
        "     2      2.3701  2.6100    0.1250  0.2000",
        "     3      1.3295  3.2000    0.1923  0.1900  *",
    ]

    # What the Trainer logs when the training ends is not the loss of an epoch
    epochs.on_log(args, state, None, logs={"train_runtime": 373.69, "train_loss": 1.3769, "epoch": 3.0})
    epochs.on_train_end(args, state, None)
    assert written[7:] == ["", "* The model of epoch 3 is kept: accuracy 0.1923 on the validation set."]
    # The evaluation that follows the training is the one of the model that is kept: it is not a line
    epochs.on_evaluate(args, state, None, metrics=evaluation(3, 3.2, accuracy=0.1923076923076923, f1=0.19))
    assert len(written) == 9


def test_epochs_of_a_training_that_evaluates_nothing_are_the_losses_of_the_training():
    """A corpus that has no validation set: each epoch is a line with the loss of its training, and the run says that it keeps the model of the last one."""
    epochs, written = epochs_of(evaluated=False)
    args, state = arguments(chosen_by=None), state_of()
    epochs.on_train_begin(args, state, None)
    epochs.on_log(args, state, None, logs={"loss": 2.997, "grad_norm": 3.1, "learning_rate": 1e-5, "epoch": 1.0})
    epochs.on_log(args, state, None, logs={"loss": 2.3701, "epoch": 2.0})
    epochs.on_log(args, state, None, logs={"loss": 1.3295, "epoch": 3.0})
    assert written == ["Training: 3 epochs, 6 steps", "", " epoch  train loss", "     1      2.9970", "     2      2.3701", "     3      1.3295"]
    # What the Trainer logs when the training ends is not the loss of an epoch
    epochs.on_log(args, state, None, logs={"train_runtime": 373.69, "train_loss": 1.3769, "epoch": 3.0})
    epochs.on_train_end(args, state, None)
    assert written[6:] == ["", "* The model of the last epoch is kept: the corpus has no validation set to choose another one on."]
    # Another process of a shared training writes nothing
    epochs, written = epochs_of(evaluated=False)
    epochs.on_log(args, state_of(first_process=False), None, logs={"loss": 2.997, "epoch": 1.0})
    epochs.on_train_end(args, state_of(first_process=False), None)
    assert written == []
    # A training that evaluates writes its lines when it does, and says nothing of a last epoch
    epochs, written = epochs_of()
    epochs.on_log(arguments(), state, None, logs={"loss": 2.997, "epoch": 1.0})
    assert written == [] and epochs.evaluated is True
    epochs.on_train_end(arguments(), state, None)
    assert written == []


def test_star_is_on_the_model_that_the_trainer_keeps():
    """A model takes the place of the one that is kept when its score is better, and not when it is the same: as the Trainer decides."""
    def stars(scores, **kwargs):
        epochs, written = epochs_of()
        args = arguments(**kwargs)
        name = args.metric_for_best_model
        for epoch, score in enumerate(scores, start=1):
            metrics = evaluation(epoch, 1.0)
            metrics[name if name.startswith("eval_") else f"eval_{name}"] = score
            epochs.on_evaluate(args, state_of(), None, metrics=metrics)
        epochs.on_train_end(args, state_of(), None)
        return [line.endswith(progress.KEPT) for line in written[3:-2]], written[-1]

    kept, last = stars([0.2, 0.2, 0.1, 0.3, 0.3])
    assert kept == [True, False, False, True, False] and last == "* The model of epoch 4 is kept: accuracy 0.3000 on the validation set."
    # The lowest score, for a score that is given as better when it is lower
    kept, last = stars([2.5, 2.7, 2.5, 2.1], chosen_by="rmse", greater_is_better=False)
    assert kept == [True, False, False, True] and last == "* The model of epoch 4 is kept: rmse 2.1000 on the validation set."
    # The highest one otherwise, whatever the score is: the star says what is kept, not what should be
    kept, last = stars([2.5, 2.7, 2.5, 2.1], chosen_by="rmse", greater_is_better=True)
    assert kept == [True, True, False, False] and last == "* The model of epoch 2 is kept: rmse 2.7000 on the validation set."
    # The name of the score may be the one that the Trainer logs
    kept, _ = stars([0.9, 0.5], chosen_by="eval_loss", greater_is_better=False)
    assert kept == [True, True]


def test_scores_that_are_shown_are_the_ones_of_the_kind_of_the_task():
    scores = {"hamming_score": 0.3227, "exact_match": 0.1399, "accuracy": 0.1399, "f1": 0.1, "precision": 0.2, "recall": 0.1399}
    epochs, written = epochs_of(shown=registry.MULTIPLE_CHOICE.validation)
    epochs.on_evaluate(arguments(chosen_by="hamming_score"), state_of(), None, metrics=evaluation(1, 2.5, **scores))
    assert registry.MULTIPLE_CHOICE.validation == ("hamming_score", "exact_match")
    assert written == ["", "                    validation set", " epoch  train loss    loss  hamming score  exact match", "     1           -  2.5000         0.3227       0.1399  *"]
    # The score that chooses the model of a run is shown with them when the run is given another one: after them, also under the name that the Trainer logs
    for chosen_by in ("accuracy", "eval_accuracy"):
        epochs, written = epochs_of(shown=registry.MULTIPLE_CHOICE.validation)
        epochs.on_evaluate(arguments(chosen_by=chosen_by), state_of(), None, metrics=evaluation(1, 2.5, **scores))
        assert written[2:] == [" epoch  train loss    loss  hamming score  exact match  accuracy", "     1           -  2.5000         0.3227       0.1399    0.1399  *"]
    # The questions that have one right answer show their accuracy, which chooses the model of their runs
    assert registry.ONE_RIGHT_ANSWER.validation == ("accuracy",)
    epochs, written = epochs_of(shown=registry.ONE_RIGHT_ANSWER.validation)
    epochs.on_evaluate(arguments(chosen_by="accuracy"), state_of(), None, metrics=evaluation(1, 2.5, **scores))
    assert written[2:] == [" epoch  train loss    loss  accuracy", "     1           -  2.5000    0.1399  *"]
    # A run of theirs that is given the Hamming score shows it after their accuracy
    epochs, written = epochs_of(shown=registry.ONE_RIGHT_ANSWER.validation)
    epochs.on_evaluate(arguments(chosen_by="hamming_score"), state_of(), None, metrics=evaluation(1, 2.5, **scores))
    assert written[2:] == [" epoch  train loss    loss  accuracy  hamming score", "     1           -  2.5000    0.1399         0.3227  *"]
    # The loss has its column already. A score that the training does not compute has none, and a run that keeps its last model chooses on nothing
    for chosen_by, starred in (("loss", True), ("eval_loss", True), ("edrm", False), (None, False)):
        epochs, written = epochs_of(shown=registry.MULTIPLE_CHOICE.validation)
        epochs.on_evaluate(arguments(chosen_by=chosen_by, greater_is_better=False), state_of(), None, metrics=evaluation(1, 2.5, **scores))
        assert written[2] == " epoch  train loss    loss  hamming score  exact match" and written[3].endswith("  *") is starred, chosen_by
    # Every score of a kind that names none, in the order that the training computes them in
    assert registry.CLASSIFICATION.validation == registry.TOKEN_CLASSIFICATION.validation == registry.SIMILARITY.validation == ()
    epochs, written = epochs_of()
    epochs.on_evaluate(arguments(), state_of(), None, metrics=evaluation(1, 2.5, **scores))
    assert written[2] == " epoch  train loss    loss  hamming score  exact match  accuracy      f1  precision  recall"
    # And of a training that computes none of the scores that are named
    epochs, written = epochs_of(shown=("hamming_score",))
    epochs.on_evaluate(arguments(), state_of(), None, metrics=evaluation(1, 2.5, accuracy=0.5))
    assert written[2] == " epoch  train loss    loss  accuracy"


def test_only_the_first_process_of_a_training_writes():
    """The processes of a distributed training all evaluate: one table is written."""
    epochs, written = epochs_of()
    args, state = arguments(), state_of(first_process=False)
    epochs.on_train_begin(args, state, None)
    epochs.on_log(args, state, None, logs={"loss": 1.0})
    epochs.on_evaluate(args, state, None, metrics=evaluation(1, 2.5, accuracy=0.5))
    epochs.on_train_end(args, state, None)
    assert written == [] and epochs.loss is None
    # A training that does not say its examples, and one that keeps no model
    epochs, written = epochs_of()
    epochs.on_train_begin(arguments(), state_of(epochs=1.0, steps=2), None)
    epochs.on_evaluate(arguments(chosen_by=None), state_of(), None, metrics=evaluation(1, 2.5, accuracy=0.5))
    epochs.on_train_end(arguments(chosen_by=None), state_of(), None)
    assert written == ["Training: 1 epochs, 2 steps", "", "                    validation set", " epoch  train loss    loss  accuracy", "     1           -  2.5000    0.5000"]


def test_step_is_written_between_two_epochs_where_no_bar_is_drawn():
    """In the log of a job, a long epoch is not silent: its step is a line every so many steps, until the last one."""
    def steps_written(every, first_process=True, last=1200):
        epochs, written = epochs_of()
        epochs.steps = every
        for step in range(1, last + 1):
            state = state_of(first_process=first_process, steps=last)
            state.global_step = step
            epochs.on_step_end(arguments(), state, None)
        return written

    assert steps_written(500) == ["        step 500 of 1200", "        step 1000 of 1200"]
    # The last step is the end of an epoch, which has its line
    assert steps_written(500, last=1000) == ["        step 500 of 1000"]
    assert steps_written(0) == [] and steps_written(500, first_process=False) == [] and steps_written(500, last=499) == []
    assert progress.Epochs().steps == 0


class FakeTrainer:
    """A Trainer, for what follows its callbacks."""

    def __init__(self, callbacks, eval_dataset=None):
        self.callbacks = list(callbacks)
        self.eval_dataset = eval_dataset

    def remove_callback(self, kind):
        self.callbacks = [callback for callback in self.callbacks if callback is not kind and not isinstance(callback, kind)]

    def add_callback(self, callback):
        self.callbacks.append(callback)


@pytest.mark.parametrize("terminal", [True, False])
def test_trainer_writes_the_lines_instead_of_its_dictionaries(terminal, monkeypatch):
    """The callbacks of the Trainer that print what it logs are removed: the bars are only drawn on a terminal."""
    from transformers.trainer_callback import DefaultFlowCallback, PrinterCallback, ProgressCallback

    monkeypatch.setattr(progress.sys, "stderr", types.SimpleNamespace(isatty=lambda: terminal))
    for printer in (ProgressCallback(), PrinterCallback()):
        trainer = FakeTrainer([DefaultFlowCallback(), printer], eval_dataset=list(range(6)))
        progress.follow(trainer, ("exact_match",))
        kinds = [type(callback) for callback in trainer.callbacks]
        assert kinds == [DefaultFlowCallback] + ([progress.Bars] if terminal else []) + [progress.Epochs]
        assert trainer.callbacks[-1].shown == ("exact_match",)
        # The table says how many examples the validation set has
        assert trainer.callbacks[-1].validation == 6
        # Without the bars, the step of the training is written from time to time
        assert trainer.callbacks[-1].steps == (0 if terminal else progress.STEPS) and progress.STEPS == 500
    # A Trainer that is given no validation set: the number of its examples is not said
    trainer = FakeTrainer([DefaultFlowCallback()])
    progress.follow(trainer)
    assert trainer.callbacks[-1].validation is None
    # The bars are the ones of the Trainer, which write nothing of what it logs above them
    assert issubclass(progress.Bars, ProgressCallback)
    bars, written = progress.Bars(), []
    bars.training_bar = types.SimpleNamespace(write=written.append)
    bars.on_log(arguments(), state_of(), None, logs={"loss": 1.0, "epoch": 1.0})
    assert written == []


def test_run_says_where_its_values_come_from():
    """The files that it reads, in the order in which each takes the place of the values of the one before, then the options of its command line."""
    written = []
    display.configuration(["recipes/fr/quaero/yaml/ner.yaml", "config.yaml"], ["--model_name Dr-BERT/DrBERT-7GB", "--seed 0", "--epochs 5"], write=written.append)
    assert written == ["Configuration: recipes/fr/quaero/yaml/ner.yaml, then config.yaml, then the command line (--model_name Dr-BERT/DrBERT-7GB --seed 0 --epochs 5)"]
    # A script that is only given its YAML file has no option to show
    written = []
    display.configuration(["/somewhere/DrBenchmark/recipes/fr/cas/yaml/pos.yaml", "/somewhere/DrBenchmark/config.yaml"], write=written.append)
    assert written == ["Configuration: /somewhere/DrBenchmark/recipes/fr/cas/yaml/pos.yaml, then /somewhere/DrBenchmark/config.yaml"]


def test_scores_of_the_test_set_are_written_with_the_results():
    written = []
    display.test_scores({"hamming_score": 0.3227491961414791, "exact_match": 0.13987138263665594}, 622, "runs/frenchmedmcqa-mcqa/run.json", write=written.append)
    assert written == [
        "",
        "Test set: 622 examples",
        "    hamming score  0.3227",
        "    exact match    0.1399",
        "Results: runs/frenchmedmcqa-mcqa/run.json",
    ]
    written = []
    display.test_scores({}, 0, write=written.append)
    assert written == ["", "Test set: 0 examples"]


def test_scores_are_lines_under_a_heading():
    """What a task computes on all the labels of its test set: one line for each score, and not a dictionary in a message of the log."""
    written = []
    scores = {"f1_macro": 0.27468131351402064, "f1_micro": 0.5536585365853659, "f1_weighted": 0.4771050077439564, "accuracy": 0.06481481481481481, "roc": 0.696415303811112}
    display.scores_under("Test set, all labels:", scores, write=written.append)
    assert written == [
        "",
        "Test set, all labels:",
        "    f1 macro     0.2747",
        "    f1 micro     0.5537",
        "    f1 weighted  0.4771",
        "    accuracy     0.0648",
        "    roc          0.6964",
    ]
    assert display.lines_of({}) == [] and display.lines_of({"exact_match": 1}) == ["    exact match  1"]


def test_scores_of_each_type_are_the_lines_of_a_table():
    metrics = {
        "DISO": {"precision": 0.5431323283082077, "recall": 0.5772140631953716, "f1": 0.5596548004314994, "number": 613},
        "ANATOMY": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "number": 7.0},
        "overall_precision": 0.5, "overall_recall": 0.5, "overall_f1": 0.5, "overall_accuracy": 0.84,
    }
    written = []
    display.scores_of_types(metrics, write=written.append)
    assert written == [
        "",
        "         precision  recall      f1  number",
        "DISO        0.5431  0.5772  0.5597     613",
        "ANATOMY     0.0000  0.0000  0.0000       7",
    ]
    # Scores that have no type are not a table
    written = []
    display.scores_of_types({"overall_f1": 0.5}, write=written.append)
    assert written == []


def test_table_of_the_classes_is_written_on_its_own_lines():
    """As a library gives it, a text: after the beginning of a message of the log, its titles are not above their columns."""
    from drbenchmark.metrics import classification

    text = classification.report([0, 1, 2, 2], [0, 2, 2, 2], ["immunitaire", "endocriniennes", "cardiovasculaires"])
    written = []
    display.report(text, write=written.append)
    assert written == [
        "",
        "                   precision    recall  f1-score   support",
        "",
        "      immunitaire     1.0000    1.0000    1.0000         1",
        "   endocriniennes     0.0000    0.0000    0.0000         1",
        "cardiovasculaires     0.6667    1.0000    0.8000         2",
        "",
        "         accuracy                         0.7500         4",
        "        macro avg     0.5556    0.6667    0.6000         4",
        "     weighted avg     0.5833    0.7500    0.6500         4",
    ]
    # Each title ends where the numbers of its column end
    assert len({len(line) for line in written if line}) == 1


def test_lines_are_printed_at_once(monkeypatch):
    """A line is on the standard output when it is written, and not when its buffer is full: the log of a job shows the epochs as they end."""
    class Output:
        def __init__(self):
            self.written, self.flushed = "", []

        def write(self, text):
            self.written += text

        def flush(self):
            self.flushed.append(self.written)

    output = Output()
    monkeypatch.setattr(display.sys, "stdout", output)
    display.write("     1      2.9970")
    assert output.written == "     1      2.9970\n" and output.flushed[-1:] == ["     1      2.9970\n"]


def test_line_is_written_above_a_progress_bar(monkeypatch, capsys):
    """With the library of the bars, a bar that is being drawn stays below the line. A run that stops before it loads the library has no bar: the line is printed."""
    import tqdm.auto

    above = []
    monkeypatch.setattr(tqdm.auto.tqdm, "write", classmethod(lambda cls, line: above.append(line)))
    display.write("     1      2.9970")
    assert above == ["     1      2.9970"] and capsys.readouterr().out == ""
    # Without the library, which the script of a run that is already computed does not load
    monkeypatch.delitem(sys.modules, "tqdm")
    display.write("Results: runs/cas-pos/run.json")
    assert above == ["     1      2.9970"] and capsys.readouterr().out == "Results: runs/cas-pos/run.json\n"
    assert "tqdm" not in sys.modules


def test_run_shows_every_argument_with_where_its_value_comes_from(tmp_path, monkeypatch):
    """The value of each argument, then the file or the option that gives it, or why the run has it when nothing does: the arguments that have no value are named last."""
    monkeypatch.chdir(tmp_path)
    args = {
        "config": str(tmp_path / "recipes" / "fr" / "cas" / "yaml" / "pos.yaml"), "task": "cas-pos", "model": "Dr-BERT/DrBERT-7GB", "method": "full_finetuning",
        "seed": 0, "epochs": 10, "learning_rate": 1e-05, "offline": True, "keep_model": False, "shots": None, "strategy": None, "kept_epoch": None, "label_of_a_word": None,
        "seed_draws": None,
        "run_dir": str(tmp_path / "runs" / "cas-pos"), "data_dir": "/somewhere/else/corpora", "something_new": 3,
    }
    origins = {
        "task": str(tmp_path / "recipes" / "fr" / "cas" / "yaml" / "pos.yaml"), "model": "command line", "method": "implicit: the first method of an encoder", "seed": "command line",
        "epochs": str(tmp_path / "recipes" / "fr" / "cas" / "yaml" / "pos.yaml"), "learning_rate": "/elsewhere/config.yaml", "offline": str(tmp_path / "config.yaml"),
        "keep_model": "command line", "run_dir": "implicit: the directory of the repository", "data_dir": "command line",
    }
    written = []
    display.parameters(args, origins, write=written.append)
    assert written == [
        "Parameters: every argument of the run, and where its value comes from",
        # In the order of what a run is, does and keeps: the files and the directories are written from the current directory when they are in it
        "    task           cas-pos                  recipes/fr/cas/yaml/pos.yaml",
        "    model          Dr-BERT/DrBERT-7GB       command line",
        "    method         full_finetuning          implicit: the first method of an encoder",
        "    seed           0                        command line",
        "    epochs         10                       recipes/fr/cas/yaml/pos.yaml",
        "    learning_rate  1e-05                    /elsewhere/config.yaml",
        "    offline        true                     config.yaml",
        "    keep_model     false                    command line",
        "    data_dir       /somewhere/else/corpora  command line",
        "    run_dir        runs/cas-pos             implicit: the directory of the repository",
        # An argument that the list does not have yet is shown after the other ones, and one whose origin is not said is one of the run
        "    something_new  3                        implicit",
        # What the run says of itself is not something that it lacks, and the YAML file of the task is in the line of the configuration
        "    without a value: shots, strategy",
    ]
    assert display.NOT_PARAMETERS == ("config",) and display.ONLY_WITH_A_VALUE == ("kept_epoch", "label_of_a_word", "seed_draws")
    assert len(set(display.PARAMETERS)) == len(display.PARAMETERS) and set(display.PATHS) <= set(display.PARAMETERS)

    # A run that has a value for each of its arguments has no last line
    written = []
    display.parameters({"task": "cas-pos", "kept_epoch": None, "label_of_a_word": None, "seed_draws": None}, {"task": "command line"}, write=written.append)
    assert written == ["Parameters: every argument of the run, and where its value comes from", "    task  cas-pos  command line"]


# ---------------------------------------------------------------------------------------------
# What a run really prints
# ---------------------------------------------------------------------------------------------

from helpers import ALL_TASKS, REPO, read_json  # noqa: E402


@pytest.mark.e2e
@pytest.mark.parametrize("task", ALL_TASKS, ids=lambda task: task.name)
def test_run_shows_a_line_for_its_epoch_then_the_scores_of_its_test_set(task, run_recipe, tiny_bert, synthetic_data):
    """The run of each task, as `test_recipe` does it: what it prints is the table, and none of the dictionaries of the Trainer."""
    run = run_recipe(task.name, tiny_bert)
    result, printed = run.result, run.log.splitlines()
    # Where its values come from, first: the YAML file of its task, the file of every task, then its options as `run_recipe` gives them.
    # The run was started from its directory, which the files are not in: their paths are whole
    subset = f" --subset {task.cli_subset}" if task.cli_subset else ""
    options = (f"--model_name {tiny_bert} --output_dir {run.directory / 'models'}/ --run_dir {run.directory / 'runs'}/ --data_dir {synthetic_data}/ "
               f"--seed 0 --epochs 1{subset} --offline true")
    configuration = f"Configuration: {task.config_path}, then {REPO / 'config.yaml'}, then the command line ({options})"
    assert [line for line in printed if line.startswith("Configuration: ")] == [configuration]
    # It is the first line that the script writes, before it loads what trains
    assert printed[0] == configuration
    # Then every argument of the run, with the ones that nothing gave to it: each of them once, and the ones that have no value on the last line
    assert printed[1] == "Parameters: every argument of the run, and where its value comes from" and run.log.count("Parameters: ") == 1
    last = next(number for number, line in enumerate(printed) if line.startswith("    without a value: "))
    # A line has the name of an argument, its value and where it comes from, in columns that at least two spaces set apart
    cells = {name: (value, origin) for name, value, origin in (re.split(r" {2,}", line.strip()) for line in printed[2:last])}
    shown, hyperparameters = set(cells), result["hyperparameters"]
    without = printed[last][len("    without a value: "):].split(", ")
    assert set(shown) | set(without) == set(hyperparameters) - {"config"} - (set(display.ONLY_WITH_A_VALUE) - set(shown)) and not set(shown) & set(without)
    assert all(hyperparameters[name] is None for name in without) and all(hyperparameters[name] is not None for name in shown)
    assert cells["task"] == (task.name, str(task.config_path)) and cells["seed"] == ("0", "command line")
    assert cells["model"] == (str(tiny_bert), "command line") and cells["offline"] == ("true", "command line")
    assert cells["method"] == ("full_finetuning", "implicit: the first method of an encoder")
    assert cells["devices"] == ("1", "implicit: one GPU, the first one that is visible, or the CPU")
    assert cells["max_position_embeddings"] == ("512", str(REPO / "config.yaml")) and cells["keep_model"] == ("true", "implicit: a run keeps its best model")
    kept = {"regr": "highest edrm", "cls": None if task.name in ("morfitt-cls", "deft2021-cls") else "highest weighted_f1",
            "mcqa": "highest hamming_score" if task.name in ("frenchmedmcqa-mcqa", "mediqal-mcqa_mcqm") else None}.get(task.kind)
    assert cells.get("kept_epoch") == ((kept, "implicit: the score of the validation set that chooses the model of the task") if kept else None)
    # The tokenizer of this model says the word of a sub-token: the run has nothing to say of the label of a word
    assert "label_of_a_word" not in cells and "label_of_a_word" not in without and hyperparameters["label_of_a_word"] is None
    # The seed of the run draws its training: the run says so, after what it says of its epoch
    assert cells["seed_draws"] == ("order and dropout", "implicit: what the seed of the run draws while the run trains") and "seed_draws" not in without
    assert all(origin == "command line" or origin.startswith("implicit: ") or origin.endswith(".yaml") for _, origin in cells.values())
    state = result["trainer_state"]
    evaluation = next(entry for entry in state["log_history"] if "eval_loss" in entry)
    # The kind of the task by its scores: the questions that have one right answer show their accuracy, which the name of their task does not say
    kind = registry.scored_as(task.name)

    assert f"Training: 12 examples, 1 epochs, {state['max_steps']} steps" in printed
    header = next(line for line in printed if line.startswith(" epoch  train loss    loss"))
    # The scores of the table are the ones of the validation set, which has 6 examples: the line above their columns says it
    assert printed[printed.index(header) - 1] == "                    validation set (6 examples)"
    titles = [title.strip() for title in header.split("  ") if title.strip()][3:]
    computed = [name[len("eval_"):] for name in evaluation if name.startswith("eval_") and name not in progress.NOT_SCORES]
    assert titles == [display.title(name) for name in (kind.validation or computed)] and titles
    # One epoch: its line has the loss of the training and what the evaluation logged, and its model is the one that is kept
    loss = next(entry["loss"] for entry in state["log_history"] if "loss" in entry)
    cells = ["1", display.number(loss), display.number(evaluation["eval_loss"])] + [display.number(evaluation[f"eval_{name}"]) for name in (kind.validation or computed)]
    assert printed[printed.index(header) + 1].split() == cells + [progress.KEPT]
    chosen_by = result["validation"]["metric"]
    assert f"* The model of epoch 1 is kept: {display.title(chosen_by)} {display.number(result['validation']['score'])} on the validation set." in printed
    # What the Trainer logs is not printed as it is
    assert "{'eval_" not in run.log and "'train_runtime'" not in run.log and "{'loss'" not in run.log
    # Nor a value that only its name in the code explains, as the scores that the lines of the test set already have
    assert ">> " not in run.log and "Spearman Correlation: " not in run.log
    # Nor a message for each step of the run, which the lines of the run already say
    assert "*****" not in run.log and "Starting Training" not in run.log and "Starting Evaluation" not in run.log and "Save the best model" not in run.log

    # The scores that are kept of the run, and where its results are
    examples = len(result["predictions"]["real_labels"])
    block = printed[printed.index(f"Test set: {examples} examples"):]
    assert [line.split() for line in block[1:1 + len(kind.scores)]] == [[*display.title(score.name).split(), display.number(score.of(result["metrics"]))] for score in kind.scores]
    # The run was started from its directory: the path is the one from there
    assert block[1 + len(kind.scores)] == f"Results: runs/{run.run_files[0].name}"


@pytest.mark.e2e
@pytest.mark.parametrize("task_name", ["frenchmedmcqa-mcqa", "mediqal-mcqa_mcqm"])
def test_scores_of_the_questions_are_computed_on_the_validation_set(task_name, run_recipe, tiny_bert):
    """A task of questions that have several right answers shows the scores that its run has on the test set, at each epoch: the model that is kept is chosen by the first one, the Hamming score."""
    run = run_recipe(task_name, tiny_bert, "--epochs", "3")
    result, printed = run.result, run.log.splitlines()
    header = " epoch  train loss    loss  hamming score  exact match"
    rows = printed[printed.index(header) + 1:printed.index(header) + 4]
    evaluations = [entry for entry in result["trainer_state"]["log_history"] if "eval_loss" in entry][:3]
    assert [row.split()[:5] for row in rows] == [
        [str(epoch), display.number(loss["loss"]), display.number(entry["eval_loss"]), display.number(entry["eval_hamming_score"]), display.number(entry["eval_exact_match"])]
        for epoch, (entry, loss) in enumerate(zip(evaluations, [entry for entry in result["trainer_state"]["log_history"] if "loss" in entry]), start=1)
    ]
    # The scores of the questions come first in what an evaluation logs, and the ones of the classes are still there
    assert all(list(entry)[:3] == ["eval_loss", "eval_hamming_score", "eval_exact_match"] for entry in evaluations)
    assert all({"eval_accuracy", "eval_weighted_f1", "eval_precision", "eval_recall"} <= set(entry) for entry in evaluations)
    # The exact match ratio is the accuracy of the classes, which chose the model before: the Hamming score, which is at least as high, chooses it
    assert all(entry["eval_exact_match"] == pytest.approx(entry["eval_accuracy"]) for entry in evaluations)
    assert all(0.0 <= entry["eval_exact_match"] <= entry["eval_hamming_score"] <= 1.0 for entry in evaluations)
    assert result["validation"]["metric"] == "hamming_score"
    assert result["validation"]["score"] == pytest.approx(max(entry["eval_hamming_score"] for entry in evaluations))
    best = [entry["eval_hamming_score"] for entry in evaluations].index(max(entry["eval_hamming_score"] for entry in evaluations)) + 1
    assert f"* The model of epoch {best} is kept: hamming score {result['validation']['score']:.4f} on the validation set." in printed
    # The run says which epoch it keeps: it is not a run of before, which chose it on the accuracy of its classes
    assert result["hyperparameters"]["kept_epoch"] == "highest hamming_score"
    # The scores are written once, with the ones of the test set: computing them logs nothing
    assert "Hamming Score" not in run.log and "Exact Match Ratio" not in run.log
    # The questions have no accuracy: the one of their classes is their exact match ratio
    assert list(result["metrics"]) == ["hamming_score", "exact_match"]


@pytest.mark.e2e
@pytest.mark.parametrize("task_name", ["mediqal-mcqa_mcqu", "medexpqa-mcqa", "frbmedqa-mcqa"])
def test_accuracy_of_the_questions_that_have_one_right_answer_is_computed_on_the_validation_set(task_name, run_recipe, tiny_bert):
    """A task whose questions have one right answer shows their accuracy at each epoch: it is the score of the task, and the one that chooses the model that is kept."""
    run = run_recipe(task_name, tiny_bert, "--epochs", "3")
    result, printed = run.result, run.log.splitlines()
    header = " epoch  train loss    loss  accuracy"
    rows = printed[printed.index(header) + 1:printed.index(header) + 4]
    evaluations = [entry for entry in result["trainer_state"]["log_history"] if "eval_loss" in entry][:3]
    assert [row.split()[:4] for row in rows] == [
        [str(epoch), display.number(loss["loss"]), display.number(entry["eval_loss"]), display.number(entry["eval_accuracy"])]
        for epoch, (entry, loss) in enumerate(zip(evaluations, [entry for entry in result["trainer_state"]["log_history"] if "loss" in entry]), start=1)
    ]
    # The accuracy of the questions comes first in what an evaluation logs, then their two other scores, and the ones of the classes are still there
    assert all(list(entry)[:4] == ["eval_loss", "eval_accuracy", "eval_hamming_score", "eval_exact_match"] for entry in evaluations)
    assert all({"eval_weighted_f1", "eval_precision", "eval_recall"} <= set(entry) for entry in evaluations)
    # An encoder gives one answer to a question, which is right or wrong: the three scores of the questions are one number
    assert all(entry["eval_hamming_score"] == entry["eval_exact_match"] == pytest.approx(entry["eval_accuracy"]) for entry in evaluations)
    assert result["validation"]["metric"] == "accuracy"
    assert result["validation"]["score"] == pytest.approx(max(entry["eval_accuracy"] for entry in evaluations))
    best = [entry["eval_accuracy"] for entry in evaluations].index(max(entry["eval_accuracy"] for entry in evaluations)) + 1
    assert f"* The model of epoch {best} is kept: accuracy {result['validation']['score']:.4f} on the validation set." in printed
    # The epoch is the one that the runs of these tasks always kept: the run says nothing of it
    assert result["hyperparameters"]["kept_epoch"] is None and result["hyperparameters"]["selection_metric"] is None
    # The test set: the results have the accuracy first, with the two scores of the questions, and the run shows the accuracy
    metrics = result["metrics"]
    assert list(metrics) == ["accuracy", "hamming_score", "exact_match"] and metrics["accuracy"] == metrics["exact_match"] == metrics["hamming_score"]
    block = printed[printed.index(f"Test set: {len(result['predictions']['real_labels'])} examples"):]
    assert block[1].split() == ["accuracy", display.number(metrics["accuracy"])] and block[2].startswith("Results: ")
    assert "hamming score" not in run.log and "exact match" not in run.log


@pytest.mark.e2e
@pytest.mark.parametrize("task_name", ["cas-cls", "morfitt-cls", "deft2021-cls"])
def test_titles_of_the_table_of_the_classes_are_above_their_columns(task_name, run_recipe, tiny_bert):
    """One class or several labels for an example: the table of the test set is not written after the beginning of a message of the log."""
    run = run_recipe(task_name, tiny_bert)
    printed = run.log.splitlines()
    titles = next(index for index, line in enumerate(printed) if line.split() == ["precision", "recall", "f1-score", "support"])
    # The titles are a line of their own, after an empty one: the lines of the classes and of the averages end where they end
    assert printed[titles].startswith(" ") and printed[titles - 1] == ""
    table = printed[titles + 1:next(index for index, line in enumerate(printed) if line.startswith("Test set: "))]
    rows = [line for line in table if line.strip()]
    assert {len(line) for line in rows} == {len(printed[titles])}
    # One line for each class, then the averages
    names = read_json(run.model_dir / "drbenchmark.json")["labels"]
    assert [line.split()[0] for line in rows[:len(names)]] == [name.split()[0] for name in names]
    assert [" ".join(line.split()[:2]) for line in rows[-2:]] == (["weighted avg", "samples avg"] if "samples avg" in run.log else ["macro avg", "weighted avg"])
    # Nothing of the table is in a message of the log
    assert not [line for line in printed if " - INFO - " in line and ("precision" in line or "f1-score" in line)]


@pytest.mark.e2e
@pytest.mark.parametrize("task_name", ["morfitt-cls", "deft2021-cls"])
def test_scores_of_all_the_labels_are_lines_and_not_a_dictionary(task_name, run_recipe, tiny_bert):
    """A task that gives several labels to an example: the scores of its test set on all the labels, before the ones of each label."""
    run = run_recipe(task_name, tiny_bert)
    metrics, printed = run.result["metrics"], run.log.splitlines()
    heading = printed.index("Test set, all labels:")
    assert printed[heading - 1] == "" and [line.split()[:-1] for line in printed[heading + 1:heading + 6]] == [
        ["f1", "macro"], ["f1", "micro"], ["f1", "weighted"], ["accuracy"], ["roc"]]
    # The three averages of the F1 are the ones of the table of the labels, which the results keep
    assert [line.split()[-1] for line in printed[heading + 1:heading + 4]] == [
        display.number(metrics[average]["f1-score"]) for average in ("macro avg", "micro avg", "weighted avg")]
    # The two other ones are kept too: the proportion of the examples whose labels are all right, and the area under the ROC curve
    assert [line.split()[-1] for line in printed[heading + 4:heading + 6]] == [display.number(metrics["accuracy"]), display.number(metrics["roc"])]
    assert 0.0 <= metrics["accuracy"] <= 1.0 and 0.0 <= metrics["roc"] <= 1.0
    # Then the table of the labels, and nothing of these scores in a message of the log
    assert printed[heading + 6] == "" and printed[heading + 7].split() == ["precision", "recall", "f1-score", "support"]
    assert "f1_macro" not in run.log and "{'" not in run.log


@pytest.mark.e2e
def test_scores_of_the_types_of_a_labelling_task_are_a_table(run_recipe, tiny_bert):
    run = run_recipe("quaero-ner_emea", tiny_bert)
    result, printed = run.result, run.log.splitlines()
    types = {name: scores for name, scores in result["metrics"].items() if isinstance(scores, dict)}
    assert types
    header = next(index for index, line in enumerate(printed) if line.split() == ["precision", "recall", "f1", "number"])
    assert [line.split() for line in printed[header + 1:header + 1 + len(types)]] == [
        [name, display.number(scores["precision"]), display.number(scores["recall"]), display.number(scores["f1"]), str(int(scores["number"]))]
        for name, scores in types.items()
    ]
    assert "{'" not in run.log
