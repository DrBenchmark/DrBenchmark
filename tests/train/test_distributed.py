"""Tests of the training of a run on several GPUs: the processes that the run starts, and what they are given.

The trainings themselves are in `test_recipes.py`, with two processes that share the CPU.
"""

import argparse
import os
import shutil
import sys
import types

import pytest

from drbenchmark.train import arguments as script_arguments, distributed


def args_of(devices=2, strategy="ddp", seed=7):
    return argparse.Namespace(devices=devices, strategy=strategy, seed=seed)


def test_one_process_trains_a_run_unless_it_is_shared():
    assert distributed.processes(args_of(1, None)) == distributed.processes(args_of("cpu", None)) == 1
    assert distributed.processes(args_of(4, "ddp")) == 4


def test_processes_are_the_script_of_the_run(monkeypatch):
    """The script, started once per GPU by torch with the arguments of the run, and the seed that the run has."""
    monkeypatch.setattr(sys, "argv", ["recipes/fr/cas/scripts/pos.py", "--config", "pos.yaml", "--model_name", "a model", "--devices", "2", "--strategy", "ddp"])
    assert distributed.command(args_of(seed=42)) == [
        sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2",
        "recipes/fr/cas/scripts/pos.py", "--config", "pos.yaml", "--model_name", "a model", "--devices", "2", "--strategy", "ddp", "--seed", "42",
    ]


@pytest.mark.parametrize("visible", [None, "4,5,6", ""])
def test_processes_see_the_gpus_that_the_run_saw(visible, monkeypatch):
    """The run keeps one GPU for itself: its processes get back the ones that were visible when it started."""
    monkeypatch.delenv(script_arguments.DISTRIBUTED_WORKER, raising=False)
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    script_arguments.use_devices(2)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ("0" if visible is None else visible.split(",")[0])
    assert not distributed.is_worker()

    environ = distributed.environ()
    assert environ.get("CUDA_VISIBLE_DEVICES") == visible
    assert environ[script_arguments.DISTRIBUTED_WORKER] == "1"
    # A process knows that it is one of them, and does not choose its GPUs again
    monkeypatch.setenv(script_arguments.DISTRIBUTED_WORKER, "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6")
    script_arguments.use_devices(2)
    assert distributed.is_worker() and os.environ["CUDA_VISIBLE_DEVICES"] == "4,5,6"


def test_processes_share_the_cpu_when_it_is_asked(monkeypatch):
    monkeypatch.delenv(distributed.ON_CPU, raising=False)
    assert not distributed.on_cpu()
    monkeypatch.setenv(distributed.ON_CPU, "1")
    assert distributed.on_cpu() and distributed.ON_CPU == "DRBENCHMARK_DISTRIBUTED_ON_CPU"


def test_task_that_a_run_leaves_is_said_once_by_a_training_that_is_shared(trainer, monkeypatch):
    """The processes of a shared training are the script of the run too: the run says the tasks of `--test` that it leaves, and not each of them."""
    from drbenchmark.predict import evaluation

    left = "left-pos is not tested with a model of mine-pos: the classes of its corpus and the ones of the model have no name in common."

    def test_set(name, *others, **more):
        if name == "left-pos":
            raise evaluation.NothingInCommon(left)

    said = []
    monkeypatch.setattr(evaluation, "test_set", test_set)
    monkeypatch.setattr(trainer.display, "write", said.append)
    task = types.SimpleNamespace(inputs={"tokens": "words"}, label_names=lambda dataset: ["B-NOM"])
    for worker, lines in ((False, [left]), (True, [])):
        monkeypatch.setattr(distributed.arguments, "is_distributed_worker", lambda worker=worker: worker)
        args = argparse.Namespace(test=["left-pos", "essai-pos"], task="mine-pos", data_dir="corpora/", offline=True, architecture="encoder")
        trainer.check_tests(args, task, "the corpus")
        # Each process leaves the task, as the run does: they are given the same ones to test
        assert args.test == ["essai-pos"] and said == lines
        said.clear()


def test_run_stops_when_its_processes_fail(monkeypatch, tmp_path):
    run = types.SimpleNamespace(args=args_of(), checkpoints=str(tmp_path / "run.checkpoints"))
    monkeypatch.setattr(distributed, "command", lambda args: [sys.executable, "-c", "import sys; sys.exit(3)"])
    with pytest.raises(SystemExit) as stopped:
        distributed.train(run)
    assert stopped.value.code == "The training on 2 GPUs failed: its processes stopped with the exit code 3."

    # Processes that end without what the run needs to write its results
    monkeypatch.setattr(distributed, "command", lambda args: [sys.executable, "-c", "pass"])
    with pytest.raises(SystemExit) as stopped:
        distributed.train(run)
    assert stopped.value.code == f"The training on 2 GPUs did not keep its state in {tmp_path}/run.checkpoints: its results cannot be written."

    os.makedirs(run.checkpoints)
    open(os.path.join(run.checkpoints, distributed.STATE), "w").close()
    assert distributed.train(run) is None


def test_processes_are_started_as_such(monkeypatch, tmp_path):
    """They are told that they are the processes of a training: a script that is started by hand is not one."""
    recorded = tmp_path / "environ.txt"
    monkeypatch.delenv(script_arguments.DISTRIBUTED_WORKER, raising=False)
    monkeypatch.setattr(distributed, "command", lambda args: [
        sys.executable, "-c", f"import os; open({str(recorded)!r}, 'w').write(os.environ.get({script_arguments.DISTRIBUTED_WORKER!r}, 'no'))"])
    run = types.SimpleNamespace(args=args_of(), checkpoints=str(tmp_path / "run.checkpoints"))
    os.makedirs(run.checkpoints)
    open(os.path.join(run.checkpoints, distributed.STATE), "w").close()
    distributed.train(run)
    assert recorded.read_text() == "1" and script_arguments.DISTRIBUTED_WORKER not in os.environ


def frozen_and_trained(value):
    """A model of two layers, whose first one stays what it is: as the weights of a model under small matrices that are trained."""
    import torch

    model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.Linear(2, 2))
    for parameter in model.parameters():
        torch.nn.init.constant_(parameter, value)
    model[0].requires_grad_(False)
    return model


def process(model, first=True):
    """What `leave` reads of the Trainer of a process of the training."""
    from transformers import TrainerState

    return types.SimpleNamespace(model=model, state=TrainerState(global_step=6, best_metric=0.25), is_world_process_zero=lambda: first)


def test_processes_leave_the_weights_that_they_trained_to_a_run_that_keeps_no_model(tmp_path):
    """The weights that the training changes, and they alone: the run gives them to the model that it loaded, whose other weights stay what they are."""
    import torch

    run = types.SimpleNamespace(args=args_of(), checkpoints=str(tmp_path))
    trained = frozen_and_trained(1.0)
    names = distributed.trained(trained)
    assert names == ["1.weight", "1.bias"]
    # A process that is not the first one leaves nothing: the first one writes for all of them
    distributed.leave(run, process(trained, first=False), {"device": "cpu"}, names)
    assert os.listdir(tmp_path) == []
    distributed.leave(run, process(trained), {"device": "cpu", "processes": 2}, names)
    assert sorted(os.listdir(tmp_path)) == sorted([distributed.STATE, distributed.HARDWARE, distributed.WEIGHTS])
    assert sorted(torch.load(tmp_path / distributed.WEIGHTS, weights_only=True)) == ["1.bias", "1.weight"]

    # A training that evaluated nothing, on a corpus without a validation set, wrote no checkpoint: the directory is made for what is left
    without = types.SimpleNamespace(args=args_of(), checkpoints=str(tmp_path / "not" / "there"))
    distributed.leave(without, process(trained), {"device": "cpu", "processes": 2}, names)
    assert sorted(os.listdir(tmp_path / "not" / "there")) == sorted([distributed.STATE, distributed.HARDWARE, distributed.WEIGHTS])
    shutil.rmtree(tmp_path / "not")

    # The model of the run, as it was before the training: it gets the weights that were trained, the state of the training and what it was computed on
    of_the_run = types.SimpleNamespace(model=frozen_and_trained(0.0), state=None)
    assert distributed.take(run, of_the_run, saved=False) == {"device": "cpu", "processes": 2}
    assert torch.equal(of_the_run.model[1].weight, torch.ones(2, 2)) and torch.equal(of_the_run.model[1].bias, torch.ones(2))
    assert torch.equal(of_the_run.model[0].weight, torch.zeros(2, 3)) and torch.equal(of_the_run.model[0].bias, torch.zeros(2))
    assert (of_the_run.state.global_step, of_the_run.state.best_metric) == (6, 0.25)
    # What the model trains is what it trained before: the run may be trained again
    assert distributed.trained(of_the_run.model) == names


def test_weights_are_the_ones_of_the_best_epoch_whatever_the_library_freezes(tmp_path):
    """The weights are named before the training: the ones that a library freezes once it has loaded the best ones are still left to the run."""
    import torch

    run = types.SimpleNamespace(args=args_of(), checkpoints=str(tmp_path))
    trained = frozen_and_trained(1.0)
    names = distributed.trained(trained)
    trained.requires_grad_(False)
    distributed.leave(run, process(trained), {}, names)
    of_the_run = frozen_and_trained(0.0)
    distributed.give(run, of_the_run)
    assert torch.equal(of_the_run[1].weight, torch.ones(2, 2))


def test_run_that_keeps_its_model_is_left_no_weights(tmp_path):
    """The run of an encoder reads the model that its processes saved where it keeps it: they leave no other file of weights."""
    run = types.SimpleNamespace(args=args_of(), checkpoints=str(tmp_path))
    distributed.leave(run, process(frozen_and_trained(1.0)), {"device": "cpu"})
    assert sorted(os.listdir(tmp_path)) == sorted([distributed.STATE, distributed.HARDWARE])


def test_run_stops_when_the_weights_are_not_the_ones_that_it_trains(tmp_path):
    """A run asks the model that its processes trained: without their weights, or with other ones, it stops and says so."""
    import torch

    run = types.SimpleNamespace(args=args_of(devices=4), checkpoints=str(tmp_path))
    with pytest.raises(SystemExit) as stopped:
        distributed.give(run, frozen_and_trained(0.0))
    assert stopped.value.code == f"The training on 4 GPUs did not leave the weights that it trained in {tmp_path}: the run has no model to ask."

    trained = frozen_and_trained(1.0)
    distributed.leave(run, process(trained), {}, ["1.weight"])
    of_the_run = frozen_and_trained(0.0)
    with pytest.raises(SystemExit) as stopped:
        distributed.give(run, of_the_run)
    assert stopped.value.code == "The training on 4 GPUs left 1 weights, which are not the 2 that the run trains: its model cannot be given them."
    # Nothing was given to the model
    assert torch.equal(of_the_run[1].weight, torch.zeros(2, 2))


@pytest.mark.parametrize("has_a_gpu", [True, False])
def test_run_gives_back_the_memory_of_its_gpu(has_a_gpu, monkeypatch):
    """The library keeps the memory of a model that is moved to the CPU: the run gives it back, for the process that trains on the same GPU."""
    import torch

    emptied = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: has_a_gpu)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(True))
    distributed.release()
    assert emptied == [True] * has_a_gpu


@pytest.mark.parametrize("saved", [True, False])
def test_run_leaves_its_gpu_to_its_processes_then_takes_what_they_trained(saved, monkeypatch, tmp_path):
    """The run moves its model to the CPU, gives the memory of its GPU back and starts its processes: its model then comes back, with what they trained."""
    from drbenchmark.train import progress, trainer as training

    done = []

    class Model:
        device = "its GPU"

        def to(self, device):
            done.append(f"model to {device}")

    monkeypatch.delenv(script_arguments.DISTRIBUTED_WORKER, raising=False)
    monkeypatch.setattr(progress, "follow", lambda trainer, shown=(): None)
    monkeypatch.setattr(distributed, "release", lambda: done.append("memory given back"))
    monkeypatch.setattr(distributed, "train", lambda run: done.append("processes"))
    monkeypatch.setattr(distributed, "take", lambda run, trainer, saved=True: done.append(f"taken (saved: {saved})") or {"processes": 2})
    checkpoints = tmp_path / "run.checkpoints"
    checkpoints.mkdir()
    run = types.SimpleNamespace(args=argparse.Namespace(devices=2, strategy="ddp", seed=7, task="cas-cls"), checkpoints=str(checkpoints), hardware=None)
    training.train(run, types.SimpleNamespace(model=Model()), saved=saved)
    assert done == ["model to cpu", "memory given back", "processes", "model to its GPU", f"taken (saved: {saved})"]
    # What the processes were computed on is what the run was trained on, and nothing is left of the training
    assert run.hardware == {"processes": 2} and not checkpoints.exists()
    # A training that evaluated nothing, on a corpus without a validation set, wrote no checkpoint: there may be no directory to remove
    training.train(run, types.SimpleNamespace(model=Model()), saved=saved)
    assert run.hardware == {"processes": 2} and not checkpoints.exists()


@pytest.mark.parametrize("saved", [True, False])
@pytest.mark.parametrize("splits", [("train", "validation", "test"), ("train", "test")])
def test_process_names_the_weights_that_it_trains_before_it_trains(saved, splits, monkeypatch, tmp_path):
    """A process of the training of a run that keeps no model leaves the weights that it had to train when it began, whatever the training does of them once it has loaded its best ones.

    The model that it keeps is evaluated on the validation set that chose it: nothing is evaluated for a corpus that has none.
    """
    from drbenchmark.train import progress, trainer as training

    model, done, left = frozen_and_trained(1.0), [], []
    trainer = types.SimpleNamespace(
        model=model,
        # A training that ends with a model whose weights are all frozen
        train=lambda: (done.append("trained"), model.requires_grad_(False)),
        evaluate=lambda: done.append("evaluated"),
        save_model=lambda path: done.append(f"saved in {path}"))
    monkeypatch.setenv(script_arguments.DISTRIBUTED_WORKER, "1")
    monkeypatch.setattr(progress, "follow", lambda trainer, shown=(): None)
    monkeypatch.setattr(training, "hardware", lambda run, trainer: {"processes": 2})
    monkeypatch.setattr(distributed, "leave", lambda run, trainer, hardware, weights=None: left.append((hardware, weights)))
    run = types.SimpleNamespace(
        args=argparse.Namespace(devices=2, strategy="ddp", seed=7, task="cas-cls"), checkpoints=str(tmp_path / "run.checkpoints"), model_path=str(tmp_path / "run"), hardware=None,
        dataset=dict.fromkeys(splits))
    # The process only trains: it stops once it has left what the run needs
    with pytest.raises(SystemExit) as stopped:
        training.train(run, trainer, saved=saved)
    assert stopped.value.code == 0
    evaluated = ["evaluated"] if "validation" in splits else []
    assert done == ["trained", *evaluated] + ([f"saved in {tmp_path / 'run'}"] if saved else [])
    # A run that keeps its model reads it where its processes saved it: it is left no weights
    assert left == [({"processes": 2}, None if saved else ["1.weight", "1.bias"])]
