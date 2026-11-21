"""Tests of the training of a run on several GPUs: the processes that the run starts, and what they are given.

The trainings themselves are in `test_recipes.py`, with two processes that share the CPU.
"""

import argparse
import os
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
    monkeypatch.setattr(sys, "argv", ["recipes/cas/scripts/pos.py", "--config", "pos.yaml", "--model_name", "a model", "--devices", "2", "--strategy", "ddp"])
    assert distributed.command(args_of(seed=42)) == [
        sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", "2",
        "recipes/cas/scripts/pos.py", "--config", "pos.yaml", "--model_name", "a model", "--devices", "2", "--strategy", "ddp", "--seed", "42",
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
