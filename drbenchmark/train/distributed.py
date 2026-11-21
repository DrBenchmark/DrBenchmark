"""A run that is trained on several GPUs: the processes of its training, and what they leave to the run.

`--devices N --strategy ddp`: the model is trained by N processes, one per GPU, which share
each batch (`DistributedDataParallel`). Each of them reads `batch_size / N` examples: the
batch is the one of the task, and the weights are updated as often as on one GPU.

The processes only train. They are the script of the run, started N times by
`torch.distributed.run`: they evaluate on the validation set after each epoch, together, keep
the best model and the state of the training, and stop. The run that started them then reads
this model, evaluates it on the test set and writes its results as a run on one GPU does: one
process evaluates on the test set and writes.

A machine without GPUs can try it: with `DRBENCHMARK_DISTRIBUTED_ON_CPU=1` in the environment,
the processes share the CPU instead. It is slower than one process: it is only a way to check
that a task trains in this way.

This module does not load the libraries that train: they are loaded when a function needs them.
"""

import json
import os
import subprocess
import sys

from . import arguments

# In the environment: the processes of the training share the CPU, on a machine that has not the GPUs
ON_CPU = "DRBENCHMARK_DISTRIBUTED_ON_CPU"
# What the first process of the training writes in the directory of the checkpoints, for the run that started it
STATE = "state_of_the_training.json"
HARDWARE = "hardware_of_the_training.json"


def is_worker():
    """Whether this process is one of the processes of a distributed training."""
    return arguments.is_distributed_worker()


def processes(args):
    """The number of processes that train a run: one, unless the run is shared between several GPUs."""
    return args.devices if args.strategy == "ddp" else 1


def command(args):
    """What starts the processes of the training of a run: the script of the run, with its arguments, once per GPU.

    The seed of the run is given: a run that drew its seed is the one that its processes train.
    """
    return [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node", str(args.devices), sys.argv[0], *sys.argv[1:], "--seed", str(args.seed)]


def environ():
    """The environment of the processes of the training: they see the GPUs that the run saw before it chose its own."""
    variables = dict(os.environ, **{arguments.DISTRIBUTED_WORKER: "1"})
    variables.pop("CUDA_VISIBLE_DEVICES", None)
    if arguments.visible_devices() is not None:
        variables["CUDA_VISIBLE_DEVICES"] = arguments.visible_devices()
    return variables


def on_cpu():
    """Whether the processes of the training share the CPU instead of having one GPU each."""
    return os.environ.get(ON_CPU) == "1"


def check_devices(args):
    """Stop a process of the training when the machine does not have the GPUs that are asked for."""
    import torch

    if not on_cpu() and torch.cuda.device_count() < args.devices:
        sys.exit(f"`--devices {args.devices} --strategy ddp`: {torch.cuda.device_count()} GPU(s) are visible on this machine. "
                 f"To try the training with processes that share the CPU, set {ON_CPU}=1.")


def train(run):
    """Start the processes that train a run, and wait for them: the run stops when they fail."""
    completed = subprocess.run(command(run.args), env=environ())
    if completed.returncode != 0:
        sys.exit(f"The training on {run.args.devices} GPUs failed: its processes stopped with the exit code {completed.returncode}.")
    if not os.path.isfile(os.path.join(run.checkpoints, STATE)):
        sys.exit(f"The training on {run.args.devices} GPUs did not keep its state in {run.checkpoints}: its results cannot be written.")


def leave(run, trainer, hardware):
    """What the first process of the training leaves to the run that started it: the state of the training, and what it was computed on."""
    if trainer.is_world_process_zero():
        trainer.state.save_to_json(os.path.join(run.checkpoints, STATE))
        with open(os.path.join(run.checkpoints, HARDWARE), "w", encoding="utf-8") as f:
            json.dump(hardware, f)


def take(run, trainer):
    """Give the trainer of the run what its processes trained: the best model, the state of the training, and what it was computed on."""
    from transformers import TrainerState

    trained = type(trainer.model).from_pretrained(run.model_path)
    trainer.model.load_state_dict(trained.state_dict())
    trainer.state = TrainerState.load_from_json(os.path.join(run.checkpoints, STATE))
    with open(os.path.join(run.checkpoints, HARDWARE), encoding="utf-8") as f:
        return json.load(f)
