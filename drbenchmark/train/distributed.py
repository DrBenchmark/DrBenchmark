"""A run that is trained on several GPUs: the processes of its training, and what they leave to the run.

`--devices N --strategy ddp`: the model is trained by N processes, one per GPU, which share
each batch (`DistributedDataParallel`). Each of them reads `batch_size / N` examples: the
batch is the one of the task, and the weights are updated as often as on one GPU.

The processes only train. They are the script of the run, started N times by
`torch.distributed.run`: they evaluate on the validation set after each epoch, together, keep
the best model and the state of the training, and stop. The run that started them then reads
this model, evaluates it on the test set and writes its results as a run on one GPU does: one
process evaluates on the test set and writes. For a corpus that has no validation set, they
evaluate nothing, and the model that they leave is the one of their last epoch.

The run of a decoder is left the weights that the processes trained: its small matrices, or all
its weights. It gives them to the model that it loaded, which then answers the test set as the
model of a run on one GPU does, and it writes itself what it keeps of them.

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
# The weights that the processes trained, in the same directory: for a run whose processes do not write its model
WEIGHTS = "trained_weights.pt"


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


def release():
    """Give back the memory that the run took on its GPU: its processes train on this GPU too.

    A model that is moved to the CPU leaves its memory to the library, which keeps it for the next
    tensors of the run. The one of a decoder is most of the memory of a GPU.
    """
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def trained(model):
    """The names of the weights that a training changes: the ones that the model has to train, as its small matrices."""
    return [name for name, parameter in model.named_parameters() if parameter.requires_grad]


def leave(run, trainer, hardware, weights=None):
    """What the first process of the training leaves to the run that started it: the state of the training, and what it was computed on.

    `weights` are the names of the weights that the training changed, for a run that keeps no
    model: they are left too, as the processes trained them.
    """
    if trainer.is_world_process_zero():
        # A training that evaluated nothing wrote no checkpoint there
        os.makedirs(run.checkpoints, exist_ok=True)
        if weights is not None:
            import torch

            parameters = dict(trainer.model.named_parameters())
            torch.save({name: parameters[name].detach().cpu() for name in weights}, os.path.join(run.checkpoints, WEIGHTS))
        trainer.state.save_to_json(os.path.join(run.checkpoints, STATE))
        with open(os.path.join(run.checkpoints, HARDWARE), "w", encoding="utf-8") as f:
            json.dump(hardware, f)


def give(run, model):
    """Give a model the weights that the processes of its training left: the run stops when they are not the ones that it trains."""
    import torch

    path = os.path.join(run.checkpoints, WEIGHTS)
    if not os.path.isfile(path):
        sys.exit(f"The training on {run.args.devices} GPUs did not leave the weights that it trained in {run.checkpoints}: the run has no model to ask.")
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if sorted(weights) != sorted(trained(model)):
        sys.exit(f"The training on {run.args.devices} GPUs left {len(weights)} weights, which are not the {len(trained(model))} that the run trains: "
                 "its model cannot be given them.")
    model.load_state_dict(weights, strict=False)


def take(run, trainer, saved=True):
    """Give the trainer of the run what its processes trained: the best model, the state of the training, and what it was computed on.

    `saved` is whether the processes wrote the best model where the run keeps its model. A run that
    keeps none is given the weights that they left.
    """
    from transformers import TrainerState

    if saved:
        kept = type(trainer.model).from_pretrained(run.model_path)
        trainer.model.load_state_dict(kept.state_dict())
    else:
        give(run, trainer.model)
    trainer.state = TrainerState.load_from_json(os.path.join(run.checkpoints, STATE))
    with open(os.path.join(run.checkpoints, HARDWARE), encoding="utf-8") as f:
        return json.load(f)
