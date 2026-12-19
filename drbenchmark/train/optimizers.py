"""What updates the weights of a run that trains its model, when the run asks for another optimizer than the one of the library: `--optimizer`.

The Trainer of the library updates the weights of a run with AdamW, unless it is given something
else. An optimizer that the library does not build is built here, from the Trainer of the run:
`drbenchmark.train.trainer.Trainer.create_optimizer` asks for the one of its run, once its model
is on what it is trained on. Another optimizer is one more function here, under its name in
`BUILT`, and its name among the ones of the option, `run.OPTIMIZERS`.

`muon` is Muon (https://kellerjordan.github.io/posts/muon/), as torch has it since its version
2.9. It updates a matrix by a matrix whose rows, or columns, are close to orthogonal: the
gradient with its momentum, which a few products of matrices make so. It is an optimizer for the
matrices of the hidden layers of a network, and the one of torch refuses any other weight: a
model is trained by Muon and by another optimizer, which updates its other weights. See `shared`
for which weights each of them updates, and `muon` for their values.
"""

import sys
import logging

import torch

from .run import MUON


# The attribute of the arguments of a Trainer that has the name of the optimizer of its run: None for the AdamW of the library
OF_THE_RUN = "optimizer_of_the_run"
# The version of torch that brought Muon
TORCH_OF_MUON = "2.9"
# The torch that a run is told to install when the one that it has is earlier: the one that `requirements.txt` allows (a test compares the two)
TORCH = "torch<2.16"
# How Muon scales the update of a matrix: so that the root mean square of its numbers is the one of an update of AdamW,
# whatever the shape of the matrix. It is the scale of https://arxiv.org/abs/2502.16982, which torch gives for a run to keep
# the learning rate and the weight decay that were tuned for AdamW, the ones of the YAML files of the tasks. The scale of
# Muon without it is another one: the example of torch gives Muon a learning rate of 0.02, next to 0.0003 for AdamW. A run
# may still need another learning rate than with AdamW: see what was measured in docs/train.md
SCALE = "match_rms_adamw"
# The other values of Muon. They are the ones that torch gives it: they are written here, so that a run is the same with a
# torch that would choose others. The last three are the ones of what makes a matrix orthogonal (Newton-Schulz)
VALUES = {"momentum": 0.95, "nesterov": True, "ns_steps": 5, "ns_coefficients": (3.4445, -4.775, 2.0315), "eps": 1e-7}
# What a run that Muon trains on the CPU is told: torch computes its products of matrices in bfloat16, on anything
ON_THE_CPU = (f"`--optimizer {MUON}`: this run is trained on the CPU, where the updates of Muon are slow. torch computes them with numbers of 16 bits "
              "(bfloat16), which a CPU does not multiply fast: several seconds for each matrix of a model of the size of BERT, at each update.")


class Together(torch.optim.Optimizer):
    """Several optimizers that a Trainer takes for one: each of them updates its own weights.

    Its groups of weights are the ones of its optimizers themselves, and not copies of them: the
    scheduler of a Trainer, which changes the learning rate of each group of its optimizer after
    each update, changes the one of every optimizer.

    An optimizer that is given a state has other groups than before, with the same weights: the
    groups are then taken from the optimizers again. accelerate, which the Trainer trains
    through, gives its state back to an optimizer when it takes it, once it is moved to the device
    of the training: without this, the scheduler would go on changing groups that no optimizer
    reads, and the learning rate of the run would stay what it is at its first update.
    """

    def __init__(self, optimizers):
        self.optimizers = list(optimizers)
        super().__init__(self.groups(), {})

    def groups(self):
        return [group for optimizer in self.optimizers for group in optimizer.param_groups]

    def add_param_group(self, param_group):
        """A group of weights is the one of an optimizer, which updates it: a group that is added here would be updated by none."""
        if not any(param_group is group for group in self.groups()):
            raise ValueError("A group of weights is added to the optimizer that updates it, not to the several optimizers that are taken for one.")
        super().add_param_group(param_group)

    def __getstate__(self):
        # What a copy is made from: an optimizer of torch only gives its groups and its state
        return {**super().__getstate__(), "optimizers": self.optimizers}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for optimizer in self.optimizers:
            optimizer.step()
        return loss

    def state_dict(self):
        return {"optimizers": [optimizer.state_dict() for optimizer in self.optimizers]}

    def load_state_dict(self, state_dict):
        states = state_dict["optimizers"]
        # Before any optimizer is given a state: the state of the first ones would be loaded, and their groups would not be read again
        if len(states) != len(self.optimizers):
            raise ValueError(f"A state of {len(states)} optimizers is given to {len(self.optimizers)} optimizers.")
        for optimizer, state in zip(self.optimizers, states):
            optimizer.load_state_dict(state)
        self.param_groups = self.groups()


def shared(model, decayed):
    """The weights that a run trains, as Muon and another optimizer share them: (matrices, weights that decay, other weights), each one [(name, weight)].

    Muon updates the matrices of the hidden layers: the weights of two dimensions of the body of
    the model (`base_model`), but the ones of its embeddings. The other optimizer updates all the
    other weights that are trained: the embeddings, the biases and the weights of the
    normalisations, which are not matrices or not the ones of a layer, and what the model has
    around its body, the head of an encoder for the task of the run or the layer that gives a
    decoder the scores of its tokens. It is what torch says of its Muon (`Other parameters, such as
    bias, and embedding, should be optimized by a standard method such as AdamW`), and what its
    author says of the embeddings, of the heads and of the gains and biases of the hidden layers
    (https://github.com/KellerJordan/Muon).

    The body of a model is what the library names so, which is not the same layers for every
    model: the layer that pools a BERT is in its body, and the ones that do so for a RoBERTa, a
    DeBERTa or a ModernBERT are in their head. A model that names no body has all its matrices
    updated by Muon, but its embeddings.

    `decayed` are the names of the weights that the library decays: the other optimizer is given
    two groups, as the library gives them to its own, and the weight decay of a run is not applied
    to a bias nor to the weights of a normalisation.

    The small matrices that a method adds to the layers of a decoder (LoRA) are matrices of its
    body: Muon updates them, and the other optimizer the magnitudes of DoRA, which are vectors. The
    weights that are not trained, as the ones of the model under these matrices, are nobody's.
    """
    body = {id(weight) for weight in getattr(model, "base_model", model).parameters()}
    embeddings = {id(weight) for module in model.modules() if isinstance(module, torch.nn.Embedding) for weight in module.parameters()}
    matrices, decaying, others = [], [], []
    for name, weight in model.named_parameters():
        if not weight.requires_grad:
            continue
        if weight.ndim == 2 and id(weight) in body and id(weight) not in embeddings:
            matrices.append((name, weight))
        elif name in decayed:
            decaying.append((name, weight))
        else:
            others.append((name, weight))
    return matrices, decaying, others


def muon(trainer):
    """Muon for the matrices of the hidden layers of the model of a Trainer, and the AdamW of the library for its other weights: see `shared`.

    Both have the learning rate and the weight decay of the run, which the scheduler of the
    library changes for both. Muon scales its updates as `SCALE` says, and its other values are
    `VALUES`: a momentum of 0.95, of Nesterov, and five steps of what makes a matrix orthogonal.
    AdamW is the one that the library builds for the arguments of the run, with its groups of
    weights: the ones that decay, and the ones that do not.

    The run stops, and says so, when it trains no matrix that Muon updates. It is told when it is
    trained on the CPU, where Muon is slow: see `ON_THE_CPU`.
    """
    model, args = trainer.model, trainer.args
    matrices, decaying, others = shared(model, set(trainer.get_decay_parameter_names(model)))
    if not matrices:
        sys.exit(f"`--optimizer {MUON}`: Muon updates the matrices of the hidden layers of a model, and this run trains none. "
                 "Without the option, the weights of the run are updated by AdamW.")
    optimizers = [torch.optim.Muon([weight for _, weight in matrices], lr=args.learning_rate, weight_decay=args.weight_decay, adjust_lr_fn=SCALE, **VALUES)]
    if decaying or others:
        of_the_library, values = trainer.get_optimizer_cls_and_kwargs(args, model)
        groups = [{"params": [weight for _, weight in decaying], "weight_decay": args.weight_decay},
                  {"params": [weight for _, weight in others], "weight_decay": 0.0}]
        optimizers.append(of_the_library([group for group in groups if group["params"]], **values))
    # The processes that share a training each build their optimizer: the first one says it for all
    if trainer.is_world_process_zero():
        logging.info(said(matrices, decaying + others))
        if args.device.type == "cpu":
            logging.warning(ON_THE_CPU)
    return Together(optimizers)


def said(matrices, others):
    """What a run that is trained with Muon says of its weights: how many each optimizer updates."""
    def counted(weights):
        return f"{sum(weight.numel() for _, weight in weights):,} weights"

    rest = f"and AdamW its {len(others)} other tensors of weights ({counted(others)})" if others else "which are all the weights that the run trains"
    return f"`{MUON}`: Muon updates {len(matrices)} matrices of the hidden layers of the model ({counted(matrices)}), {rest}."


# How the optimizer that a run asks for is built, from the Trainer of the run: {name: function}. The AdamW of the library is not
# built here: the Trainer of a run that asks for none builds it
BUILT = {MUON: muon}


def create(name, trainer):
    """The optimizer that a run asks for, for its Trainer."""
    return BUILT[name](trainer)


def stop_if_not_installed(name):
    """Stop a run that asks for an optimizer which the torch that is installed does not have, before it loads anything: Muon came with torch 2.9."""
    if name == MUON and not hasattr(torch.optim, "Muon"):
        sys.exit(f"`--optimizer {MUON}`: torch {torch.__version__} has no Muon, which came with torch {TORCH_OF_MUON} (`pip install -U \"{TORCH}\"`). "
                 "Without the option, the weights of the run are updated by AdamW.")
