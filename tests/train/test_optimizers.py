"""Tests of what updates the weights of a run that trains its model: the optimizer that the run asks for, `--optimizer`, and what its Trainer does with it.

The models are tiny ones, whose weights the library draws: what is asserted of them holds for any weights.
"""

import argparse
import copy
import importlib
import logging
import pickle
import re
import types
from pathlib import Path

import pytest

from drbenchmark.train import arguments as script_arguments, run as run_module

EXAMPLES, EPOCHS, BATCH = 12, 2, 4
LEARNING_RATE, WEIGHT_DECAY = 2e-3, 0.01
# The matrices of a layer of a BERT: the ones of its hidden layers
OF_A_LAYER = ("attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense", "intermediate.dense", "output.dense")
EMBEDDINGS = ["bert.embeddings.word_embeddings.weight", "bert.embeddings.position_embeddings.weight", "bert.embeddings.token_type_embeddings.weight"]
# What a test gives for the optimizer of a run of before, whose arguments had none
OF_BEFORE = object()
# The other kinds of encoders that `models.yaml` names, as tiny ones: (kind of the library, its values, where the matrices of its layers are,
# the matrices that it has around its body). The values of the DeBERTa are the ones of CamemBERTa, which reads the positions of its words in its layers
SMALL = {"vocab_size": 40, "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 32, "max_position_embeddings": 64, "num_labels": 3}
OTHER_ENCODERS = [
    ("CamembertForSequenceClassification", SMALL, ("roberta.encoder.layer.",), ["classifier.dense.weight", "classifier.out_proj.weight"]),
    ("XLMRobertaForTokenClassification", SMALL, ("roberta.encoder.layer.",), ["classifier.weight"]),
    ("DebertaV2ForSequenceClassification", {**SMALL, "relative_attention": True, "pos_att_type": ["p2c", "c2p"], "position_buckets": 8, "norm_rel_ebd": "layer_norm",
                                            "share_att_key": True, "max_relative_positions": -1, "position_biased_input": False},
     ("deberta.encoder.layer.",), ["pooler.dense.weight", "classifier.weight"]),
    ("FlaubertForSequenceClassification", {"vocab_size": 40, "emb_dim": 16, "n_layers": 1, "n_heads": 2, "max_position_embeddings": 64, "num_labels": 3},
     ("transformer.attentions.", "transformer.ffns."), ["sequence_summary.summary.weight"]),
    ("ModernBertForSequenceClassification", {**SMALL, "reference_compile": False, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2, "cls_token_id": 1, "sep_token_id": 2},
     ("model.layers.",), ["head.dense.weight", "classifier.weight"]),
]


@pytest.fixture(scope="module")
def optimizers():
    """The module `drbenchmark.train.optimizers`. It loads torch: it is only imported by the tests that need it."""
    return importlib.import_module("drbenchmark.train.optimizers")


@pytest.fixture
def with_muon():
    """The tests of Muon itself are skipped with a torch that has none: such a run stops, see `test_run_stops_before_it_reads_anything_with_a_torch_that_has_no_muon`."""
    import torch

    if not hasattr(torch.optim, "Muon"):
        pytest.skip("the torch that is installed has no Muon, which came with torch 2.9")


def tiny(kind="BertForSequenceClassification"):
    """An encoder of two small layers with the head of a kind of task, as a run builds it."""
    import transformers

    config = transformers.BertConfig(vocab_size=40, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, max_position_embeddings=64, num_labels=3)
    return getattr(transformers, kind)(config)


def decoder(tied=False):
    """A decoder of one small layer, as a run that trains all its weights has it: `tied`, one that reads and writes its tokens with the same matrix."""
    import transformers

    return transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, tie_word_embeddings=tied))


def with_small_matrices(dora=False):
    """This decoder with the small matrices that a run adds to its linear layers, and the magnitudes of DoRA when it is asked."""
    import peft

    return peft.get_peft_model(decoder(), peft.LoraConfig(task_type="CAUSAL_LM", r=2, target_modules="all-linear", use_dora=dora))


def decayed_by_the_library(model):
    """The names of the weights that the Trainer of the library decays: what does not use the Trainer itself."""
    from transformers import Trainer

    return set(Trainer.get_decay_parameter_names(None, model))


def names(weights):
    return [name for name, _ in weights]


def created(trainer, tmp_path, model, optimizer=None, **options):
    """The Trainer of a run that asks for an optimizer, for a tiny training on the CPU: 12 examples by batches of 4, without a validation set."""
    import torch

    class Examples(torch.utils.data.Dataset):
        def __len__(self):
            return EXAMPLES

        def __getitem__(self, index):
            return {"input_ids": [index + 5, 3, 4], "attention_mask": [1, 1, 1], "labels": index % 3}

    def batch(examples):
        return {name: torch.tensor([example[name] for example in examples]) for name in examples[0]}

    args = argparse.Namespace(output_dir=str(tmp_path / "models"), batch_size=BATCH, learning_rate=LEARNING_RATE, gradient_accumulation_steps=1, epochs=EPOCHS,
                              weight_decay=WEIGHT_DECAY, devices="cpu", strategy=None, half_precision=None, seed=0)
    if optimizer is not OF_BEFORE:
        args.optimizer = optimizer
    run = types.SimpleNamespace(args=args, checkpoints=str(tmp_path / "models" / "run.checkpoints"), dataset={"train": None, "test": None})
    return trainer.create_trainer(model, trainer.training_arguments(run, "weighted_f1"), Examples(), None, None, None, data_collator=batch, **options)


def test_optimizers_that_a_run_may_ask_for(optimizers):
    """The first one is the AdamW of the library, which builds it itself: the other ones are built for the Trainer of the run."""
    assert run_module.OPTIMIZERS == ("adamw", "muon") == (run_module.ADAMW, run_module.MUON)
    assert set(optimizers.BUILT) == set(run_module.OPTIMIZERS) - {run_module.ADAMW}
    # The command line of a run is given one of them
    parser = argparse.ArgumentParser()
    script_arguments.add_arguments(parser)
    for name in run_module.OPTIMIZERS:
        assert parser.parse_args(["--config", "pos.yaml", "--optimizer", name]).optimizer == name
    assert parser.parse_args(["--config", "pos.yaml"]).optimizer is None
    with pytest.raises(SystemExit):
        parser.parse_args(["--config", "pos.yaml", "--optimizer", "sgd"])


def test_several_optimizers_are_one_for_what_schedules_their_learning_rate(optimizers):
    """The groups of weights of the optimizers are the ones that a scheduler changes: before and after the optimizers are given their state back, as accelerate does."""
    import torch

    first, second = (torch.nn.Parameter(torch.ones(2)) for _ in range(2))
    of_each = [torch.optim.SGD([first], lr=1.0), torch.optim.SGD([second], lr=1.0, momentum=0.5)]
    together = optimizers.Together(of_each)
    assert isinstance(together, torch.optim.Optimizer) and together.optimizers == of_each
    assert len(together.param_groups) == 2 and all(group is of_one.param_groups[0] for group, of_one in zip(together.param_groups, of_each))
    scheduler = torch.optim.lr_scheduler.LambdaLR(together, lambda step: 0.5 ** step)

    def update():
        for weight in (first, second):
            weight.grad = torch.ones(2)
        together.step()
        scheduler.step()

    # Each optimizer updates its own weights with the rate that it has, and is given the next one
    update()
    assert first.tolist() == [0.0, 0.0] and second.tolist() == [0.0, 0.0]
    assert [of_one.param_groups[0]["lr"] for of_one in of_each] == [0.5, 0.5]

    # The state of each optimizer, in their order. An optimizer that is given a state has other groups than before
    state = together.state_dict()
    assert list(state) == ["optimizers"] and state["optimizers"] == [of_one.state_dict() for of_one in of_each]
    before = [of_one.param_groups[0] for of_one in of_each]
    together.load_state_dict(state)
    assert all(of_one.param_groups[0] is not group for of_one, group in zip(of_each, before))
    # The groups are the ones of the optimizers again: the scheduler goes on changing what they read
    assert all(group is of_one.param_groups[0] for group, of_one in zip(together.param_groups, of_each))
    update()
    # The second optimizer kept its momentum: 0.5 x 1 + 1, with a rate of 0.5
    assert first.tolist() == [-0.5, -0.5] and second.tolist() == [-0.75, -0.75]
    assert [of_one.param_groups[0]["lr"] for of_one in of_each] == [0.25, 0.25]

    # A state is the one of as many optimizers: another one is refused before any of them is given a state
    groups = [of_one.param_groups[0] for of_one in of_each]
    with pytest.raises(ValueError, match="^A state of 1 optimizers is given to 2 optimizers.$"):
        together.load_state_dict({"optimizers": state["optimizers"][:1]})
    assert all(of_one.param_groups[0] is group for of_one, group in zip(of_each, groups))

    # A group of weights is the one of an optimizer: one that is added to the optimizers together would be updated by none
    with pytest.raises(ValueError, match="^A group of weights is added to the optimizer that updates it, not to the several optimizers that are taken for one.$"):
        together.add_param_group({"params": [torch.nn.Parameter(torch.ones(2))]})
    assert len(together.param_groups) == 2 and all(group is of_one.param_groups[0] for group, of_one in zip(together.param_groups, of_each))


@pytest.mark.parametrize("copied", [copy.deepcopy, lambda together: pickle.loads(pickle.dumps(together))], ids=["copy", "pickle"])
def test_copy_of_several_optimizers_has_its_own_optimizers(copied, optimizers):
    """A copy updates the copies of the weights, with optimizers of its own whose groups are its groups: an optimizer of torch only gives a copy its groups and its state."""
    import torch

    first, second = (torch.nn.Parameter(torch.ones(2)) for _ in range(2))
    together = optimizers.Together([torch.optim.SGD([first], lr=1.0), torch.optim.SGD([second], lr=0.5)])
    other = copied(together)
    assert [type(of_one) for of_one in other.optimizers] == [torch.optim.SGD, torch.optim.SGD]
    assert all(of_one is not original for of_one, original in zip(other.optimizers, together.optimizers, strict=True))
    assert len(other.param_groups) == 2 and all(group is of_one.param_groups[0] for group, of_one in zip(other.param_groups, other.optimizers))
    weights = [group["params"][0] for group in other.param_groups]
    assert all(weight is not original for weight, original in zip(weights, (first, second)))
    for weight in weights:
        weight.grad = torch.ones(2)
    other.step()
    assert [weight.tolist() for weight in weights] == [[0.0, 0.0], [0.5, 0.5]]
    # The weights of the first one are where they were
    assert first.tolist() == second.tolist() == [1.0, 1.0]


def test_closure_of_several_optimizers_is_evaluated_once(optimizers):
    """What computes the loss again is called once, with gradients, whatever the number of optimizers: each of them then updates its weights."""
    import torch

    first, second = (torch.nn.Parameter(torch.ones(1)) for _ in range(2))
    together = optimizers.Together([torch.optim.SGD([first], lr=0.5), torch.optim.SGD([second], lr=0.25)])
    calls = []

    def closure():
        calls.append(torch.is_grad_enabled())
        loss = (first ** 2).sum() + (second ** 2).sum()
        loss.backward()
        return loss

    assert together.step(closure).item() == 2.0 and calls == [True]
    assert (first.item(), second.item()) == (0.0, 0.5)
    # Without one, nothing is given back
    assert together.step() is None


@pytest.mark.parametrize("kind, pooled", [("BertForSequenceClassification", True), ("BertForTokenClassification", False)])
def test_muon_is_given_the_matrices_of_the_hidden_layers(kind, pooled, optimizers):
    """The matrices of the body of the model, but its embeddings: the head of the task, the embeddings, the biases and the normalisations are the ones of the other optimizer."""
    model = tiny(kind)
    matrices, decaying, others = optimizers.shared(model, decayed_by_the_library(model))
    of_the_body = [f"bert.encoder.layer.{layer}.{of_one}.weight" for layer in (0, 1) for of_one in OF_A_LAYER] + (["bert.pooler.dense.weight"] if pooled else [])
    assert names(matrices) == of_the_body and all(weight.ndim == 2 for _, weight in matrices)
    # The embeddings are matrices too, and the weights of the head: they decay, as the library decays them
    assert names(decaying) == EMBEDDINGS + ["classifier.weight"]
    # What does not decay: the biases, and the weights of the normalisations
    assert others and all(weight.ndim == 1 and (name.endswith(".bias") or name.endswith("LayerNorm.weight")) for name, weight in others)
    # Each weight of the model has one optimizer, and the weights themselves are given
    assert sorted(names(matrices + decaying + others)) == sorted(name for name, _ in model.named_parameters())
    assert all(weight is dict(model.named_parameters())[name] for name, weight in matrices + decaying + others)

    # A weight that is not trained is nobody's
    frozen = f"bert.encoder.layer.0.{OF_A_LAYER[0]}.weight", "bert.embeddings.word_embeddings.weight", "classifier.bias"
    for name in frozen:
        dict(model.named_parameters())[name].requires_grad_(False)
    left = optimizers.shared(model, decayed_by_the_library(model))
    assert [names(weights) for weights in left] == [[name for name in names(weights) if name not in frozen] for weights in (matrices, decaying, others)]


@pytest.mark.parametrize("kind, values, layers, of_the_head", OTHER_ENCODERS, ids=[kind for kind, *_ in OTHER_ENCODERS])
def test_muon_is_given_the_matrices_of_the_layers_of_the_other_encoders(kind, values, layers, of_the_head, optimizers):
    """The matrices of the layers of each kind of encoder, and no other: its embeddings and the matrices of its head, which the library does not put in its body, are the ones of the other optimizer."""
    import torch
    import transformers

    try:
        of_this_kind, of_its_values = getattr(transformers, kind), getattr(transformers, kind.split("For")[0] + "Config")
    except Exception as error:
        # A kind that the library does not have, or one that it cannot import with the torch that is installed. It says the second
        # in more than one way: transformers 4.40 with a RuntimeError, which `hasattr` does not take for an answer
        pytest.skip(f"the library that is installed does not give {kind} ({type(error).__name__})")
    model = of_this_kind(of_its_values(**values))
    matrices, decaying, others = optimizers.shared(model, decayed_by_the_library(model))
    weights = dict(model.named_parameters())
    of_the_embeddings = {f"{name}.weight" for name, module in model.named_modules() if isinstance(module, torch.nn.Embedding)}
    assert of_the_embeddings and of_the_embeddings <= set(weights) and set(of_the_head) <= set(weights)
    # Muon: every matrix of the layers, and they are all the matrices of the body but its embeddings
    assert names(matrices) == [name for name, weight in weights.items() if weight.ndim == 2 and name.startswith(layers) and name not in of_the_embeddings]
    assert len(matrices) >= 4
    # The other optimizer: the embeddings and the matrices of the head, which decay, and what is not a matrix
    assert {name for name, weight in decaying + others if weight.ndim == 2} == of_the_embeddings | set(of_the_head) <= set(names(decaying))
    assert sorted(names(matrices + decaying + others)) == sorted(weights)


def test_matrices_of_a_model_without_a_body_are_all_its_matrices_but_its_embeddings(optimizers):
    """What is not a model of the library has no body that is named: its matrices are the ones of its layers."""
    import torch

    model = torch.nn.Sequential(torch.nn.Embedding(5, 4), torch.nn.Linear(4, 3), torch.nn.LayerNorm(3), torch.nn.Linear(3, 2, bias=False), torch.nn.Conv1d(2, 2, 3, bias=False))
    matrices, decaying, others = optimizers.shared(model, {"0.weight", "1.weight", "3.weight", "4.weight"})
    # The weights of a convolution have three dimensions: the Muon of torch only updates matrices
    assert model[4].weight.ndim == 3
    assert [names(weights) for weights in (matrices, decaying, others)] == [["1.weight", "3.weight"], ["0.weight", "4.weight"], ["1.bias", "2.weight", "2.bias"]]


def test_muon_is_given_the_matrices_of_the_layers_of_a_decoder_that_is_trained_whole(optimizers):
    """The matrices of its layers: the embeddings of its tokens and the layer that gives the scores of its tokens, which is not in its body, are the ones of the other optimizer."""
    model = decoder()
    matrices, decaying, others = optimizers.shared(model, decayed_by_the_library(model))
    # Seven linear layers in a layer of a Llama: four of its attention, three of what follows it
    of_the_layer = [f"model.layers.0.{of_one}.weight" for of_one in (
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]
    assert names(matrices) == of_the_layer
    # The two other matrices of the model decay, and the weights of its normalisations are vectors: the library decays them or not, with its version
    assert {"model.embed_tokens.weight", "lm_head.weight"} <= set(names(decaying))
    rest = [name for name, _ in decaying + others if name not in ("model.embed_tokens.weight", "lm_head.weight")]
    assert sorted(rest) == ["model.layers.0.input_layernorm.weight", "model.layers.0.post_attention_layernorm.weight", "model.norm.weight"]

    # A decoder that reads and writes its tokens with the same matrix has it once: it is an embedding, for the other optimizer
    tied = decoder(tied=True)
    assert tied.lm_head.weight is tied.model.embed_tokens.weight
    of_muon, decaying, others = optimizers.shared(tied, decayed_by_the_library(tied))
    assert names(of_muon) == of_the_layer and [name for name in names(decaying + others) if "embed" in name or "head" in name] == ["model.embed_tokens.weight"]
    assert "model.embed_tokens.weight" in names(decaying)


@pytest.mark.parametrize("dora", [False, True], ids=["lora", "dora"])
def test_muon_is_given_the_small_matrices_of_a_decoder(dora, optimizers):
    """The small matrices that a method adds to the layers of a decoder are the matrices that its run trains: the magnitudes of DoRA are vectors, for the other optimizer."""
    model = with_small_matrices(dora)
    matrices, decaying, others = optimizers.shared(model, decayed_by_the_library(model))
    trained = [name for name, weight in model.named_parameters() if weight.requires_grad]
    # Seven linear layers in a layer of a Llama, with two small matrices each: the weights of the model itself are not trained
    assert len(matrices) == 14 and all(("lora_A" in name or "lora_B" in name) and weight.ndim == 2 for name, weight in matrices)
    assert sorted(names(matrices + decaying + others)) == sorted(trained)
    magnitudes = decaying + others
    if dora:
        assert len(magnitudes) == 7 and all("lora_magnitude_vector" in name and weight.ndim == 1 for name, weight in magnitudes)
    else:
        assert magnitudes == []


def test_muon_and_adamw_have_the_learning_rate_and_the_weight_decay_of_the_run(trainer, optimizers, with_muon, tmp_path, caplog, monkeypatch):
    """Muon for the matrices, scaled so that the values of the run mean what they mean for AdamW, and the AdamW of the library for the other weights, in its two groups."""
    import torch

    model = tiny()
    of_the_run = created(trainer, tmp_path, model, "muon")
    assert getattr(of_the_run.args, optimizers.OF_THE_RUN) == "muon" and of_the_run.optimizer is None
    with caplog.at_level(logging.INFO):
        together = of_the_run.create_optimizer()
    assert type(together) is optimizers.Together and [type(of_one) for of_one in together.optimizers] == [torch.optim.Muon, torch.optim.AdamW]
    muon, adamw = together.optimizers
    [of_muon], (decaying, others) = muon.param_groups, adamw.param_groups
    assert (of_muon["lr"], of_muon["weight_decay"], of_muon["adjust_lr_fn"]) == (LEARNING_RATE, WEIGHT_DECAY, "match_rms_adamw") and optimizers.SCALE == "match_rms_adamw"
    # Its other values are the ones that are written for it, which are the ones of torch 2.9 and 2.15
    assert {name: of_muon[name] for name in optimizers.VALUES} == optimizers.VALUES
    assert optimizers.VALUES == {"momentum": 0.95, "nesterov": True, "ns_steps": 5, "ns_coefficients": (3.4445, -4.775, 2.0315), "eps": 1e-7}
    # AdamW is the one that the library builds for the arguments of the run, with a group that decays and one that does not
    of_the_library, values = of_the_run.get_optimizer_cls_and_kwargs(of_the_run.args, model)
    assert of_the_library is torch.optim.AdamW and values["lr"] == LEARNING_RATE
    assert [(group["lr"], group["weight_decay"]) for group in (decaying, others)] == [(LEARNING_RATE, WEIGHT_DECAY), (LEARNING_RATE, 0.0)]
    for name in set(values) - {"lr"}:
        assert decaying[name] == others[name] == values[name], name

    # The weights of each group are the ones that `shared` gives it: every weight of the model is in one of them
    weights = optimizers.shared(model, decayed_by_the_library(model))
    assert [[id(weight) for weight in group["params"]] for group in together.param_groups] == [[id(weight) for _, weight in of_a_group] for of_a_group in weights]
    assert sorted(id(weight) for group in together.param_groups for weight in group["params"]) == sorted(id(weight) for weight in model.parameters())
    # The run says how many weights each optimizer updates
    in_matrices = sum(weight.numel() for name, weight in model.named_parameters() if weight.ndim == 2 and name.startswith(("bert.encoder", "bert.pooler")))
    in_the_others = sum(weight.numel() for weight in model.parameters()) - in_matrices
    # And, as it is trained on the CPU, that Muon is slow there
    assert [(record.levelname, record.getMessage()) for record in caplog.records if "Muon" in record.getMessage()] == [
        ("INFO", f"`muon`: Muon updates 13 matrices of the hidden layers of the model ({in_matrices:,} weights), "
                 f"and AdamW its 28 other tensors of weights ({in_the_others:,} weights)."),
        ("WARNING", "`--optimizer muon`: this run is trained on the CPU, where the updates of Muon are slow. torch computes them with numbers of 16 bits "
                    "(bfloat16), which a CPU does not multiply fast: several seconds for each matrix of a model of the size of BERT, at each update.")]
    # The Trainer that is asked again has its optimizer
    assert of_the_run.create_optimizer() is together

    # A run that is trained on a GPU is not told so
    on_a_gpu = created(trainer, tmp_path, tiny(), "muon")
    caplog.clear()
    with monkeypatch.context() as elsewhere, caplog.at_level(logging.INFO):
        elsewhere.setattr(type(on_a_gpu.args), "device", property(lambda self: torch.device("cuda")))
        assert type(on_a_gpu.create_optimizer()) is optimizers.Together
    assert [record.levelname for record in caplog.records if "Muon" in record.getMessage()] == ["INFO"]

    # The values of Muon are given to it, whatever the ones that torch would choose
    monkeypatch.setattr(optimizers, "VALUES", {**optimizers.VALUES, "momentum": 0.5, "ns_steps": 3})
    [of_another] = created(trainer, tmp_path, tiny(), "muon").create_optimizer().optimizers[0].param_groups
    assert (of_another["momentum"], of_another["ns_steps"], of_another["nesterov"]) == (0.5, 3, True)

    # The processes that share a training each build their optimizer, and the first one alone says so
    of_another_process = created(trainer, tmp_path, tiny(), "muon")
    monkeypatch.setattr(of_another_process, "is_world_process_zero", lambda: False)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert type(of_another_process.create_optimizer()) is optimizers.Together
    assert not [record for record in caplog.records if "Muon" in record.getMessage()]


def test_small_matrices_alone_are_trained_by_muon_alone(trainer, optimizers, with_muon, tmp_path, caplog):
    """A run that trains nothing but matrices has no other optimizer, and says so."""
    import torch

    model = with_small_matrices()
    of_the_run = created(trainer, tmp_path, model, "muon")
    with caplog.at_level(logging.INFO):
        together = of_the_run.create_optimizer()
    assert [type(of_one) for of_one in together.optimizers] == [torch.optim.Muon] and len(together.param_groups) == 1
    trained = [weight for weight in model.parameters() if weight.requires_grad]
    assert [id(weight) for weight in together.param_groups[0]["params"]] == [id(weight) for weight in trained]
    assert [record.getMessage() for record in caplog.records if "Muon" in record.getMessage()] == [
        f"`muon`: Muon updates 14 matrices of the hidden layers of the model ({sum(weight.numel() for weight in trained):,} weights), "
        "which are all the weights that the run trains.", optimizers.ON_THE_CPU]

    # With the magnitudes of DoRA, the other optimizer has them
    together = created(trainer, tmp_path, with_small_matrices(dora=True), "muon").create_optimizer()
    assert [type(of_one) for of_one in together.optimizers] == [torch.optim.Muon, torch.optim.AdamW]
    # The magnitudes decay, as the library decays them: AdamW has one group of weights, and none that is empty
    assert [(len(group["params"]), group["weight_decay"]) for group in together.param_groups] == [(14, WEIGHT_DECAY), (7, WEIGHT_DECAY)]


def test_run_that_asks_for_no_optimizer_is_trained_by_the_one_of_the_library(trainer, optimizers, tmp_path):
    """The AdamW of the library, for all the weights: the run that asks for it by its name, the one that asks for nothing, and a run of before, which had no such argument."""
    import torch

    model = tiny()
    for asked in (None, "adamw", OF_BEFORE):
        of_the_run = created(trainer, tmp_path, model, asked)
        assert getattr(of_the_run.args, optimizers.OF_THE_RUN) == (None if asked is OF_BEFORE else asked)
        optimizer = of_the_run.create_optimizer()
        assert type(optimizer) is torch.optim.AdamW and [group["weight_decay"] for group in optimizer.param_groups] == [WEIGHT_DECAY, 0.0]
        assert sum(len(group["params"]) for group in optimizer.param_groups) == len(list(model.parameters()))
    # What the library gives to its own Trainer does not name an optimizer of a run
    assert not hasattr(trainer.TrainingArguments(str(tmp_path / "library"), report_to="none"), optimizers.OF_THE_RUN)

    # An optimizer that a Trainer is given is the one that it has, whatever its run asks for
    given = torch.optim.SGD(model.parameters(), lr=0.1)
    assert created(trainer, tmp_path, model, "muon", optimizers=(given, None)).create_optimizer() is given


def test_learning_rate_of_both_optimizers_is_the_one_that_the_trainer_schedules(trainer, optimizers, with_muon, tmp_path):
    """A training of a few updates: accelerate takes the optimizer of the Trainer, and the rate of Muon and of AdamW goes down to nothing, update after update."""
    import torch
    from transformers import TrainerCallback

    rates = []

    class Watch(TrainerCallback):
        def on_step_end(self, args, state, control, optimizer=None, **kwargs):
            rates.append([group["lr"] for group in optimizer.param_groups])

    model = tiny()
    before = {name: weight.detach().clone() for name, weight in model.named_parameters()}
    matrices, decaying, others = optimizers.shared(model, decayed_by_the_library(model))
    of_the_run = created(trainer, tmp_path, model, "muon", callbacks=[Watch()])
    of_the_run.train()

    # 12 examples by batches of 4, twice: six updates, and a rate that is the same for the three groups of weights
    updates = EPOCHS * EXAMPLES // BATCH
    assert len(rates) == updates == of_the_run.state.global_step and all(len(of_an_update) == 3 and len(set(of_an_update)) == 1 for of_an_update in rates)
    assert [of_an_update[0] for of_an_update in rates] == pytest.approx([LEARNING_RATE * (1 - update / updates) for update in range(1, updates + 1)])
    # The optimizers themselves read this rate, under what accelerate made of the one of the Trainer
    together = of_the_run.optimizer
    while hasattr(together, "optimizer"):
        together = together.optimizer
    assert type(together) is optimizers.Together
    muon, adamw = together.optimizers
    assert [group["lr"] for of_one in (muon, adamw) for group in of_one.param_groups] == [0.0, 0.0, 0.0]
    # Each of them updated its weights: Muon has the momentum of each matrix, and AdamW counted the updates of each other weight
    assert all("momentum_buffer" in muon.state[weight] for _, weight in matrices) and len(muon.state) == len(matrices)
    assert all(int(adamw.state[weight]["step"]) == updates for _, weight in decaying + others) and len(adamw.state) == len(decaying + others)
    # The weights that decay are not what they were, the matrices among them, and none is lost
    assert all(not torch.equal(weight, before[name]) for name, weight in matrices + decaying)
    assert all(torch.isfinite(weight).all() for weight in model.parameters())


def test_gradients_of_every_optimizer_are_unscaled_and_their_update_skipped_together(optimizers, with_muon):
    """Half precision on a GPU: the loss of a run is scaled, and what scales it unscales the gradients of the groups of the optimizer before its update. The groups are the ones of every optimizer, and an update whose gradients are not all finite is the one of none."""
    import torch

    features, expected = (torch.randn(5, size, generator=torch.Generator().manual_seed(size)) for size in (6, 4))

    def built():
        torch.manual_seed(0)
        layer = torch.nn.Linear(6, 4)
        of_each = [torch.optim.Muon([layer.weight], lr=0.01, weight_decay=0.01, adjust_lr_fn=optimizers.SCALE), torch.optim.AdamW([layer.bias], lr=0.01, weight_decay=0.0)]
        return layer, optimizers.Together(of_each)

    def loss(layer):
        return ((layer(features) - expected) ** 2).mean()

    plain, together = built()
    for _ in range(3):
        loss(plain).backward()
        together.step()
        together.zero_grad()

    # A scale that is a power of two changes no number of a gradient: the three updates are the ones without it, for both optimizers
    layer, together = built()
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    for _ in range(3):
        scaler.scale(loss(layer)).backward()
        assert layer.bias.grad is not None and layer.weight.grad is not None
        scaler.unscale_(together)
        scaler.step(together)
        scaler.update()
        together.zero_grad()
    assert scaler.get_scale() == 1024.0 and not torch.equal(layer.weight, built()[0].weight)
    assert torch.equal(layer.weight, plain.weight) and torch.equal(layer.bias, plain.bias)

    # A gradient of the second optimizer that is not finite: the matrix of the first one is not updated either, and the scale is lowered
    layer, together = built()
    scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
    scaler.scale(loss(layer)).backward()
    layer.bias.grad[0] = float("inf")
    before = layer.weight.detach().clone(), layer.bias.detach().clone()
    scaler.unscale_(together)
    scaler.step(together)
    scaler.update()
    assert torch.equal(layer.weight, before[0]) and torch.equal(layer.bias, before[1])
    assert [len(of_one.state) for of_one in together.optimizers] == [0, 0] and scaler.get_scale() == 512.0


def test_run_that_trains_no_matrix_is_not_trained_by_muon(trainer, with_muon, tmp_path):
    """Muon has nothing to update in a model whose hidden layers are not trained: the run stops, and says so."""
    model = tiny()
    for name, weight in model.named_parameters():
        weight.requires_grad_(not name.startswith(("bert.encoder", "bert.pooler")))
    with pytest.raises(SystemExit) as stopped:
        created(trainer, tmp_path, model, "muon").create_optimizer()
    assert str(stopped.value) == ("`--optimizer muon`: Muon updates the matrices of the hidden layers of a model, and this run trains none. "
                                  "Without the option, the weights of the run are updated by AdamW.")


def test_run_stops_before_it_reads_anything_with_a_torch_that_has_no_muon(trainer, optimizers, monkeypatch, tmp_path):
    """Muon came with torch 2.9: a run that asks for it with an earlier torch stops when it starts, before it looks for its corpus and its model."""
    import torch

    class Read(Exception):
        """The run went on to look for its corpus and its model."""

    def looked_for(*given, **more):
        raise Read()

    monkeypatch.setattr(trainer, "check_copies", looked_for)

    def start(optimizer):
        args = argparse.Namespace(task="cas-pos", model="some/model", seed=0, run_dir=str(tmp_path / "runs"), output_dir=str(tmp_path / "models"))
        if optimizer is not OF_BEFORE:
            args.optimizer = optimizer
        trainer.start("DrBenchmark/CAS", args=args)

    monkeypatch.delattr(torch.optim, "Muon", raising=False)
    with pytest.raises(SystemExit) as stopped:
        start("muon")
    assert str(stopped.value) == (
        f"`--optimizer muon`: torch {torch.__version__} has no Muon, which came with torch 2.9 (`pip install -U \"torch<2.16\"`). "
        "Without the option, the weights of the run are updated by AdamW.")
    # The other runs go on: the one of AdamW, and a run of before, which has no such argument
    for optimizer in (None, OF_BEFORE):
        with pytest.raises(Read):
            start(optimizer)
    optimizers.stop_if_not_installed(None)
    optimizers.stop_if_not_installed("adamw")

    # With a torch that has it, the run that asks for Muon goes on too
    monkeypatch.setattr(torch.optim, "Muon", object(), raising=False)
    with pytest.raises(Read):
        start("muon")


def test_torch_that_a_run_is_told_to_install_is_the_one_of_the_requirements(optimizers):
    """The message of a torch that has no Muon names the torch to install: the one that `requirements.txt` allows, and not a later one that the benchmark cannot be used with."""
    requirements = [line.split("#")[0].strip() for line in (Path(__file__).resolve().parents[2] / "requirements.txt").read_text().splitlines()]
    assert [requirement for requirement in requirements if re.split(r"[^A-Za-z0-9._-]", requirement)[0] == "torch"] == [optimizers.TORCH]
