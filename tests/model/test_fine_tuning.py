"""Tests of `drbenchmark.model.decoders.fine_tuning`: what a decoder is given when it is trained, and how its model is loaded for each method.

No model is trained here: the runs that train a small decoder are in `tests/train/test_decoders.py`.
"""

from types import SimpleNamespace

import pytest

import conftest

from drbenchmark.model.decoders import prompts
from drbenchmark.task import multiple_choice as questions
from drbenchmark.task import sequence_classification as classes

# The template of a model that begins its answers with something that its earlier answers do not have, as the models that may write their thoughts first
CHAT_TEMPLATE_THAT_BEGINS_AN_ANSWER = conftest.CHAT_TEMPLATE.replace("<|assistant|>\n{% endif %}", "<|assistant|>\n<think>\n\n</think>\n\n{% endif %}")
assert CHAT_TEMPLATE_THAT_BEGINS_AN_ANSWER != conftest.CHAT_TEMPLATE


@pytest.fixture(scope="module")
def fine_tuning():
    """The module that trains a decoder: it loads the libraries that train."""
    from drbenchmark.model.decoders import fine_tuning

    return fine_tuning


@pytest.fixture(scope="module")
def generation():
    from drbenchmark.model.decoders import generation

    return generation


@pytest.fixture(scope="module")
def tokenizers(tmp_path_factory):
    """The tokenizers of small decoders: with a chat template, with one that begins an answer in its own way, and without one."""
    from transformers import AutoTokenizer

    loaded = {}
    for name, template in (("chat", conftest.CHAT_TEMPLATE), ("thinks", CHAT_TEMPLATE_THAT_BEGINS_AN_ANSWER), ("text", None)):
        path = tmp_path_factory.mktemp(name)
        conftest.build_tiny_decoder(path, chat_template=template)
        loaded[name] = AutoTokenizer.from_pretrained(path)
    return loaded


@pytest.fixture
def prompt(tmp_path):
    """A prompt that tells something to the model first, and one that does not and begins an answer in its own way."""
    (tmp_path / "yaml").mkdir()
    (tmp_path / "prompts").mkdir()
    (tmp_path / "yaml" / "cls.yaml").write_text("task: mine-cls\n", encoding="utf-8")
    (tmp_path / "prompts" / "cls.yaml").write_text(
        "first:\n  system: Tu es un assistant.\n  user: 'Phrase : {{ text }}'\nsecond:\n  user: '{{ text }}'\n  answer: 'Classe :'\n", encoding="utf-8")
    return lambda name: prompts.find(tmp_path / "yaml" / "cls.yaml", name)


# ---------------------------------------------------------------------------------------------
# What a model is taught to write
# ---------------------------------------------------------------------------------------------

def test_model_that_continues_a_text_is_taught_the_answer_and_what_ends_a_text(generation, tokenizers):
    """After what begins an answer, a space then the answer, as an example that is shown has it: the token that ends a text follows it."""
    tokenizer = tokenizers["text"]
    assert generation.taught(tokenizer, "Une question ?", "A, C", None, "Réponse :") == " A, C</s>"
    assert generation.taught(tokenizer, "Une question ?", "A, C", "Tu es un assistant.", "Réponse :") == " A, C</s>"
    # A prompt that begins an answer with nothing: the answer is on the next line
    assert generation.taught(tokenizer, "Une question ?", "neutral", None, "") == "\nneutral</s>"
    text, _ = generation.text_of(tokenizer, "Une question ?", None, "Réponse :")
    assert text + generation.taught(tokenizer, "Une question ?", "A, C", None, "Réponse :") == "Une question ?\nRéponse : A, C</s>"


def test_model_that_has_a_chat_template_is_taught_its_answer_as_a_turn(generation, tokenizers):
    """What the template writes for the answer of the model, after what it writes for what the model is asked: the whole is the conversation."""
    tokenizer = tokenizers["chat"]
    for system in (None, "Tu es un assistant."):
        text, _ = generation.text_of(tokenizer, "Une question ?", system)
        taught = generation.taught(tokenizer, "Une question ?", "A, C", system)
        assert taught == "A, C\n"
        assert text + taught == generation.conversation(
            tokenizer, [{"role": "user", "content": "Une question ?"}, {"role": "assistant", "content": "A, C"}], system, to_answer=False)


def test_template_that_begins_an_answer_in_its_own_way_is_followed_by_the_answer(generation, tokenizers):
    """A template that writes the earlier answers of a model without what begins a new one: the answer follows what the model continues, then the token that ends a text."""
    tokenizer = tokenizers["thinks"]
    text, _ = generation.text_of(tokenizer, "Une question ?")
    assert text == "<s><|user|>\nUne question ?\n<|assistant|>\n<think>\n\n</think>\n\n"
    assert generation.taught(tokenizer, "Une question ?", "A, C") == "A, C</s>"


# ---------------------------------------------------------------------------------------------
# An example of a training, and a batch
# ---------------------------------------------------------------------------------------------

def features():
    from datasets import ClassLabel, Features, Value

    return Features({"id": Value("string"), "text": Value("string"), "label": ClassLabel(names=["negation", "neutral"])})


def test_loss_of_an_example_is_the_one_of_its_answer(fine_tuning, generation, tokenizers, prompt):
    """The model reads what a run that trains nothing gives it, then the answer of the example: the tokens of the answer are the ones that the loss counts."""
    task = classes.Task(dataset="Some/Dataset", build_text=None, inputs={"text": "text"})
    example = {"id": "7", "text": "Pas de fièvre.", "label": 0}
    for name, tokenizer, written in (("first", tokenizers["chat"], "negation\n"), ("second", tokenizers["text"], " negation</s>"), ("first", tokenizers["text"], " negation</s>")):
        asked = prompt(name)
        templates = prompts.compiled(asked), prompts.compiled(asked, "reference", "{{ reference }}")
        encoded = fine_tuning.encoded(task, tokenizer, asked, templates, example, ["negation", "neutral"], features())
        question = "Phrase : Pas de fièvre." if name == "first" else "Pas de fièvre."
        text, begins = generation.text_of(tokenizer, question, asked.system, asked.answer)
        read = tokenizer(text, add_special_tokens=begins)["input_ids"]
        taught = tokenizer(written, add_special_tokens=False)["input_ids"]
        assert encoded["input_ids"] == read + taught and encoded["attention_mask"] == [1] * len(encoded["input_ids"])
        assert encoded["labels"] == [-100] * len(read) + taught and encoded["fits"] is True
        # What the model reads is the text of a run that trains nothing, to the token: the first one begins a text, once
        assert encoded["input_ids"].count(tokenizer.bos_token_id) == 1 and encoded["input_ids"][0] == tokenizer.bos_token_id
        assert tokenizer.decode(encoded["input_ids"][len(read):], clean_up_tokenization_spaces=False) == written
        # The model reads a number of tokens: an example that has more, with its answer, does not fit
        whole = len(encoded["input_ids"])
        assert fine_tuning.encoded(task, tokenizer, asked, templates, example, ["negation", "neutral"], features(), whole)["fits"] is True
        assert fine_tuning.encoded(task, tokenizer, asked, templates, example, ["negation", "neutral"], features(), whole - 1)["fits"] is False


def test_answer_that_a_model_is_taught_is_the_one_that_the_prompt_writes(fine_tuning, tokenizers, prompt, tmp_path):
    """The letters of the answers of a question, or what `reference` writes: an answer that the run would not read stops it."""
    from datasets import ClassLabel, Features, Sequence, Value

    question = questions.Task(dataset="Some/Dataset", build_text=None, inputs={"question": "text"}, labels=questions.LETTERS)
    of_a_question = Features({"id": Value("string"), "question": Value("string"), "correct_answers": Sequence(ClassLabel(names=list(questions.LETTERS)))})
    (tmp_path / "prompts" / "cls.yaml").write_text("letters:\n  user: '{{ question }}'\nwrong:\n  user: '{{ question }}'\n  reference: 'Je ne sais pas.'\n", encoding="utf-8")
    tokenizer = tokenizers["text"]
    asked = prompt("letters")
    templates = prompts.compiled(asked), prompts.compiled(asked, "reference", "{{ reference | upper | join(', ') }}")
    encoded = fine_tuning.encoded(question, tokenizer, asked, templates, {"id": "q1", "question": "Une question ?", "correct_answers": [0, 2]}, questions.LETTERS, of_a_question)
    taught = [token for token, label in zip(encoded["input_ids"], encoded["labels"]) if label != -100]
    assert tokenizer.decode(taught, clean_up_tokenization_spaces=False) == " A, C</s>"
    wrong = prompt("wrong")
    with pytest.raises(SystemExit) as error:
        fine_tuning.encoded(question, tokenizer, wrong, (prompts.compiled(wrong), prompts.compiled(wrong, "reference")), {"id": "q1", "question": "Une question ?", "correct_answers": [0, 2]},
                            questions.LETTERS, of_a_question)
    assert str(error.value).endswith("the answer of the example q1 of the training set is written 'Je ne sais pas.', which is not read as 'ac'. "
                                     "`reference` is how the answer of an example is written for the model.")


def test_batch_fills_its_shortest_examples_with_what_nothing_counts(fine_tuning):
    """On their right: the tokens of an example keep their places, and neither the model nor the loss counts what follows them."""
    batch = fine_tuning.batches(padding=9)([
        {"input_ids": [2, 5, 6, 7, 8], "attention_mask": [1] * 5, "labels": [-100, -100, 6, 7, 8]},
        {"input_ids": [2, 5, 4], "attention_mask": [1] * 3, "labels": [-100, -100, 4]},
    ])
    assert {name: values.tolist() for name, values in batch.items()} == {
        "input_ids": [[2, 5, 6, 7, 8], [2, 5, 4, 9, 9]],
        "attention_mask": [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]],
        "labels": [[-100, -100, 6, 7, 8], [-100, -100, 4, -100, -100]],
    }
    assert fine_tuning.NOT_COUNTED == -100 and fine_tuning.OF_THE_MODEL == ("input_ids", "attention_mask", "labels") and fine_tuning.CHECKPOINT == "loss"


# ---------------------------------------------------------------------------------------------
# The model of each method
# ---------------------------------------------------------------------------------------------

class Loaded:
    """What stands for a model that is loaded: it says its precision."""

    def __init__(self, dtype):
        self.dtype = dtype


def arguments(method, **more):
    return SimpleNamespace(devices=1, model="some/writer", model_name="some/writer", hub_model_name="some/writer", method=method,
                           lora_r=8, lora_alpha=16, lora_dropout=0.1, **more)


@pytest.fixture
def loads(fine_tuning, generation, monkeypatch):
    """What `fine_tuning.load` asks the libraries, in the order it does: [(what, arguments)]. The device is the one that a test gives."""
    import peft

    asked = []
    device = {"name": "cpu"}
    monkeypatch.setattr(generation, "device_of", lambda args: device["name"])
    monkeypatch.setattr(fine_tuning.AutoTokenizer, "from_pretrained", lambda name, **options: asked.append(("tokenizer", name, options)) or "tokenizer")
    monkeypatch.setattr(generation.MODEL_CLASS, "from_pretrained", lambda name, **options: asked.append(("model", name, options)) or "model")
    monkeypatch.setattr(peft, "LoraConfig", lambda **options: asked.append(("matrices", options)) or "matrices")
    monkeypatch.setattr(peft, "get_peft_model", lambda model, matrices: asked.append(("with matrices", model, matrices)) or "model with matrices")
    monkeypatch.setattr(peft, "prepare_model_for_kbit_training", lambda model: asked.append(("for 4 bits", model)) or "model of 4 bits")
    return asked, device


def test_every_weight_is_trained_in_single_precision(fine_tuning, generation, loads):
    """The model is loaded from its files, without a head, in single precision on every device: the Trainer moves it."""
    import torch

    asked, device = loads
    for name in ("cpu", "mps", "cuda"):
        asked.clear()
        device["name"] = name
        assert fine_tuning.load(arguments("full_finetuning")) == ("tokenizer", "model")
        assert asked == [
            ("tokenizer", "some/writer", {"use_fast": True, "trust_remote_code": False}),
            ("model", "some/writer", {generation.PRECISION: torch.float32, "low_cpu_mem_usage": True, "trust_remote_code": False}),
        ]


@pytest.mark.parametrize("method", ["lora", "dora"])
def test_small_matrices_are_added_to_every_linear_layer(method, fine_tuning, generation, loads):
    """`lora` and `dora` keep the weights as they are saved on a GPU of NVIDIA, in single precision elsewhere, and add the matrices of the run to the model: with their magnitudes, for `dora`."""
    import torch

    asked, device = loads
    for name, precision in (("cpu", torch.float32), ("mps", torch.float32), ("cuda", "auto")):
        asked.clear()
        device["name"] = name
        assert fine_tuning.load(arguments(method)) == ("tokenizer", "model with matrices")
        assert asked[1:] == [
            ("model", "some/writer", {generation.PRECISION: precision, "low_cpu_mem_usage": True, "trust_remote_code": False}),
            ("matrices", {"task_type": "CAUSAL_LM", "r": 8, "lora_alpha": 16, "lora_dropout": 0.1, "target_modules": "all-linear", "use_dora": method == "dora"}),
            ("with matrices", "model", "matrices"),
        ]
    assert fine_tuning.ON_WEIGHTS_AS_SAVED == ("lora", "dora")


@pytest.mark.parametrize("method, trained", [("lora", {"lora_A", "lora_B"}), ("dora", {"lora_A", "lora_B", "lora_magnitude_vector"})])
def test_weights_that_a_method_trains_are_its_matrices_and_the_magnitudes_of_dora(method, trained, fine_tuning, generation, monkeypatch, tmp_path):
    """The model of a run, as the library builds it: `lora` trains two small matrices for each linear layer, and `dora` a magnitude with them. They are what the processes of a shared training leave to the run."""
    import conftest

    from drbenchmark.train import distributed

    conftest.build_tiny_decoder(tmp_path, answer=None, linear=True)
    monkeypatch.setattr(generation, "device_of", lambda args: "cpu")
    tokenizer, model = fine_tuning.load(SimpleNamespace(
        devices="cpu", model=str(tmp_path), model_name=str(tmp_path), hub_model_name=None, method=method, lora_r=4, lora_alpha=8, lora_dropout=0.0))
    names = distributed.trained(model)
    assert {part for name in names for part in name.split(".") if part.startswith("lora_")} == trained
    # Every weight that is trained is one of them, and the ones of the model itself stay what they are
    assert all(any(part in trained for part in name.split(".")) for name in names)
    layers = len([name for name, module in model.named_modules() if name.endswith("lora_A")])
    assert layers > 0 and len(names) == len(trained) * layers


def test_dora_says_when_the_library_cannot_add_it_to_the_layers_of_gpt2(fine_tuning, monkeypatch):
    """The first versions of peft that have DoRA fail on the layers of GPT-2: the run says which library it is, what it answered, and what to do."""
    import peft
    import torch
    from transformers.pytorch_utils import Conv1D

    def fails(model, matrices):
        raise RuntimeError("The size of tensor a (96) must match the size of tensor b (32) at non-singleton dimension 1")

    monkeypatch.setattr(peft, "get_peft_model", fails)
    of_gpt2, of_llama = torch.nn.Sequential(Conv1D(4, 4)), torch.nn.Sequential(torch.nn.Linear(4, 4))
    with pytest.raises(SystemExit) as error:
        fine_tuning.with_adapters(arguments("dora"), of_gpt2, "matrices")
    assert str(error.value) == (
        f"`dora`: peft {peft.__version__} cannot add its matrices to the layers of some/writer, which are the ones of GPT-2 "
        "(The size of tensor a (96) must match the size of tensor b (32) at non-singleton dimension 1). "
        "A later version of peft can: `pip install -U \"peft<1\"`. `lora` trains small matrices on these layers.")
    # Another failure is the one of the library: on the linear layers of most decoders, or with another method
    for method, model in (("dora", of_llama), ("lora", of_gpt2), ("qlora", of_gpt2)):
        with pytest.raises(RuntimeError, match="The size of tensor a"):
            fine_tuning.with_adapters(arguments(method), model, "matrices")
    # A model that gets its matrices is the one that the library gives
    monkeypatch.setattr(peft, "get_peft_model", lambda model, matrices: (model, matrices))
    assert fine_tuning.with_adapters(arguments("dora"), of_gpt2, "matrices") == (of_gpt2, "matrices")


def test_weights_of_four_bits_are_loaded_on_the_gpu(fine_tuning, generation, loads, monkeypatch):
    """`qlora` loads the weights in 4 bits on the GPU itself, prepares the model for its training, then adds the matrices of the run."""
    asked, device = loads
    device["name"] = "cuda"
    monkeypatch.setattr(fine_tuning, "four_bits", lambda: "4 bits")
    assert fine_tuning.load(arguments("qlora")) == ("tokenizer", "model with matrices")
    assert asked[1:] == [
        ("model", "some/writer", {"quantization_config": "4 bits", "device_map": {"": 0}, "trust_remote_code": False}),
        ("for 4 bits", "model"),
        ("matrices", {"task_type": "CAUSAL_LM", "r": 8, "lora_alpha": 16, "lora_dropout": 0.1, "target_modules": "all-linear", "use_dora": False}),
        ("with matrices", "model of 4 bits", "matrices"),
    ]


def test_what_a_run_kept_is_given_back_to_the_model_as_the_run_loaded_it(fine_tuning, generation, monkeypatch, tmp_path):
    """A computed run is asked again with what it kept: its small matrices on the model as the run loaded it, or the weights of the directory. The model of `qlora` is prepared as its training prepared it."""
    import peft
    import torch

    asked, device = [], {"name": "cpu"}

    class Model:
        """What stands for a model: it says its name and its precision, and what is done with it."""

        def __init__(self, name, dtype=torch.float32):
            self.name, self.dtype = name, dtype

        def to(self, where):
            asked.append(("moved", self.name, where))

        def eval(self):
            asked.append(("evaluates", self.name))

    monkeypatch.setattr(generation, "device_of", lambda args: device["name"])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(fine_tuning.AutoTokenizer, "from_pretrained", lambda name, **options: asked.append(("tokenizer", name, options)) or "tokenizer")
    monkeypatch.setattr(generation.MODEL_CLASS, "from_pretrained", lambda name, **options: asked.append(("model", name, options)) or Model("model"))
    monkeypatch.setattr(peft.PeftModel, "from_pretrained", lambda model, directory: asked.append(("matrices", model.name, directory)) or Model("with matrices", torch.bfloat16))
    monkeypatch.setattr(peft, "prepare_model_for_kbit_training", lambda model: asked.append(("for 4 bits", model.name)) or Model("of 4 bits"))
    monkeypatch.setattr(fine_tuning, "four_bits", lambda: "4 bits")
    matrices, whole = tmp_path / "matrices", tmp_path / "whole"
    for directory in (matrices, whole):
        directory.mkdir()
    (matrices / fine_tuning.OF_ADAPTERS).write_text("{}")
    assert fine_tuning.OF_ADAPTERS == "adapter_config.json"
    code = {"trust_remote_code": False}

    def kept_by(method, directory, on):
        asked.clear()
        device["name"] = on
        tokenizer, model, hardware = fine_tuning.kept_by(arguments(method), str(directory))
        assert tokenizer == "tokenizer" and asked[0] == ("tokenizer", str(directory), {"use_fast": True, **code})
        assert hardware == {"device": on, "gpus": [], "processes": 1, "strategy": None, "dtype": str(model.dtype).replace("torch.", "")}
        return model.name, asked[1:]

    # The small matrices are added to the model of the run, in the precision of the run: the one of its files on a GPU of NVIDIA
    for method in ("lora", "dora"):
        for on, precision in (("cpu", torch.float32), ("mps", torch.float32), ("cuda", "auto")):
            assert kept_by(method, matrices, on) == ("with matrices", [
                ("model", "some/writer", {generation.PRECISION: precision, "low_cpu_mem_usage": True, **code}),
                ("matrices", "model", str(matrices)), ("moved", "with matrices", on), ("evaluates", "with matrices")])
    # All the weights that a run trained are the ones of its directory, in single precision
    for on in ("cpu", "cuda"):
        assert kept_by("full_finetuning", whole, on) == ("model", [
            ("model", str(whole), {generation.PRECISION: torch.float32, "low_cpu_mem_usage": True, **code}), ("moved", "model", on), ("evaluates", "model")])
    # The model of 4 bits is loaded on the GPU and prepared as for its training, before its matrices are added: it is not moved
    assert kept_by("qlora", matrices, "cuda") == ("with matrices", [
        ("model", "some/writer", {"quantization_config": "4 bits", "device_map": {"": 0}, **code}),
        ("for 4 bits", "model"), ("matrices", "of 4 bits", str(matrices)), ("evaluates", "with matrices")])


def test_qlora_stops_where_the_weights_cannot_be_loaded_in_four_bits(fine_tuning, monkeypatch):
    """Without the library that loads them, or without a GPU of NVIDIA: the run says which, and what trains the same matrices."""
    import importlib.util

    import torch

    found = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *more: None if name == "bitsandbytes" else found(name, *more))
    with pytest.raises(SystemExit) as error:
        fine_tuning.four_bits()
    assert str(error.value).startswith("`qlora` loads the weights of the model in 4 bits with the library bitsandbytes, which is not installed for the Python that runs this command: ")
    assert str(error.value).endswith("`lora` trains the same matrices on the weights as they are.")

    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *more: object() if name == "bitsandbytes" else found(name, *more))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as error:
        fine_tuning.four_bits()
    assert str(error.value) == ("`qlora` loads the weights of the model in 4 bits on a GPU of NVIDIA, and this machine has none that is visible. "
                                "`lora` trains the same matrices on the weights as they are.")

    # Where they can be: in 4 bits, as the method does it, with computations in half precision
    import transformers

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(transformers, "BitsAndBytesConfig", lambda **options: options)
    assert fine_tuning.four_bits() == {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_use_double_quant": True, "bnb_4bit_compute_dtype": torch.bfloat16}


def test_validation_set_only_gives_its_loss(fine_tuning, generation, monkeypatch):
    """The Trainer is asked for the loss of the validation set, which chooses the epoch, and not for the scores of every token: they do not fit in memory."""
    import torch

    from drbenchmark.train import trainer as training

    asked = []
    monkeypatch.setattr(training, "training_arguments", lambda run, checkpoint, **options: asked.append((run, checkpoint, options)) or "arguments")
    monkeypatch.setattr(generation, "device_of", lambda args: "cpu")
    run = SimpleNamespace(args=arguments("lora"))
    assert fine_tuning.arguments_of_the_training(run, Loaded(torch.float32)) == "arguments"
    assert asked == [(run, "loss", {"prediction_loss_only": True})]
    # With the half precision of the computations, on a GPU of NVIDIA
    monkeypatch.setattr(generation, "device_of", lambda args: "cuda")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    fine_tuning.arguments_of_the_training(run, Loaded(torch.bfloat16))
    assert asked[-1] == (run, "loss", {"prediction_loss_only": True, "bf16": True})


def test_computations_are_in_half_precision_on_a_gpu_of_nvidia(fine_tuning, generation, monkeypatch):
    """Where the weights are in half precision, and where they are all trained: the Trainer is told which half precision. Elsewhere, nothing is said."""
    import torch

    device = {"name": "cuda"}
    monkeypatch.setattr(generation, "device_of", lambda args: device["name"])
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert fine_tuning.half_precision(arguments("lora"), Loaded(torch.bfloat16)) == {"bf16": True}
    assert fine_tuning.half_precision(arguments("lora"), Loaded(torch.float16)) == {"fp16": True}
    # Weights that are saved in single precision stay in it under their small matrices
    assert fine_tuning.half_precision(arguments("lora"), Loaded(torch.float32)) == {}
    # The ones of `dora` are the ones of `lora`: as they are saved
    assert fine_tuning.half_precision(arguments("dora"), Loaded(torch.bfloat16)) == {"bf16": True}
    assert fine_tuning.half_precision(arguments("dora"), Loaded(torch.float16)) == {"fp16": True}
    assert fine_tuning.half_precision(arguments("dora"), Loaded(torch.float32)) == {}
    assert fine_tuning.half_precision(arguments("full_finetuning"), Loaded(torch.float32)) == {"bf16": True}
    assert fine_tuning.half_precision(arguments("qlora"), Loaded(torch.float32)) == {"bf16": True}
    # A GPU that does not have this half precision has the other one
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert fine_tuning.half_precision(arguments("full_finetuning"), Loaded(torch.float32)) == {"fp16": True}
    assert fine_tuning.half_precision(arguments("lora"), Loaded(torch.bfloat16)) == {"fp16": True}
    for name in ("mps", "cpu"):
        device["name"] = name
        assert fine_tuning.half_precision(arguments("lora"), Loaded(torch.bfloat16)) == {} == fine_tuning.half_precision(arguments("full_finetuning"), Loaded(torch.float32))
