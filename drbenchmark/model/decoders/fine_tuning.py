"""The fine-tuning of a decoder for a task: the model learns to write the answer of each example of the training set after its prompt.

- `full_finetuning`: all the weights of the model are trained.
- `lora`: the weights of the model stay what they are, and small matrices that are added to its
  layers are trained (LoRA, with the library `peft`).
- `qlora`: the same, on weights that are loaded in 4 bits (QLoRA, with the library `bitsandbytes`,
  on a GPU of NVIDIA).
- `dora`: the small matrices of `lora`, and a magnitude for each output of a layer, which is trained
  with them: the matrices then only change the direction of the weights of the layer (DoRA).

What the model reads for an example is what a run that trains nothing gives it, the prompt of the
run, and what it learns to write is the answer of the example, as a `few_shot` run shows one. The
loss is the one of the tokens of the answer: the model does not learn to write the prompts. The model
of the run is the one of the epoch whose loss on the validation set is the lowest, or of the last
epoch for a corpus that has no validation set. It then answers the test set as a model that is not
trained does: its answers are read and scored in the same way.

`--devices N --strategy ddp` shares the training of `full_finetuning`, `lora` and `dora` between N GPUs:
N processes train together, each on its part of a batch, and leave the weights that they trained to
the run, which answers the test set alone, on one GPU (`drbenchmark.train.distributed`). `qlora` is
trained on one GPU.

A run keeps what it trained where the run of an encoder keeps its model, `models/fine_tuned/<task>/`:
the small matrices of `lora`, `qlora` and `dora`, without the weights of the model that they are
added to, unless `--keep_model false` is given; and all the weights of `full_finetuning`, which are
as large as the model, when `--keep_model true` is given. See `keep`.
"""

import dataclasses
import importlib.util
import logging
import os
import sys

import torch
from transformers import AutoTokenizer

from . import generation, in_context, of, prompts
from .. import methods
from ...train import display, distributed, trainer as training

# The label of a token that the loss does not count: the ones of the prompt, and what fills a batch
NOT_COUNTED = -100
# What a model is given of an example when it is trained
OF_THE_MODEL = ("input_ids", "attention_mask", "labels")
# The score of the validation set that chooses the epoch whose model is the one of the run: the lowest loss
CHECKPOINT = "loss"
# The methods whose small matrices are added to weights that stay as they are saved: on a GPU of NVIDIA, in half precision for most decoders
ON_WEIGHTS_AS_SAVED = (methods.LORA, methods.DORA)
# The file that says which model small matrices are added to, in the directory where a run keeps them
OF_ADAPTERS = "adapter_config.json"


def four_bits():
    """How the weights of a model are loaded in 4 bits, for `qlora`: the run stops, and says why, where they cannot be."""
    if importlib.util.find_spec("bitsandbytes") is None:
        sys.exit(
            "`qlora` loads the weights of the model in 4 bits with the library bitsandbytes, which is not installed for the Python that runs this "
            "command: `pip install bitsandbytes`, on a machine that has a GPU of NVIDIA. `lora` trains the same matrices on the weights as they are.")
    if not torch.cuda.is_available():
        sys.exit("`qlora` loads the weights of the model in 4 bits on a GPU of NVIDIA, and this machine has none that is visible. "
                 "`lora` trains the same matrices on the weights as they are.")
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)


def in_four_bits(args, options):
    """The model of a `qlora` run: its weights are loaded in 4 bits, and the library prepares it for its training.

    What is not in 4 bits, as the weights that normalise, is then in single precision. A run that
    is asked again with the small matrices that it kept loads its model in the same way: it
    computes with the weights that the run computed with.
    """
    import peft

    # The weights are loaded on the GPU itself: the ones of 4 bits are not moved
    model = generation.MODEL_CLASS.from_pretrained(args.model_name, quantization_config=four_bits(), device_map={"": 0}, **options)
    return peft.prepare_model_for_kbit_training(model)


def load(args):
    """The tokenizer and the model that a run trains, with the small matrices of its method when it has some: (tokenizer, model).

    All the weights are trained in single precision. The ones that stay what they are, under
    small matrices, are loaded as they are saved on a GPU of NVIDIA, in half precision for most
    decoders, or in 4 bits for `qlora`. The Trainer moves the model to what it is computed on.
    """
    device = generation.device_of(args)
    options = training.code_options(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True, **options)
    if args.method == methods.QLORA:
        model = in_four_bits(args, options)
    else:
        precision = "auto" if device == "cuda" and args.method in ON_WEIGHTS_AS_SAVED else torch.float32
        model = generation.MODEL_CLASS.from_pretrained(args.model_name, **{generation.PRECISION: precision}, low_cpu_mem_usage=True, **options)
    if args.method in methods.WITH_ADAPTERS:
        import peft

        # Small matrices on every linear layer of the model, but the one that gives the scores of the tokens. With the
        # magnitudes of DoRA, which are trained with them, the matrices only change the direction of the weights of a layer
        adapters = peft.LoraConfig(
            task_type="CAUSAL_LM", r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, target_modules="all-linear",
            use_dora=args.method == methods.DORA)
        model = with_adapters(args, model, adapters)
    return tokenizer, model


def kept_by(args, directory):
    """The tokenizer and the model of a run that trained a decoder, from what it kept of its training in a directory, and what describes what the model is on: (tokenizer, model, hardware).

    The small matrices of the run are given back to the model that they were added to, which is
    loaded as the run loaded it, or the directory has all the weights that the run trained. The
    model is on what the run is computed on, to answer as the run asked it. `OSError` or
    `ValueError` from the libraries when the directory does not have what the run kept there.
    """
    device = generation.device_of(args)
    options = training.code_options(args)
    tokenizer = AutoTokenizer.from_pretrained(directory, use_fast=True, **options)
    matrices = os.path.isfile(os.path.join(directory, OF_ADAPTERS))
    if args.method == methods.QLORA:
        model = in_four_bits(args, options)
    else:
        precision = "auto" if device == "cuda" and args.method in ON_WEIGHTS_AS_SAVED else torch.float32
        model = generation.MODEL_CLASS.from_pretrained(args.model_name if matrices else directory, **{generation.PRECISION: precision}, low_cpu_mem_usage=True, **options)
    if matrices:
        import peft

        model = peft.PeftModel.from_pretrained(model, directory)
    if args.method != methods.QLORA:
        # The weights of 4 bits are loaded on the GPU itself, and are not moved
        model.to(device)
    model.eval()
    return tokenizer, model, generation.hardware_of(device, model)


def with_adapters(args, model, adapters):
    """A model with the small matrices of the method of a run: the run stops, and says why, where the library cannot add the ones of `dora`.

    The first versions of peft that have DoRA add it to the linear layers of most decoders, and not
    to the ones of GPT-2 (`Conv1D`), where they fail on the sizes of two tensors.
    """
    import peft
    from transformers.pytorch_utils import Conv1D

    try:
        return peft.get_peft_model(model, adapters)
    except RuntimeError as error:
        if args.method == methods.DORA and any(isinstance(module, Conv1D) for module in model.modules()):
            sys.exit(
                f"`dora`: peft {peft.__version__} cannot add its matrices to the layers of {args.model}, which are the ones of GPT-2 ({error}). "
                "A later version of peft can: `pip install -U \"peft<1\"`. `lora` trains small matrices on these layers.")
        raise


def half_precision(args, model):
    """What the Trainer is told of the precision of the computations: half precision on a GPU of NVIDIA, where the weights are in it or are all trained."""
    if generation.device_of(args) != "cuda":
        return {}
    if model.dtype == torch.float16:
        return {"fp16": True}
    if model.dtype == torch.bfloat16 or args.method not in ON_WEIGHTS_AS_SAVED:
        return {"bf16": True} if torch.cuda.is_bf16_supported() else {"fp16": True}
    return {}


def arguments_of_the_training(run, model):
    """The arguments of the Trainer of a run: the ones of every training, with what a decoder asks for.

    The loss alone is computed on the validation set: the Trainer would keep the scores that the
    model gives to every token of its vocabulary, for every token of every example, which do not fit
    in memory.
    """
    return training.training_arguments(run, CHECKPOINT, prediction_loss_only=True, **half_precision(run.args, model))


def encoded(task, tokenizer, prompt, templates, example, labels, features, context=None):
    """What a model is given of an annotated example when it is trained: the tokens of its prompt, then the ones of its answer, which the loss counts.

    `templates` are the ones of what the prompt asks and of how it writes an answer. `fits` says
    whether the model can read the example whole: `context` is the number of tokens that it reads.
    """
    asked, written = templates
    question = prompts.rendered(prompt, asked, prompts.values_of(task, example, labels))
    answer = in_context.answer_of(task, prompt, written, example, labels, features)
    text, begins = generation.text_of(tokenizer, question, prompt.system, prompt.answer)
    read = tokenizer(text, add_special_tokens=begins, return_token_type_ids=False)["input_ids"]
    taught = tokenizer(generation.taught(tokenizer, question, answer, prompt.system, prompt.answer), add_special_tokens=False, return_token_type_ids=False)["input_ids"]
    return {
        "input_ids": read + taught,
        "attention_mask": [1] * (len(read) + len(taught)),
        "labels": [NOT_COUNTED] * len(read) + taught,
        "fits": context is None or len(read) + len(taught) <= context,
    }


def batches(padding):
    """What makes a batch of examples that do not have the same number of tokens: the shortest ones are filled on their right, with tokens that nothing counts."""
    def batch(examples):
        longest = max(len(example["input_ids"]) for example in examples)
        filled = {name: [] for name in OF_THE_MODEL}
        for example in examples:
            missing = longest - len(example["input_ids"])
            filled["input_ids"].append(list(example["input_ids"]) + [padding] * missing)
            filled["attention_mask"].append(list(example["attention_mask"]) + [0] * missing)
            filled["labels"].append(list(example["labels"]) + [NOT_COUNTED] * missing)
        return {name: torch.tensor(values) for name, values in filled.items()}

    return batch


def keep(run, trainer):
    """Write what a run trained where a run keeps its model, with its tokenizer: the directory.

    The small matrices of a method that trains some are written alone, with what says which model
    they are added to: tens of megabytes for a model of several gigabytes. A model whose weights
    were all trained is written whole. The weights are the ones of the best epoch of the run, or
    of its last epoch for a corpus that has no validation set, which the run has in memory: the
    processes of a shared training left them to it.
    """
    trainer.save_model(run.model_path)
    return run.model_path


def fine_tune(task, args=None):
    """Train a decoder to write the answers of the training set, ask it for its answer to each example of the test set, and write the results of the run.

    `args` are the arguments of the run, when what starts it read them: the ones of the command line otherwise.
    """
    run = training.start(task.dataset, task=task, args=args)
    args, dataset = run.args, run.dataset
    try:
        prompt = prompts.of_a_run(args)
        templates = prompts.compiled(prompt), prompts.compiled(prompt, "reference", of(task).REFERENCE)
    except prompts.PromptError as error:
        sys.exit(str(error))
    labels = task.label_names(dataset)
    run.labels = labels

    tokenizer, model = load(args)
    context = generation.context_of(model)
    features = dataset["train"].features

    def of_the_model(example):
        return encoded(task, tokenizer, prompt, templates, example, labels, features, context)

    try:
        train, validation, test = training.prepare_splits(run, of_the_model, batched=False)
    except prompts.PromptError as error:
        sys.exit(str(error))
    learned = []
    for name, split in (("training", train), ("validation", validation)):
        if split is None:
            # A corpus that has no validation set: the model of the last epoch is the one that the run asks
            learned.append(None)
            continue
        fits = split.select([number for number, whole in enumerate(split["fits"]) if whole])
        # The processes that share a training are this script too: the run says it once, and not each of them
        if len(fits) < len(split) and not distributed.is_worker():
            logging.warning(f"{len(split) - len(fits)} of the {len(split)} examples of the {name} set are left out: the model reads {context} tokens, and they have more with their answers.")
        if len(fits) == 0:
            sys.exit(f"No example of the {name} set is left to train the model: it reads {context} tokens, and each of them has more with its answer.")
        learned.append(fits.remove_columns([column for column in fits.column_names if column not in OF_THE_MODEL]))

    if not distributed.is_worker():
        display.write(f"Fine-tuning ({args.method}): the model learns to write the answers of the training set after the prompt `{prompt.name}` of {display.shown_path(prompt.file)}")
    padding = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    trainer = training.create_trainer(model, arguments_of_the_training(run, model), learned[0], learned[1], tokenizer, None, data_collator=batches(padding))
    training.train(run, trainer, saved=False)
    run.hardware = {**run.hardware, "dtype": str(trainer.model.dtype).replace("torch.", "")}
    # Before the model answers the test set: answers that fail do not lose what was trained
    kept = keep(run, trainer) if args.keep_model else None

    trainer.model.eval()
    display.write("")
    display.write(f"Fine-tuned: {len(test)} examples of the test set, prompt `{prompt.name}` of {display.shown_path(prompt.file)}")
    in_context.write_answers(
        run, task, trainer.model, tokenizer, prompt, test, labels, kept=kept,
        validation=training.validation_score(trainer), trainer_state=dataclasses.asdict(trainer.state))
