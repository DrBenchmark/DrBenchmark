"""A decoder that answers: the model as it is loaded, the text that it is given for a prompt, and what it generates after it.

The model is loaded as it is saved, without a head: `AutoModelForCausalLM`. It answers one prompt
at a time, and always in the same way: the token that it gives its highest score to is taken at
each step, and nothing is drawn.
"""

import re

import torch
from packaging.version import parse as parse_version
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import __version__ as transformers_version

from ...train import trainer as training

# The class of `transformers` that loads a decoder
MODEL_CLASS = AutoModelForCausalLM
# What names the precision of the weights that are loaded: `dtype` since transformers 4.56
PRECISION = "dtype" if parse_version(transformers_version) >= parse_version("4.56") else "torch_dtype"

# What some models write before their answer, between these marks: it is not their answer
THOUGHTS = re.compile(r"<think>.*?(</think>|\Z)", re.DOTALL)


def device_of(args):
    """What the model is computed on: the first GPU that is visible, the one of a Mac, or the CPU. `--devices cpu` asks for the CPU."""
    if args.devices == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load(args):
    """The tokenizer and the model of a run, on what it is computed on, and what describes this for the results: (tokenizer, model, hardware).

    On a GPU, the weights are loaded as they are saved: in half precision for most decoders, which
    is half of their memory. A CPU computes in single precision.

    The weights are read from their files as they are needed, then moved to the device. The library
    can also load them on the device itself (`device_map`): it then first reserves the memory of the
    whole model there, which the GPU of a Mac does not give back to the weights. A model of 16 GB
    took 29 GB, and the machine ran out of memory.
    """
    device = device_of(args)
    options = training.code_options(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True, **options)
    model = MODEL_CLASS.from_pretrained(args.model_name, **{PRECISION: torch.float32 if device == "cpu" else "auto"}, low_cpu_mem_usage=True, **options)
    model.to(device)
    model.eval()
    hardware = {
        "device": device,
        "gpus": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())] if device == "cuda" else [],
        "processes": 1,
        "strategy": None,
        "dtype": str(model.dtype).replace("torch.", ""),
    }
    return tokenizer, model, hardware


def context_of(model):
    """The number of tokens that a model reads, with the ones that it generates: None when its configuration does not say it."""
    for name in ("max_position_embeddings", "n_positions"):
        length = getattr(model.config, name, None)
        if isinstance(length, int) and length > 0:
            return length
    return None


def text_of(tokenizer, user, system=None, answer="", shown=()):
    """The text that the model continues for a prompt, and whether the tokenizer still has to add what begins a text: (text, bool).

    - A tokenizer that has a chat template writes the text: what the model is told first, `system`, and
      what it is asked, `user`, then what begins an answer. A template that knows no first message of
      this kind is given both in what the model is asked.
    - Without a chat template, the model continues a text: `system`, `user`, then `answer`, as `Réponse :`.

    `shown` are the examples that the model reads before what it is asked, each with its answer:
    [(what is asked for the example, its answer)]. They are earlier turns of the conversation, for a
    chat template: what was asked, then what the model answered. In a text, each of them is written
    as what the model is asked, with its answer after what begins an answer.
    """
    if tokenizer.chat_template is None:
        def with_what_begins_an_answer(asked, answered=None):
            beginning = "\n".join(part for part in (asked, answer) if part)
            if answered is None:
                return beginning
            return f"{beginning} {answered}" if answer else f"{beginning}\n{answered}"

        parts = [system, *(with_what_begins_an_answer(asked, answered) for asked, answered in shown), with_what_begins_an_answer(user)]
        return "\n\n".join(part for part in parts if part), True

    messages = [message for asked, answered in shown for message in ({"role": "user", "content": asked}, {"role": "assistant", "content": answered})]
    messages.append({"role": "user", "content": user})
    return conversation(tokenizer, messages, system), False


def conversation(tokenizer, messages, system=None, to_answer=True):
    """The text that a chat template writes for messages, after what the model is told first: with what begins an answer, when the model is `to_answer`."""
    import jinja2

    def written(messages):
        # A model that may write what it thinks before its answer is asked for its answer: a template that does not know this ignores it
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=to_answer, enable_thinking=False)

    if not system:
        return written(messages)
    try:
        return written([{"role": "system", "content": system}] + messages)
    except jinja2.TemplateError:
        # Before the first thing that the model is asked: the first example that it is shown, when it is shown some
        return written([{"role": "user", "content": f"{system}\n\n{messages[0]['content']}"}] + messages[1:])


def taught(tokenizer, user, answered, system=None, answer=""):
    """What a model is taught to write after the text that `text_of` gives for a prompt: the answer of the example, then what ends an answer.

    A chat template writes the answer as a turn of the conversation, with what ends a turn. When what
    it writes for the whole conversation does not begin with the text that the model continues, and for
    a model that continues a text, the answer is followed by the token that ends a text.
    """
    end = tokenizer.eos_token or ""
    if tokenizer.chat_template is None:
        return (f" {answered}" if answer else f"\n{answered}") + end
    text, _ = text_of(tokenizer, user, system, answer)
    whole = conversation(tokenizer, [{"role": "user", "content": user}, {"role": "assistant", "content": answered}], system, to_answer=False)
    return whole[len(text):] if whole.startswith(text) and whole[len(text):].strip() else answered + end


def answer_to(model, tokenizer, text, add_special_tokens, max_new_tokens):
    """What the model generates after a text: None for a text that it cannot read whole, with what it would generate."""
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=add_special_tokens, return_token_type_ids=False).to(model.device)
    length = inputs["input_ids"].shape[1]
    context = context_of(model)
    if context is not None and length + max_new_tokens > context:
        return None
    with torch.inference_mode():
        generated = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            # The token of the highest score at each step: what a model says of how its tokens are drawn is not used
            do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    # As the model wrote it: some tokenizers remove the space that is before a punctuation mark when they are not told otherwise
    return tokenizer.decode(generated[0, length:], skip_special_tokens=True, clean_up_tokenization_spaces=False)


def without_thoughts(answer):
    """The answer of a model, without what it wrote as its thoughts before it."""
    return THOUGHTS.sub("", answer).strip()
