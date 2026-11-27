"""A decoder that answers: the model as it is loaded, the text that it is given for a prompt, and what it generates after it.

The model is loaded as it is saved, without a head: `AutoModelForCausalLM`. It answers one prompt
at a time, and always in the same way: the token that it gives its highest score to is taken at
each step, and nothing is drawn.

A model may write what it thinks before its answer, between two marks: `<think>` and `</think>`.
A run asks it for its answer alone, unless it gives it tokens to think with (`--thinking`): the
model then writes its thoughts first, within this number of tokens, and its answer after them.
See `answer_after_thoughts`, and `Thoughts` for what stops a model while it writes.
"""

import re

import torch
from packaging.version import parse as parse_version
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
from transformers import __version__ as transformers_version

from ...train import trainer as training

# The class of `transformers` that loads a decoder
MODEL_CLASS = AutoModelForCausalLM
# What names the precision of the weights that are loaded: `dtype` since transformers 4.56
PRECISION = "dtype" if parse_version(transformers_version) >= parse_version("4.56") else "torch_dtype"

# What some models write before their answer, between these marks: it is not their answer
OPENED, CLOSED = "<think>", "</think>"
THOUGHTS = re.compile(r"<think>.*?(</think>|\Z)", re.DOTALL)
# What ends the thoughts of a model that did not end them within the tokens that it was given for them
ENDED_FOR_THE_MODEL = f"\n{CLOSED}\n\n"
# The last tokens of what a model wrote in which the marks of its thoughts are looked for, at each token: a tokenizer
# that does not have a mark as one token writes it with a few of them
TOKENS_OF_A_MARK = 16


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
    return tokenizer, model, hardware_of(device, model)


def hardware_of(device, model):
    """What describes, for the results, what a model that is asked is computed on: its device, the GPUs of the machine, and the precision of its weights."""
    return {
        "device": device,
        "gpus": [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())] if device == "cuda" else [],
        "processes": 1,
        "strategy": None,
        "dtype": str(model.dtype).replace("torch.", ""),
    }


def context_of(model):
    """The number of tokens that a model reads, with the ones that it generates: None when its configuration does not say it."""
    for name in ("max_position_embeddings", "n_positions"):
        length = getattr(model.config, name, None)
        if isinstance(length, int) and length > 0:
            return length
    return None


def text_of(tokenizer, user, system=None, answer="", shown=(), thinking=False):
    """The text that the model continues for a prompt, and whether the tokenizer still has to add what begins a text: (text, bool).

    - A tokenizer that has a chat template writes the text: what the model is told first, `system`, and
      what it is asked, `user`, then what begins an answer. A template that knows no first message of
      this kind is given both in what the model is asked.
    - Without a chat template, the model continues a text: `system`, `user`, then `answer`, as `Réponse :`.

    `shown` are the examples that the model reads before what it is asked, each with its answer:
    [(what is asked for the example, its answer)]. They are earlier turns of the conversation, for a
    chat template: what was asked, then what the model answered. In a text, each of them is written
    as what the model is asked, with its answer after what begins an answer.

    `thinking` is whether the model is asked to think before its answer: see `conversation`.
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
    return conversation(tokenizer, messages, system, thinking=thinking), False


def conversation(tokenizer, messages, system=None, to_answer=True, thinking=False):
    """The text that a chat template writes for messages, after what the model is told first: with what begins an answer, when the model is `to_answer`.

    A model that may write what it thinks before its answer is asked for its answer alone, unless
    the run gives it tokens to think with, `thinking`: the template is told so (`enable_thinking`),
    and one that does not know this ignores it.
    """
    import jinja2

    def written(messages):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=to_answer, enable_thinking=bool(thinking))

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


def continued(model, tokenizer, input_ids, max_new_tokens, **more):
    """The tokens of a text with what the model generates after them: at most `max_new_tokens` tokens, the one of the highest score at each step."""
    with torch.inference_mode():
        return model.generate(
            input_ids=input_ids, attention_mask=torch.ones_like(input_ids), max_new_tokens=max_new_tokens,
            # The token of the highest score at each step: what a model says of how its tokens are drawn is not used
            do_sample=False, num_beams=1, temperature=None, top_p=None, top_k=None,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id, **more)


def written_after(tokenizer, generated, length):
    """What a model wrote after the first `length` tokens, as it wrote it: some tokenizers remove the space that is before a punctuation mark when they are not told otherwise."""
    return tokenizer.decode(generated[0, length:], skip_special_tokens=True, clean_up_tokenization_spaces=False)


def answer_to(model, tokenizer, text, add_special_tokens, max_new_tokens):
    """What the model generates after a text: None for a text that it cannot read whole, with what it would generate."""
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=add_special_tokens, return_token_type_ids=False).to(model.device)
    length = inputs["input_ids"].shape[1]
    context = context_of(model)
    if context is not None and length + max_new_tokens > context:
        return None
    return written_after(tokenizer, continued(model, tokenizer, inputs["input_ids"], max_new_tokens), length)


class Thoughts(StoppingCriteria):
    """Follows what a model writes after the first `length` tokens of what it reads, token by token, and stops it.

    - Once it has written the mark that ends its thoughts: they are `ended`.
    - A model that thinks, once it has written the tokens that its thoughts are given, `budget`. Its
      thoughts are `begun` by the mark that begins them: the one that it writes, or the one that
      ends the text which it continues.
    - A model that has begun no thought, once it has written `watched` tokens: it does not think,
      and what it wrote is its answer.

    The marks are looked for in the last tokens that the model wrote, with their special tokens: a
    mark is such a token for some tokenizers.
    """

    def __init__(self, tokenizer, length, budget, watched, begun=False):
        self.tokenizer, self.length, self.budget, self.watched = tokenizer, length, budget, watched
        self.begun, self.ended = begun, False

    def __call__(self, input_ids, scores, **kwargs):
        last = self.tokenizer.decode(input_ids[0, max(self.length, input_ids.shape[1] - TOKENS_OF_A_MARK):], skip_special_tokens=False)
        self.begun = self.begun or OPENED in last
        self.ended = self.ended or CLOSED in last
        stops = self.ended or input_ids.shape[1] - self.length >= (self.budget if self.begun else self.watched)
        return torch.full((input_ids.shape[0],), stops, dtype=torch.bool, device=input_ids.device)


def opens_thoughts(text):
    """Whether the text that a model continues ends with the mark that begins its thoughts: some chat templates begin the thoughts of the model themselves.

    The mark is the end of the text: one that is in what the model is asked begins nothing.
    """
    return text.rstrip().endswith(OPENED)


def answer_after_thoughts(model, tokenizer, text, add_special_tokens, max_new_tokens, budget):
    """What the model generates after a text when it may think before its answer: (its answer, its thoughts, whether they were ended for it).

    The model first writes at most `budget` tokens, until the mark that ends its thoughts. Thoughts
    that it did not end within them are ended for it, with this mark: it then writes its answer, in
    at most `max_new_tokens` tokens, as a model that does not think. The answer is what follows the
    thoughts, and the thoughts are given apart, as the model wrote them. What a model writes before
    the mark that ends its thoughts is its thoughts, also when nothing that is read here began them.

    A model that begins no thought within its first tokens does not think: the tokens of an answer,
    and the ones of a mark at least, for a tokenizer that writes the mark with several of them. Its
    answer is its first `max_new_tokens` tokens, the ones of the model that is not given tokens to
    think with, and its thoughts are None. It is asked once, as that model is. A model that stops in
    the middle of its thoughts has no answer.

    A text that is long for its model leaves fewer tokens to the thoughts: the ones that the model
    still reads once the tokens of what ends the thoughts and of the answer are counted.

    (None, None, False) for a text that the model cannot read whole with its answer, as without
    thoughts, and for one that it cannot read with its thoughts and its answer, once it has thought.
    """
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=add_special_tokens, return_token_type_ids=False).to(model.device)
    length = inputs["input_ids"].shape[1]
    context = context_of(model)
    if context is not None and length + max_new_tokens > context:
        return None, None, False
    ending = tokenizer(ENDED_FOR_THE_MODEL, return_tensors="pt", add_special_tokens=False, return_token_type_ids=False)["input_ids"].to(model.device)
    watched = max(max_new_tokens, TOKENS_OF_A_MARK)
    if context is not None:
        budget, watched = min(budget, context - length - ending.shape[1] - max_new_tokens), min(watched, context - length)
    followed = Thoughts(tokenizer, length, budget, watched, begun=opens_thoughts(text))
    generated = continued(model, tokenizer, inputs["input_ids"], max(budget, watched), stopping_criteria=StoppingCriteriaList([followed]))
    if not followed.begun and not followed.ended:
        return written_after(tokenizer, generated[:, :length + max_new_tokens], length), None, False
    thoughts, ended_for_it = written_after(tokenizer, generated, length), False
    if not followed.ended:
        if ended_by_itself(model, tokenizer, generated, length, budget):
            return "", thoughts, False
        generated, ended_for_it = torch.cat([generated, ending], dim=1), True
    end = generated.shape[1]
    if context is not None and end + max_new_tokens > context:
        # A model that thinks after a text which leaves no token to its thoughts, or which wrote the tokens of an answer before it began them
        return None, None, False
    return written_after(tokenizer, continued(model, tokenizer, generated, max_new_tokens), end), thoughts, ended_for_it


def ends_a_text(model, tokenizer):
    """The tokens that end what a model writes: the ones that its configuration names for what it generates, or else the one of its tokenizer."""
    named = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if named is None:
        named = tokenizer.eos_token_id
    return set() if named is None else set(named) if isinstance(named, (list, tuple)) else {named}


def ended_by_itself(model, tokenizer, generated, length, budget):
    """Whether a model stopped by itself: before it had written the tokens that it was given, or with a token that ends what it writes."""
    return generated.shape[1] - length < budget or int(generated[0, -1]) in ends_a_text(model, tokenizer)


def without_thoughts(answer):
    """The answer of a model, without what it wrote as its thoughts before it."""
    return THOUGHTS.sub("", answer).strip()
