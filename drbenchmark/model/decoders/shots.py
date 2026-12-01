"""Which examples of the training set a run shows to its model, before each example of its test set.

A run chooses them in one of three ways, `--shot_selection`:

- `random`, the choice of a run that names none: the examples whose identifier, hashed with the
  seed of the run, comes first. The same ones before every example of the test set, and another
  seed shows other ones.
- `balanced`: the same ones before every example too, taken in the same order so that each class
  has as many of them as the other ones, as far as their number allows. What the classes of an
  example are depends on the kind of its task: see `classes_of`.
- `semantic`: for each example of the test set, the examples of the training set that are the
  closest to it for an encoder, `--shot_encoder`. A text is given to the encoder, the vectors of
  its tokens are averaged, and two texts are as close as the cosine of their vectors is high. The
  closest example is the last one that the model reads, right before what it is asked.

The first two load nothing. The third one loads its encoder, reads the two sets with it, and
leaves the memory of the device to the model of the run.
"""

import collections
import hashlib
import sys

from . import of
from .. import methods, store

# The class of an example that has none: it is one that the examples of a run are balanced with
NO_CLASS = None
# The tokens of a text that an encoder reads, at most: the ones that the encoders of the benchmark are fine-tuned on
MAX_TOKENS = 512
# The texts that an encoder reads at once, and the examples of the test set whose closest examples are looked for at once
TEXTS, EXAMPLES = 32, 1024


def ranked(task, train, seed):
    """The examples of a training set, by their numbers in it, in the order of a seed: the ones whose identifier, hashed with the seed, comes first.

    The order does not depend on what draws random numbers, on its version or on the machine, nor
    on where the examples are in the training set.
    """
    identifiers = list(train[task.id_column])
    return sorted(range(len(identifiers)), key=lambda index: (hashlib.sha256(f"{seed}|{identifiers[index]}".encode()).hexdigest(), index))


def classes_of(task, reference):
    """What an example counts for when the examples of a run are balanced: its classes, from what a model should predict for it.

    The class of an example, or the letters of the right answers of a question, is one class. The
    kinds of tasks whose examples have several say which: the labels of an abstract, the kinds of
    entities of a sentence, the whole number that a similarity score is the closest to. An example
    that has none has `NO_CLASS` for its class.
    """
    kind = of(task)
    classes = list(kind.classes(reference)) if hasattr(kind, "classes") else [reference]
    return classes or [NO_CLASS]


def balanced(order, classes, number):
    """The `number` examples that give each class as many examples as the other ones, among examples in the order `order`: in this order.

    `classes` has the classes of each example. One example is taken at a time: the first one, in
    the order, of the class that the examples taken so far have the least, among the classes that
    still have an example to give. An example that has several classes counts for each of them. The
    examples of a smaller number are among the ones of a larger one.
    """
    place = {example: position for position, example in enumerate(order)}
    left, taken, counts = list(order), [], collections.Counter()
    while len(taken) < number and left:
        # The first example that each class still has
        first = {}
        for example in left:
            for name in classes[example]:
                first.setdefault(name, example)
        name = min(first, key=lambda name: (counts[name], place[first[name]]))
        taken.append(first[name])
        left.remove(first[name])
        counts.update(set(classes[first[name]]))
    return sorted(taken, key=place.get)


def chosen(task, train, number, seed, selection=None, labels=None):
    """The examples of the training set that a run shows before every example of its test set, in the order it shows them: their numbers in the training set.

    With the seed of the run, and so that they balance the classes when the run asks for it. The
    examples of a run that shows fewer of them are among the ones of a run that shows more, with the
    same seed: the first ones, for a run that only draws them.
    """
    order = ranked(task, train, seed)
    if selection != methods.BALANCED:
        return order[:number]
    classes = [classes_of(task, task.reference(example, labels, train.features)) for example in train]
    return balanced(order, classes, number)


def text_of(task, example):
    """What an encoder reads of an example: the columns that its task gives to read, each on a line, the words of a sentence with a space between them."""
    parts = []
    for column in task.inputs:
        value = example[column]
        parts.append("" if value is None else value if isinstance(value, str) else " ".join(str(word) for word in value))
    return "\n".join(parts)


def load(args):
    """The tokenizer and the model of the encoder of a run, on what the run is computed on, with what describes the encoder for the results of the run.

    The run stops when the encoder cannot be read, as it does for its own model: a copy that is
    not saved in offline mode, or that lost a file, or a model that the libraries do not load.
    """
    from transformers import AutoModel, AutoTokenizer
    from transformers.utils import logging as said_by_the_library

    from . import generation

    model = store.resolve(args.shot_encoder, args.offline)
    for wrong in (store.missing(model, args.offline), store.damaged(model), store.too_recent(model), store.untrusted_code(model)):
        if wrong is not None:
            sys.exit(f"The encoder that chooses the examples of the run, `shot_encoder`, cannot be read.\n\n{wrong}")
    options = store.code_options(model)
    tokenizer = AutoTokenizer.from_pretrained(model.location, use_fast=True, **options)
    # The library says of every encoder that the weights which predict masked words are not used, and that others should be trained: none of them is read here
    verbosity = said_by_the_library.get_verbosity()
    said_by_the_library.set_verbosity_error()
    try:
        encoder = AutoModel.from_pretrained(model.location, **options)
    finally:
        said_by_the_library.set_verbosity(verbosity)
    encoder.to(generation.device_of(args))
    encoder.eval()
    return tokenizer, encoder, {"name": args.shot_encoder, "revision": store.revision_of(model, encoder)}


def tokens_read(tokenizer, encoder):
    """The number of tokens of a text that an encoder reads: `MAX_TOKENS`, or fewer for an encoder that has fewer positions.

    The positions of the models that were built after RoBERTa begin after the number of the token
    that fills a batch: they read two tokens fewer than their configuration has positions.
    """
    positions = getattr(encoder.config, "max_position_embeddings", None) or MAX_TOKENS
    after = getattr(getattr(encoder, "embeddings", None), "padding_idx", None)
    if isinstance(after, int):
        positions -= after + 1
    return max(1, min(MAX_TOKENS, tokenizer.model_max_length, positions))


def vectors_of(texts, tokenizer, encoder):
    """One vector for each text, of length 1: the average of the vectors that the encoder gives to its tokens, the first ones when it has too many."""
    import torch

    limit = tokens_read(tokenizer, encoder)
    vectors = [None] * len(texts)
    # The texts of a batch are filled to the length of its longest one: the ones of about the same length are read together
    by_length = sorted(range(len(texts)), key=lambda number: len(texts[number]))
    with torch.no_grad():
        for start in range(0, len(texts), TEXTS):
            numbers = by_length[start:start + TEXTS]
            batch = tokenizer([texts[number] for number in numbers], padding=True, truncation=True, max_length=limit, return_tensors="pt").to(encoder.device)
            hidden = encoder(**batch).last_hidden_state.float()
            read = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            averaged = (hidden * read).sum(dim=1) / read.sum(dim=1).clamp(min=1)
            for number, vector in zip(numbers, torch.nn.functional.normalize(averaged, dim=-1).cpu()):
                vectors[number] = vector
    return torch.stack(vectors) if vectors else torch.zeros((0, 0))


def closest(asked, known, number, device="cpu"):
    """For each vector of `asked`, the `number` vectors of `known` that are the closest to it, by their numbers: the closest one last.

    Two vectors of length 1 are as close as their product is high. Two vectors that are as close
    as each other to a third one are taken in their order: among products that are equal, the
    library gives some of them, which are not the same ones on every machine, and what a run
    shows does not depend on it.
    """
    import torch

    found = []
    known = known.to(device)
    for start in range(0, len(asked), EXAMPLES):
        products = asked[start:start + EXAMPLES].to(device) @ known.T
        best = torch.topk(products, number, dim=1)
        # The vectors that are as close as the last one that is taken, for each line: the first of them are the ones that are taken
        as_close = products == best.values[:, -1:]
        for values, numbers, as_close_as_the_last in zip(best.values.cpu().tolist(), best.indices.cpu().tolist(), as_close):
            closer = [(value, number_of) for value, number_of in zip(values, numbers) if value > values[-1]]
            in_their_order = torch.nonzero(as_close_as_the_last).flatten().cpu().tolist()[:number - len(closer)]
            # The closest one first, then the last one that is read is the closest
            nearest = sorted(closer + [(values[-1], number_of) for number_of in in_their_order], key=lambda pair: (-pair[0], pair[1]))
            found.append([number_of for _, number_of in reversed(nearest)])
    return found


def closest_examples(task, train, test, number, args):
    """For each example of the test set, the examples of the training set that a `semantic` run shows before it, the closest one last: their numbers in the training set.

    With what describes the encoder for the results of the run: its name and, for a model of the
    HuggingFace Hub, the commit that was read. The encoder is not kept in memory: the model of the
    run is loaded after it.

    A training set often has the same text several times. It is shown once, by the first example
    that has it: the closest examples of an example are examples whose texts differ. The run stops
    when the training set does not have this number of them.
    """
    found, described = closest_examples_of_each(task, train, [test], number, args)
    return found[0], described


def closest_examples_of_each(task, train, tests, number, args):
    """`closest_examples` for several test sets: the examples of the training set that are shown before each example of each of them, and what describes the encoder.

    The encoder is loaded once and reads the training set once, then each test set by itself:
    what it finds for the examples of a test set does not depend on the other ones. A run that is
    also asked about the test set of other tasks shows its own test set what it shows it without them.
    """
    import torch

    texts = [text_of(task, example) for example in train]
    first = {}
    for index, text in enumerate(texts):
        first.setdefault(text, index)
    different = sorted(first.values())
    if number > len(different):
        sys.exit(f"`--shots {number}`: the training set of the task has {len(different)} examples whose texts differ, and a `{methods.SEMANTIC}` run shows a text once.")
    tokenizer, encoder, described = load(args)
    device = encoder.device
    known = vectors_of([texts[index] for index in different], tokenizer, encoder)
    found = []
    for test in tests:
        asked = vectors_of([text_of(task, example) for example in test], tokenizer, encoder)
        found.append([[different[position] for position in of_an_example] for of_an_example in closest(asked, known, number, device)])
        del asked
    del encoder, known
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
    return found, described
