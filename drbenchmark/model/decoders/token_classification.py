"""What a decoder answers for a task that gives a label to each word of a sentence: the words, each with its label.

A prediction is the labels of the words of the sentence, in their order, as the corpus names them:
`B-DISO`, `I-DISO`, `O`. The model writes one word on each line, followed by its label:

    Le O
    patient O
    présente O
    une O
    douleur B-DISO
    thoracique I-DISO

The labels are read line by line, and the words of the answer are matched with the ones of the
sentence, in their order, whatever their case and their accents: a word of the sentence has the
label that the answer gives to it. A label is read whatever its case, and without its accents
when no other label of the task is then the same: `DIAGNOSI_E_COMORBIDITA` for `DIAGNOSI_E_COMORBIDITÀ`. A word that the answer does not have, or whose label is none of
the task, is outside of everything (`O`): a line that has two words of the sentence gives no label
to either, and does not shift the labels of the next ones. An answer that labels no word of the
sentence is not read.
"""

import difflib
import re

from .sequence_classification import plain

# How the answer of an example is written, when a run shows examples to the model and its prompt does not say it: one word on each line, then its label
REFERENCE = "{% for word, label in words %}\n{{ word }} {{ label }}\n{% endfor %}"
# The label of a word that is outside of everything, and of a word whose label is not read
OUTSIDE = "O"
# What begins the label of the first word of an entity, and the one of its next words: `B-DISO`, `I-DISO`, `B_scope_neg`
BEGINNING = re.compile(r"^[BI][-_]")
# The tokens that a model may need to write a word and its label: an answer is as long as its sentence
TOKENS_OF_A_WORD = 12
# What may be written between a word and its label, besides spaces. Not a colon: a label may have one, as `B-DET:ART`
BETWEEN = ("\t", "|", "→", "->")
# What may number a line, or begin an item of a list, before its word
ITEM = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+(?=\S+\s+\S)")


def values(task, example, reference):
    """What the template of an answer is given besides the example: `words`, each word of the sentence with its label."""
    return {"words": list(zip(example["tokens"], reference))}


def classes(reference):
    """What a sentence counts for when the examples that a run shows are balanced: the kinds of its entities, or of its words for a task that labels each of them.

    The kind of a label is what follows what begins and continues an entity: `DISO` for `B-DISO`
    and `I-DISO`, `scope_neg` for `B_scope_neg`. The words that are outside of everything count for
    nothing, unless the whole sentence is: it then has this for its class.
    """
    kinds = {BEGINNING.sub("", label) for label in reference if label != OUTSIDE}
    return sorted(kinds) or [OUTSIDE]


def max_new_tokens(task, prompt, example):
    """The number of tokens that a model may generate for a sentence: the ones of its words and of their labels, or the number of the prompt when it is larger."""
    return max(prompt.max_new_tokens, TOKENS_OF_A_WORD * len(example["tokens"]))


def lines_of(answer, labels):
    """The words that an answer labels, in its order: [(word, label)]. A line whose last word is no label of the task is not one of them."""
    names = {label.casefold(): label for label in labels}
    # A label that is written without its accents is this label, when no other label of the task is then the same
    without_accents = {}
    for label in labels:
        without_accents.setdefault(plain(label), []).append(label)
    without_accents = {name: of_the_name[0] for name, of_the_name in without_accents.items() if len(of_the_name) == 1}
    found = []
    for line in answer.splitlines():
        for separator in BETWEEN:
            line = line.replace(separator, " ")
        fields = ITEM.sub("", line).split()
        if len(fields) == 1 and "/" in fields[0]:
            # `douleur/B-DISO`
            fields = fields[0].rsplit("/", 1)
        label = (names.get(fields[-1].casefold()) or without_accents.get(plain(fields[-1]))) if len(fields) >= 2 else None
        if label is not None:
            # `douleur : B-DISO` is the word `douleur`
            found.append((" ".join(fields[:-1]).rstrip(":").rstrip() or fields[0], label))
    return found


def read(task, answer, labels, example=None):
    """The prediction that an answer gives for a sentence: the label of each of its words. None when the answer labels no word of it.

    `example` is the example of the answer: its words are the ones of the column `tokens`.
    """
    words = list(example["tokens"])
    found = lines_of(answer, labels)
    if not found:
        return None
    # The words that the answer and the sentence share, in their order, have the labels of the answer
    matcher = difflib.SequenceMatcher(a=[plain(word) for word in words], b=[plain(word) for word, _ in found], autojunk=False)
    predicted = [None] * len(words)
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            predicted[block.a + offset] = found[block.b + offset][1]
    if not any(predicted):
        return None
    return [OUTSIDE if label is None else label for label in predicted]
