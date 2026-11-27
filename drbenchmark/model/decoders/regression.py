"""What a decoder answers for a task that gives a similarity score to two sentences: a number.

A prediction is a score between 0 and 5. It is the number that the model writes: `3`, `3.5`,
`3,5`, `Note : 4`, `4/5`. An answer that has no number, whose number is not such a score, or whose
first line with a number has several of them, is not read.
"""

import re

# How the answer of an example is written, when a run shows examples to the model and its prompt does not say it: `3`, `3.5`
REFERENCE = "{{ '%g' | format(reference) }}"
# A number, with a dot or a comma before its decimals
NUMBER = re.compile(r"(?<![\w.,])-?\d+(?:[.,]\d+)?")
# What says the highest score after a score, and is not one: `4/5`, `4 sur 5`
OUT_OF = re.compile(r"\s*(/|sur|out of)\s*5(?![\d.,])")
# Two scores are the same one when they are closer than this: a score is written with a few decimals
CLOSE = 1e-4


def read(task, answer, labels, example=None):
    """The prediction that an answer gives: the number of its first line that has one, when it is a score. None otherwise.

    A line that has several numbers does not say which one is the score: the answer is not read.
    """
    # Imported where it is used: the scores of the task load the libraries that compute them
    from ...metrics import similarity

    for line in answer.splitlines():
        numbers = NUMBER.findall(OUT_OF.sub("", line))
        if numbers:
            score = float(numbers[0].replace(",", "."))
            return score if len(numbers) == 1 and similarity.LOWEST <= score <= similarity.HIGHEST else None
    return None


def classes(reference):
    """What a pair counts for when the examples that a run shows are balanced: the whole number that its score is the closest to, from 0 to 5."""
    return [int(reference + 0.5)]


def same(prediction, reference):
    """Whether a score that is read is the one of an example: the scores of a corpus have 32 bits, and are written with fewer digits."""
    return prediction is not None and abs(prediction - reference) < CLOSE
