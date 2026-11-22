#!/usr/bin/env python3

# Copyright  2023 Yanis Labrak (Avignon University - LIA)
#            2023 Mickael Rouvier (Avignon University - LIA)
# Apache 2.0

import sys
from pathlib import Path

# The package `drbenchmark` is at the root of the repository, which is added to the search path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from drbenchmark.train import arguments  # noqa: E402

if __name__ == '__main__':
    # A run whose results exist stops here, before the libraries that train are loaded: it takes seconds
    arguments.stop_if_already_computed()

from drbenchmark.task import multiple_choice  # noqa: E402

LETTERS = ["a", "b", "c", "d", "e"]

# A question and its five answers
INPUTS = {"question": "text", **{f"answer_{letter}": "text" for letter in LETTERS}}

# The classes of the model: every set of right answers, in the order of the first runs
LABELS = ["c", "a", "e", "d", "b", "be", "ae", "bc", "bd", "ab", "de", "cd", "ac", "ad", "ce", "bce", "abc", "cde", "bcd", "ace", "ade", "abe", "acd", "bde", "abd", "abde", "abcd", "bcde", "abce", "acde", "abcde"]


def build_text(e, tokenizer):
    return multiple_choice.question_and_answers(e, tokenizer, LETTERS)


# What is specific to the task: the code that the recipes share does the rest
TASK = multiple_choice.Task(dataset="DrBenchmark/FrenchMedMCQA", build_text=build_text, inputs=INPUTS, labels=LABELS, label_column="correct_answers")


if __name__ == '__main__':
    TASK.train()
