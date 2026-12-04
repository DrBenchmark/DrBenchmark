#!/usr/bin/env python3

# Apache 2.0

import sys
from pathlib import Path

# The package `drbenchmark` is at the root of the repository, which is added to the search path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from drbenchmark.train import arguments  # noqa: E402

if __name__ == '__main__':
    # A run whose results exist stops here, before the libraries that train are loaded: it takes seconds
    arguments.stop_if_already_computed()

from drbenchmark.task import multiple_choice  # noqa: E402

# The four answers of a question
LETTERS = multiple_choice.LETTERS[:4]
INPUTS = {"question": "text", **{f"answer_{letter}": "text" for letter in LETTERS}}


def build_text(e, tokenizer):
    return multiple_choice.question_and_answers(e, tokenizer, letters=LETTERS)


# What is specific to the task: the code that the recipes share does the rest
# A question has one right answer: the classes of the model are the four answers
TASK = multiple_choice.Task(dataset="DrBenchmark/MedMCQAit", build_text=build_text, inputs=INPUTS, labels=LETTERS, letters=LETTERS)

if __name__ == '__main__':
    TASK.train()
