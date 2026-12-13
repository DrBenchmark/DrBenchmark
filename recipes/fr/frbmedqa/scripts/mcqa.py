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

from drbenchmark.metrics import multiple_choice, registry  # noqa: E402
from drbenchmark.task import base, sequence_classification  # noqa: E402
from drbenchmark.task.multiple_choice import validation_of_questions  # noqa: E402

# Where the entity is missing in the question, and what separates the candidates in their column
PLACEHOLDER = "@placeholder"
SEPARATOR = "|"

# The question, in which an entity is missing, the candidates and the passage that the question follows
INPUTS = {"question": "text", "candidates": "text", "passage": "text"}


def build_text(e, tokenizer):
    first, between, last = base.tokens_of_a_text(tokenizer)
    # The missing entity is written as the token of a masked word, for a tokenizer that has one
    question = e["question"].replace(PLACEHOLDER, tokenizer.special_tokens_map.get("mask_token") or PLACEHOLDER)
    # Each candidate comes after its number, which is what the model predicts
    candidates = f" {between} ".join(f"{number} : {name.strip()}" for number, name in enumerate(e["candidates"].split(SEPARATOR)))
    return f"{first} {question} {between} {candidates} {between} {e['passage']} {last}"


class CandidateTask(sequence_classification.Task):
    """A question whose answer is one of its candidates, which are numbered: the model gives the number of the right one.

    A prediction is the number of a candidate, from 0. The scores are the ones of the questions
    whose answers are chosen that have one right answer: their accuracy.
    """

    kind = "multiple-choice question answering"
    # The score of the questions that have one right answer, which chooses the checkpoint of a run: `validation` computes it
    metric_for_best_model = registry.ONE_RIGHT_ANSWER.checkpoint

    def metrics(self, references, predictions, labels, identifiers=None):
        # An answer is one number, whatever its digits
        return multiple_choice.scores([(reference,) for reference in references], [(prediction,) for prediction in predictions], one_answer=True)

    def validation(self, labels):
        return validation_of_questions(self, labels)

    def results(self, references, predictions, labels):
        y_true = [labels[index] for index in references]
        y_pred = [labels[index] for index in predictions]
        return self.metrics(y_true, y_pred, labels), y_true, y_pred


# What is specific to the task: the code that the recipes share does the rest
TASK = CandidateTask(dataset="DrBenchmark/FrBMedQA", build_text=build_text, inputs=INPUTS, label_column="answer")

if __name__ == '__main__':
    TASK.train()
