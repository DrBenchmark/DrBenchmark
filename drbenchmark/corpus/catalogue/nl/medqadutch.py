"""MedQA-Dutch: questions of the United States medical licensing examinations, translated in Dutch by a language model, with their answers to choose among.

MedQA_Dutch, as its authors write its name, is a Dutch translation of the English questions of
MedQA, the questions of the examinations of the United States Medical Licensing Examination
(USMLE), which are clinical cases: a language model translated them (GPT 4.1 mini, as its card
says). The corpus is read where its authors distribute it, the repository `UMCU/MedQA_Dutch` of
the HuggingFace Hub, in one file of JSON lines. **The metadata of its card give `unknown` as its licence**: its
authors write there that they found no licence for MedQA, and that they use a permissive CC BY
licence, of which they give no version.

**The file does not give the answers of a question one by one.** A question ends with a
sentence that lists them, separated by commas, and its right answer is written in full: an
answer that has a comma cannot be told from two answers. The questions that are read are the
ones whose five answers are told apart with certainty: the list has five parts in Dutch and in
the English text that the file keeps, and the right answer is exactly one of them. They are
9,715 of the 14,368 questions of the file.

**The corpus has no splits**: the converter splits its questions, always in the same way
(`drbenchmark.corpus.splits`), in a training (70%), a validation (10%) and a test set (20%).

    python -m drbenchmark.corpus.cli download MedQADutch

Its directory has `GPT41_mini_MEDQA.jsonl`.
"""

import json
import os
import re

from ... import splits
from ...base import Corpus
from ...sources import HubFiles

FILE = "GPT41_mini_MEDQA.jsonl"
LETTERS = ("a", "b", "c", "d", "e")
# What ends a question, in Dutch and in the English text that the file keeps of it: the list of its answers
ANSWERS = re.compile(r"\s*De opties zijn:\s*(.*?)\s*$", re.S)
ENGLISH_ANSWERS = re.compile(r"The options are:\s*(.*?)\.?\s*\n?\|SPLIT\|", re.S)


def question_of(row):
    """A question of the file, with its five answers and the rank of the right one: None for a question whose answers are not told apart with certainty."""
    listed, english = ANSWERS.search(row["question"]), ENGLISH_ANSWERS.search(row["original_question_answer"])
    if listed is None or english is None or len(english.group(1).split(",")) != len(LETTERS):
        return None
    answers = [answer.strip().rstrip(".") for answer in listed.group(1).split(", ")]
    right = row["answer"].partition(":")[2].strip().rstrip(".")
    if len(answers) != len(LETTERS) or answers.count(right) != 1 or not all(answers):
        return None
    return {"id": str(row["id"]), "question": row["question"][:listed.start()].strip(), **{f"answer_{letter}": answer for letter, answer in zip(LETTERS, answers)},
            "correct_answers": [answers.index(right)]}


class MedQADutch(Corpus):
    source = HubFiles("UMCU/MedQA_Dutch", "f704a9263ba9c873900bddad14196525cf9f84f9", {FILE: "f29abe95e1eb6b800a3e935f9c5387036a71de7cc3086c7564570a10ca15ace9"})
    # What its card gives
    licence = "unknown"
    homepage = "https://huggingface.co/datasets/UMCU/MedQA_Dutch"

    def convert(self, directory, subset=None):
        """The corpus, from the directory of its file: its three splits. It has no subset."""
        import datasets

        path = os.path.join(directory, FILE)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} does not exist: the directory of MedQA_Dutch has {FILE}")
        with open(path, encoding="utf-8") as f:
            questions = [question for question in (question_of(json.loads(line)) for line in f if line.strip()) if question is not None]
        where = splits.split([question["id"] for question in questions])
        features = datasets.Features({
            "id": datasets.Value("string"), "question": datasets.Value("string"), **{f"answer_{letter}": datasets.Value("string") for letter in LETTERS},
            "correct_answers": datasets.Sequence(datasets.ClassLabel(names=list(LETTERS))),
        })
        examples = {split: [question for question in questions if where[question["id"]] == split] for split in ("train", "validation", "test")}
        return datasets.DatasetDict({split: datasets.Dataset.from_list(of_the_split, features=features) for split, of_the_split in examples.items()})
