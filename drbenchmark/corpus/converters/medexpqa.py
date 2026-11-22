"""MedExpQA: questions of medical examinations with their answers to choose among, and the explanation that doctors wrote of the right one.

MedExpQA is a multilingual benchmark made of the commented examinations of the Spanish medical
residency (MIR), in English, French, Italian and Spanish. The corpus is read where its authors
distribute it, the repository `HiTZ/MedExpQA` of the HuggingFace Hub (CC BY 4.0): the benchmark
reads its French part, with its own splits.

A question has four or five answers, and one right answer. The explanation is kept in the column
`explanation`: a model does not read it, since it gives the answer.

    python -m drbenchmark.corpus.cli download MedExpQA

Its directory has `data/fr/train.fr.casimedicos.rag.jsonl`, `data/fr/dev.fr.casimedicos.rag.jsonl`
and `data/fr/test.fr.casimedicos.rag.jsonl`: one question per line, as a JSON object.
"""

import os

import datasets

from .. import formats

# The file of each split: the validation set is the one that the corpus calls `dev`
FILES = {split: os.path.join("data", "fr", f"{name}.fr.casimedicos.rag.jsonl") for split, name in (("train", "train"), ("validation", "dev"), ("test", "test"))}
LETTERS = ("a", "b", "c", "d", "e")

# The columns of the corpus. `correct_answers` has the letter of the right answer: the answers 1 to 5 of the files are `a` to `e`
FEATURES = datasets.Features({
    "id": datasets.Value("string"),
    "question": datasets.Value("string"),
    **{f"answer_{letter}": datasets.Value("string") for letter in LETTERS},
    "correct_answers": datasets.Sequence(datasets.ClassLabel(names=list(LETTERS))),
    "explanation": datasets.Value("string"),
    "type": datasets.Value("string"),
    "year": datasets.Value("int32"),
})


def example_of(row):
    """An example of the corpus, from a question of a file: an answer that the question does not have is an empty text."""
    options = row.get("options") or {}
    return {
        "id": str(row["id"]),
        "question": row.get("full_question") or "",
        **{f"answer_{letter}": options.get(str(number)) or "" for number, letter in enumerate(LETTERS, start=1)},
        "correct_answers": [int(row["correct_option"]) - 1],
        "explanation": row.get("full_answer") or "",
        "type": row.get("type") or "",
        "year": row.get("year"),
    }


def convert(directory, subset=None):
    """The corpus, from the directory of its files: its three splits. It has no subset."""
    splits = {}
    for split, name in FILES.items():
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} does not exist: the directory of MedExpQA has " + ", ".join(FILES.values()))
        splits[split] = datasets.Dataset.from_list([example_of(row) for row in formats.read_jsonl(path)], features=FEATURES)
    return datasets.DatasetDict(splits)
