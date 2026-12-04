"""MediQAl: questions of the French medical examinations, each with five answers to choose among.

The corpus is read where its authors distribute it, the repository `ANR-MALADES/MediQAl` of the
HuggingFace Hub (CC BY 4.0). Two of its subsets are tasks of the benchmark:

- `mcqu`: the questions that have one right answer;
- `mcqm`: the questions that have several right answers.

Four questions in ten come with a clinical case. The third subset of MediQAl, `oeq`, has open
questions with a short answer to write, and only a test set: it is not read.

    python -m drbenchmark.corpus.cli download MediQAl

Its directory has `<subset>/train.json`, `<subset>/validation.json` and `<subset>/test.json`: one question
per line, as a JSON object.
"""

import os

from ... import formats
from ...base import Corpus
from ...sources import HubFiles

SUBSETS = ("mcqu", "mcqm")
SPLITS = ("train", "validation", "test")
LETTERS = ("a", "b", "c", "d", "e")


class MediQAl(Corpus):
    source = HubFiles("ANR-MALADES/MediQAl", "5af34948a74c7b8807c476204a21149ffb00ea2c", {
        "mcqu": {
            "mcqu/train.json": "7c8f5bae0255e297955da633101bd0d43784be9fe4972572465c1285783f13f2",
            "mcqu/validation.json": "ef0af56870fe1b958a066a14c2099a00d5a2e82d90b96d67fa90e2c270f37015",
            "mcqu/test.json": "4801aee3e62f9e1d6ebc33c549f8f91767bd2ccc3be222d6c20db73abe078ed7",
        },
        "mcqm": {
            "mcqm/train.json": "de87e95e00d847f967cb1bd6b603dab2c7437915b2bd7037736fea0e3955dc02",
            "mcqm/validation.json": "4ddda7ac6d097ec86db3050c50254fddf88a691a39166b862e178b1d7eee48d7",
            "mcqm/test.json": "b331ddb4795285477fa21b7ffbb4480c7fa8e9786a96734ae5547808449c7f63",
        },
    })
    licence = "cc-by-4.0"
    homepage = "https://huggingface.co/datasets/ANR-MALADES/MediQAl"

    def convert(self, directory, subset=None):
        """A subset of the corpus, from the directory of its files: its three splits."""
        import datasets

        if subset not in SUBSETS:
            raise ValueError(f"MediQAl has no subset {subset}: its subsets are {', '.join(SUBSETS)}")
        splits = {}
        for split in SPLITS:
            path = os.path.join(directory, subset, f"{split}.json")
            if not os.path.isfile(path):
                raise FileNotFoundError(f"{path} does not exist: the directory of MediQAl has " + ", ".join(f"{subset}/{name}.json" for name in SPLITS))
            splits[split] = datasets.Dataset.from_list([example_of(row) for row in formats.read_jsonl(path)], features=features())
        return datasets.DatasetDict(splits)


def features():
    """The columns of the corpus. `correct_answers` has the letters of the right answers: one for `mcqu`, several for `mcqm`."""
    import datasets

    return datasets.Features({
        "id": datasets.Value("string"),
        "clinical_case": datasets.Value("string"),
        "question": datasets.Value("string"),
        **{f"answer_{letter}": datasets.Value("string") for letter in LETTERS},
        "correct_answers": datasets.Sequence(datasets.ClassLabel(names=list(LETTERS))),
        "medical_subject": datasets.Value("string"),
        "question_type": datasets.Value("string"),
    })


def example_of(row):
    """An example of the corpus, from a question of a file: a text that is missing is an empty one."""
    answers = [letter.strip().lower() for letter in row["correct_answers"].split(",") if letter.strip()]
    return {
        "id": str(row["id"]),
        "clinical_case": row.get("clinical_case") or "",
        "question": row.get("question") or "",
        **{f"answer_{letter}": row.get(f"answer_{letter}") or "" for letter in LETTERS},
        "correct_answers": [LETTERS.index(letter) for letter in sorted(answers)],
        "medical_subject": row.get("medical_subject") or "",
        "question_type": row.get("question_type") or "",
    }
