"""What the Italian translations of two English corpora of questions share: the files of the repositories of FBK on the HuggingFace Hub, and their columns."""

import os

FILE = "train-00000-of-00001.parquet"
LETTERS = ("a", "b", "c", "d")


def features():
    """The columns of the questions. `correct_answers` has the letter of the right answer: the answers 1 to 4 of the files are `a` to `d`."""
    import datasets

    return datasets.Features({
        "id": datasets.Value("string"),
        "question": datasets.Value("string"),
        **{f"answer_{letter}": datasets.Value("string") for letter in LETTERS},
        "correct_answers": datasets.Sequence(datasets.ClassLabel(names=list(LETTERS))),
        "subject": datasets.Value("string"),
    })


def questions(directory, split, corpus):
    """The questions of the file of a split, which is in the directory of its name: a question whose right answer the file does not give is left out."""
    import pyarrow.parquet

    path = os.path.join(directory, split, FILE)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} does not exist: the directory of {corpus} has {split}/{FILE}")
    file = pyarrow.parquet.ParquetFile(path)
    examples = []
    for row in file.read(columns=["id", "full_question", "options", "correct_option", "subject_name"]).to_pylist():
        options, right = row["options"] or {}, int(row["correct_option"] or 0)
        if not 1 <= right <= len(LETTERS):
            continue
        examples.append({
            "id": str(row["id"]), "question": row["full_question"] or "",
            **{f"answer_{letter}": options.get(str(number)) or "" for number, letter in enumerate(LETTERS, start=1)},
            "correct_answers": [right - 1], "subject": row["subject_name"] or "",
        })
    return examples


def corpus(directory, splits, name):
    """The corpus, from the directory of its files: {split of the toolkit: split of the files}."""
    import datasets

    return datasets.DatasetDict({split: datasets.Dataset.from_list(questions(directory, of_the_files, name), features=features()) for split, of_the_files in splits.items()})
