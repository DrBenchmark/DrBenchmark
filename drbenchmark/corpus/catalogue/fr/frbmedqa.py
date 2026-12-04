"""FrBMedQA: passages of the biomedical articles of the French Wikipedia, each with a sentence in which an entity is missing.

FrBMedQA is a cloze-style question answering dataset, made automatically: the biomedical entities
of a passage and of the sentence that follows it were found by an annotator, and one entity of the
sentence, the answer, is replaced by `@placeholder`. The answer is one of the entities of the
example, its candidates. The corpus is read in the repository `abdellahennajari/FrBMedQA` of the
HuggingFace Hub (CC BY 4.0), in its files `FrBMedQA/Setting_a/`.

What the converter does of the files:

- **The entities have their names.** In the files, an entity is `@entity3` in the texts, and its
  name is in a list. The texts of the corpus have the names, and the candidates of an example are
  the names of its entities, in the order of their numbers: the answer is the number of one of them.
  A number is sometimes followed by digits of the text, which are kept: `@entity33` is the entity 3
  and the digit 3 in an example that has six entities.
- **An example is kept once.** The files have the same example several times, and a fifth of the
  examples of their validation and test sets are also in their training set. An example is left
  out when it is already in its set, in the training set, or, for the test set, in the validation set.

The other directory of the repository, `Setting_b`, has the same examples in other splits.

    python -m drbenchmark.corpus.cli download FrBMedQA

Its directory has `FrBMedQA/Setting_a/train.json`, `FrBMedQA/Setting_a/val.json` and
`FrBMedQA/Setting_a/test.json`: a list of examples, as JSON.
"""

import json
import os
import re

from ...base import Corpus
from ...sources import HubFiles

# The file of each split, in the order that the examples are kept in: the validation set is the one that the corpus calls `val`
FILES = {split: os.path.join("FrBMedQA", "Setting_a", f"{name}.json") for split, name in (("train", "train"), ("validation", "val"), ("test", "test"))}
ENTITY = re.compile(r"@entity(\d+)")
# What separates the candidates of an example, in their column
SEPARATOR = " | "
# The classes of the task: the numbers of the entities of an example, which has at most 39
CLASSES = 39


class FrBMedQA(Corpus):
    # One of its two directories: the other one has the same examples in other splits
    source = HubFiles("abdellahennajari/FrBMedQA", "284c4394327f694784e58998e6a35b1799a766fb", {
        "FrBMedQA/Setting_a/train.json": "17479a0bc907f946535690fd13d8289feddf00df2543f65076abcb0115cbb487",
        "FrBMedQA/Setting_a/val.json": "6f5d88d5f3df40d2b1a1e2474c0272b97bd5e034479916c0a2b15db3e1f942c7",
        "FrBMedQA/Setting_a/test.json": "d4407237ab149ec246f7344922866d595fa2c27a8481438f81684c89eb9e9c43",
    })
    licence = "cc-by-4.0"
    homepage = "https://huggingface.co/datasets/abdellahennajari/FrBMedQA"

    def convert(self, directory, subset=None):
        """The corpus, from the directory of its files: its three splits. It has no subset."""
        import datasets

        for name in FILES.values():
            if not os.path.isfile(os.path.join(directory, name)):
                raise FileNotFoundError(f"{os.path.join(directory, name)} does not exist: the directory of FrBMedQA has " + ", ".join(FILES.values()))
        seen, examples = set(), {}
        for split, name in FILES.items():
            with open(os.path.join(directory, name), encoding="utf-8") as f:
                rows = json.load(f)
            examples[split] = []
            for row in rows:
                # An example is its passage and its question, as the file has them
                key = (row["passage"], row["question"])
                if key not in seen:
                    seen.add(key)
                    examples[split].append(example_of(row, len(seen) - 1))
        return datasets.DatasetDict({split: datasets.Dataset.from_list(of_the_split, features=features()) for split, of_the_split in examples.items()})


def features():
    """The columns of the corpus: the answer of an example is the number of one of its candidates."""
    import datasets

    return datasets.Features({
        "id": datasets.Value("string"),
        "passage": datasets.Value("string"),
        "question": datasets.Value("string"),
        "candidates": datasets.Value("string"),
        "answer": datasets.ClassLabel(names=[str(number) for number in range(CLASSES)]),
    })


def names_of(row):
    """The names of the entities of an example of a file, in the order of their numbers: `@entity0` is the first one."""
    names = {}
    for entity in row["entities_list"]:
        names.update(entity)
    if list(names) != [f"@entity{number}" for number in range(len(names))] or len(names) > CLASSES:
        raise ValueError(f"FrBMedQA has an example whose entities are not numbered from 0 to at most {CLASSES - 1}: {', '.join(names)}")
    return [(name or "").strip() for name in names.values()]


def with_names(text, names):
    """A text in which each entity is its name.

    The number of an entity is not always followed by a space: in an example that has six
    entities, `@entity33` is the entity 3, then the digit 3 of the text (`Vitamine D3`). The
    number is the longest one that the example has an entity for, written without a zero before
    it, and the digits that follow it are kept. An entity that the example does not name is
    left as it is.
    """
    def name(entity):
        digits = entity.group(1)
        for length in range(len(digits), 0, -1):
            number = digits[:length]
            if (number == "0" or not number.startswith("0")) and int(number) < len(names):
                return names[int(number)] + digits[length:]
        return entity.group(0)

    return ENTITY.sub(name, text).strip()


def example_of(row, number):
    names = names_of(row)
    answer = ENTITY.fullmatch(row["answer"])
    if answer is None or int(answer.group(1)) >= len(names):
        raise ValueError(f"FrBMedQA has an example whose answer is not one of its entities: {row['answer']!r}")
    return {
        "id": str(number),
        "passage": with_names(row["passage"], names),
        "question": with_names(row["question"], names),
        "candidates": SEPARATOR.join(names),
        "answer": int(answer.group(1)),
    }
