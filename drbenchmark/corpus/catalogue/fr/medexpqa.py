"""MedExpQA: questions of medical examinations with their answers to choose among, and the explanation that doctors wrote of the right one.

MedExpQA is a multilingual benchmark made of the commented examinations of the Spanish medical
residency (MIR), in English, French, Italian and Spanish: the questions are Spanish ones, and were
translated. The corpus is read where its authors distribute it, the repository `HiTZ/MedExpQA` of
the HuggingFace Hub (CC BY 4.0), with its own splits.

The benchmark reads its French part. The same questions in English, in Italian and in Spanish
are saved when they are asked for (`python -m drbenchmark.corpus.cli download MedExpQA
--languages es it`), each in a subset that has the code of its language, and a task reads them
under its name followed by the language, `medexpqa-mcqa@es`.

A question has four or five answers, and one right answer. The explanation is kept in the column
`explanation`: a model does not read it, since it gives the answer.

    python -m drbenchmark.corpus.cli download MedExpQA

Its directory has `data/fr/train.fr.casimedicos.rag.jsonl`, `data/fr/dev.fr.casimedicos.rag.jsonl`
and `data/fr/test.fr.casimedicos.rag.jsonl`: one question per line, as a JSON object. The files of
another language have its code in the place of `fr`.
"""

import os

from ... import formats
from ...base import Corpus
from ...sources import HubFiles

# The splits, by the names that the files give them: the validation set is the one that the corpus calls `dev`
SPLITS = {"train": "train", "validation": "dev", "test": "test"}
# The SHA-256 of the files of each language, in the order of the splits
SHA256 = {
    "fr": ("a3d6c868c4e7f3a015c57ab73d22de00f24c3c6960f08dac782e1082185a527b", "960b8e08345d7a28a5a88aca21232ced3769fbfc56ccb40cebb4184b15a84078",
           "af484feba8c5af37aba3c9e21bafb769a1a72df4ce14eea081feafb7972f55e0"),
    "en": ("96f99857f39b919ad5c09a7b34f1162fcd4c43c3deaf3736cf0cc796df673ca8", "737ef51fc0b4ac4b611f6d5e23db000d31e7e9aed58437e8a16c0396f63f700d",
           "ad08ba40fbde3023e6e50eedc940efd853f9b4293b48e8879160f52c14993293"),
    "es": ("753a3ac207bc757115ea5e47d0a216e2e766ba106ce20eda90f5a143dd44e12b", "6b38d44b67d2df688ef0234c630c2d7ed0a219205ad996a5ed8df1d6da178fdf",
           "1a9111253fdbf2c257a0db1f6a58f5326fc106c04e4f88eb9e760f1d529884d0"),
    "it": ("86a2deb049090e7522dfa1b4a9ba8fb65193b13798c851d92dafb2eafe4f8290", "16ccf831ed39041ff2df44cf898c9994304a76c464e72262968c8d93b8eb775f",
           "d19f3f314ec8403fbbd1828ef98db219aca5d7f23c9faaf31dc47d2c58f9cd1f"),
}
LETTERS = ("a", "b", "c", "d", "e")


def files_of(language):
    """The file of each split of a language, by its path in the repository: {split: path}."""
    return {split: f"data/{language}/{name}.{language}.casimedicos.rag.jsonl" for split, name in SPLITS.items()}


# The files of the French part, which is the one of the benchmark
FILES = {split: os.path.join(*path.split("/")) for split, path in files_of("fr").items()}


class MedExpQA(Corpus):
    # Its French part has no name, and each other language is a subset that has its code
    source = HubFiles("HiTZ/MedExpQA", "78b57699763e00e38acd550f28de24d8a65f1643", {
        (None if language == "fr" else language): dict(zip(files_of(language).values(), digests)) for language, digests in SHA256.items()})
    licence = "cc-by-4.0"
    homepage = "https://huggingface.co/datasets/HiTZ/MedExpQA"
    subsets = (None,)
    others = {language: (language,) for language in SHA256 if language != "fr"}

    def convert(self, directory, subset=None):
        """The questions of a language, from the directory of its files: its three splits. The French ones without a subset, and the ones of another language for its code."""
        import datasets

        language = "fr" if subset is None else subset
        if language not in SHA256 or subset == "fr":
            raise ValueError(f"MedExpQA has no subset {subset}: its French part has none, and its other languages are {', '.join(self.others)}")
        splits, files = {}, {split: os.path.join(*path.split("/")) for split, path in files_of(language).items()}
        for split, name in files.items():
            path = os.path.join(directory, name)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"{path} does not exist: the directory of MedExpQA has " + ", ".join(files.values()))
            splits[split] = datasets.Dataset.from_list([example_of(row) for row in formats.read_jsonl(path)], features=features())
        return datasets.DatasetDict(splits)


def features():
    """The columns of the corpus. `correct_answers` has the letter of the right answer: the answers 1 to 5 of the files are `a` to `e`."""
    import datasets

    return datasets.Features({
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
