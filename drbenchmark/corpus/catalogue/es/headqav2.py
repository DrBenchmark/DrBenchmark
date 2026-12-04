"""HEAD-QA-v2: questions of ten years of examinations for specialised positions in the Spanish healthcare system, with their answers to choose among.

HEAD-QA v2 is the second version of HEAD-QA: 12,751 questions of the examinations that give
access to a specialised position in the Spanish public healthcare system, from 2013 to 2022, in
six fields: medicine, nursing, pharmacology, psychology, biology and chemistry. Its questions of
2013 to 2017 are the ones of the first version. The corpus is read where its authors distribute
it, the repository `alesi12/head_qa_v2` of the HuggingFace Hub (MIT licence), in one Parquet
file for each language.

A question has four or five answers, and one right answer. The file gives no right answer to 28
questions, which are not read. The questions that are asked about an image are kept: the image
is not read, and the column `image` says which ones they are.

**The corpus has no splits**: the converter splits its examinations, always in the same way
(`drbenchmark.corpus.splits`), in a training (70%), a validation (10%) and a test set (20%). The
examinations of each field are split on their own: of its ten examinations, one for each year,
seven are in the training set, one in the validation set and two in the test set. The questions
of an examination are in the split of the examination.

The questions are Spanish ones. The repository has them in English, Galician, Italian and
Russian too, **translated by a language model** (Llama 3.1 8B Instruct, as its card says): each
language is a subset that has its code, which is saved when it is asked for
(`python -m drbenchmark.corpus.cli download HEADQAv2 --languages it`), and a task reads it under
its name followed by the language, `headqav2-mcqa@it`. An examination is in the same split in
every language.

    python -m drbenchmark.corpus.cli download HEADQAv2

Its directory has `es/train-00000-of-00001.parquet`. The file of another language is in the
directory of its code.
"""

import os

from ... import splits
from ...base import Corpus
from ...sources import HubFiles
from ._headqa import example_of, features

FILE = "train-00000-of-00001.parquet"
# The SHA-256 of the file of each language
SHA256 = {
    "es": "53cbf5f0dfc1f1732cf51eda5b55a18524007b3f2800ebcc21a9e20b9b544870",
    "en": "1a4ef755bcb278d626d9392f7e69241962ee24204a3d09fb3b64f54eda7934c2",
    "gl": "7979c3b0e8afb6406fc07b32bf5cf121d0eab08227dd39455f55177210c5cede",
    "it": "fef6330e28dcaee5979c345d7421169a1dbca359ea855ee97dbfd3b4c468598b",
    "ru": "388110ec46c44f0ba1638fc951f7e8335bdfcf17c1d6e58b490799f71371fb00",
}


def asked_about_an_image(file):
    """Whether each question of a Parquet file is asked about an image: one whose bytes the file has, or the name of its file.

    The images are not made values of Python: what is read of them is whether they are there.
    """
    import pyarrow.compute

    if "image" not in file.schema_arrow.names:
        return [False] * file.metadata.num_rows
    images = file.read(columns=["image"]).column("image").combine_chunks()
    # The bytes of each image and the name of its file, which a question that has no image does not have
    parts = dict(zip((field.name for field in images.type), images.flatten()))
    has_bytes = pyarrow.compute.is_valid(parts["bytes"]).to_pylist() if "bytes" in parts else [False] * len(images)
    names = parts["path"].to_pylist() if "path" in parts else [None] * len(images)
    return [of_bytes or bool(name) for of_bytes, name in zip(has_bytes, names)]


class HEADQAv2(Corpus):
    # The Spanish questions are the ones of the corpus, which have no subset: each other language is a subset that has its code
    source = HubFiles("alesi12/head_qa_v2", "e62818d085fe22f7021543cd60d09aa223f47024", {
        (None if language == "es" else language): {f"{language}/{FILE}": digest} for language, digest in SHA256.items()})
    licence = "mit"
    homepage = "https://huggingface.co/datasets/alesi12/head_qa_v2"
    subsets = (None,)
    others = {language: (language,) for language in SHA256 if language != "es"}

    def convert(self, directory, subset=None):
        """The questions of a language, from the directory of its file: its three splits. The Spanish ones without a subset, and the ones of another language for its code."""
        import datasets
        import pyarrow.parquet

        language = "es" if subset is None else subset
        if language not in SHA256 or subset == "es":
            raise ValueError(f"HEAD-QA v2 has no subset {subset}: its Spanish questions have none, and its other languages are {', '.join(self.others)}")
        path = os.path.join(directory, language, FILE)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} does not exist: the directory of HEAD-QA v2 has {language}/{FILE}")
        file = pyarrow.parquet.ParquetFile(path)
        # Whether a question has an image is read, and not the image
        rows = file.read(columns=[name for name in file.schema_arrow.names if name != "image"]).to_pylist()
        with_an_image = asked_about_an_image(file)
        # The examinations of each field are split on their own: each split has every field
        fields = {}
        for row in rows:
            fields.setdefault((row["category"] or "").strip(), set()).add(row["name"])
        where = splits.stratified({field: sorted(exams) for field, exams in sorted(fields.items())})
        examples = {split: [] for split in ("train", "validation", "test")}
        for row, image in zip(rows, with_an_image):
            example = example_of(row, row["name"], row["category"], row["year"], image)
            if example is not None:
                examples[where[row["name"]]].append(example)
        return datasets.DatasetDict({split: datasets.Dataset.from_list(of_the_split, features=features()) for split, of_the_split in examples.items()})
