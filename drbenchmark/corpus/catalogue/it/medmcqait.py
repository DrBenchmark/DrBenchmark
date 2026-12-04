"""MedMCQA-it: questions of Indian medical entrance examinations, translated in Italian, with their answers to choose among.

MedMCQA-it is the Italian translation of MedMCQA: the questions of the entrance examinations of
the Indian medical schools (AIIMS and NEET PG), in twenty-one medical subjects. The corpus is
read where its authors distribute it, the repository `NLP-FBK/medmcqa-it` of the HuggingFace Hub
(CC BY 4.0), in one Parquet file for each split.

A question has four answers, and one right answer. **The test set of MedMCQA has no answers**:
its questions are not read, and the test set of the corpus is here its validation set, as in
most evaluations on MedMCQA. **It has no validation set.** The questions were translated
automatically: a language model translated each question with its answers (Qwen 2.5 72B, as the
paper of the corpus says), and the translations were checked by translating them back. Some
texts keep a leftover of what the translation was asked with, `/no_pensiero` and the like:
they are read as the files have them. The English texts, which the files have too, are not read.

    python -m drbenchmark.corpus.cli download MedMCQAit

Its directory has `train/train-00000-of-00001.parquet` and
`validation/train-00000-of-00001.parquet`.
"""

from ...base import Corpus
from ...sources import HubFiles
from . import _fbk


class MedMCQAit(Corpus):
    # The file of the test set of the repository, whose questions have no answers, is not downloaded
    source = HubFiles("NLP-FBK/medmcqa-it", "c3c40ebc6aaf79b6f61cae81289cc13e17513ed7", {
        f"train/{_fbk.FILE}": "58856858ecccbbc72c67463a72ac1b8e5cfa8d32450e6bce78b14b217564edea",
        f"validation/{_fbk.FILE}": "ac5c01302c6bbef6c755e4ab626da9f43b31adb67a10197340e8573b47841b42",
    })
    licence = "cc-by-4.0"
    homepage = "https://huggingface.co/datasets/NLP-FBK/medmcqa-it"

    def convert(self, directory, subset=None):
        """The corpus, from the directory of its files: a training set, and a test set that is the validation set of the files. It has no subset."""
        return _fbk.corpus(directory, {"train": "train", "test": "validation"}, "MedMCQA-it")
