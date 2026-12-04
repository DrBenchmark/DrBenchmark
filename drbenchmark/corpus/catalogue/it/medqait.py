"""MedQA-it: questions of the United States medical licensing examinations, translated in Italian, with their answers to choose among.

MedQA-it is the Italian translation of the questions of MedQA that have four answers: the
questions of the examinations of the United States Medical Licensing Examination (USMLE), which
are clinical cases. The corpus is read where its authors distribute it, the repository
`NLP-FBK/medqa-it` of the HuggingFace Hub (CC BY 4.0), in one Parquet file for each split, with
the splits of MedQA.

A question has four answers, and one right answer. **The questions were translated
automatically**: a language model translated each question with its answers (Qwen 2.5 72B, as
the paper of the corpus says), and the translations were checked by translating them back. Of
the questions of the test set, 4% have a translation that is less than half as long as the
English question. The English
texts, which the files have too, are not read.

    python -m drbenchmark.corpus.cli download MedQAit

Its directory has `train/train-00000-of-00001.parquet`, `validation/train-00000-of-00001.parquet`
and `test/train-00000-of-00001.parquet`.
"""

from ...base import Corpus
from ...sources import HubFiles
from . import _fbk


class MedQAit(Corpus):
    source = HubFiles("NLP-FBK/medqa-it", "d6253baad65f6ca0822060c25c4eeb6c7dcadf86", {
        f"train/{_fbk.FILE}": "da3e8da90d140107d1ceac1a67fc3090fbe2deddf21f6cac269c5bcffa06a6fd",
        f"validation/{_fbk.FILE}": "1561489cefdaf7e9b039ddb1ccb67a994fa7c6e35870855ec56a5e8ce091accc",
        f"test/{_fbk.FILE}": "cf7ef2bf3ae24bf9577167d360a7c002d960c8ba0d98adb0656a2248595f247a",
    })
    licence = "cc-by-4.0"
    homepage = "https://huggingface.co/datasets/NLP-FBK/medqa-it"

    def convert(self, directory, subset=None):
        """The corpus, from the directory of its files: its three splits. It has no subset."""
        return _fbk.corpus(directory, {"train": "train", "validation": "validation", "test": "test"}, "MedQA-it")
