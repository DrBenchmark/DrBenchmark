"""CLISTER: pairs of sentences of clinical cases in French, with their similarity.

CLISTER is a clinical semantic textual similarity corpus of 1,000 pairs of sentences. Several
annotators gave each pair a similarity score from 0 to 5: the score of a pair is their average,
a floating point number. Its only subset is `source`.

The corpus is in the organisation of the benchmark on the HuggingFace Hub, `DrBenchmark/CLISTER`,
with the splits that the runs read.
"""

from ...base import Corpus
from ...sources import Hub


class CLISTER(Corpus):
    source = Hub("DrBenchmark/CLISTER")
    homepage = "https://aclanthology.org/2022.jeptalnrecital-taln.28.pdf"
    subsets = ("source",)
