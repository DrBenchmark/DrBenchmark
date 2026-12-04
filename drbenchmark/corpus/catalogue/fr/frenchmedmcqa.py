"""FrenchMedMCQA: questions of the French pharmacy examinations, each with five answers to choose among.

FrenchMedMCQA is a multiple-choice question answering dataset in French for the medical domain.
It has 3,105 questions that come from real exams of the French medical specialization diploma in
pharmacy, with one or several right answers. It has no subset: the two tasks of the benchmark
read the same questions.

The corpus is in the organisation of the benchmark on the HuggingFace Hub,
`DrBenchmark/FrenchMedMCQA`, with the splits that the runs read.
"""

from ...base import Corpus
from ...sources import Hub


class FrenchMedMCQA(Corpus):
    source = Hub("DrBenchmark/FrenchMedMCQA")
    homepage = "https://aclanthology.org/2022.louhi-1.5.pdf"
