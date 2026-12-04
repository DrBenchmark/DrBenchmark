"""DEFT-2020: the two similarity tasks of the 2020 edition of the French Text Mining Challenge.

Each of its subsets has the data of a task, on texts of the general and health domains:

- `task_1`: pairs of sentences with their degree of similarity, from 0 (the less similar) to 5
  (the most similar);
- `task_2`: a source sentence and three other ones, among which the closest one is to identify.

The corpus is in the organisation of the benchmark on the HuggingFace Hub, `DrBenchmark/DEFT2020`,
with the splits that the runs read.
"""

from ...base import Corpus
from ...sources import Hub


class DEFT2020(Corpus):
    source = Hub("DrBenchmark/DEFT2020")
    homepage = "https://aclanthology.org/2020.jeptalnrecital-deft.1.pdf"
    subsets = ("task_1", "task_2")
