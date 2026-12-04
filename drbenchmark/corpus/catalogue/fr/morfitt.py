"""MorFITT: abstracts of biomedical articles in French, annotated with their medical specialties.

MorFITT is a corpus of 3,624 abstracts of scientific articles from PubMed, annotated in 12
specialties of the medical field, for a total of 5,116 annotations: an abstract has several
labels. Its only subset is `source`.

The corpus is in the organisation of the benchmark on the HuggingFace Hub, `DrBenchmark/MORFITT`,
with the splits that the runs read.
"""

from ...base import Corpus
from ...sources import Hub


class MORFITT(Corpus):
    source = Hub("DrBenchmark/MORFITT")
    homepage = "https://hal.science/hal-04125879"
    subsets = ("source",)
