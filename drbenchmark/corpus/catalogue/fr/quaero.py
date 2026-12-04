"""QUAERO: biomedical documents in French, annotated with the entities of ten semantic groups.

The QUAERO French Medical Corpus is annotated at the entity and concept levels, with ten
categories of entities that are the Semantic Groups of the UMLS. The benchmark has two of its
text genres, each in a subset: the drug leaflets of the EMEA (`emea`), which are split into
sentences, and the titles of MEDLINE (`medline`). Nested entities are not kept: of several
annotations that overlap, the longest one is.

The corpus is in the organisation of the benchmark on the HuggingFace Hub, `DrBenchmark/QUAERO`,
with the splits that the runs read.
"""

from ...base import Corpus
from ...sources import Hub


class QUAERO(Corpus):
    source = Hub("DrBenchmark/QUAERO")
    homepage = "https://web.archive.org/web/20240624042319/https://quaerofrenchmed.limsi.fr/"
    subsets = ("emea", "medline")
