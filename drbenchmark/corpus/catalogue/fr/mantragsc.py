"""Mantra-GSC: biomedical texts of three sources in five languages, annotated with entities.

Mantra-GSC is a multilingual corpus annotated for biomedical named-entity recognition, in
Spanish, French, German, Dutch and English. Its texts come from three sources, which are
evaluated separately since they have two annotation schemas: Medline (11 classes), EMEA and
patents (10 classes). A subset is a source in a language, `fr_emea`: a language does not have
every source.

The benchmark has the French subsets. The ones of the other languages are saved when they are
asked for (`python -m drbenchmark.corpus.cli download MANTRAGSC --languages de`), and a task
reads them under its name followed by the language, `mantragsc-ner_emea@de`.

The corpus is in the organisation of the benchmark on the HuggingFace Hub,
`DrBenchmark/MANTRAGSC`, with the splits that the runs read.
"""

from ...base import Corpus
from ...sources import Hub


class MANTRAGSC(Corpus):
    source = Hub("DrBenchmark/MANTRAGSC")
    homepage = "https://doi.org/10.1093/jamia/ocv037"
    subsets = ("fr_emea", "fr_medline", "fr_patents")
    # A language does not have every source
    others = {
        "de": ("de_emea", "de_medline", "de_patents"),
        "en": ("en_emea", None, "en_patents"),
        "es": ("es_emea", "es_medline", None),
        "nl": ("nl_emea", "nl_medline", None),
    }
