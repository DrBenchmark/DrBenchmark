"""CAS: clinical cases in French, annotated for four tasks.

CAS is a corpus of 717 clinical cases, split into 3,790 sentences. Each of its subsets has the
annotations of a task: the part of speech of the words (`pos`), whether a sentence contains a
negation, a speculation, both or none (`cls`), and the scope of the negations (`ner_neg`) and of
the speculations (`ner_spec`).

The corpus is in the organisation of the benchmark on the HuggingFace Hub, `DrBenchmark/CAS`, with
the splits that the runs read.
"""

from ...base import Corpus
from ...sources import Hub


class CAS(Corpus):
    source = Hub("DrBenchmark/CAS")
    homepage = "http://natalia.grabar.free.fr/resources.php"
    subsets = ("pos", "cls", "ner_neg", "ner_spec")
