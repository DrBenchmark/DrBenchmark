"""GPTNERMED: sentences in German that a language model wrote, with the drugs, the doses and the diagnoses that it annotated in them.

GPTNERMED has 9,845 sentences in German, as the ones of clinical notes about medications: a
language model (GPT NeoX, as its repository says) wrote them, with their annotations. **They
were not checked by medical professionals**: as its authors say, the corpus is not a gold
standard. The corpus is read where its authors distribute it, the repository
`frankkramer-lab/GPTNERMED` of GitHub, in one file of JSON lines. **Neither this repository nor
the one of the HuggingFace Hub, `jfrei/GPTNERMED`, says its licence.**

The task is the recognition of its three entities:

- `Medikation`: a drug (`Diuretika`);
- `Dosis`: a dose, a strength or a frequency (`1x/die`);
- `Diagnose`: a diagnosis.

A line of the file is an example: a sentence with the positions of its entities, which is not
cut again. Its words are the ones of `drbenchmark.corpus.brat`, with one label for each of them:
of two entities that have a word in common, the longest one is kept, which leaves out 16 of the
23,411 entities of the file.

**The corpus has no splits**: the converter splits its sentences, always in the same way
(`drbenchmark.corpus.splits`), in a training (70%), a validation (10%) and a test set (20%). A
sentence that the file has several times, with the same words, is in one split. The loading
script of the Hub draws other splits, with a random generator. The repository also has thirty sentences that were
annotated by hand, with other entities: they are not read.

    python -m drbenchmark.corpus.cli download GPTNERMED

Its directory has `sentences.jsonl`.
"""

import json
import os

from ... import brat, splits
from ...base import Corpus
from ...sources import GitHub

FILE = "sentences.jsonl"
# The entities of the task, in the order of the classes of the words
LABELS = ("Medikation", "Dosis", "Diagnose")


class GPTNERMED(Corpus):
    source = GitHub("frankkramer-lab/GPTNERMED", "4f85c93dadcd9e6692aa1ec9d5526fd023cb632a", {FILE: "b6e4a4a7d9493b6f3054a89c0fc922872aca102413df4364ec4fa6c575527d61"})
    # Its repositories do not say it
    licence = "unknown"
    homepage = "https://github.com/frankkramer-lab/GPTNERMED"

    def convert(self, directory, subset=None):
        """The corpus, from the directory of its file: its three splits. It has no subset."""
        import datasets

        path = os.path.join(directory, FILE)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} does not exist: the directory of GPTNERMED has {FILE}")
        with open(path, encoding="utf-8") as f:
            sentences = [json.loads(line) for line in f if line.strip()]
        # A sentence is split by its words: the ones that the file has several times, whatever their spaces, are in one split
        worded = [(sentence, brat.words_of(sentence["text"])) for sentence in sentences]
        where = splits.split(sorted({" ".join(word for _, _, word in words) for _, words in worded if words}))
        features = datasets.Features({
            "id": datasets.Value("string"),
            "tokens": datasets.Sequence(datasets.Value("string")),
            "ner_tags": datasets.Sequence(datasets.ClassLabel(names=brat.tag_names(LABELS))),
        })
        examples = {split: [] for split in ("train", "validation", "test")}
        for rank, (sentence, words) in enumerate(worded):
            fragments = [(start, end, label) for start, end, label in sentence["label"] if label in LABELS and end > start]
            tags, _ = brat.labels_of(words, fragments)
            if words:
                examples[where[" ".join(word for _, _, word in words)]].append({"id": str(rank), "tokens": [word for _, _, word in words], "ner_tags": tags})
        return datasets.DatasetDict({split: datasets.Dataset.from_list(of_the_split, features=features) for split, of_the_split in examples.items()})
