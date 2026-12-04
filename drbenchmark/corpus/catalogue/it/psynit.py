"""PsyNIT: neuropsychiatric medical reports in Italian, annotated by hand with five types of clinical entities.

PsyNIT (Psychiatric NER for ITalian) has 100 electronic medical reports of an Italian research
hospital, the IRCCS Centro San Giovanni di Dio Fatebenefratelli of Brescia, which were anonymised
by hand and annotated by a psychologist. Four sections of each report are kept: the
pharmacological history, the remote pathological history and the active diseases, the cognitive
history, and the psychological evaluation. The corpus is read where its authors distribute it,
the repository `IVN-RIN/PsyNIT` of the HuggingFace Hub (CC BY-SA 4.0), in one JSON file.

The task is the recognition of its five entities:

- `TRATTAMENTO_FARMACOLOGICO`: a drug, without its dosage (`Madopar`);
- `TEST`: a test or a medical examination (`MMSE`, `RM encefalo`);
- `DIAGNOSI_E_COMORBIDITÀ`: a disease, the one that the report is about or another one (`Ipoacusia`);
- `SINTOMI_COGNITIVI`: a cognitive symptom (`Anomia`);
- `SINTOMI_NEUROPSICHIATRICI`: a neuropsychiatric symptom (`Apatico`).

The labels of the file have spaces, which are underscores here: a decoder writes a word and its
label on one line. `drbenchmark.corpus.brat` says how the sections are made sentences, with one
label for each word. The entities are the ones of the file, with the signs that it puts in
them: one in six ends with a full stop, which then has the label of the entity.

**The corpus has no splits**: the converter splits its reports, always in the same way
(`drbenchmark.corpus.splits`), in a training (70%), a validation (10%) and a test set (20%). The
sections of a report are in the split of the report. A report has no name in the file: it is
named by its rank there, `report-001`.

    python -m drbenchmark.corpus.cli download PsyNIT

Its directory has `PsyNIT.json`.
"""

import json
import os

from ... import brat, splits
from ...base import Corpus
from ...sources import HubFiles

FILE = "PsyNIT.json"
# The entities of the task, in the order of the classes of the words, which is the one of the file: their names have underscores where the file has spaces
LABELS = ("TRATTAMENTO_FARMACOLOGICO", "TEST", "DIAGNOSI_E_COMORBIDITÀ", "SINTOMI_COGNITIVI", "SINTOMI_NEUROPSICHIATRICI")


class PsyNIT(Corpus):
    source = HubFiles("IVN-RIN/PsyNIT", "494c511522d1bfe9ebfd6da7d534ec9f23198178", {FILE: "39c613a9e226d8041a83d7587fd4d191a0aa7ea722d813d9c603829e96779310"})
    licence = "cc-by-sa-4.0"
    homepage = "https://huggingface.co/datasets/IVN-RIN/PsyNIT"

    def convert(self, directory, subset=None):
        """The corpus, from the directory of its file: its three splits, in sentences. It has no subset."""
        path = os.path.join(directory, FILE)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} does not exist: the directory of PsyNIT has {FILE}")
        with open(path, encoding="utf-8") as f:
            reports = json.load(f)
        names = [f"report-{rank:03d}" for rank in range(1, len(reports) + 1)]
        where = splits.split(names)
        documents = {split: [] for split in ("train", "validation", "test")}
        for name, report in zip(names, reports):
            # A section of the report: its text, and its entities with their positions in it
            for text, annotated in report["annotations"]:
                fragments = [(start, end, label.replace(" ", "_")) for start, end, label in annotated["entities"]]
                documents[where[name]].append((name, text, [fragment for fragment in fragments if fragment[2] in LABELS and fragment[1] > fragment[0]]))
        return brat.corpus_of(documents, LABELS)
