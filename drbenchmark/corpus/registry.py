"""The corpora of the benchmark that are on the HuggingFace Hub, and their subsets."""

# The name of a corpus, `DrBenchmark/<name>` on the Hub, and one of its subsets: None for a corpus that has no subset.
# DEFT-2019 is not here: its access is restricted, and it is not on the Hub.
CORPORA = [
    ["CLISTER", "source"],
    ["DEFT2020", "task_1"],
    ["DEFT2020", "task_2"],
    ["E3C", "French_clinical"],
    ["E3C", "French_temporal"],
    ["FrenchMedMCQA", None],
    ["MANTRAGSC", "fr_emea"],
    ["MANTRAGSC", "fr_medline"],
    ["MANTRAGSC", "fr_patents"],
    ["MORFITT", "source"],
    ["QUAERO", "emea"],
    ["QUAERO", "medline"],
    ["PxCorpus", None],
    ["DiaMED", None],
    ["DEFT2021", "cls"],
    ["DEFT2021", "ner"],

    ["CAS", "pos"],
    ["CAS", "cls"],
    ["CAS", "ner_neg"],
    ["CAS", "ner_spec"],

    ["ESSAI", "pos"],
    ["ESSAI", "cls"],
    ["ESSAI", "ner_neg"],
    ["ESSAI", "ner_spec"],
]
