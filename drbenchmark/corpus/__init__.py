"""The corpora: the datasets that the tasks are trained and evaluated on, the ones of the benchmark and the ones of other languages.

- `cli`: the command, `python -m drbenchmark.corpus.cli`
- `catalogue`: the corpora, one module for each of them, in the directory of its language: its subsets, where it comes from, and what reads its files when it is not in the organisation of the benchmark on the HuggingFace Hub
- `registry`: the corpora that the catalogue has, and the corpus of a dataset
- `store`: the copies of the corpora, where they are read in offline mode
"""
