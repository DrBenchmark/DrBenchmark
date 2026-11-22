"""What reads the files of a corpus that is not in the organisation of the benchmark on the HuggingFace Hub.

A module has the name of its corpus, in lower case. Its function `convert(directory, subset=None)` gives the
corpus of the files of a directory, with its three splits: the files of its distribution, as they are
downloaded (`sources.Web`) or as they were acquired (`python -m drbenchmark.corpus.cli prepare`).
"""
