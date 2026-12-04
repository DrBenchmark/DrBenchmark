"""Sentences that are annotated in CoNLL files, as the corpus of a task that labels words.

A CoNLL file has one word per line with its label at the end of the line, in the IOB2 format, and
an empty line after each sentence: `formats.read_conll` reads it. A corpus that is distributed in
such files, one for each of its splits, already has its sentences and one label for each word.
"""

import os

from . import brat, formats


def corpus(files, labels, name):
    """The corpus of the CoNLL file of each of its splits: {split: path}, in their order. `labels` are the entities, in the order of the classes of the words.

    The examples are numbered from one split to the next, and have their words and the labels of
    their words. A file that is not there is a `FileNotFoundError`; a label that is not one of
    the entities of the corpus and a file that has no sentence are a `ValueError`: they name
    the corpus.
    """
    import datasets

    names = brat.tag_names(labels)
    features = datasets.Features({
        "id": datasets.Value("string"),
        "tokens": datasets.Sequence(datasets.Value("string")),
        "ner_tags": datasets.Sequence(datasets.ClassLabel(names=names)),
    })
    examples, number = {}, 0
    for split, path in files.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} does not exist: the directory of {name} has the file of its {split} set there")
        examples[split] = []
        for sentence in formats.read_conll(path, "ner_tags"):
            unknown = sorted(set(sentence["ner_tags"]) - set(names))
            if unknown:
                raise ValueError(f"{path}: {', '.join(unknown)} {'is' if len(unknown) == 1 else 'are'} not among the labels of {name}, which are {', '.join(names)}")
            examples[split].append({"id": str(number), **sentence})
            number += 1
        if not examples[split]:
            raise ValueError(f"{path} has no sentence: it is the file of the {split} set of {name}")
    return datasets.DatasetDict({split: datasets.Dataset.from_list(of_the_split, features=features) for split, of_the_split in examples.items()})
