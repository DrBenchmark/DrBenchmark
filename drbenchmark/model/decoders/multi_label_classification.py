"""What a decoder answers for a task that gives several labels to an example: the names of its classes.

A prediction is the names of the classes that the model gives to the example, as the corpus has
them. They are read in what the model writes, whatever their case and their accents: on one line,
`virology, immunology`, or one on each line. An answer that names no class is not read.
"""

from .sequence_classification import AROUND, named, plain

# How the answer of an example is written, when a run shows examples to the model and its prompt does not say it: `virology, immunology`
REFERENCE = "{{ reference | join(', ') }}"


def read(task, answer, labels, example=None):
    """The prediction that an answer gives: the names of the classes that it names, in the order it names them. None when it names none.

    The classes are read in the first lines of the answer, up to its first empty line: what follows
    is often an explanation, which names other classes than the ones that the model chose.
    """
    names = {}
    for label in labels:
        names.setdefault(plain(label).strip(AROUND), []).append(label)
    names = {name: of_the_name[0] for name, of_the_name in names.items() if name and len(of_the_name) == 1}

    blocks, block = [], []
    for line in answer.splitlines():
        if plain(line).strip(AROUND):
            block.append(plain(line))
        elif block:
            blocks.append(block)
            block = []
    blocks += [block] if block else []
    for lines in (blocks[:1], blocks):
        text = "\n".join(line for block in lines for line in block)
        found = named(text, names)
        if found:
            return found
    return None


def classes(reference):
    """What an example counts for when the examples that a run shows are balanced: each of its classes."""
    return list(reference)


def in_results(prediction, labels):
    """The classes of an example as the results of a run have them: 0 or 1 for each class of the task, as the run of an encoder writes them."""
    return [float(label in prediction) for label in labels]
