"""The splits of a corpus that its authors distribute without them: always the same ones.

A converter splits the documents of such a corpus in a training, a validation and a test set.
What decides the split of a document is the SHA-256 of its identifier: neither the order of the
files, nor a random generator, whose numbers a version of Python or of a library may change.
"""

import hashlib

# The splits, with the share of the documents that each of them gets, out of 100
PARTS = (("train", 70), ("validation", 10), ("test", 20))


def ordered(identifiers):
    """Identifiers in the order of their SHA-256: an order that only depends on them."""
    return sorted(identifiers, key=lambda identifier: hashlib.sha256(str(identifier).encode("utf-8")).hexdigest())


def split(identifiers, parts=PARTS):
    """The split of each identifier: {identifier: split}.

    The identifiers are put in the order of their SHA-256: the first ones are the training
    set, the next ones the validation set and the last ones the test set, by their shares.
    """
    identifiers = list(identifiers)
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("The same identifier is given twice: what is split has distinct identifiers")
    in_order, total = ordered(identifiers), sum(share for _, share in parts)
    found, start, shares = {}, 0, 0
    for name, share in parts:
        shares += share
        end = len(in_order) * shares // total
        found.update({identifier: name for identifier in in_order[start:end]})
        start = end
    return found


def stratified(groups, parts=PARTS):
    """The split of each identifier, {identifier: split}, when each group of identifiers is split on its own: {group: identifiers}.

    The groups are the classes of a corpus: each class then has its share of each split.
    """
    found = {}
    for identifiers in groups.values():
        found.update(split(identifiers, parts))
    return found
