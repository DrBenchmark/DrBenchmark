"""What a decoder answers for a task that gives one class to an example: the name of the class.

A prediction is the name of a class, as the corpus has it. It is read in what the model writes,
whatever its case and its accents: the name alone, `neutral`, a sentence that names one class, `La
phrase est une négation : negation.`, or the beginning of the name of one class, `A00-B99` for
`A00-B99 Certain infectious and parasitic diseases`. An answer that names no class, or several, is
not read.
"""

import re
import unicodedata

# How the answer of an example is written, when a run shows examples to the model and its prompt does not say it: the name of its class
REFERENCE = "{{ reference }}"
# What may be written around the name of a class, and is not part of it
AROUND = " \t\r\n\"'`*_.,;:!?()[]{}«»“”‘’"


def plain(text):
    """A text as it is compared with another one: without its accents, in lower case, with one space between its words."""
    without_accents = "".join(character for character in unicodedata.normalize("NFKD", text) if not unicodedata.combining(character))
    return " ".join(without_accents.casefold().split())


def named(text, names):
    """The classes that a text names, in the order it names them: the ones whose name is written in it as words, and not inside the name of another class that is."""
    found = []
    for name, label in names.items():
        for match in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", text):
            found.append((match.start(), match.end(), label))
    inside = {
        (start, end, label) for start, end, label in found
        if any(other_start <= start and end <= other_end and (other_start, other_end) != (start, end) for other_start, other_end, _ in found)
    }
    return list(dict.fromkeys(label for start, end, label in sorted(found) if (start, end, label) not in inside))


def read(task, answer, labels, example=None):
    """The prediction that an answer gives: the name of the class that it names. None when it names none, or several.

    The first line of the answer is read first: what follows it is often an explanation, which
    names other classes than the one that the model chose.
    """
    # A class is looked for by its name without what may be written around it: `CHIR.CARDIO-VASC` for `CHIR.CARDIO-VASC.`
    names = {}
    for label in labels:
        names.setdefault(plain(label).strip(AROUND), []).append(label)
    names = {name: of_the_name[0] for name, of_the_name in names.items() if name and len(of_the_name) == 1}

    lines = [plain(line) for line in answer.splitlines() if plain(line).strip(AROUND)]
    if not lines:
        return None
    whole = " ".join(lines).strip(AROUND)
    if whole in names:
        return names[whole]
    for text in dict.fromkeys((lines[0], " ".join(lines))):
        classes = named(text, names)
        if len(classes) == 1:
            return classes[0]
        if classes:
            return None
    # The beginning of the name of one class, up to the end of a word
    first = lines[0].strip(AROUND)
    begun = [label for name, label in names.items() if name.startswith(first) and not re.match(r"\w", name[len(first):])]
    return begun[0] if len(begun) == 1 else None
