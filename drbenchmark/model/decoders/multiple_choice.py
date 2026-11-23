"""What a decoder answers to a question whose right answers are among the ones that it gives: their letters.

A prediction is the letters of the answers that the model takes for right, e.g. `ab`. They are
read in what the model writes: `B`, `A, C`, `a et c`, `Réponses : A, C et E`, or `La bonne
réponse est B.`. An answer that names no letter is not read.
"""

import re

# How the answer of an example is written, when a run shows examples to the model and its prompt does not say it: `A, C`
REFERENCE = "{{ reference | upper | join(', ') }}"
# What is written between two letters, and is none
BETWEEN = ("et", "and", "ou", "or")
# The words of a line: letters and digits, without what is around them
WORD = re.compile(r"[^\W_]+")
# A letter before a closing parenthesis, as `a)`
BEFORE_A_PARENTHESIS = re.compile(r"(?<![^\W_])([^\W\d_])\)")


def letters_of(words, among):
    """The letters that words are made of, when each of them is letters of the answers, or what is written between two letters: None otherwise."""
    letters = []
    for word in words:
        if word.lower() in BETWEEN:
            continue
        if not all(letter in among for letter in word.lower()):
            return None
        letters.extend(word.lower())
    return letters or None


def first_letters(words, among):
    """The upper-case letters that a line begins with, before its first other word: `B` in `B. Parce que`."""
    letters = []
    for word in words:
        if word.lower() in BETWEEN and letters:
            continue
        if not (word.isupper() and all(letter in among for letter in word.lower())):
            break
        letters.extend(word.lower())
    return letters or None


def read_line(line, among):
    """The letters that a line names, and whether the line is made of letters only: (letters, bool). No letter for a line that names none."""
    words = WORD.findall(line)
    alone = letters_of(words, among)
    if alone:
        return alone, True
    # The line as it is, then what follows the name that it gives to its letters: `Réponse : B`
    for part in (line, *line.split(":", 1)[1:]):
        named = letters_of(WORD.findall(part), among) or first_letters(WORD.findall(part), among)
        if named:
            return named, False
    with_a_parenthesis = [letter.lower() for letter in BEFORE_A_PARENTHESIS.findall(line) if letter.lower() in among]
    if with_a_parenthesis:
        return with_a_parenthesis, False
    # A sentence: the upper-case letters that are words of it, as in `La bonne réponse est B.`
    return [word.lower() for word in words if len(word) == 1 and word.isupper() and word.lower() in among], False


def read(task, answer, labels, example=None):
    """The prediction that an answer gives: the letters of the answers that it names, in their order, e.g. `ab`. None when it names none.

    The letters are read on the first line that names one, and on the next ones while they are made
    of letters only: an answer may have one letter on each line. What follows is not read: an
    explanation names other answers than the ones that the model chose.
    """
    among = [letter.lower() for letter in task.letters]
    found = []
    for line in answer.splitlines():
        letters, alone = read_line(line, among)
        if found and not alone:
            break
        found.extend(letters)
        if found and not alone:
            break
    return "".join(sorted(set(found))) or None
