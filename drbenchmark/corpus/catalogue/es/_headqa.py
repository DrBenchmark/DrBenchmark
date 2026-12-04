"""What the two versions of HEAD-QA share: how a question of their files is an example of the toolkit."""

LETTERS = ("a", "b", "c", "d", "e")


def features():
    """The columns of the questions. `correct_answers` has the letter of the right answer: the answers 1 to 5 of the files are `a` to `e`."""
    import datasets

    return datasets.Features({
        "id": datasets.Value("string"),
        "question": datasets.Value("string"),
        **{f"answer_{letter}": datasets.Value("string") for letter in LETTERS},
        "correct_answers": datasets.Sequence(datasets.ClassLabel(names=list(LETTERS))),
        "exam": datasets.Value("string"),
        "category": datasets.Value("string"),
        "year": datasets.Value("int32"),
        "image": datasets.Value("bool"),
    })


def example_of(question, exam, category, year, image):
    """An example, from a question of a file and from its examination: None for a question whose right answer the file does not give.

    The answers of a question are numbered from 1, and an answer that the question does not
    have is an empty text: a question has four or five answers. `image` is whether the
    question is asked about an image, which is not read: a boolean, or the name of the file
    of the image, which is empty or spaces for a question that has none.
    """
    answers = {int(answer["aid"]): answer["atext"] for answer in question["answers"]}
    right = int(str(question["ra"]).strip() or 0)
    if right not in answers or right > len(LETTERS):
        return None
    return {
        "id": f"{exam}-{question['qid']}",
        "question": question["qtext"] or "",
        **{f"answer_{letter}": answers.get(number) or "" for number, letter in enumerate(LETTERS, start=1)},
        "correct_answers": [right - 1],
        "exam": exam,
        "category": (category or "").strip(),
        "year": int(str(year).strip()),
        "image": bool(image.strip() if isinstance(image, str) else image),
    }
