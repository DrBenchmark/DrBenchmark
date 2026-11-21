"""A prediction as it is shown to a person: in a terminal, or in a notebook."""


# ---------------------------------------------------------------------------------------------
# What is read and written
# ---------------------------------------------------------------------------------------------

def spans(labels):
    """The entities of a sentence, from the labels of its words: (first word, word after the last one, type).

    A label is `B-<type>` for the first word of an entity and `I-<type>` for the next ones,
    with `-` or `_`. A label without such a mark is a type by itself. `O` is no entity.
    """
    found = []
    for index, label in enumerate(labels):
        mark, kind = (label[0], label[2:]) if len(label) > 2 and label[0] in "BI" and label[1] in "-_" else (None, label)
        if label == "O":
            continue
        continues = found and found[-1][1] == index and found[-1][2] == kind and mark != "B"
        if continues:
            found[-1] = (found[-1][0], index + 1, kind)
        else:
            found.append((index, index + 1, kind))
    return found


def words_with_labels(words, labels):
    """A sentence with its entities marked: `word/TYPE`, or `[several words]/TYPE`."""
    shown, position = [], 0
    for first, after, kind in spans(labels):
        shown.extend(words[position:first])
        entity = words[first:after]
        shown.append((entity[0] if len(entity) == 1 else "[" + " ".join(entity) + "]") + "/" + kind)
        position = after
    shown.extend(words[position:])
    return " ".join(shown)


def highlight(words, labels):
    """A sentence with its entities highlighted, in HTML: for a notebook."""
    import html

    colours = ["#ffd54f", "#81d4fa", "#a5d6a7", "#f48fb1", "#ce93d8", "#ffab91", "#b0bec5", "#e6ee9c"]
    kinds = []
    shown, position = [], 0
    for first, after, kind in spans(labels):
        if kind not in kinds:
            kinds.append(kind)
        colour = colours[kinds.index(kind) % len(colours)]
        shown.extend(html.escape(word) for word in words[position:first])
        shown.append(
            f'<mark style="background: {colour}; padding: 0.1em 0.3em; border-radius: 0.3em;">'
            f'{html.escape(" ".join(words[first:after]))} '
            f'<small style="font-weight: bold;">{html.escape(kind)}</small></mark>'
        )
        position = after
    shown.extend(html.escape(word) for word in words[position:])
    return '<div style="line-height: 2;">' + " ".join(shown) + "</div>"


def shown(model, example, prediction):
    """A prediction as it is shown to a person."""
    if model.task.word_labels:
        return words_with_labels(example["tokens"], prediction)
    if isinstance(prediction, (list, tuple)):
        return ", ".join(prediction) if prediction else "(no label)"
    if isinstance(prediction, float):
        return f"{prediction:.2f}"
    return str(prediction)


def as_html(model, example, prediction):
    """A prediction as it is shown in a notebook: the entities are highlighted in their sentence."""
    import html

    if model.task.word_labels:
        return highlight(example["tokens"], prediction)
    return f"<div><b>{html.escape(shown(model, example, prediction))}</b></div>"
