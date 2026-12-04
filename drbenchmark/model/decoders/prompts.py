"""The prompts of a task: what a decoder is asked for an example.

The prompts of a task are written in a file of its recipe, `recipes/fr/<recipe>/prompts/<task>.yaml`:
next to the directory of the YAML file of the task, under the same name. The file gives each
prompt a name:

    default:
      system: |-
        Tu es un assistant spécialisé en pharmacie.
      user: |-
        {{ question }}
        A. {{ answer_a }}
        B. {{ answer_b }}

        Réponds uniquement par la ou les lettres des bonnes réponses.

- `user`: what the model is asked for an example. It is a template of Jinja, which is given the
  columns of the example that the task gives to read, `Task.inputs`, and the names of its
  classes, `labels`. A column of words is a list: `{{ tokens | join(' ') }}`.
- `system`: what the model is told before, for every example (optional).
- `answer`: what begins the answer, for a model that has no chat template and continues a text
  (optional: `Réponse :`).
- `max_new_tokens`: the number of tokens that the model may generate for an example (optional: 32).
- `reference`: how the answer of an example is written, for the examples of the training set that a
  run shows to the model (`one_shot`, `few_shot`). A template that is also given `reference`, what
  should be predicted for the example (optional: the letters of the answers, `A, C`, or the name of the class).

A run has one prompt: the first one of the file, or the one that `--prompt` names. A file of
another place is given by its path: the prompt is then its first one.

A run is named with what its prompt has, and not with the name of the prompt: a prompt whose text
changes gives other runs. See `digest`.

This module does not load the libraries that train: what reads the arguments of a run reads its prompt.
"""

import dataclasses
import hashlib
import json
import os

from ..store import in_repository

# What a prompt may have, and the ones of them that are texts
KEYS = ("system", "user", "answer", "max_new_tokens", "reference")
TEXTS = ("system", "user", "answer", "reference")
# What begins the answer of a model that continues a text, and the tokens that a model may generate, when a prompt does not say them
ANSWER = "Réponse :"
MAX_NEW_TOKENS = 32


class PromptError(ValueError):
    """The prompt of a run cannot be read: the message says what is wrong with it, and what a file of prompts has."""


@dataclasses.dataclass(frozen=True)
class Prompt:
    """A prompt of a task, as its file gives it."""
    name: str
    # The file that has it
    file: str
    user: str
    system: str = None
    answer: str = ANSWER
    max_new_tokens: int = MAX_NEW_TOKENS
    # How the answer of an example that is shown is written: None for the way of the kind of the task
    reference: str = None

    @property
    def digest(self):
        """What names the content of the prompt: a run is named with it.

        Two prompts that have the same texts and the same number of tokens are the same prompt,
        whatever their names and their files. A prompt that changes is another prompt: its runs
        are computed again, under other names. A prompt that does not say how the answer of an
        example is written has the digest that it had before a prompt could say it.
        """
        content = {"system": self.system, "user": self.user, "answer": self.answer, "max_new_tokens": self.max_new_tokens}
        if self.reference is not None:
            content["reference"] = self.reference
        return hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=True).encode()).hexdigest()[:16]

    def described(self):
        """The prompt as the results of a run have it: a path of the repository is written from its root."""
        described = {
            "name": self.name, "file": in_repository(self.file), "digest": self.digest,
            "system": self.system, "user": self.user, "answer": self.answer, "max_new_tokens": self.max_new_tokens,
        }
        return described if self.reference is None else {**described, "reference": self.reference}


def file_of(config):
    """The file of the prompts of a task, from the YAML file of the task: `prompts/<task>.yaml`, next to the directory of this file."""
    config = os.path.abspath(config)
    return os.path.join(os.path.dirname(os.path.dirname(config)), "prompts", os.path.basename(config))


def read(path):
    """The prompts of a file, in its order: {name: prompt}. `PromptError` for a file that is not one of prompts."""
    # Imported where it is used: a command starts without the libraries, and says the one that is not installed (see `dependencies`)
    import yaml

    try:
        with open(path, encoding="utf-8") as f:
            written = yaml.safe_load(f)
    except OSError as error:
        raise PromptError(f"{path} cannot be read: {error.strerror or error}.")
    except yaml.YAMLError as error:
        raise PromptError(f"{path} is not a YAML file: {error}")
    if not isinstance(written, dict) or not written:
        raise PromptError(f"{path} has no prompt: a file of prompts gives each prompt a name, then its texts, `user` and `system`.")

    found = {}
    for name, texts in written.items():
        where = f"{path}, prompt `{name}`"
        if not isinstance(name, str) or not isinstance(texts, dict):
            raise PromptError(f"{where}: a prompt has a name, then its texts, `user` and `system`.")
        unknown = sorted(str(key) for key in texts if key not in KEYS)
        if unknown:
            raise PromptError(f"{where}: `{'`, `'.join(unknown)}` is not known. A prompt has `{'`, `'.join(KEYS)}`.")
        for key in TEXTS:
            if texts.get(key) is not None and not isinstance(texts[key], str):
                raise PromptError(f"{where}: `{key}` is a text, got {texts[key]!r}.")
        if not (texts.get("user") or "").strip():
            raise PromptError(f"{where}: `user` is not given. It is what the model is asked for an example.")
        tokens = texts.get("max_new_tokens")
        if tokens is not None and not (isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 1):
            raise PromptError(f"{where}: `max_new_tokens` is a whole number, at least 1, got {tokens!r}.")
        prompt = Prompt(
            name=name, file=os.path.abspath(path), user=texts["user"], system=texts.get("system") or None,
            answer=ANSWER if texts.get("answer") is None else texts["answer"], max_new_tokens=tokens or MAX_NEW_TOKENS,
            reference=texts.get("reference") or None)
        # What cannot be read as a template is said before anything is loaded
        compiled(prompt)
        if prompt.reference is not None:
            compiled(prompt, "reference")
        found[name] = prompt
    return found


def find(config, asked=None):
    """The prompt of a run: the one that is asked for, or the first one of the file of the prompts of its task.

    `config` is the YAML file of the task. `asked` is the name of a prompt of the file of the task, or
    the path of another file of prompts, whose first prompt is taken. `PromptError` says what is
    wrong: a task that has no file of prompts has nothing for a decoder to read.
    """
    path = file_of(config)
    if asked is not None and (not os.path.isfile(path) or asked not in read(path)) and os.path.isfile(asked):
        return next(iter(read(asked).values()))
    if not os.path.isfile(path):
        raise PromptError(
            f"A decoder has no prompt for this task: {path} is not there. The prompts of a task are written in this file, "
            "which gives each of them a name, then its texts, `user` and `system`.")
    prompts = read(path)
    if asked is None:
        return next(iter(prompts.values()))
    if asked not in prompts:
        raise PromptError(f"`{asked}` is neither a prompt of {path}, which has `{'`, `'.join(prompts)}`, nor a file of prompts.")
    return prompts[asked]


def of_a_run(args):
    """The prompt that the arguments of a run name: the one of this name in the file that they give. `PromptError` when it is not there any more."""
    found = read(args.prompt_file)
    if args.prompt not in found:
        raise PromptError(f"`{args.prompt}` is not a prompt of {args.prompt_file} any more, which has `{'`, `'.join(found)}`.")
    return found[args.prompt]


def environment():
    """What reads the templates: a variable that an example does not have is an error, and a template changes nothing."""
    import jinja2
    import jinja2.sandbox

    return jinja2.sandbox.ImmutableSandboxedEnvironment(undefined=jinja2.StrictUndefined, trim_blocks=True, lstrip_blocks=True)


def compiled(prompt, key="user", otherwise=None):
    """A template of a prompt, which `rendered` fills: what it asks for an example, `user`, or how the answer of an example is written, `reference`.

    `otherwise` is the template of a prompt that does not have this one. `PromptError` when the template cannot be read.
    """
    import jinja2

    template = getattr(prompt, key)
    try:
        return environment().from_string(otherwise if template is None else template)
    except jinja2.TemplateError as error:
        line = f", line {error.lineno}" if getattr(error, "lineno", None) else ""
        raise PromptError(f"{prompt.file}, prompt `{prompt.name}`: `{key}` is not a template that Jinja reads{line}: {error}")


def values_of(task, example, labels):
    """What a template is given for an example: the columns that the task gives to read, and the names of its classes.

    The other columns of the example are not given: the one that has what the model should predict is among them.
    """
    return {**{column: example[column] for column in task.inputs}, "labels": list(labels or [])}


def rendered(prompt, template, values):
    """What a prompt asks for an example: its template with the values of the example. `PromptError` for a value that the example does not have."""
    import jinja2

    try:
        return template.render(**values).strip()
    except jinja2.TemplateError as error:
        raise PromptError(
            f"{prompt.file}, prompt `{prompt.name}`: {error}. The template is given `{'`, `'.join(values)}`: "
            "the columns that the task gives to read, and the names of its classes.")
