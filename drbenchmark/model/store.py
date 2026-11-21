"""The models that are fine-tuned: the ones of `models.txt`, their copies, and how a model is found.

A model is given by its name on the HuggingFace Hub, or by the path of its directory. `resolve`
is the one place that says what a model is and where it is read: the runs, the command that
predicts and the tools call it.

The copy of a model of the Hub is in `models/pretrained/<name>/`, under its name: its directories
are the organisation and the model, as on the Hub. It has a manifest, `model.json`.
"""

import dataclasses
import datetime
import json
import logging
import os
import sys

from .. import paths

HUB = "on a machine that has access to the HuggingFace Hub"
MANIFEST = "model.json"
# Where the first scripts read the copy of a model of the Hub, as their results have it: from the scripts of a recipe
EARLIER_COPIES = "../../../models/"


@dataclasses.dataclass(frozen=True)
class Model:
    """A model that is fine-tuned, as `resolve` finds it."""
    # What names it in the results and in the names of the runs: its name on the Hub, or the path of its directory
    name: str
    # What is given to `from_pretrained`: a directory, or the name on the Hub
    location: str
    # Its name on the HuggingFace Hub: None for a model that is only a directory
    hub_name: str = None


def models_to_evaluate():
    """Models of `models.txt`: one per line, but the empty lines and the comments (`#`)."""
    with open(paths.MODELS_FILE) as f_in:
        lines = [line.strip() for line in f_in]
    return [line for line in lines if line and not line.startswith('#')]


def local_copy(name):
    """Directory of the copy of a model of the HuggingFace Hub: `models/pretrained/<organisation>/<model>/`."""
    return os.path.join(paths.PRETRAINED_DIR, *name.strip("/").split("/"))


def manifest_of(directory):
    """What `download` wrote with the copy of a model: None for a directory that is not such a copy."""
    path = os.path.join(directory, MANIFEST)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def in_repository(path):
    """A path as it is written in the results: from the root of the repository when it is in it, whole otherwise.

    The results of a run do not depend on where the repository is.
    """
    path, root = os.path.abspath(path), os.path.abspath(paths.REPO_DIR)
    # The root is looked for among the parents of the path as it is written: the repository may be
    # reached through a link, and a directory of the repository may be a link to another disk
    parent, below = os.path.dirname(path), [os.path.basename(path)]
    while parent != os.path.dirname(parent):
        if parent == root or (os.path.isdir(parent) and os.path.isdir(root) and os.path.samefile(parent, root)):
            return "/".join(reversed(below))
        parent, below = os.path.dirname(parent), below + [os.path.basename(parent)]
    return path


def resolve(reference, offline=False):
    """The model that a reference names: a path that exists, or else a name of the HuggingFace Hub.

    - A directory, by its path from the current directory or from the root of the repository: the
      model is this directory. The copy of a model of the Hub is this model of the Hub.
    - A name of the Hub: its copy is read when there is one. Without a copy, the model is read
      from the Hub, or from where its copy should be when `offline` forbids the network:
      `missing` then says how to save it.
    """
    location = None
    if os.path.exists(reference):
        location = os.path.abspath(reference)
    elif not os.path.isabs(reference) and os.path.exists(os.path.join(paths.REPO_DIR, reference)):
        location = os.path.normpath(os.path.join(paths.REPO_DIR, reference))
    if location is not None:
        manifest = manifest_of(location)
        if manifest is not None and manifest.get("name"):
            return Model(manifest["name"], location, manifest["name"])
        return Model(in_repository(location), location, None)

    copy = local_copy(reference)
    if os.path.isdir(copy):
        # The copy says its name: on a disk that does not tell upper and lower case apart, it is found whatever the case that is typed
        name = (manifest_of(copy) or {}).get("name") or reference
        return Model(name, copy, name)
    if offline:
        return Model(reference, copy, reference)
    return Model(reference, reference, reference)


def missing(model, offline):
    """What is said of a model of the Hub whose copy is needed and is not there: None when the model can be read."""
    if model.hub_name is None or not offline or os.path.isdir(model.location):
        return None
    return (
        f"The model {model.hub_name} is not a directory, and its copy is not in {os.path.abspath(model.location)}, where it is read in offline mode.\n"
        f"Save it with `python -m drbenchmark.model.cli download {model.hub_name}`, {HUB}."
    )


def earlier_copy_name(name):
    """The name that the first scripts gave to the copy of a model of the Hub: in lower case, with `_` between the organisation and the model."""
    return name.lower().replace("/", "_")


def earlier_copy(written):
    """The name of the copy of a model in the results of the first scripts, `dr-bert_drbert-7gb` for `../../../models/dr-bert_drbert-7gb`: None for another path."""
    written = str(written).replace(os.sep, "/")
    return written[len(EARLIER_COPIES):].strip("/") if written.startswith(EARLIER_COPIES) else None


def name_in_results(hyperparameters):
    """The name of the model of a run, from the arguments that its results have.

    A run names its model, `model`: its name on the HuggingFace Hub, or the path of its
    directory. The first scripts did not: their runs have the name on the Hub of a model that
    was not a directory, `hub_model_name`, or only its copy, in offline mode. The name is then
    rebuilt from the directory of the copy, in lower case: `dr-bert/drbert-7gb`.
    """
    name = str(hyperparameters.get("model") or hyperparameters.get("hub_model_name") or hyperparameters["model_name"])
    copy = earlier_copy(name)
    return name if copy is None else "/".join(copy.split("_", 1))


def is_same(reference, names):
    """Whether a model that is given, by its name or by its path, is one of the names that a run has for its model."""
    names = {str(name) for name in names if name}
    if reference in names:
        return True
    resolved = resolve(reference)
    if {resolved.name, resolved.hub_name, in_repository(resolved.location) if os.path.isdir(resolved.location) else None} & names:
        return True
    # A run of the first scripts, which only has the copy of its model
    return earlier_copy_name(reference) in {earlier_copy(name) for name in names}


def save_locally(model_name):
    """Download a model and its tokenizer from the HuggingFace Hub, and save them where they are read without the network."""
    from transformers import AutoTokenizer, AutoModel

    logging.info(f">> Downloading {model_name}")
    local_path = local_copy(model_name)

    model = AutoModel.from_pretrained(model_name)
    model.save_pretrained(local_path)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.save_pretrained(local_path)
    with open(os.path.join(local_path, MANIFEST), "w", encoding="utf-8") as f:
        # The revision of the Hub that was downloaded, when the library says it
        revision = getattr(getattr(model, "config", None), "_commit_hash", None)
        json.dump({"name": model_name, "revision": revision, "saved": datetime.date.today().isoformat()}, f, ensure_ascii=False, indent=4)
        f.write("\n")
    return local_path


def local_model(name, offline):
    """What a tool gives to `from_pretrained` to load a model: it stops when `--offline` forbids the network and the copy is not there."""
    model = resolve(name, offline)
    message = missing(model, offline)
    if message is not None:
        sys.exit(message.replace("in offline mode", "with --offline") + " Or do not give --offline.")
    return model.location
