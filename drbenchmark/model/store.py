"""The models that are fine-tuned: the ones of `models.yaml`, their copies, and how a model is found.

A model is given by its short name of `models.yaml`, by its name on the HuggingFace Hub, or by
the path of its directory. `resolve` is the one place that says what a model is and where it is
read: the runs, the command that predicts and the tools call it.

The copy of a model of the Hub is in `models/pretrained/<name>/`, under its name: its directories
are the organisation and the model, as on the Hub. It is made of the files that the repository
of the model has at one commit, as they are: the weights with every head of the model, and the
files of the tokenizer. Its manifest, `model.json`, says which commit it is and lists its files,
with their sizes and their digests.

This module does not load the libraries that train: the script of a task reads it first.
"""

import dataclasses
import datetime
import fnmatch
import hashlib
import json
import logging
import os
import shutil
import sys
import time
import uuid

from .. import paths

HUB = "on a machine that has access to the HuggingFace Hub"
MANIFEST = "model.json"
# The version of what `save_locally` writes: the manifest of a copy that an earlier version saved has none
FORMAT = 1
# What the name of a directory begins with while a copy is written in it, and while the copy that it replaces is removed
BEING_SAVED = ".saving-"
BEING_REPLACED = ".replaced-"
# Seconds that the HuggingFace Hub has to say which files a model is made of
HUB_TIMEOUT = 60

# The files of the repository of a model that its copy does not have: the ones that no load of PyTorch reads.
# Patterns on the path of a file in its repository, where `*` also stands for the `/` of directories. Anything
# else is copied: which files a tokenizer reads depends on its class, and it seldom says that one is missing.
NOT_COPIED = (
    # The weights of other libraries, and the exports of the model
    "tf_model.h5", "flax_model.msgpack", "rust_model.ot", "*.onnx", "onnx/*", "openvino/*", "openvino_model.*", "coreml/*",
    "*.mlmodel", "*.tflite", "*.ckpt*", "*.gguf", "*.neuron",
    # What a training left next to the model: its states and its checkpoints, which are pickles that no load reads, and its logs
    "*.pt", "*.pth", "training_args.bin", "trainer_state.json", "*tfevents*", "checkpoint-*/*",
    # Code that recent versions of `transformers` run from a directory without asking, and from the Hub only when it is asked
    "custom_generate/*",
    # The files and the directories whose names begin with a dot, as the `.gitattributes` that every repository has:
    # a copy that is carried with `cp -r <copy>/* <there>/` loses the ones of its root, and would not be whole any more
    ".*", "*/.*",
)
# The weights that `from_pretrained` reads: the first of these files that a model has
SAFETENSORS = ("model.safetensors", "model.safetensors.index.json")
WEIGHTS = SAFETENSORS + ("pytorch_model.bin", "pytorch_model.bin.index.json")
# The other weights of PyTorch, which are not read when the model has safetensors ones
NOT_READ_WITH_SAFETENSORS = ("pytorch_model*.bin", "pytorch_model.bin.index.json")

# What a directory is as the copy of a model: see `state_of`
WHOLE, DAMAGED, EARLIER, BY_HAND = "whole", "damaged", "earlier", "by hand"
# What `verify` finds of a copy whose files have the sizes of its manifest: another content, or a file that was added.
# `state_of`, which does not read the files, takes it for a copy that is whole
CHANGED = "changed"
# What is wrong with a copy whose manifest was cut, or does not describe its files as `download` writes them
UNREADABLE = f"its manifest, {MANIFEST}, cannot be read"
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


class ModelsFileError(ValueError):
    """`models.yaml` cannot be read: the message says what it should have."""


class CopyError(Exception):
    """A model of the HuggingFace Hub cannot be saved: the message says why, and what to do."""


# The architectures of the models: an encoder, as BERT and the models that were built after it, or a decoder, which
# generates a text. The architecture of a model says what a run can do with it
ENCODER, DECODER = "encoder", "decoder"
# The parts of `models.yaml`, and the architecture of the models of each of them
PARTS = {"encoders": ENCODER, "decoders": DECODER}


def models_by_architecture():
    """The models of `models.yaml`, by architecture: {architecture: {short name: name on the HuggingFace Hub, or path of a directory}}.

    The file has a part for the encoders and a part for the decoders, `encoders:` and `decoders:`, each with
    one line for each of its models. A file without parts, as the ones that were written before, lists
    encoders. `FileNotFoundError` when the file is not there.
    """
    # Imported where it is used: a command starts without the libraries, and says the one that is not installed (see `dependencies`)
    import yaml

    with open(paths.MODELS_FILE, encoding="utf-8") as f:
        try:
            written = yaml.safe_load(f)
        except yaml.YAMLError as error:
            raise ModelsFileError(f"{paths.MODELS_FILE} is not a YAML file: {error}")

    def lines(part):
        """Whether a part of the file has one line for each model: a short name, then the model."""
        return isinstance(part, dict) and all(isinstance(short, str) and isinstance(model, str) and model.strip() for short, model in part.items())

    if written is None:
        parts = {}
    elif lines(written):
        # A file without parts: every model is an encoder
        parts = {"encoders": written}
    elif isinstance(written, dict) and set(written) <= set(PARTS) and all(part is None or lines(part) for part in written.values()):
        parts = {name: part or {} for name, part in written.items()}
    else:
        raise ModelsFileError(
            f"{paths.MODELS_FILE}: each line has a short name, then a model: `DrBERT-FS: Dr-BERT/DrBERT-7GB`, "
            f"in the part of the architecture of the model, `{'`, `'.join(f'{name}:' for name in PARTS)}`")
    # In the order of the file, then the architecture that it has no part for
    models = {PARTS[name]: {short.strip(): model.strip() for short, model in part.items()} for name, part in parts.items()}
    models.update({architecture: {} for architecture in PARTS.values() if architecture not in models})
    # A short name stands for one model, whatever its case, and a model has one architecture
    seen = {}
    for architecture, of_the_part in models.items():
        for short, model in of_the_part.items():
            for name, what in ((short.lower(), "the short name of two models"), (model.lower(), "a model of two architectures")):
                if seen.setdefault((name, what), architecture) != architecture:
                    raise ModelsFileError(f"{paths.MODELS_FILE}: {short if what.startswith('the') else model} is {what}, in `encoders:` and in `decoders:`")
    return models


def models_file():
    """The models of `models.yaml`, in its order: {short name: name on the HuggingFace Hub, or path of a directory}.

    The encoders and the decoders, whatever their part of the file: see `models_by_architecture`.
    `FileNotFoundError` when the file is not there.
    """
    return {short: model for models in models_by_architecture().values() for short, model in models.items()}


def architecture_in_the_file(model):
    """The architecture that `models.yaml` gives to a model, the one of its part: None for a model that the file does not have.

    The model is given by its name or by its short name, whatever their case. Without the file, no model has one.
    """
    try:
        models = models_by_architecture()
    except FileNotFoundError:
        return None
    name = str(model).lower()
    for architecture, of_the_part in models.items():
        if any(name in (short.lower(), written.lower()) for short, written in of_the_part.items()):
            return architecture
    return None


def architecture_of(model):
    """The architecture of a model: the one of its part of `models.yaml`, and an encoder for a model that the file does not have."""
    return architecture_in_the_file(model) or ENCODER


def models_to_evaluate():
    """The models of `models.yaml`, in its order: their names on the HuggingFace Hub, or the paths of their directories."""
    return list(models_file().values())


def as_in_the_file(name):
    """The name of a model as `models.yaml` writes it, when the file has this name in another case: the name itself otherwise.

    The HuggingFace Hub answers for a name whatever its case: `dr-bert/drbert-7gb` is the model
    that the file names `Dr-BERT/DrBERT-7GB`. Under the name that is typed, it would be a second
    model, with a copy and runs of its own.
    """
    try:
        names = list(models_file().values())
    except (FileNotFoundError, ModelsFileError):
        # A file that is not there, or that cannot be read, names no model: what needs the file says what is wrong with it
        return name
    if name in names:
        return name
    # The first one of the file, when it has a model twice
    return next((model for model in names if model.lower() == name.lower()), name)


def model_of_short_name(reference):
    """The model of `models.yaml` that a reference names, whatever its case: by its short name, or by its own name.

    Anything else is what it is, and so is a path that exists: a directory is the one that its path says.
    """
    try:
        models = models_file()
    except FileNotFoundError:
        return reference
    named = {short.lower(): model for short, model in models.items()}.get(reference.lower())
    if named is not None:
        return named
    if os.path.exists(reference) or (not os.path.isabs(reference) and os.path.exists(os.path.join(paths.REPO_DIR, reference))):
        return reference
    return as_in_the_file(reference)


def short_names():
    """The short names of the models of `models.yaml`: {model: short name}. Nothing when the file is not there, or cannot be read."""
    try:
        return {model: short for short, model in reversed(models_file().items())}
    except (FileNotFoundError, ModelsFileError):
        return {}


def short_name(model):
    """The name of a model in the tables and the figures: its short name of `models.yaml`, or else its own name.

    The model is the one of the file, or its short name in another case.
    """
    return short_names().get(model_of_short_name(model) if short_names() else model, model)


def local_copy(name):
    """Directory of the copy of a model of the HuggingFace Hub: `models/pretrained/<organisation>/<model>/`."""
    return os.path.join(paths.PRETRAINED_DIR, *name.strip("/").split("/"))


def place_of(copy):
    """Where the copy of a model is written: where its directory leads, when it is a link to another disk."""
    return os.path.realpath(copy) if os.path.islink(copy) else copy


def saved_copies():
    """The copies of models that are saved in `models/pretrained/`: [(name of the model, directory, manifest)].

    A copy is a directory that has a model: the one of a model of an organisation is in the
    directory of the organisation. Its manifest is None when `download` did not write one.
    """
    found = []

    def look_in(directory, names):
        for entry in sorted(os.listdir(directory)) if os.path.isdir(directory) else []:
            path = os.path.join(directory, entry)
            if entry.startswith(".") or not os.path.isdir(path):
                continue
            if is_copy(path):
                manifest = manifest_of(path)
                # As the file names the model, when the copy was saved under its name in another case
                found.append((as_in_the_file((manifest or {}).get("name") or "/".join(names + [entry])), path, manifest))
            elif not names:
                look_in(path, [entry])

    look_in(paths.PRETRAINED_DIR, [])
    return found


def manifest_of(directory):
    """What `download` wrote with the copy of a model: None for a directory that is not such a copy.

    A manifest that cannot be read is an empty one: the copy is a damaged one.
    """
    path = os.path.join(directory, MANIFEST)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, ValueError):
        return {}
    return manifest if isinstance(manifest, dict) else {}


def lists_its_files(files):
    """Whether the files of a manifest are described as `download` describes them: each one with its size."""
    return all(isinstance(described, dict) and isinstance(described.get("size"), int) for described in files.values())


def is_copy(directory):
    """Whether a directory is the copy of a model: it has a manifest, or a model that was put there by hand.

    Neither an empty directory, nor the one of an organisation, nor what an interrupted download left.
    """
    return os.path.isfile(os.path.join(directory, MANIFEST)) or os.path.isfile(os.path.join(directory, "config.json"))


def is_filled(directory):
    """Whether the place of a copy has files that are not a model: what somebody put there, or what a copy by hand that was interrupted left.

    Not the directory of an organisation, which has copies, nor what a file browser leaves in a directory that it showed.
    """
    if not os.path.isdir(directory) or is_copy(directory):
        return False
    try:
        entries = [entry for entry in os.listdir(directory) if not entry.startswith(".")]
    except OSError:
        # A directory that this user cannot list, as the copy that somebody else saved for themselves: what saves the model says why it cannot
        return False
    return bool(entries) and not any(is_copy(os.path.join(directory, entry)) for entry in entries)


def state_of(directory):
    """What a directory is as the copy of a model, and what is wrong with it: (state, problem).

    - None: not a copy.
    - `BY_HAND`: a model that `download` did not save: it has no manifest, and nothing says what it is.
    - `EARLIER`: a copy that an earlier version saved. Its manifest does not list its files: it may be
      what `AutoModel` loads and saves again, and not the files of the HuggingFace Hub.
    - `WHOLE`: the files that its manifest lists are there, with their sizes.
    - `DAMAGED`: one of them is missing or has another size, or the manifest cannot be read. The problem says which.

    The content of the files is not read: `verify` compares it with the digests of the manifest.
    """
    if not is_copy(directory):
        return None, None
    manifest = manifest_of(directory)
    if manifest is None:
        return BY_HAND, None
    if not manifest:
        return DAMAGED, UNREADABLE
    files = manifest.get("files")
    if not isinstance(files, dict):
        return EARLIER, None
    if not lists_its_files(files):
        return DAMAGED, UNREADABLE
    for name, described in files.items():
        path = os.path.join(directory, *name.split("/"))
        if not os.path.isfile(path):
            return DAMAGED, f"{name} is missing"
        if os.path.getsize(path) != described.get("size"):
            return DAMAGED, f"{name} has {os.path.getsize(path)} bytes instead of {described.get('size')}"
    return WHOLE, None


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
    """The model that a reference names: a short name, a path that exists, or else a name of the HuggingFace Hub.

    - A short name of `models.yaml`, whatever its case: the model that the file gives for it.
    - A directory, by its path from the current directory or from the root of the repository: the
      model is this directory. The copy of a model of the Hub is this model of the Hub.
    - A name of the Hub: its copy is read when there is one. Without a copy, the model is read
      from the Hub, or from where its copy should be when `offline` forbids the network:
      `missing` then says how to save it.
    """
    reference = model_of_short_name(reference)
    location = None
    if os.path.exists(reference):
        location = os.path.abspath(reference)
    elif not os.path.isabs(reference) and os.path.exists(os.path.join(paths.REPO_DIR, reference)):
        location = os.path.normpath(os.path.join(paths.REPO_DIR, reference))
    if location is not None:
        manifest = manifest_of(location)
        if manifest is not None and manifest.get("name"):
            name = as_in_the_file(manifest["name"])
            return Model(name, location, name)
        if manifest == {}:
            # A copy whose manifest cannot be read any more: its place among the copies still says which model it is
            for name, directory, _ in saved_copies():
                if os.path.samefile(directory, location):
                    return Model(name, location, name)
        return Model(in_repository(location), location, None)

    copy = local_copy(reference)
    if is_copy(copy):
        # The copy says its name: on a disk that does not tell upper and lower case apart, it is found whatever the case that is typed.
        # A copy that was saved under the name of a model of the file in another case is the copy of this model
        name = as_in_the_file((manifest_of(copy) or {}).get("name") or reference)
        return Model(name, copy, name)
    if offline:
        return Model(reference, copy, reference)
    return Model(reference, reference, reference)


def missing(model, offline):
    """What is said of a model of the Hub whose copy is needed and is not there: None when the model can be read."""
    if model.hub_name is None or not offline or is_copy(model.location):
        return None
    command = f"`python -m drbenchmark.model.cli download {model.hub_name}"
    if os.path.isfile(model.location):
        # `download` does not replace a file without being asked either
        return (
            f"The model {model.hub_name} is not a directory, and its copy is not in {os.path.abspath(model.location)}, where it is read in offline mode: "
            f"a file is there, not the copy of a model.\n"
            f"{command} --force` replaces it by the copy of the model, {HUB}."
        )
    if is_filled(model.location):
        # `download` does not replace what somebody put there without being asked
        return (
            f"The model {model.hub_name} is not a directory, and its copy is not in {os.path.abspath(model.location)}, where it is read in offline mode: "
            f"this directory has neither config.json nor {MANIFEST}.\n"
            f"{command} --force` replaces this directory, and what it has, by the copy of the model, {HUB}."
        )
    return (
        f"The model {model.hub_name} is not a directory, and its copy is not in {os.path.abspath(model.location)}, where it is read in offline mode.\n"
        f"Save it with {command}`, {HUB}."
    )


def is_elsewhere(model):
    """Whether a model of the Hub is read in another directory than the one of its copy: a copy that was given by its path."""
    copy = local_copy(model.name)
    # The same directory, however it is written: through a link, or in another case on a disk that does not tell them apart
    return os.path.isdir(model.location) and not (os.path.isdir(copy) and os.path.samefile(model.location, copy))


def how_to_save_again(model, state):
    """What saves the copy of a model again, for a copy that is `DAMAGED`, `CHANGED` or `EARLIER`.

    `download` only writes the copy of a model in its place, under its name: it does not change a
    copy that is in another directory, and was given by its path. Nor does it replace the copy
    that the model already has in its place, unless `--force` is given.
    """
    command = f"`python -m drbenchmark.model.cli download {model.name}"
    # A copy that lost a file, or whose files changed, is saved as the commit that it was: the runs of the model read the same files before and after
    revision = (manifest_of(model.location) or {}).get("revision") if state in (DAMAGED, CHANGED) else None
    # A manifest that somebody wrote may have anything there: only a text names a commit
    commit = f" --revision {revision}" if isinstance(revision, str) and revision else ""
    if is_elsewhere(model):
        place = local_copy(model.name)
        where = f"`download` saves the copy of {model.name} in {os.path.abspath(place)}, not in this directory: carry the copy again from where it was saved, or "
        kept, there = state_of(place)[0], (manifest_of(place) or {}).get("revision")
        if commit and kept in (WHOLE, BY_HAND, EARLIER) and (kept, there) != (WHOLE, revision):
            # The model already has a copy in its place, which is not this commit: a model that is saved is not downloaded again
            # without `--force`, whatever `--revision` asks for. The command would save nothing, and the name would give that copy
            other = f"Its copy there is another commit, {there}" if kept == WHOLE and isinstance(there, str) and there else "Nothing says that its copy there has the same files"
            return f"{where}give the model by its name. {other}: {command}{commit} --force` replaces it by the commit of this copy, {HUB}"
        return f"{where}save one with {command}{commit}`, {HUB}, and give the model by its name"
    if state == CHANGED:
        # Its files have their sizes: `download` takes it for a copy that is whole, and only replaces it when it is asked, by the commit that is given
        return f"{command} --force{commit}` saves it again, {HUB}"
    # A damaged copy is saved again as the commit that it was. Another one is only replaced when it is asked, by the last commit
    return f"{command}{'' if state == DAMAGED else ' --force'}` saves it again, {HUB}"


def damaged(model):
    """What is said of the copy of a model that does not have the files of its manifest any more: None for any other model."""
    if model.hub_name is None:
        if os.path.isdir(model.location) and manifest_of(model.location) == {}:
            # A copy that is somewhere else, given by its path: read as a directory, its runs would be the ones of another model.
            # A model of one's own that has a file of this name is not told from it: the sentence says what to do for both
            return (
                f"{os.path.abspath(model.location)} has a file {MANIFEST} that cannot be read: it is taken for the manifest of the copy of a model, "
                f"and nothing says which model it is.\n"
                f"If this directory is the copy of a model, carry it again from where it was saved, or save one with `python -m drbenchmark.model.cli download <model>`, "
                f"{HUB}, and give the model by its name. If it is a model of your own, give this file another name."
            )
        return None
    state, problem = state_of(model.location)
    if state != DAMAGED:
        return None
    return f"The copy of {model.hub_name} in {os.path.abspath(model.location)} is damaged: {problem}.\n{how_to_save_again(model, DAMAGED)}."


def earlier(model):
    """What is said of the copy of a model that an earlier version saved: None for any other model."""
    if model.hub_name is None or state_of(model.location)[0] != EARLIER:
        return None
    return (
        f"The copy of {model.hub_name} in {os.path.abspath(model.location)} was saved by an earlier version of the toolkit: "
        f"it may not be the files that the HuggingFace Hub has for this model (see docs/model.md). {how_to_save_again(model, EARLIER)}."
    )


def too_recent(model):
    """What to say of a model that the libraries which are installed are too old to load: None for any other model.

    - Its architecture, `model_type` in its config.json, is one that `transformers` knows from the
      version that added it: ModernBERT since 4.48. A model whose repository has the code of its
      own classes (`auto_map`) is not looked at: this code says what it is.
    - The file of its tokenizer, tokenizer.json, is written as the library `tokenizers` writes it
      since a later version than the one that is installed.

    The library then fails on the tokenizer of the model, or on its configuration, with an error
    that says neither. Only a directory is looked at: the copy of a model, or a model of one's own.
    """
    try:
        with open(os.path.join(model.location, "config.json"), encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, ValueError):
        # A model that is read from the Hub, or a directory whose configuration cannot be read: the library says what is wrong
        return None
    if not isinstance(config, dict):
        return None
    install = "`pip install -U -r requirements.txt` installs the last versions that the benchmark allows."
    # The libraries are only loaded here: this module is read by commands that do not need them
    import tokenizers
    import transformers
    from packaging.version import InvalidVersion, parse as parse_version
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    # The version that wrote the files of the model is said when it is a later one than the one that is installed
    written = config.get("transformers_version")
    try:
        later = isinstance(written, str) and parse_version(written) > parse_version(transformers.__version__)
    except InvalidVersion:
        later = False
    written = f": its files were written by transformers {written}" if later else ""
    kind = config.get("model_type")
    if isinstance(kind, str) and not config.get("auto_map") and kind not in CONFIG_MAPPING_NAMES:
        return (f"The model {model.name} is a `{kind}` model, an architecture that the version of transformers which is installed, "
                f"{transformers.__version__}, does not know{written}.\n{install}")
    tokenizer = os.path.join(model.location, "tokenizer.json")
    if os.path.isfile(tokenizer):
        try:
            tokenizers.Tokenizer.from_file(tokenizer)
        except Exception as error:
            # What the library says of a file that has what it does not know. A file that was cut is another error, which the load gives
            if "did not match any variant" in str(error):
                return (f"The tokenizer of the model {model.name} cannot be read by the version of tokenizers which is installed, "
                        f"{tokenizers.__version__}{written}.\n{install}")
    return None


# What names, in `config.yaml`, the models whose own code may be executed
TRUSTED_CODE = "trust_remote_code"


def trusted_code():
    """The models whose own code may be executed: the ones that `config.yaml` names in `trust_remote_code`.

    A model as EuroBERT, before transformers 5, is not made of classes of the library: its
    repository has the code of its classes, and loading the model executes this code. Nothing
    is executed for a model that is not named there.
    """
    # Imported where it is used: a command starts without the libraries, and says the one that is not installed (see `dependencies`)
    import yaml

    try:
        with open(paths.CONFIG_FILE, encoding="utf-8") as f:
            values = yaml.safe_load(f)
    except (OSError, yaml.YAMLError):
        return []
    listed = values.get(TRUSTED_CODE) if isinstance(values, dict) else None
    if isinstance(listed, str):
        listed = [listed]
    return [name for name in listed if isinstance(name, str)] if isinstance(listed, list) else []


def is_trusted(model):
    """Whether `config.yaml` names a model among the ones whose own code may be executed: by its name, whatever its case for a model of `models.yaml`."""
    listed = {as_in_the_file(name) for name in trusted_code()}
    return bool({model.name, model.hub_name} & listed)


def own_code(directory):
    """The code that the configuration of a model names for its classes, `auto_map` in its config.json: [] for a model that has the classes of the library.

    `modeling_eurobert.EuroBertModel` is the class `EuroBertModel` of modeling_eurobert.py, a file
    of the directory: the file is named. `<repository>--<module>.<class>` is code of another
    repository, which the library would download: it is named as it is written.
    """
    try:
        with open(os.path.join(directory, "config.json"), encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, ValueError, TypeError):
        return []
    references = config.get("auto_map") if isinstance(config, dict) else None
    if not isinstance(references, dict):
        return []
    code = set()
    for reference in references.values():
        for written in reference if isinstance(reference, (list, tuple)) else [reference]:
            if isinstance(written, str) and written:
                code.add(written if "--" in written else written.split(".")[0] + ".py")
    return sorted(code)


def untrusted_code(model):
    """What is said of a model whose own code is not executed: None for a model without such code, and for one whose code may be executed.

    The code of a model is executed when `config.yaml` names the model, and only from a
    directory: its copy, whose files of code are the ones that were saved, or a directory of
    one's own. It is never code that the library would download when the model is loaded.
    """
    directory = model.location if os.path.isdir(model.location) else None
    code = own_code(directory) if directory is not None else []
    name = model.hub_name or model.name
    if not code:
        if directory is None and model.hub_name is not None and is_trusted(model):
            # Named in the file, and read from the Hub: the code that would be executed is the one that the repository has that day
            return (f"{paths.CONFIG_FILE} names {name} among the models whose own code may be executed (`{TRUSTED_CODE}`): this code is only executed "
                    f"from the copy of the model, which is saved at one commit.\n`python -m drbenchmark.model.cli download {name}` saves it, {HUB}.")
        return None
    directory = os.path.abspath(directory)
    elsewhere = [written for written in code if "--" in written]
    if elsewhere:
        return (f"The model {name} names code of another repository for its classes ({', '.join(elsewhere)}, in {os.path.join(directory, 'config.json')}): "
                "the library would download this code to execute it, which a run does not do.")
    if not is_trusted(model):
        return (
            f"The model {name} has the code of its own classes, {' and '.join(code)} in {directory}: they are not classes of transformers, "
            f"and loading the model executes this code.\nThe code of a model is only executed when {paths.CONFIG_FILE} names the model. "
            f"Read these files, then add the model there:\n\n{TRUSTED_CODE}:\n  - {name}"
        )
    # The copy of a model has the digests of its files: the code that is executed is the one that was saved, which could be read
    files = (manifest_of(directory) or {}).get("files")
    if model.hub_name is not None and isinstance(files, dict) and lists_its_files(files):
        changed = []
        for root, _, names in os.walk(directory):
            for file in sorted(names):
                if not file.endswith(".py"):
                    continue
                path = os.path.join(root, file)
                relative = os.path.relpath(path, directory).replace(os.sep, "/")
                if relative not in files:
                    changed.append(f"{relative} was added")
                elif digests_of(path)[1] != files[relative].get("sha256"):
                    changed.append(f"{relative} changed")
        if changed:
            return (f"The code of the copy of {name} in {directory} is not the one that was saved: {', '.join(sorted(changed))}. "
                    f"A run does not execute it.\n{how_to_save_again(model, CHANGED)}.")
    return None


def code_options(model):
    """What `from_pretrained` is given about the code of a model: whether it may execute the one that the model has.

    It is always said, so that the library never asks the question, which would stop a run until
    somebody answers: true for a model whose code may be executed, see `untrusted_code`, and
    false for every other model, whose classes are the ones of the library.
    """
    directory = model.location if os.path.isdir(model.location) else None
    return {TRUSTED_CODE: bool(directory is not None and own_code(directory) and untrusted_code(model) is None)}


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

    A name that `models.yaml` writes in another case is read as the file writes it: such a run,
    of the first scripts or of a model that was typed in another case, is a run of the model of
    the file. See `as_in_the_file`.
    """
    name = str(hyperparameters.get("model") or hyperparameters.get("hub_model_name") or hyperparameters["model_name"])
    copy = earlier_copy(name)
    return as_in_the_file(name if copy is None else "/".join(copy.split("_", 1)))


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


def digests_of(path):
    """The size of a file, the SHA-256 of its content, and the identifier that Git gives to this content."""
    size = os.path.getsize(path)
    sha256, git = hashlib.sha256(), hashlib.sha1(b"blob %d\0" % size)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha256.update(block)
            git.update(block)
    return size, sha256.hexdigest(), git.hexdigest()


def selection(names):
    """The files of the repository of a model that its copy has, and the ones that it leaves out: (copied, not copied).

    `names` are the paths of the files in the repository. The weights of PyTorch that are not
    safetensors ones are only left out when the model has safetensors ones, which
    `from_pretrained` then reads: this is said by these files at the root of the repository, as
    `from_pretrained` looks for them.
    """
    patterns = NOT_COPIED + (NOT_READ_WITH_SAFETENSORS if any(name in names for name in SAFETENSORS) else ())
    # A file of the repository that has the name of the manifest would be taken for it. In any case: on a disk that
    # does not tell upper and lower case apart, the manifest would be written in a `Model.json`
    not_copied = sorted(name for name in names if name.lower() == MANIFEST or any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns))
    return sorted(set(names) - set(not_copied)), not_copied


def some_of(names, shown=5):
    """Names for a reader: the first ones and how many more there are, when there are many. A manifest has all of them."""
    names = list(names)
    return names if len(names) <= shown + 1 else names[:shown] + [f"and {len(names) - shown} more"]


def check_selection(model_name, commit, copied, not_copied):
    """Stop before anything is downloaded when what would be copied is not a model that `from_pretrained` loads."""
    # Every file of the repository, the ones that are not copied too: a repository of the Hub has no such name. A `\\` is only
    # refused in the name of a file that is copied: Git allows it, and the logs that a training sent from Windows have some
    for name in sorted([*copied, *not_copied]):
        if os.path.isabs(name) or ".." in name.split("/") or ("\\" in name and name in copied) or not name.strip("/"):
            raise CopyError(f"{model_name} has a file whose name is not one of a file of a repository, {name!r}: nothing was saved.")
    if "config.json" not in copied:
        raise CopyError(f"{model_name} has no config.json at the commit {commit}: it is not a model that `transformers` loads. Nothing was saved.")
    if not any(name in copied for name in WEIGHTS):
        others = some_of(name for name in not_copied if name.lower() != MANIFEST)
        raise CopyError(
            f"{model_name} has no weights that PyTorch loads at the commit {commit}, neither model.safetensors nor pytorch_model.bin"
            + (f": only {', '.join(others)}" if others else "") + ". Nothing was saved.")


def difference(size, sha256, git, described):
    """How a file differs from the one that the HuggingFace Hub describes: None when it is the same, as far as the Hub says."""
    expected = getattr(described, "size", None)
    if expected is not None and size != expected:
        return f"it has {size} bytes instead of {expected}"
    lfs = getattr(described, "lfs", None)
    if lfs:
        # A file of Git LFS, as the weights are: the Hub gives the SHA-256 of its content
        if lfs["sha256"] != sha256:
            return f"its SHA-256 is {sha256} instead of {lfs['sha256']}"
    elif getattr(described, "blob_id", None) and described.blob_id != git:
        return f"Git names its content {git} instead of {described.blob_id}"
    return None


def fetch(model_name, commit, name, described, target):
    """Copy a file of a model, from the cache of the Hub, where it is downloaded when it is not there: its size and its SHA-256.

    The copy is compared with what the Hub says of the file. A file of the cache that is not the
    one of the Hub, cut or damaged, is removed from the cache and downloaded once more.
    """
    import huggingface_hub

    os.makedirs(os.path.dirname(target), exist_ok=True)
    for again in (False, True):
        source = huggingface_hub.hf_hub_download(model_name, name, revision=commit, force_download=again)
        # The content, not the link of the cache nor its rights
        shutil.copyfile(source, target)
        size, sha256, git = digests_of(target)
        problem = difference(size, sha256, git, described)
        if problem is None:
            return {"size": size, "sha256": sha256}
        if not again:
            logging.warning(f">> {name} is not the file of {model_name} at the commit {commit}: {problem}. It is downloaded again")
            # The file of the cache and the link to it: the versions of the library before 0.23 give a file that
            # they have for a commit again, even when they are asked to download it
            for path in (os.path.realpath(source), source):
                if os.path.lexists(path):
                    os.remove(path)
    raise CopyError(f"{name} of {model_name} was downloaded twice, and is not the file that the HuggingFace Hub describes at the commit {commit}: {problem}. Nothing was saved.")


def remove_entry(path):
    """Remove a directory with what it has, or what is there instead of one: a link is removed, not what it leads to."""
    if os.path.islink(path) or not os.path.isdir(path):
        try:
            os.unlink(path)
        except OSError:
            pass
    else:
        shutil.rmtree(path, ignore_errors=True)


def remove_leftovers(copy):
    """Remove what downloads of a model that were interrupted left next to its copy: the directories of an hour ago or more.

    A download that is killed cannot remove them. A more recent one may be a download that is running.
    """
    parent, name = os.path.split(copy)
    try:
        entries = os.listdir(parent)
    except OSError:
        # A directory that is not there, or that this user cannot list, as the one of somebody else: nothing is removed from it
        entries = []
    for entry in entries:
        path = os.path.join(parent, entry)
        if not entry.startswith((f"{BEING_SAVED}{name}.", f"{BEING_REPLACED}{name}.")):
            continue
        try:
            # The entry itself: a link may lead nowhere, and another download may have removed it since it was listed
            age = time.time() - os.lstat(path).st_mtime
        except OSError:
            continue
        if age > 3600:
            remove_entry(path)


def install(temporary, copy):
    """Put a copy that is whole in its place. The copy that was there is replaced at once, and stays when the new one cannot take its place."""
    aside = os.path.join(os.path.dirname(copy), f"{BEING_REPLACED}{os.path.basename(copy)}.{uuid.uuid4().hex}")
    try:
        os.rename(copy, aside)
    except FileNotFoundError:
        aside = None
    try:
        os.rename(temporary, copy)
    except OSError:
        if aside is not None:
            os.rename(aside, copy)
        raise
    if aside is not None:
        remove_entry(aside)


def refusal(model_name, revision, error):
    """A sentence for what stopped the download of a model: what the HuggingFace Hub answered, the network, or the disk."""
    from huggingface_hub.utils import (
        GatedRepoError, HFValidationError, HfHubHTTPError, LocalEntryNotFoundError, OfflineModeIsEnabled, RepositoryNotFoundError, RevisionNotFoundError)

    address = f"https://huggingface.co/{model_name}"
    if isinstance(error, HFValidationError):
        return f"{model_name} is neither a directory of this machine, nor the name of a model of the HuggingFace Hub, `<organisation>/<model>`."
    if isinstance(error, OfflineModeIsEnabled):
        return f"{model_name} was not downloaded: HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE forbids the network in this shell. Unset it, {HUB}."
    if isinstance(error, GatedRepoError):
        return f"{model_name} is a model whose access is asked for: ask for it on {address}, then log in with `huggingface-cli login`."
    if isinstance(error, RepositoryNotFoundError):
        return f"{model_name} is not a model of the HuggingFace Hub, or it is a private one: check its name on {address}, or log in with `huggingface-cli login`."
    if isinstance(error, RevisionNotFoundError):
        return f"{model_name} has no revision {revision or 'main'}: a revision is a branch, a tag or a whole commit of {address}."
    if isinstance(error, HfHubHTTPError) and getattr(getattr(error, "response", None), "status_code", None) == 401:
        return f"{model_name} was not downloaded: the HuggingFace Hub refuses the token of this machine. Log in again with `huggingface-cli login`, or unset HF_TOKEN."
    try:
        from requests.exceptions import RequestException as OfTheNetwork
    except ImportError:
        OfTheNetwork = HfHubHTTPError
    # What the network, the Hub or the disk said. An answer of the Hub says more than its cause, which is its status alone.
    # Another error may only say that the files were not found, or not downloaded again: its cause is what stopped it
    cause = error
    if error.__cause__ is not None and (isinstance(error, LocalEntryNotFoundError) or not isinstance(error, HfHubHTTPError)):
        cause = error.__cause__
    # On one line, without the full stop that the sentence adds
    said = " ".join(str(cause).split()).rstrip(".") or type(cause).__name__
    if isinstance(error, (OfTheNetwork, HfHubHTTPError, ConnectionError, TimeoutError)) or isinstance(cause, (OfTheNetwork, HfHubHTTPError, ConnectionError, TimeoutError)):
        return f"{model_name} was not downloaded from the HuggingFace Hub: {said}. A model is downloaded {HUB}."
    return f"{model_name} was not saved: {said}."


def lacks_the_revision(error):
    """Whether a model was not saved because its repository does not have the revision that was asked for: `error` is the `CopyError` of `save_locally`."""
    from huggingface_hub.utils import RevisionNotFoundError

    return isinstance(error.__cause__, RevisionNotFoundError)


def save_locally(model_name, revision=None):
    """Save a model of the HuggingFace Hub where it is read without the network: the directory of its copy.

    The copy is what the repository of the model has at one commit, file for file: the weights with
    every head of the model, and the files of the tokenizer as they are. `revision` is a branch, a
    tag or a commit: the last commit of the main branch without it. The files that no load of
    PyTorch reads are left out: see `NOT_COPIED`.

    The files are downloaded in the cache of the Hub, which keeps the ones that it has when a
    download is interrupted, then copied. Each of them is compared with what the Hub says of it,
    and the copy takes its place at once, with its manifest: the copy that was there stays until
    then, and a copy that is there is whole. A copy that is a link, to another disk, is saved
    where the link leads. `CopyError` says why a model is not saved.
    """
    import huggingface_hub

    from .fine_tuned import as_size

    logging.info(f">> Downloading {model_name}" + (f" (revision {revision})" if revision else ""))
    copy = local_copy(model_name)
    # A copy that is a link, to another disk: the new copy is saved where the link leads, and the link stays
    place = place_of(copy)
    temporary, commit = None, None
    try:
        if place != copy and not os.path.isdir(os.path.dirname(place)):
            # Before anything is downloaded. A disk that is not there: its directories are not made again somewhere else
            raise CopyError(f"{copy} is a link to {place}, and {os.path.dirname(place)} is not there: is the disk of this link there? "
                            "Make this directory, or remove the link, then save the model again.")
        info = huggingface_hub.HfApi().model_info(model_name, revision=revision, files_metadata=True, timeout=HUB_TIMEOUT)
        commit, described = info.sha, {sibling.rfilename: sibling for sibling in info.siblings or []}
        written = getattr(info, "id", None)
        if isinstance(written, str) and written != model_name and written.lower() == model_name.lower():
            # The Hub answers for a name whatever its case: under two cases, a model would have two copies and two sets of runs
            logging.warning(f">> {model_name} is written {written} on the HuggingFace Hub: its copy, and its runs, have the name that is asked for, {model_name}")
        copied, not_copied = selection(list(described))
        check_selection(model_name, commit, copied, not_copied)
        if os.path.isdir(copy) and not is_copy(copy) and any(is_copy(os.path.join(copy, entry)) for entry in os.listdir(copy)):
            raise CopyError(f"{copy} has the copies of other models: {model_name} cannot be saved in their place.")
        size = as_size(sum(getattr(described[name], "size", None) or 0 for name in copied))
        logging.info(f">> {model_name} at the commit {commit}: {len(copied)} files, {size}"
                     + (f". Not copied, no load of PyTorch reads them: {', '.join(some_of(not_copied))}" if not_copied else ""))

        unknown = [name for name in copied if not (getattr(described[name], "lfs", None) or getattr(described[name], "blob_id", None))]
        if unknown:
            # Another service than the Hub, which only gives the names of the files, or their sizes: a size does not tell other bytes of the same number
            logging.warning(f">> The HuggingFace Hub does not give the digest of {len(unknown)} of these files ({', '.join(some_of(unknown))}): "
                            "their content is saved as it is received, and is not compared with anything")

        # Every file is in the cache before the copy starts: what takes time is done where the files that are downloaded are kept
        for name in copied:
            huggingface_hub.hf_hub_download(model_name, name, revision=commit)

        os.makedirs(os.path.dirname(place), exist_ok=True)
        remove_leftovers(place)
        # A directory of its own next to the copy, on the same disk, with the rights of any directory that is created
        temporary = os.path.join(os.path.dirname(place), f"{BEING_SAVED}{os.path.basename(place)}.{uuid.uuid4().hex}")
        os.mkdir(temporary)
        files = {name: fetch(model_name, commit, name, described[name], os.path.join(temporary, *name.split("/"))) for name in copied}
        with open(os.path.join(temporary, MANIFEST), "w", encoding="utf-8") as f:
            manifest = {
                "format": FORMAT, "name": model_name, "revision": commit, "saved": datetime.date.today().isoformat(),
                "files": files, "not_copied": not_copied,
            }
            json.dump(manifest, f, ensure_ascii=False, indent=4)
            f.write("\n")
        install(temporary, place)
    except CopyError:
        raise
    except (OSError, ValueError, RuntimeError) as error:
        raise CopyError(refusal(model_name, revision or commit, error)) from error
    finally:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)
    logging.info(f">> {model_name} is saved in {copy}: the commit {commit}, {len(files)} files")
    return copy


def verify(directory):
    """How the copy of a model differs from what its manifest says: nothing for a copy that is as `download` saved it.

    Every file is read: its size and its SHA-256 are the ones of the manifest. A file that was
    added is said too: a tokenizer may read it.
    """
    manifest = manifest_of(directory)
    files = (manifest or {}).get("files")
    if manifest == {} or (isinstance(files, dict) and not lists_its_files(files)):
        # A manifest that was cut is not the one of another version
        return [UNREADABLE]
    if not isinstance(files, dict):
        return ["its files are not listed: it was not saved by this version of `download`, and cannot be compared with anything"]
    problems = []
    for name, described in sorted(files.items()):
        path = os.path.join(directory, *name.split("/"))
        if not os.path.isfile(path):
            problems.append(f"{name} is missing")
            continue
        size, sha256, _ = digests_of(path)
        if size != described.get("size"):
            problems.append(f"{name} has {size} bytes instead of {described.get('size')}")
        elif sha256 != described.get("sha256"):
            problems.append(f"{name} has another content: its SHA-256 is {sha256} instead of {described.get('sha256')}")
    for parent, _, names in os.walk(directory):
        for name in names:
            file = os.path.relpath(os.path.join(parent, name), directory).replace(os.sep, "/")
            # Neither the manifest, nor what a file browser leaves
            if file not in files and file != MANIFEST and not name.startswith("."):
                problems.append(f"{file} was added")
    return sorted(problems)


def revision_of(model, loaded=None):
    """The revision of a model that a run fine-tunes: the commit of its repository on the HuggingFace Hub, None when it is not known.

    The copy of a model says it in its manifest. A model that is read from the Hub has it once
    it is loaded: `loaded` is then the model that `from_pretrained` gave.
    """
    manifest = manifest_of(model.location) if os.path.isdir(model.location) else None
    if manifest is not None:
        return manifest.get("revision")
    if model.hub_name is None:
        return None
    return getattr(getattr(loaded, "config", None), "_commit_hash", None)


# The copies of an earlier version that a tool was told of: it reads each of its models several times
TOLD = set()


def local_model(name, offline):
    """What a tool gives to `from_pretrained` to load a model.

    It stops when `--offline` forbids the network and the copy is not there, when the copy
    lost one of its files, and when the libraries that are installed are too old to load the
    model. A copy that an earlier version saved is said, once.
    """
    try:
        model = resolve(name, offline)
    except ModelsFileError as error:
        sys.exit(str(error))
    message = missing(model, offline)
    if message is not None:
        sys.exit(message.replace("in offline mode", "with --offline") + " Or do not give --offline.")
    if damaged(model) is not None:
        sys.exit(damaged(model))
    if too_recent(model) is not None:
        sys.exit(too_recent(model))
    if earlier(model) is not None and model.location not in TOLD:
        TOLD.add(model.location)
        logging.warning(earlier(model))
    return model.location
