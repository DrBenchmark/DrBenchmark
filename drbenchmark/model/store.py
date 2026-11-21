"""The models to evaluate, and their copies in `models/`, where they are read in offline mode."""

import logging
import os
import sys

from .. import paths


HUB = "on a machine that has access to the HuggingFace Hub"


def models_to_evaluate():
    """Models of `models.txt`: one per line, but the empty lines and the comments (`#`)."""
    with open(paths.MODELS_FILE) as f_in:
        lines = [line.strip() for line in f_in]
    return [line for line in lines if line and not line.startswith('#')]


def local_copy(name):
    """Directory of the copy of a model of the HuggingFace Hub: its name in lower case, with `_` for `/`."""
    return os.path.join(paths.MODELS_DIR, name.lower().replace('/', '_'))


def save_locally(model_name):
    """Download a model and its tokenizer from the HuggingFace Hub, and save them where they are read in offline mode."""
    from transformers import AutoTokenizer, AutoModel

    logging.info(f">> Downloading {model_name}")
    local_path = local_copy(model_name)

    model = AutoModel.from_pretrained(model_name)
    model.save_pretrained(local_path)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.save_pretrained(local_path)


def local_model(name, offline):
    """What is given to `from_pretrained` to load a model.

    In offline mode, a model that is not given by a path is read where
    `python -m drbenchmark.model.cli download` saves it, as the recipes do. The tool stops when it is not there.
    """
    if offline and not os.path.exists(name):
        path = local_copy(name)
        if not os.path.isdir(path):
            sys.exit(
                f"The model {name} is not a directory, and its copy is not in {path}, where it is read with --offline.\n"
                f"Save it with `python -m drbenchmark.model.cli download {name}`, "
                f"{HUB}, or do not give --offline."
            )
        return path
    return name
