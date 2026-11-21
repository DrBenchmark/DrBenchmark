"""The copies of the corpora: `recipes/<recipe>/data/local_hf_<subset>/`, where they are read in offline mode."""

import logging
import os
import sys
from glob import glob

from .. import paths


HUB = "on a machine that has access to the HuggingFace Hub"


def local_copy(corpus, subset):
    """Directory of the copy of a corpus of the benchmark, for one of its subsets."""
    return os.path.join(paths.RECIPES_DIR, corpus.lower(), "data", f"local_hf_{subset}")


def save_locally(corpus, subset):
    """Download a corpus of the benchmark from the HuggingFace Hub, and save it where it is read in offline mode."""
    import aiohttp
    from datasets import load_dataset

    logging.info(f">> Downloading {corpus}{' - '+subset if subset else ''}")

    dataset = load_dataset(
        f"DrBenchmark/{corpus}",
        subset,
        trust_remote_code=True,
        storage_options={
            'client_kwargs': {'timeout': aiohttp.ClientTimeout(20 * 60)}
        }
    )
    dataset.save_to_disk(local_copy(corpus, subset))


def load_benchmark_dataset(name, subset, offline, **kwargs):
    """A dataset of the benchmark, with its three splits: `DrBenchmark/<corpus>` on the HuggingFace Hub.

    In offline mode, it is read where `python -m drbenchmark.corpus.cli download` saves it, as
    the recipes do: `recipes/<corpus>/data/local_hf_<subset>/`. The tool stops when it is not
    there. `kwargs` are given to `datasets.load_dataset`.
    """
    # Imported here: most of the tools do not read any dataset
    from datasets import load_dataset, load_from_disk

    if not offline:
        return load_dataset(name, subset, **kwargs)

    data_dir = os.path.join(paths.RECIPES_DIR, name.split('/')[1].lower(), "data")
    path = os.path.join(data_dir, f"local_hf_{subset}")
    if subset is None and not os.path.isdir(path):
        # The only subset of the dataset, which the Hub gives when none is asked for
        copies = glob(os.path.join(data_dir, "local_hf_*"))
        if len(copies) == 1:
            path = copies[0]
    if not os.path.isdir(path):
        of_the_subset = f" (subset {subset})" if subset else ""
        sys.exit(
            f"The dataset {name}{of_the_subset} is not in {path}, where it is read with --offline.\n"
            f"Save the datasets with `python -m drbenchmark.corpus.cli download`, "
            f"{HUB}, or do not give --offline."
        )
    return load_from_disk(path)


def label_names(feature):
    """Names of the labels of a column of labels, or of lists of labels.

    A list of labels is a `Sequence` or a `List` for `datasets`, depending on its version,
    and was a Python list for the oldest ones.
    """
    if isinstance(feature, list):
        feature = feature[0]
    return getattr(feature, "feature", feature).names
