"""The models that are evaluated.

    python -m drbenchmark.model.cli download
    python -m drbenchmark.model.cli download Dr-BERT/DrBERT-7GB

`download` saves models of the HuggingFace Hub in `models/`, where the runs read them in
offline mode: the models that are given, or else the ones of `models.txt`.
"""

import argparse
import logging
import sys

from .. import paths
from .store import models_to_evaluate, save_locally


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    download = commands.add_parser("download", help="Save models of the HuggingFace Hub where the runs read them in offline mode.")
    download.add_argument("models", nargs="*", metavar="MODEL",
                          help="Names, on the HuggingFace Hub, of the models to save (default: the models of models.txt).")
    return parser.parse_args()


def main():
    args = arguments()
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO
    )

    models = args.models
    if not models:
        try:
            models = models_to_evaluate()
        except FileNotFoundError:
            sys.exit(f"`models.txt` is not in {paths.REPO_DIR}: give the models to save, `download <model> ...`.")
    for model in models:
        save_locally(model)


if __name__ == '__main__':
    main()
