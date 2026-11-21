"""The corpora of the benchmark.

    python -m drbenchmark.corpus.cli download
    python -m drbenchmark.corpus.cli download QUAERO CAS

`download` saves the corpora of the benchmark that are on the HuggingFace Hub where the runs
read them in offline mode: `recipes/<recipe>/data/local_hf_<subset>/`. Every subset of a corpus
is saved. Without a name, all the corpora are.
"""

import argparse
import logging

from .registry import CORPORA
from .store import save_locally


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    download = commands.add_parser("download", help="Save corpora of the HuggingFace Hub where the runs read them in offline mode.")
    names = sorted({corpus for corpus, _ in CORPORA}, key=str.lower)
    download.add_argument("corpora", nargs="*", metavar="CORPUS",
                          help=f"Corpora to save (default: all of them). Choose from {', '.join(names)}.")
    args = parser.parse_args()
    unknown = [name for name in args.corpora if name.lower() not in {corpus.lower() for corpus in names}]
    if unknown:
        parser.error(f"unknown corpus {', '.join(unknown)}: the corpora are {', '.join(names)}")
    return args


def main():
    args = arguments()
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO
    )

    asked = {name.lower() for name in args.corpora}
    for corpus, subset in CORPORA:
        if not asked or corpus.lower() in asked:
            save_locally(corpus, subset)


if __name__ == '__main__':
    main()
