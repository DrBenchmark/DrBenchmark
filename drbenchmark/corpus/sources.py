"""Where a corpus comes from: the HuggingFace Hub, an address of the web, or files that are already on the disk.

A source gives the corpus with its splits (`fetch`), and says what it is (`describe`): what
is written in the manifest of the corpus. Whatever the source, the corpus is then saved in the
same format, which is the only one that the runs read: see `store`.
"""

import hashlib
import importlib
import os
import shutil
import tarfile
import tempfile
import urllib.request

from . import formats

HUB = "on a machine that has access to the HuggingFace Hub"
WEB = "on a machine that has access to the web"
# The splits of a corpus, in their order, and the ones that it cannot do without. A corpus has a validation set or not: the
# model that a run keeps is chosen on it, and is the one of its last epoch for a corpus that has none
SPLITS = ("train", "validation", "test")
REQUIRED = ("train", "test")


class SourceError(Exception):
    """A corpus cannot be read from its source: the message says why."""


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url, target):
    """Write in a file what an address of the web gives."""
    try:
        with urllib.request.urlopen(url, timeout=20 * 60) as response, open(target, "wb") as f:
            shutil.copyfileobj(response, f)
    except OSError as error:
        raise SourceError(f"{url} cannot be downloaded: {error}")
    return target


def is_archive(name):
    """Whether the name of a file is the one of an archive that is unpacked: a zip or a tar archive."""
    return name.lower().endswith(tuple(extension for _, extensions, _ in shutil.get_unpack_formats() for extension in extensions))


def unpack(archive, directory, url):
    """Unpack an archive of the web in a directory.

    The archive is not trusted: a file of a tar archive is refused when it would be written out
    of the directory, and a file of a zip archive is written in it whatever its name says.
    """
    try:
        shutil.unpack_archive(archive, directory, **({"filter": "data"} if tarfile.is_tarfile(archive) else {}))
    except (shutil.ReadError, ValueError, tarfile.TarError) as error:
        raise SourceError(f"{url} is not an archive that can be unpacked: {error}")


class Hub:
    """A dataset of the HuggingFace Hub: its repository, and a revision of it when one is asked for."""

    kind = "hub"
    # What the list of the corpora says of the source, and where the corpus can be saved from it
    label = "HuggingFace Hub"
    reached = HUB

    def __init__(self, repository, revision=None):
        self.repository = repository
        self.revision = revision

    def fetch(self, subset):
        import aiohttp
        import datasets
        from packaging.version import parse as parse_version

        options = {"storage_options": {"client_kwargs": {"timeout": aiohttp.ClientTimeout(20 * 60)}}}
        if parse_version(datasets.__version__) < parse_version("4"):
            # The datasets that have a loading script: the versions that still read them ask for it
            options["trust_remote_code"] = True
        if self.revision is not None:
            options["revision"] = self.revision
        return datasets.load_dataset(self.repository, subset, **options)

    def describe(self):
        """The repository, the revision that the Hub has now and the licence that it gives: None for what it does not say."""
        revision, licence = self.revision, None
        try:
            from huggingface_hub import HfApi

            info = HfApi().dataset_info(self.repository, revision=self.revision)
            revision = info.sha or revision
            card = getattr(info, "card_data", None) or getattr(info, "cardData", None) or {}
            licence = card.get("license")
        except Exception:
            # The corpus was read: what describes it is not needed to save it
            pass
        return {"type": self.kind, "repository": self.repository, "revision": revision}, licence


class Files:
    """Files that are already on the disk, one per split: a corpus whose access is restricted, or a corpus of one's own.

    `reader` is a function that reads the examples of a file. With `directory`, the names of the
    files are the ones of files of this directory.
    """

    kind = "files"

    def __init__(self, files, file_format, reader=None, directory=None):
        self.files = dict(files)
        self.file_format = file_format
        self.reader = reader or (lambda path: formats.read(path, file_format))
        self.directory = directory

    def path_of(self, split):
        path = self.files[split]
        return path if self.directory is None else os.path.join(self.directory, path)

    def splits(self):
        """The splits that the corpus has a file for, in their order: a validation set is not one of them for a corpus that has none."""
        return [split for split in SPLITS if self.files.get(split)]

    def examples(self):
        """The examples of each split: {split: [example]}."""
        missing = [split for split in REQUIRED if not self.files.get(split)]
        if missing:
            raise SourceError(f"A corpus has a training set and a test set, and a validation set when there is one: no file for {', '.join(missing)}")
        for split in self.splits():
            if not os.path.isfile(self.path_of(split)):
                raise SourceError(f"{self.path_of(split)} does not exist")
        try:
            return {split: self.reader(self.path_of(split)) for split in self.splits()}
        except formats.FormatError as error:
            raise SourceError(str(error))

    def describe(self):
        files = {split: {"name": os.path.basename(self.files[split]), "sha256": sha256_of(self.path_of(split))} for split in self.splits()}
        return {"type": self.kind, "format": self.file_format, "files": files}, None


class Url(Files):
    """An archive, or a file for each split, that is downloaded from the web.

    The files of the splits are the ones of the archive, by their paths in it. Without an
    archive, they are addresses. What is downloaded is checked against its SHA-256 when one is given.
    """

    kind = "url"

    def __init__(self, files, file_format, url=None, sha256=None, reader=None):
        super().__init__(files, file_format, reader)
        self.url = url
        self.sha256 = sha256
        self.downloaded = None

    def download(self, url, directory):
        return download(url, os.path.join(directory, os.path.basename(urllib.request.urlparse(url).path) or "downloaded"))

    def examples(self):
        with tempfile.TemporaryDirectory(prefix="drbenchmark_") as directory:
            if self.url is not None:
                archive = self.download(self.url, directory)
                found = sha256_of(archive)
                if self.sha256 is not None and found != self.sha256:
                    raise SourceError(f"{self.url} does not have the SHA-256 that is expected: {found} instead of {self.sha256}")
                self.downloaded = found
                unpacked = os.path.join(directory, "unpacked")
                unpack(archive, unpacked, self.url)
                self.directory = unpacked
            else:
                # One address for each split that the corpus has
                self.files = {split: self.download(address, directory) for split, address in self.files.items() if address}
            examples = super().examples()
            self.described = super().describe()[0]["files"]
            return examples

    def describe(self):
        return {"type": self.kind, "url": self.url, "sha256": self.downloaded, "format": self.file_format, "files": self.described}, None


def convert(converter, directory, subset=None):
    """The corpus that a converter of the package makes of the files of a directory, for a subset: its three splits."""
    return importlib.import_module(f".converters.{converter}", __package__).convert(directory, subset)


class Web:
    """The files that the authors of a corpus distribute on the web, which a converter of the package makes the corpus of.

    A corpus of the benchmark that is not in its organisation of the HuggingFace Hub is read
    where it is distributed: the repository of its authors, or an archive. Each file is an
    address, with the SHA-256 that the file has to have: the corpus is always made of the
    same files, and a file that changed where it is distributed is refused. An archive is
    unpacked next to the other files. `converter` is the module of `converters` that reads
    the directory of the files, and gives the three splits.
    """

    kind = "web"
    label = "the web"
    reached = WEB

    def __init__(self, files, converter, licence=None):
        # The files of each subset: {subset: {name of the file: (address, SHA-256)}}
        self.files = files
        self.converter = converter
        self.licence = licence
        self.fetched = None

    def download(self, subset, directory):
        """Download the files of a subset in a directory, under their names, and unpack the archives there."""
        for name, (url, sha256) in self.files[subset].items():
            target = os.path.join(directory, *name.split("/"))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            download(url, target)
            found = sha256_of(target)
            if found != sha256:
                raise SourceError(f"{url} does not have the SHA-256 that is expected: {found} instead of {sha256}")
            if is_archive(name):
                unpack(target, directory, url)

    def fetch(self, subset):
        # The library that a converter makes the corpus with: when it is not installed, it is said before the files are downloaded
        import datasets  # noqa: F401
        with tempfile.TemporaryDirectory(prefix="drbenchmark_") as directory:
            self.download(subset, directory)
            self.fetched = subset
            return convert(self.converter, directory, subset)

    def describe(self):
        """The converter, and the files of the subset that was read last, with their addresses and their SHA-256."""
        files = {name: {"url": url, "sha256": sha256} for name, (url, sha256) in self.files.get(self.fetched, {}).items()}
        return {"type": self.kind, "converter": self.converter, "files": files}, self.licence
