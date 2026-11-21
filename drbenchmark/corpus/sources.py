"""Where a corpus comes from: the HuggingFace Hub, an address of the web, or files that are already on the disk.

A source gives the corpus with its three splits (`fetch`), and says what it is (`describe`): what
is written in the manifest of the corpus. Whatever the source, the corpus is then saved in the
same format, which is the only one that the runs read: see `store`.
"""

import hashlib
import os
import shutil
import tarfile
import tempfile
import urllib.request

from . import formats

HUB = "on a machine that has access to the HuggingFace Hub"
SPLITS = ("train", "validation", "test")


class SourceError(Exception):
    """A corpus cannot be read from its source: the message says why."""


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Hub:
    """A dataset of the HuggingFace Hub: its repository, and a revision of it when one is asked for."""

    kind = "hub"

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

    def examples(self):
        """The examples of each split: {split: [example]}."""
        missing = [split for split in SPLITS if split not in self.files]
        if missing:
            raise SourceError(f"A corpus has three splits, train, validation and test: no file for {', '.join(missing)}")
        for split in SPLITS:
            if not os.path.isfile(self.path_of(split)):
                raise SourceError(f"{self.path_of(split)} does not exist")
        try:
            return {split: self.reader(self.path_of(split)) for split in SPLITS}
        except formats.FormatError as error:
            raise SourceError(str(error))

    def describe(self):
        files = {split: {"name": os.path.basename(self.files[split]), "sha256": sha256_of(self.path_of(split))} for split in SPLITS}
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
        target = os.path.join(directory, os.path.basename(urllib.request.urlparse(url).path) or "downloaded")
        try:
            with urllib.request.urlopen(url, timeout=20 * 60) as response, open(target, "wb") as f:
                shutil.copyfileobj(response, f)
        except OSError as error:
            raise SourceError(f"{url} cannot be downloaded: {error}")
        return target

    def examples(self):
        with tempfile.TemporaryDirectory(prefix="drbenchmark_") as directory:
            if self.url is not None:
                archive = self.download(self.url, directory)
                found = sha256_of(archive)
                if self.sha256 is not None and found != self.sha256:
                    raise SourceError(f"{self.url} does not have the SHA-256 that is expected: {found} instead of {self.sha256}")
                self.downloaded = found
                unpacked = os.path.join(directory, "unpacked")
                try:
                    # An archive of the web is not trusted: a file of a tar archive is refused when it would be written out of the directory
                    shutil.unpack_archive(archive, unpacked, **({"filter": "data"} if tarfile.is_tarfile(archive) else {}))
                except (shutil.ReadError, ValueError, tarfile.TarError) as error:
                    raise SourceError(f"{self.url} is not an archive that can be unpacked: {error}")
                self.directory = unpacked
            else:
                # One address for each split
                self.files = {split: self.download(address, directory) for split, address in self.files.items()}
            examples = super().examples()
            self.described = super().describe()[0]["files"]
            return examples

    def describe(self):
        return {"type": self.kind, "url": self.url, "sha256": self.downloaded, "format": self.file_format, "files": self.described}, None
