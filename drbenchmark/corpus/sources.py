"""Where a corpus comes from: the HuggingFace Hub, an address of the web, or files that are already on the disk.

A source gives the corpus with its splits (`fetch`), and says what it is (`describe`): what
is written in the manifest of the corpus. Whatever the source, the corpus is then saved in the
same format, which is the only one that the runs read: see `store`.
"""

import contextlib
import copy
import hashlib
import os
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile

from . import formats

HUB = "on a machine that has access to the HuggingFace Hub"
WEB = "on a machine that has access to the web"
# The address of the HuggingFace Hub: the token of an account is given to this scheme, this host and this port, and to no other address
HUB_ADDRESS = "https://huggingface.co"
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


def place_of(address):
    """Where an address leads: its scheme, its host and its port, the one of its scheme when it gives none."""
    parts = urllib.parse.urlsplit(address)
    return parts.scheme, parts.hostname, parts.port or {"http": 80, "https": 443}.get(parts.scheme)


def of_the_hub(address):
    """Whether an address is one of the HuggingFace Hub: the scheme, the host and the port of the Hub, and not an address that has its name somewhere."""
    try:
        return place_of(address) == place_of(HUB_ADDRESS)
    except ValueError:
        # A port that is not a number
        return False


def hub_token():
    """What the HuggingFace Hub is told of the account that asks, `Bearer <token>`: None when the machine has no token for it.

    It is what the library `huggingface_hub` sends with its own requests: the token of the
    variable `HF_TOKEN`, or the one that was saved when the account was logged in, unless
    `HF_HUB_DISABLE_IMPLICIT_TOKEN` says to send none. None without the library, and when the
    library is set for another address than the Hub (`HF_ENDPOINT`): its token is not for the Hub.
    """
    try:
        from huggingface_hub import constants
        from huggingface_hub.utils import build_hf_headers
    except ImportError:
        return None
    if not of_the_hub(constants.ENDPOINT):
        return None
    token = (build_hf_headers().get("authorization") or "").strip()
    if token and (len(token.split()) != 2 or not token.isprintable()):
        # Its value is not said: neither here, nor by what would refuse to send it
        raise SourceError("The token of the HuggingFace Hub that this machine has cannot be sent: it is not one word")
    return token or None


class TokenForTheHub(urllib.request.HTTPRedirectHandler):
    """What follows a redirection: the token is given again to the HuggingFace Hub, and to no other address.

    The Hub redirects to another of its addresses, or to the host that stores a large file,
    whose address is signed: the token of an account is not sent there.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        token = req.unredirected_hdrs.get("Authorization")
        if redirected is not None and token and of_the_hub(newurl):
            redirected.add_unredirected_header("Authorization", token)
        return redirected


def download(url, target, token=False):
    """Write in a file what an address of the web gives.

    With `token`, an address of the HuggingFace Hub is asked for with the token of the account
    that the machine has: the files of a dataset that has conditions are only given to an
    account that accepted them. Without it, nothing is said of who asks, as for any address.
    """
    request = urllib.request.Request(url)
    asked_with = hub_token() if token and of_the_hub(url) else None
    if asked_with:
        # A header that a redirection does not carry: `TokenForTheHub` gives it again to the Hub alone
        request.add_unredirected_header("Authorization", asked_with)
    try:
        with urllib.request.build_opener(TokenForTheHub()).open(request, timeout=20 * 60) as response, open(target, "wb") as f:
            shutil.copyfileobj(response, f)
    except urllib.error.HTTPError as error:
        refused = f"{url} cannot be downloaded: {error}"
        # What the Hub itself refuses: not the host that it redirected to
        if token and error.code in (401, 403) and of_the_hub(error.url or url):
            refused += (". The dataset has conditions: they are accepted on its page of the HuggingFace Hub, with an account, and its files are then given to "
                        "the token of this account, which this machine has to have: the variable HF_TOKEN, or the login of the library `huggingface_hub`")
        raise SourceError(refused)
    except OSError as error:
        raise SourceError(f"{url} cannot be downloaded: {error}")
    return target


def is_archive(name):
    """Whether the name of a file is the one of an archive that is unpacked: a zip or a tar archive."""
    return name.lower().endswith(tuple(extension for _, extensions, _ in shutil.get_unpack_formats() for extension in extensions))


def unpack(archive, directory, url, only=None):
    """Unpack an archive of the web in a directory.

    The archive is not trusted: a file of a tar archive is refused when it would be written out
    of the directory, and a file of a zip archive whose name would lead out of it is not
    written. `only` says, from the name that a file has in the archive, whether it is
    unpacked: every file is, without it. An archive may have much more than what a corpus is
    made of.
    """
    try:
        if only is None:
            shutil.unpack_archive(archive, directory, **({"filter": "data"} if tarfile.is_tarfile(archive) else {}))
        elif tarfile.is_tarfile(archive):
            # A tar archive first: one whose last file is a zip archive would be read as this zip archive
            with tarfile.open(archive) as packed:
                packed.extractall(directory, [member for member in packed.getmembers() if only(member.name)], filter="data")
        else:
            with zipfile.ZipFile(archive) as packed:
                # A name that is absolute, or that goes up a directory, is the one of no file of the directory: it is not written
                packed.extractall(directory, [name for name in packed.namelist() if only(name) and not name.startswith("/") and ".." not in name.split("/")])
    except (shutil.ReadError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
        raise SourceError(f"{url} is not an archive that can be unpacked: {error}")


@contextlib.contextmanager
def several_subsets(source):
    """While several subsets of a corpus are read from its source, one after the other: the files that they are made of are downloaded once.

    A source of the web then keeps the files that it downloaded for the next subset that is
    made of the same ones (`Web.fetch`): they are removed at the end, whatever happened.
    Another source has nothing to keep.
    """
    keeps = isinstance(source, Web)
    if keeps:
        source.keeps = True
    try:
        yield source
    finally:
        if keeps:
            source.keeps = False
            source.forget()


class Hub:
    """A dataset of the HuggingFace Hub: its repository, and a revision of it when one is asked for."""

    kind = "hub"
    # What the list of the corpora says of the source, and where the corpus can be saved from it
    label = "HuggingFace Hub"
    reached = HUB

    def __init__(self, repository, revision=None):
        self.repository = repository
        self.revision = revision

    @property
    def where(self):
        """Where the corpus is, as the catalogue shows it."""
        return f"{self.label}, {self.repository}" + (f" at {self.revision}" if self.revision else "")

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
    """The corpus that a corpus of the catalogue makes of the files of a directory, for a subset: its three splits. `converter` is the name of this corpus, in lower case."""
    from . import registry

    corpus = registry.CORPORA.get(converter)
    if corpus is None:
        raise SourceError(f"{converter} is not the name of a corpus of the catalogue, which reads these files")
    return corpus.convert(directory, subset)


class Web:
    """The files that the authors of a corpus distribute on the web, which the corpus makes its splits of.

    A corpus that is not in the organisation of the benchmark on the HuggingFace Hub is read
    where it is distributed: the repository of its authors, or an archive. Each file is an
    address, with the SHA-256 that the file has to have: the corpus is always made of the
    same files, and a file that changed where it is distributed is refused. An archive is
    unpacked next to the other files. `converter` is the name, in lower case, of the corpus of
    the catalogue that reads the directory of the files and gives the three splits (`convert`).
    The class of a corpus does not give it: the source of a corpus converts with this corpus
    (`of`), whether the catalogue has it or not, and is described with its name. `unpacked`
    says which files of an archive are unpacked, from their names in it, for an archive that
    has much more than the corpus: see `unpack`.
    """

    kind = "web"
    label = "the web"
    reached = WEB

    def __init__(self, files, converter=None, licence=None, unpacked=None):
        # The files of each subset: {subset: {name of the file: (address, SHA-256)}}
        self.files = files
        self.converter = converter
        self.licence = licence
        self.unpacked = unpacked
        # What makes the corpus of the files, for the source of a corpus: without it, the corpus of the catalogue that `converter` names does
        self.converts = None
        # Whether the files are asked for with the token of the account of the HuggingFace Hub: the ones of a corpus that has conditions
        self.token = False
        self.fetched = None
        # Whether the files that are downloaded are kept for another subset that is made of the same ones, which what saves several
        # subsets asks for (`several_subsets`); then the files that were downloaded last, and the directory that has them: see `fetch`
        self.keeps = False
        self.kept = None

    @property
    def where(self):
        """Where the files are, as the catalogue shows it."""
        return self.label

    def of(self, corpus):
        """The same files as the source of a corpus: this corpus converts them and they are under its licence, unless the source says otherwise."""
        source = copy.copy(self)
        if self.converter is None:
            source.converter, source.converts = corpus.key, corpus.convert
        source.licence = self.licence or corpus.licence
        return source

    def download(self, subset, directory):
        """Download the files of a subset in a directory, under their names, and unpack the archives there."""
        for name, (url, sha256) in self.files[subset].items():
            target = os.path.join(directory, *name.split("/"))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            download(url, target, self.token)
            found = sha256_of(target)
            if found != sha256:
                raise SourceError(f"{url} does not have the SHA-256 that is expected: {found} instead of {sha256}")
            if is_archive(name):
                unpack(target, directory, url, self.unpacked)

    def forget(self):
        """Remove the files that were kept for another subset: see `fetch`."""
        if self.kept is not None:
            self.kept[1].cleanup()
            self.kept = None

    def fetch(self, subset):
        """The corpus that the files of a subset make: they are downloaded in a directory that is removed once the corpus is made.

        Several subsets of a corpus may be made of the same files, as the ones of one archive.
        While what saves several subsets asks for it (`several_subsets`), the directory is kept
        for the next subset that is asked for, which downloads nothing when it is made of these
        files: it is removed by `forget`, and when other files are downloaded. Otherwise the
        directory of a subset is removed as any other: a run that reads one subset keeps nothing.
        """
        # The library that a converter makes the corpus with: when it is not installed, it is said before the files are downloaded
        import datasets  # noqa: F401
        files = self.files[subset]
        if self.kept is None or self.kept[0] != files:
            self.forget()
            directory = tempfile.TemporaryDirectory(prefix="drbenchmark_")
            try:
                self.download(subset, directory.name)
            except BaseException:
                directory.cleanup()
                raise
            self.kept = (files, directory)
        directory = self.kept[1]
        try:
            self.fetched = subset
            return self.converts(directory.name, subset) if self.converts is not None else convert(self.converter, directory.name, subset)
        finally:
            if not self.keeps or not any(other != subset and of_the_other == files for other, of_the_other in self.files.items()):
                self.forget()

    def describe(self):
        """The converter, and the files of the subset that was read last, with their addresses and their SHA-256."""
        files = {name: {"url": url, "sha256": sha256} for name, (url, sha256) in self.files.get(self.fetched, {}).items()}
        return {"type": self.kind, "converter": self.converter, "files": files}, self.licence


def addressed(files, address):
    """The files of each subset of a corpus, with their addresses: {subset: {name: (address, SHA-256)}}.

    `files` gives the SHA-256 of each file by its name, {name: SHA-256}, for a corpus that has
    no subset, or the files of each subset, {subset: {name: SHA-256}}. `address` gives the
    address of a file from its name.
    """
    without_subset = [isinstance(sha256, str) for sha256 in files.values()]
    if any(without_subset) and not all(without_subset):
        raise ValueError("The files of a corpus are given by their names, or by its subsets: not some of them by their names and other ones by subset")
    if all(without_subset):
        files = {None: files}
    return {subset: {name: (address(urllib.parse.quote(name)), sha256) for name, sha256 in of_the_subset.items()} for subset, of_the_subset in files.items()}


class Zenodo(Web):
    """Files of a record of Zenodo, by their names and with their SHA-256: `Zenodo(17284817, {"FRACCO.zip": "bdd1..."})`.

    A record is one version of what is deposited, and does not change: another version of the
    corpus is another record. The files of the subsets of a corpus are given by subset.
    """

    def __init__(self, record, files, converter=None, licence=None, unpacked=None):
        super().__init__(addressed(files, lambda name: f"https://zenodo.org/records/{record}/files/{name}?download=1"), converter, licence, unpacked)
        self.record = record

    @property
    def where(self):
        return f"Zenodo, record {self.record}"


class HubFiles(Web):
    """Files of a dataset of the HuggingFace Hub, at one commit of its repository, by their paths and with their SHA-256.

    The library `datasets` does not load the dataset: its files are downloaded as the ones of
    any address, and the corpus makes its splits of them. `Hub` is the source of a dataset that
    the library loads as it is. The files of the subsets of a corpus are given by subset.
    """

    def __init__(self, repository, revision, files, converter=None, licence=None):
        super().__init__(addressed(files, lambda path: f"{HUB_ADDRESS}/datasets/{repository}/resolve/{revision}/{path}"), converter, licence)
        self.repository, self.revision = repository, revision

    @property
    def where(self):
        return f"{Hub.label}, files of {self.repository} at the commit {self.revision[:7]}"


class GitHub(Web):
    """Files of a repository of GitHub, at one of its commits, by their paths and with their SHA-256.

    The address of a file is the one of its content at the commit, which does not change. A
    file that the repository stores with Git LFS is not read there: the address gives what
    points to it. The files of the subsets of a corpus are given by subset.
    """

    def __init__(self, repository, commit, files, converter=None, licence=None):
        super().__init__(addressed(files, lambda path: f"https://raw.githubusercontent.com/{repository}/{commit}/{path}"), converter, licence)
        self.repository, self.commit = repository, commit

    @property
    def where(self):
        return f"GitHub, files of {self.repository} at the commit {self.commit[:7]}"
