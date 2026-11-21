"""A double of the HuggingFace Hub at the level of HTTP, on this machine: the real functions of `huggingface_hub` talk to it.

The tests of the copies of the models start the real command against it, in a process whose
`HF_ENDPOINT` is its address: what is tested is the command with the library as it is installed,
its cache and its errors. Nothing is asked from the real Hub.

It serves the repositories of a directory, `<root>/<organisation>/<model>/<commit>/<files>`, with
what the library reads:
- GET  /api/models/<name>[/revision/<revision>][?blobs=True]: what `model_info` reads, the commit
  and the files, with their sizes and their digests when `blobs` is asked;
- HEAD /<name>/resolve/<revision>/<file>: what `hf_hub_download` reads first, the digest and the size;
- GET  /<name>/resolve/<revision>/<file>: the file, from an offset when it is asked.
`refs.json`, in the directory of a repository, gives the commits of its branches and tags.
"""

import hashlib
import http.server
import json
import os
import shutil
import threading
import urllib.parse

# A file of this size or more is served as a file of Git LFS, as the weights of a model are: the Hub gives its SHA-256
LFS = 4096


def digests(path):
    """The size of a file, its SHA-256, and the identifier that Git gives to its content."""
    with open(path, "rb") as f:
        content = f.read()
    return len(content), hashlib.sha256(content).hexdigest(), hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


class Handler(http.server.BaseHTTPRequestHandler):
    hub = None

    def log_message(self, *args):
        pass

    def refuse(self, status, code=None):
        self.send_response(status)
        if code:
            self.send_header("X-Error-Code", code)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def commit_of(self, repository, revision):
        """The commit of a revision of a repository, or what the Hub answers when there is none: (commit, status, error code)."""
        directory = os.path.join(self.hub.root, *repository.split("/"))
        if not os.path.isfile(os.path.join(directory, "refs.json")):
            return None, 404, "RepoNotFound"
        if repository in self.hub.gated:
            return None, 403, "GatedRepo"
        with open(os.path.join(directory, "refs.json"), encoding="utf-8") as f:
            commit = json.load(f).get(revision, revision)
        if not os.path.isdir(os.path.join(directory, commit)):
            return None, 404, "RevisionNotFound"
        return commit, 200, None

    def answer(self, with_body):
        hub = self.hub
        with hub.lock:
            hub.requests.append((self.command, self.path))
            number = len(hub.requests)
        if hub.down_from is not None and number >= hub.down_from:
            return self.refuse(hub.down_status)
        url = urllib.parse.urlsplit(self.path)
        parts = urllib.parse.unquote(url.path).strip("/").split("/")
        if parts[:2] == ["api", "models"]:
            rest, revision = parts[2:], "main"
            if "revision" in rest:
                rest, revision = rest[:rest.index("revision")], "/".join(rest[rest.index("revision") + 1:])
            repository = "/".join(rest)
            commit, status, code = self.commit_of(repository, revision)
            if commit is None:
                return self.refuse(status, code)
            siblings = []
            for name in hub.files_of(repository, commit):
                sibling = {"rfilename": name}
                if "blobs" in urllib.parse.parse_qs(url.query):
                    size, sha256, git = digests(hub.path_of(repository, commit, name))
                    sibling.update(size=size, blobId=git)
                    if size >= LFS:
                        # Git has the pointer of a file of Git LFS, not its content: the Hub gives the identifier of the pointer
                        pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{sha256}\nsize {size}\n".encode()
                        sibling["blobId"] = hashlib.sha1(b"blob %d\0" % len(pointer) + pointer).hexdigest()
                        sibling["lfs"] = {"sha256": sha256, "size": size, "pointerSize": len(pointer)}
                siblings.append(sibling)
            described = {"_id": "0", "id": hub.renamed.get(repository, repository), "modelId": repository, "sha": commit,
                         "private": False, "gated": False, "tags": [], "downloads": 0, "likes": 0, "siblings": siblings}
            body = json.dumps(described).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if "resolve" in parts:
            at = parts.index("resolve")
            repository, revision, name = "/".join(parts[:at]), parts[at + 1], "/".join(parts[at + 2:])
            commit, status, code = self.commit_of(repository, revision)
            if commit is None:
                return self.refuse(status, code)
            path = hub.path_of(repository, commit, name)
            if not os.path.isfile(path):
                return self.refuse(404, "EntryNotFound")
            size, sha256, git = digests(path)
            start = int(self.headers["Range"].split("=")[1].split("-")[0]) if self.headers.get("Range") else 0
            with open(path, "rb") as f:
                f.seek(start)
                # What a damaged transfer gives: other bytes, of the same number
                content = f.read() if name not in hub.garbled else b"?" * (size - start)
            self.send_response(206 if start else 200)
            self.send_header("ETag", '"%s"' % (sha256 if size >= LFS else git))
            self.send_header("X-Repo-Commit", commit)
            self.send_header("Content-Length", str(len(content)))
            if start:
                self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
            self.end_headers()
            if with_body:
                self.wfile.write(content)
            return
        self.refuse(404)

    def do_GET(self):
        self.answer(True)

    def do_HEAD(self):
        self.answer(False)


class Hub:
    """The double, and what a test says of it: its repositories, and how it answers."""

    def __init__(self, root):
        self.root = str(root)
        self.lock = threading.Lock()
        # What was asked: (method, path)
        self.requests = []
        # The number of the first request that is answered as by a Hub that is down, and with which status: None when it answers.
        # The library asks again several times, for 23 seconds, after a 500 or a 503: a test that does not wait gives another status.
        self.down_from, self.down_status = None, 503
        # The repositories whose access is asked for, the files that are sent with other bytes, and the names that the Hub gives to renamed repositories
        self.gated, self.garbled, self.renamed = set(), set(), {}
        handler = type("Handler", (Handler,), {"hub": self})
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        # `shutdown` waits for the next time that the server looks whether it is asked to stop: every half second without it
        threading.Thread(target=lambda: self.server.serve_forever(poll_interval=0.01), daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def path_of(self, repository, commit, name):
        return os.path.join(self.root, *repository.split("/"), commit, *name.split("/"))

    def files_of(self, repository, commit):
        top = os.path.join(self.root, *repository.split("/"), commit)
        return sorted(os.path.relpath(os.path.join(directory, name), top).replace(os.sep, "/") for directory, _, names in os.walk(top) for name in names)

    def add(self, repository, commit, files, refs=("main",)):
        """Give a commit to a repository, with its files: {path: content, or the file that is copied}. The revisions `refs` are this commit."""
        directory = os.path.join(self.root, *repository.split("/"))
        for name, content in files.items():
            path = self.path_of(repository, commit, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if isinstance(content, bytes):
                with open(path, "wb") as f:
                    f.write(content)
            else:
                shutil.copyfile(content, path)
        known = {}
        if os.path.isfile(os.path.join(directory, "refs.json")):
            with open(os.path.join(directory, "refs.json"), encoding="utf-8") as f:
                known = json.load(f)
        with open(os.path.join(directory, "refs.json"), "w", encoding="utf-8") as f:
            json.dump({**known, **{ref: commit for ref in refs}}, f)

    def asked(self, method=None):
        """The paths that were asked since the last time: the ones of a method, or all of them."""
        with self.lock:
            requests, self.requests = self.requests, []
        return [path for verb, path in requests if method in (None, verb)]
