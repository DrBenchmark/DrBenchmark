"""Tests of the documentation, `docs/`: its pages, their links, and the commands that they show."""

import re
import shlex

import pytest

from helpers import PACKAGE, REPO, python_m

DOCS = REPO / "docs"
PAGES = sorted(DOCS.glob("*.md"))
# The pages that are read from somewhere else in the repository
OTHER_PAGES = [REPO / "README.md", REPO / "recipes" / "README.md"] + sorted((REPO / "recipes").glob("*/*/README.md"))
# The sub-packages that have a command, and the ones that have sub-commands
COMMANDS = ("corpus", "model", "train", "predict", "metrics", "tools")
WITH_SUBCOMMANDS = ("corpus", "model")


def page_ids(page):
    return str(page.relative_to(REPO))


def anchors(path):
    """The anchors of the titles of a Markdown file, as GitHub builds them."""
    titles = re.findall(r"^#+ (.*)$", path.read_text(encoding="utf-8"), re.M)
    return {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles}


def test_documentation_has_a_page_for_each_sub_package():
    names = [page.name for page in PAGES]
    assert names == sorted(["README.md", "adding_a_task.md", "api.md", "corpus.md", "decoders.md", "languages.md", "metrics.md", "migration.md", "model.md", "predict.md",
                            "task.md", "tools.md", "train.md", "tutorial.md"])
    packages = sorted(path.name for path in PACKAGE.iterdir() if path.is_dir() and (path / "__init__.py").is_file())
    assert packages == ["corpus", "metrics", "model", "predict", "task", "tools", "train"]
    assert all(f"{package}.md" in names for package in packages)
    # The index lists every page, and the README of the repository leads to it
    index = (DOCS / "README.md").read_text(encoding="utf-8")
    assert all(f"[{name}](./{name})" in index for name in names if name != "README.md")
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "[docs/](./docs/README.md)" in readme and all(f"./docs/{package}.md" in readme for package in packages)


@pytest.mark.parametrize("page", PAGES + OTHER_PAGES, ids=page_ids)
def test_links_of_a_page_lead_somewhere(page):
    """A file of the repository, and a title of the page when the link names one."""
    links = [link for link in re.findall(r"\]\(([^)\s]*)\)", page.read_text(encoding="utf-8")) if not link.startswith(("http://", "https://"))]
    for link in links:
        path, _, anchor = link.partition("#")
        target = page.parent / path if path else page
        assert target.exists(), link
        if anchor and target.suffix == ".md":
            assert anchor in anchors(target), link


def test_nothing_names_what_moved():
    """The files and the commands of the earlier layout, and the earlier name of an option, are only named by the page that says where they went.

    `few_shot` is not this earlier name: it is the method of a decoder that is shown a few examples, which the pages name.
    """
    earlier = ("TUTORIAL.md", "ADDING_A_TASK.md", "tools/README.md", "models.txt", "run_all_slurm", "run_all_jean_zay", "run_one_jean_zay",
               "save_models", "local_hf_", "remove-kept-models", "write-slurm-script", "python run.py", "python predict.py", "stats/",
               "fewshot", "plot-few-shot",
               # The launchers were with the scripts of their recipe: they are in its directory
               "scripts/run", "cd scripts")
    for page in PAGES + OTHER_PAGES:
        if page.name == "migration.md":
            continue
        text = page.read_text(encoding="utf-8")
        if page.name == "tools.md":
            # The tool that moves the earlier layout says what it moves
            text = text[:text.index("### migrate-layout")] + text[text.index("## Analyses of the models"):]
        assert [name for name in earlier if name in text] == [], page_ids(page)
    # The page says what the earlier names of the option and of its tool became
    migration = (DOCS / "migration.md").read_text(encoding="utf-8")
    assert "**`--fewshot`** is now `--train_ratio`, and `fewshot` is `train_ratio` in a YAML file" in migration
    assert "`plot-few-shot-scores`, is now `plot-train-ratio-scores`" in migration and "`reports/train_ratio/` instead of `reports/fewshot/`" in migration
    # The method of today is named where the decoders are described, and the page says that it is not the earlier option
    assert "`--method few_shot`, with `--shots`" in migration and "`few_shot`" in (DOCS / "decoders.md").read_text(encoding="utf-8")


def commands_of(page):
    """The commands of the package that the blocks of a page show: [(sub-package, arguments)]."""
    found = []
    for block in re.findall(r"^```bash\n(.*?)^```$", page.read_text(encoding="utf-8"), re.M | re.S):
        for line in block.splitlines():
            line = line.split("  #")[0].split(" > ")[0].strip()
            if line.startswith("python -m drbenchmark."):
                module, *arguments = shlex.split(line)[2:]
                found.append((module.split(".")[1], arguments))
    return found


HELP = {}


def help_of(package, subcommand=None):
    """What a command, or one of its sub-commands, says of itself."""
    key = (package, subcommand)
    if key not in HELP:
        completed = python_m(f"drbenchmark.{package}.cli", *([subcommand] if subcommand else []), "--help")
        assert completed.returncode == 0, (key, completed.stderr[-2000:])
        HELP[key] = completed.stdout
    return HELP[key]


@pytest.mark.parametrize("page", PAGES + [REPO / "README.md", REPO / "recipes" / "README.md"], ids=page_ids)
def test_commands_of_a_page_are_the_ones_of_the_package(page):
    """The sub-commands, the tools and the options that a page shows exist: a page does not show what a command refuses."""
    from drbenchmark.tools import cli as tools_cli

    for package, arguments in commands_of(page):
        assert package in COMMANDS, (package, arguments)
        subcommand = None
        if package in WITH_SUBCOMMANDS and arguments and not arguments[0].startswith("-"):
            subcommand = arguments[0]
            assert re.search(rf"^\s+{re.escape(subcommand)}\s", help_of(package), re.M), (package, subcommand)
        if package == "tools":
            # A tool has its own options: its name is checked, and its options by its own help
            assert not arguments or arguments[0] in tools_cli.TOOLS or arguments[0] == "--help", arguments
            if arguments and arguments[0] in tools_cli.TOOLS:
                completed = python_m("drbenchmark.tools.cli", arguments[0], "--help")
                assert completed.returncode == 0, arguments
                HELP[("tools", arguments[0])] = completed.stdout
                subcommand = arguments[0]
            else:
                continue
        described = help_of(package, subcommand) if package != "tools" else HELP[("tools", subcommand)]
        options = [argument.split("=")[0] for argument in arguments if argument.startswith("--") and argument != "--help"]
        missing = [option for option in options if not re.search(rf"(^|[\s,\[]){re.escape(option)}([\s,\]=]|$)", described, re.M)]
        assert missing == [], (package, subcommand, arguments)


def test_pages_show_commands():
    """The test above would check nothing if the pages showed no command any more."""
    shown = {page.name: len(commands_of(page)) for page in PAGES}
    assert shown["corpus.md"] >= 8 and shown["model.md"] >= 10 and shown["train.md"] >= 5 and shown["tutorial.md"] >= 9
    assert sum(shown.values()) > 50
