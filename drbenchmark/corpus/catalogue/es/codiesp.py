"""CodiEsp: clinical cases in Spanish, coded by hand with the diagnoses and the procedures of the ICD-10.

CodiEsp (Clinical Case Coding in Spanish) has 1,000 clinical cases in Spanish of several medical
specialities, to which clinical coders gave the codes of the Spanish version of the ICD-10 (CIE-10):
the ones of its diagnoses (ICD-10-CM) and the ones of its procedures (ICD-10-PCS). It is the corpus
of the track of this name of CLEF eHealth 2020. The corpus is read where its authors distribute it,
the record 3837305 of Zenodo (CC BY 4.0), with its own splits: 500 cases to train, 250 to validate
and 250 to test.

Each of its two subsets has the codes of a subtrack:

- `diagnoses`: the codes of the diagnoses of a case, 11 on average, among 2,557;
- `procedures`: the codes of its procedures, 3 on average, among 870. A case may have none.

**A case has several codes, and most codes are rare**: 439 of the 1,143 codes of the diagnoses of
the test set are in no case of the training set. The track ranked the codes that a system gave to
a case; the tasks here give a case its set of codes, as the tasks whose examples have several
labels do, and their scores are the ones of such a task. The codes are in the column
`specialities`, which these tasks read. The positions of what justifies a code in the text, the
third subtrack, are not read, nor are the English translations of the cases.

    python -m drbenchmark.corpus.cli download CodiEsp

Its directory has, in `final_dataset_v4_to_publish/`, the directories `train/`, `dev/` and
`test/`, each with the text files of its cases (`text_files/`) and the tables of their codes
(`trainD.tsv` and `trainP.tsv` for the training set), as the archive `codiesp.zip` unpacks.
"""

import os

from ...base import Corpus
from ...sources import Zenodo

ROOT = "final_dataset_v4_to_publish"
ARCHIVE = {"codiesp.zip": "52b290233906a2eb589ac7b1d9429adeac88f6a9cae8b0d3c180504afbe61688"}
# The splits, by the names that the archive gives them: the validation set is the one that the corpus calls `dev`
SPLITS = {"train": "train", "validation": "dev", "test": "test"}
# The letter that ends the name of the table of the codes of each subset
TABLES = {"diagnoses": "D", "procedures": "P"}


class CodiEsp(Corpus):
    # The two subsets are made of the same archive
    source = Zenodo(3837305, {subset: ARCHIVE for subset in TABLES})
    licence = "cc-by-4.0"
    homepage = "https://zenodo.org/records/3837305"

    def convert(self, directory, subset=None):
        """A subset of the corpus, from the directory that its archive is unpacked in: its three splits, a case with its codes."""
        from ... import store

        if subset not in TABLES:
            raise ValueError(f"CodiEsp has no subset {subset}: its subsets are {', '.join(TABLES)}")
        examples = {}
        for split, name in SPLITS.items():
            texts, table = os.path.join(directory, ROOT, name, "text_files"), os.path.join(directory, ROOT, name, f"{name}{TABLES[subset]}.tsv")
            if not os.path.isdir(texts) or not os.path.isfile(table):
                raise FileNotFoundError(f"{table if os.path.isdir(texts) else texts} does not exist: the directory of CodiEsp has {ROOT}/{name}/, with the text files of its {split} "
                                        "set and the tables of their codes, as its archive codiesp.zip unpacks")
            cases = sorted(file[:-len(".txt")] for file in os.listdir(texts) if file.endswith(".txt"))
            codes = {case: [] for case in cases}
            with open(table, encoding="utf-8") as f:
                # A line of the table: a case, a tabulation, and one of its codes
                for line in f:
                    case, _, code = line.rstrip("\n").partition("\t")
                    if case in codes and code.strip() and code.strip() not in codes[case]:
                        codes[case].append(code.strip())
            examples[split] = []
            for case in cases:
                with open(os.path.join(texts, case + ".txt"), encoding="utf-8") as f:
                    examples[split].append({"id": case, "text": f.read().strip(), "specialities": codes[case]})
        # The classes are the codes that a case of any split has, in alphabetical order
        return store.build(examples, labels_columns=("specialities",))
