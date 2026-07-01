from __future__ import annotations

import json
import os

import pytest

from scg.spark.paths import ensure_scg_on_path

ensure_scg_on_path()


@pytest.fixture(scope="session")
def spark():
    from pyspark.sql import SparkSession
    s = (SparkSession.builder.master("local[1]").appName("test")
         .config("spark.sql.shuffle.partitions", "2")
         .config("spark.sql.execution.arrow.pyspark.enabled", "true")
         .config("spark.ui.enabled", "false")
         .config("spark.executorEnv.PYTHONPATH", os.environ.get("PYTHONPATH", ""))
         .getOrCreate())
    yield s
    s.stop()


_PEOPLE_P0 = """\
# Alice Johnson — Early Life

Alice Johnson was born in 1978 in Portland, Oregon. She grew up in a modest family
with two siblings and showed an early interest in science and mathematics.
Her parents, both teachers, encouraged her curiosity from a young age.

## Childhood and Education

During her school years Alice excelled in every subject she attempted.
She won the regional science fair three times before graduating high school.
Teachers remembered her as unusually driven and intellectually curious.

## University Studies

Alice attended MIT on a full scholarship where she studied computer science.
She graduated summa cum laude and was recruited by several top technology firms.
Her thesis on distributed systems was later published in a peer-reviewed journal.

## First Career Steps

After graduation Alice joined a startup in San Francisco focused on data infrastructure.
Within two years she rose to lead engineer, managing a team of twelve developers.
She filed her first patent for a novel indexing algorithm during this period.
"""

_PEOPLE_P1 = """\
# Alice Johnson — Research Career

Alice founded her own research lab in 2010 after leaving the startup world.
The lab specialized in knowledge graph construction and natural language processing.
She secured funding from three major technology foundations in the first year.

## Key Publications

Her landmark paper on graph embeddings attracted over two thousand citations.
She collaborated with universities across Europe and North America on joint projects.
The work led to a widely-used open-source library for semantic search.

## Awards and Recognition

Alice received the ACM Grace Hopper Award in 2018 for her contributions to computing.
She was named to MIT Technology Review's Innovators Under 40 list twice.
Her biography was featured in a popular science magazine read worldwide.

## Personal Life

Outside work Alice is an avid mountaineer and has climbed peaks on four continents.
She is married with two children and volunteers as a mentor for young women in STEM.
Alice often speaks at conferences about balancing research with family life.
"""

_SCI_P0 = """\
# Atomic Structure — Introduction

An atom is the fundamental unit of matter that defines a chemical element.
Each atom consists of a dense nucleus surrounded by a cloud of electrons.
The study of atomic structure underpins all of modern chemistry and physics.

## The Nucleus

The nucleus contains protons and neutrons bound together by the strong nuclear force.
Protons carry positive charge and determine the atomic number of an element.
Neutrons add mass without changing charge and can vary in count to form isotopes.

## Electron Configuration

Electrons occupy discrete energy levels arranged in shells around the nucleus.
The outermost shell, called the valence shell, governs chemical bonding behavior.
Elements in the same periodic group share valence electron configurations.

## Quantum Model

The Bohr model was superseded by quantum mechanics which describes electrons as wave functions.
Orbitals represent probability distributions rather than fixed circular paths.
The four quantum numbers fully characterize each electron's state in an atom.
"""

_SCI_P1 = """\
# Atomic Reactions and Bonding

Atoms interact through chemical and nuclear reactions to form compounds and release energy.
Chemical reactions involve rearrangement of electrons while nuclear reactions alter the nucleus.
Both types obey conservation laws for mass-energy, charge, and baryon number.

## Ionic Bonding

Ionic bonds form when one atom transfers electrons to another creating oppositely charged ions.
Sodium chloride is a classic example where sodium donates one electron to chlorine.
The resulting electrostatic attraction holds the crystal lattice together.

## Covalent Bonding

Covalent bonds arise when atoms share electron pairs to achieve stable configurations.
Water molecules form through covalent bonds between oxygen and two hydrogen atoms.
Bond strength and length depend on the number of shared pairs and atomic radii.

## Nuclear Reactions

Fission splits heavy nuclei releasing enormous energy as in uranium reactors.
Fusion combines light nuclei and powers stars including our own Sun.
Radioactive decay transforms unstable isotopes emitting alpha, beta, or gamma radiation.
"""

_PEOPLE_Q = [
    {
        "question": "Where was Alice Johnson born?",
        "question_type": ["single-fact"],
        "answer": "Portland, Oregon",
        "gold_statements": ["Alice Johnson was born in Portland, Oregon."],
        "ref_urls": [],
    },
    {
        "question": "Summarize Alice Johnson's career trajectory.",
        "question_type": "summary",
        "answer": "Alice moved from startup engineer to research lab founder.",
        "gold_statements": [
            "Alice joined a startup after MIT.",
            "She founded her own research lab in 2010.",
        ],
        "ref_urls": [],
    },
]

_SCI_Q = [
    {
        "question": "What determines the atomic number of an element?",
        "question_type": "single-fact",
        "answer": "The number of protons",
        "gold_statements": ["Protons carry positive charge and determine the atomic number."],
        "ref_urls": [],
    },
    {
        "question": "Summarize the main types of chemical bonding.",
        "question_type": "summary",
        "answer": "Ionic and covalent bonding differ in electron transfer vs sharing.",
        "gold_statements": [
            "Ionic bonds involve electron transfer.",
            "Covalent bonds involve electron sharing.",
        ],
        "ref_urls": [],
    },
]


@pytest.fixture()
def tiny_corpus(tmp_path):
    for domain, topic, p0, p1, questions in (
        ("people", "Alice", _PEOPLE_P0, _PEOPLE_P1, _PEOPLE_Q),
        ("sci", "Atoms", _SCI_P0, _SCI_P1, _SCI_Q),
    ):
        ref_dir = tmp_path / "corpus" / domain / topic / "reference_pages"
        ref_dir.mkdir(parents=True)
        (ref_dir / "p0.txt").write_text(p0, encoding="utf-8")
        (ref_dir / "p1.txt").write_text(p1, encoding="utf-8")
        qa_dir = tmp_path / "QA" / domain
        qa_dir.mkdir(parents=True)
        with (qa_dir / "questions.jsonl").open("w", encoding="utf-8") as f:
            for q in questions:
                f.write(json.dumps(q) + "\n")
    return str(tmp_path)
