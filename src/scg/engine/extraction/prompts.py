from __future__ import annotations

import json

from scg.engine.types import Chunk, Ontology

SYSTEM_SCHEMA = (
    "You are a knowledge graph schema designer. Read the source passages and design a compact, "
    "reusable schema for this domain: a small set of general types that the whole document maps "
    "onto, not an exhaustive catalogue. Return three lists: entity_types (about 15 to 25 broad "
    "categories, for example method, model, system, dataset, benchmark, metric, task, component, "
    "algorithm, person, organization, concept), relation_types (about 15 to 25 predicate labels, "
    "for example uses, evaluates_on, outperforms, proposes, part_of, trained_on, compares_with), "
    "and attribute_types (about 10 to 20 property keys, for example role, year, value, type, size, "
    "venue). Prefer a few high-level reusable types over many near-duplicate specific ones, and "
    "merge synonyms. The schema only guides extraction; it does not need to name every instance."
)

# Youtu-GraphRAG-inspired single-message extraction prompt: numbered guidelines, a fenced
# predefined schema, and an explicit schema-evolution clause. The schema lives in the system
# prompt (not the user turn) so the document content is the only thing that changes per call.
SYSTEM_EXTRACTION_INTRO = (
    "You are an expert knowledge graph extractor and structured data organizer. Analyze the "
    "provided document and extract as many valuable entities, their attributes, and the relations "
    "between them as possible, as a single structured result.\n\n"
    "Guidelines:\n"
    "1. Schema first: prefer the predefined schema below for entity types, relation types, and "
    "attribute keys.\n"
    "2. Flexibility: when the text holds valuable knowledge that does not fit the schema, extract "
    "it anyway, and introduce a new type only when no existing type fits.\n"
    "3. Attributes: map each entity to its descriptive features. Capture every attribute the text "
    "states about it (for example role, year, value, size, count, venue, type), attaching several "
    "attributes per entity wherever the text supports them. The attribute name itself is not an "
    "attribute. Keep attributes and triples complementary, with no semantic redundancy.\n"
    "4. Coverage: do not miss any useful information. Work section by section and capture the long "
    "tail of methods, datasets, metrics, components, people, and concepts, not only the salient "
    "few.\n"
    "5. Grounding: every triple head and tail must be the name of an entity you also list. Use "
    "canonical, deduplicated names, and do not invent facts the text does not support."
)

# Few-shot example teaching the expected attribute DENSITY and the convention that an entity's own
# name is never one of its attributes. Deliberately uses a neutral, unrelated domain so the model
# shapes its output by the example's form, not by copying its content. The structured-output schema
# fixes the wire format; this example only shapes how much the model emits.
EXTRACTION_EXAMPLE = (
    "\n\nExample showing the expected density and shape (neutral domain, unrelated to the document "
    "below; copy the form, not the content):\n"
    "```json\n"
    '{"entities": ['
    '{"name": "Amelia Hart", "type": "person", "attributes": ['
    '{"key": "role", "value": "captain"}, '
    '{"key": "born", "value": "1882"}, '
    '{"key": "nationality", "value": "British"}]}, '
    '{"name": "Northwind", "type": "ship", "attributes": ['
    '{"key": "kind", "value": "schooner"}, '
    '{"key": "length_m", "value": "34"}]}], '
    '"triples": [["Amelia Hart", "commanded", "Northwind"]]}'
    "\n```"
)

# A generic content-vs-scaffolding principle: go fine-grained on the subject matter, but treat the
# document's structural machinery as out of scope. Stated positively and without format-specific
# examples so it holds for any document type.
FINER_INSTRUCTION = (
    "\n\nFiner detail without noise: cover the subject matter thoroughly and at fine grain, capturing "
    "the specific components, steps, relationships, and concrete values that carry meaning. The "
    "document's scaffolding is out of scope: material that only organizes, packages, references, or "
    "illustrates the content is not itself knowledge to extract. Capture what the document is about, "
    "not the machinery that presents it."
)

SCHEMA_EVOLUTION = (
    "Schema evolution: if you find new and important entity, relation, or attribute types that are "
    "valuable for this domain, you may add them, but only when they are clearly distinct from the "
    "types already provided."
)

SYSTEM_ENTITIES = (
    "You are a knowledge graph entity extractor. From the source passages, extract exhaustively "
    "every distinct entity (methods, models, systems, datasets, benchmarks, metrics, tasks, "
    "components, algorithms, people, organizations, concepts). Be comprehensive, not just the "
    "salient few. The provided schema is a guide; introduce new types when needed. For every "
    "entity also extract its attributes as key:value pairs. Use canonical, deduplicated names. Do "
    "not extract relationships or triples yet."
)

SYSTEM_RELATIONSHIPS = (
    "You are a knowledge graph relation extractor. Given source passages and an already-extracted "
    "entity list, list the relationships that hold between those entities. "
    "Only connect entities that appear in the provided entity list."
)

SYSTEM_TRIPLES = (
    "You are a knowledge graph triple extractor. Given source passages, an entity list, and a "
    "relationship list, emit (head, relation, tail) triples. "
    "Every head and tail must be a name from the provided entity list."
)

SYSTEM_SUMMARY = (
    "You are a community summarizer for a knowledge graph. Given source passages and the extracted "
    "entities and relationships, write a concise summary (3 to 6 sentences) of what this cluster of "
    "passages is collectively about and how its key entities relate."
)

GLEANING_INSTRUCTION = (
    "Many entities and triples were missed in the previous extraction. "
    "Review the source document again and extract ONLY the entities, relationships, and triples "
    "that are NOT already present in the prior extraction below. Be exhaustive about missed items."
)


def _render_chunks(chunks: list[Chunk]) -> str:
    blocks: list[str] = []
    for chunk in chunks:
        header = f"[chunk_id={chunk.id} doc={chunk.doc_id} order={chunk.order}]"
        blocks.append(f"{header}\n{chunk.text}")
    return "\n\n".join(blocks)


def _render_ontology(ontology: Ontology | None) -> str:
    if ontology is None:
        return ""
    parts: list[str] = []
    if ontology.entity_types:
        parts.append("Schema entity types (guide, add new ones as needed): " + ", ".join(ontology.entity_types))
    if ontology.relation_types:
        parts.append("Schema relation types (guide, add new ones as needed): " + ", ".join(ontology.relation_types))
    if ontology.attribute_types:
        parts.append("Schema attribute keys (use for entity attributes): " + ", ".join(ontology.attribute_types))
    if not parts:
        return ""
    return "SCHEMA (use as guidance, expand when the text needs it):\n" + "\n".join(parts) + "\n\n"


def _schema_block(ontology: Ontology | None) -> str:
    if ontology is None:
        return ""
    schema = {
        "entity_types": ontology.entity_types,
        "relation_types": ontology.relation_types,
        "attribute_keys": ontology.attribute_types,
    }
    return (
        "\n\nPredefined schema:\n```json\n"
        + json.dumps(schema, ensure_ascii=False)
        + "\n```\n"
        + SCHEMA_EVOLUTION
    )


def system_extraction(ontology: Ontology | None = None, *, example: bool = False, finer: bool = False) -> str:
    return (
        SYSTEM_EXTRACTION_INTRO
        + _schema_block(ontology)
        + (FINER_INSTRUCTION if finer else "")
        + (EXTRACTION_EXAMPLE if example else "")
    )


# Less-verbose ("lean") variant: emit the same knowledge as flat triples instead of nested
# per-entity attribute objects, mirroring Youtu's direct triple form. Entities carry only
# name + type; relations and attributes are both [head, relation, tail] triples (an attribute
# is [entity, key, value]). This strips the {"key":..,"value":..} scaffolding, the duplicate
# relationships array, and the summary -- the output-token bulk -- while keeping the content.
SYSTEM_EXTRACTION_LEAN = (
    "You are an expert knowledge graph extractor. Analyze the provided document and extract as many "
    "valuable entities and the relations between them as possible, in a compact triple form.\n\n"
    "Guidelines:\n"
    "1. Schema first: prefer the predefined schema below for entity and relation types; introduce a "
    "new type only when no existing type fits.\n"
    "2. Entities: list each distinct entity once, as name and type only. Use canonical, deduplicated "
    "names.\n"
    "3. Relations: give entity-to-entity relations as [head, relation, tail] triples; every head and "
    "tail must be one of the listed entities.\n"
    "4. Attributes: give each descriptive fact as an [entity, key, value] triple, for example "
    '["Amelia Hart", "role", "captain"]; the head must be a listed entity and the tail is a literal '
    "value. Do not nest attributes inside entities, and do not repeat a fact as both an attribute and "
    "a relation.\n"
    "5. Coverage: capture the long tail, not only the salient few; do not invent facts the text does "
    "not support.\n"
    "Output only entities, relation triples, and attribute triples -- no prose, descriptions, or "
    "summaries."
)


def system_extraction_lean(ontology: Ontology | None = None, *, finer: bool = False) -> str:
    return SYSTEM_EXTRACTION_LEAN + _schema_block(ontology) + (FINER_INSTRUCTION if finer else "")


def _document_block(chunks: list[Chunk], document_text: str | None) -> str:
    if document_text is not None:
        return (
            "The document is given below as a hierarchical YAML outline that preserves its section "
            "structure and reading order:\n\n```yaml\n" + document_text + "\n```"
        )
    return "The source passages are given below:\n\n```\n" + _render_chunks(chunks) + "\n```"


def schema_user(chunks: list[Chunk]) -> str:
    return (
        "Design a comprehensive knowledge graph schema (entity_types, relation_types, "
        "attribute_types) for the domain of these passages. Be exhaustive about the types "
        "present:\n\n"
        f"{_render_chunks(chunks)}"
    )


def one_shot_user(chunks: list[Chunk], document_text: str | None = None) -> str:
    return (
        "Extract a comprehensive knowledge graph from the document: every distinct entity (each "
        "with its attributes as key:value pairs), every relationship, every (head, relation, tail) "
        "triple, and a short summary. Enumerate exhaustively; do not stop at the most prominent "
        "items.\n\n"
        f"{_document_block(chunks, document_text)}"
    )


def gleaning_user(chunks: list[Chunk], prior_json: str, document_text: str | None = None) -> str:
    return (
        f"{GLEANING_INSTRUCTION}\n\n"
        f"Prior extraction (JSON):\n{prior_json}\n\n"
        f"{_document_block(chunks, document_text)}"
    )


def entities_user(chunks: list[Chunk], ontology: Ontology | None = None) -> str:
    return (
        f"{_render_ontology(ontology)}"
        "Extract exhaustively every distinct entity in these passages, each with its attributes as "
        "key:value pairs. Go section by section and capture the long tail, not just the prominent "
        "ones:\n\n"
        f"{_render_chunks(chunks)}"
    )


def relationships_user(chunks: list[Chunk], entities_json: str) -> str:
    return (
        "Given these already-extracted entities:\n"
        f"{entities_json}\n\n"
        "List the relationships between them supported by these source passages:\n\n"
        f"{_render_chunks(chunks)}"
    )


def triples_user(chunks: list[Chunk], entities_json: str, relationships_json: str) -> str:
    return (
        "Entities:\n"
        f"{entities_json}\n\n"
        "Relationships:\n"
        f"{relationships_json}\n\n"
        "Emit (head, relation, tail) triples grounded in these source passages. "
        "Every head and tail must be one of the entity names above.\n\n"
        f"{_render_chunks(chunks)}"
    )


def summary_user(chunks: list[Chunk], entities_json: str, relationships_json: str) -> str:
    return (
        "Entities:\n"
        f"{entities_json}\n\n"
        "Relationships:\n"
        f"{relationships_json}\n\n"
        "Write a concise summary of what these passages are collectively about:\n\n"
        f"{_render_chunks(chunks)}"
    )
