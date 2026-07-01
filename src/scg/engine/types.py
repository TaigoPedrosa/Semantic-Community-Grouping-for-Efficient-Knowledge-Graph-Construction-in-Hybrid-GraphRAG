from __future__ import annotations

from pydantic import BaseModel, Field

Embedding = list[float]


class Chunk(BaseModel):
    id: str
    doc_id: str
    text: str
    order: int
    page: int | None = None
    parent_path: list[str] = Field(default_factory=list)


class Entity(BaseModel):
    name: str
    type: str
    attributes: dict[str, str] = Field(default_factory=dict)


class Relationship(BaseModel):
    source: str
    target: str
    relation: str
    description: str | None = None


class Triple(BaseModel):
    head: str
    relation: str
    tail: str


class Ontology(BaseModel):
    entity_types: list[str] = Field(default_factory=list)
    relation_types: list[str] = Field(default_factory=list)
    attribute_types: list[str] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    entities: list[Entity] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)
    triples: list[Triple] = Field(default_factory=list)
    summary: str = ""
    source_chunk_ids: list[str] = Field(default_factory=list)


class Community(BaseModel):
    id: str
    member_chunk_ids: list[str]
    label: str | None = None
    is_noise: bool = False
    extraction: ExtractionResult | None = None

    @property
    def size(self) -> int:
        return len(self.member_chunk_ids)
