"""PDF ingestion: legal schema extraction, then entities written to Neo4j chunk by chunk.

Documents are processed one at a time. Progress is stored in the graph, so a document whose
ingestion stops part way (crash, restart, Ollama failure) is resumed by uploading the same
file again: only the chunks that are not done yet go to the model.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

import httpx
import neo4j
from neo4j_graphrag.components.embedder import TextChunkEmbedder
from neo4j_graphrag.components.entity_relation_extractor import LLMEntityRelationExtractor, fix_invalid_json
from neo4j_graphrag.components.graph_pruning import GraphPruning
from neo4j_graphrag.components.lexical_graph import LexicalGraphBuilder
from neo4j_graphrag.components.resolver import SinglePropertyExactMatchResolver
from neo4j_graphrag.components.schema import GraphSchema, SchemaFromTextExtractor
from neo4j_graphrag.components.text_splitters.fixed_size_splitter import FixedSizeSplitter
from neo4j_graphrag.components.types import (
    LexicalGraphConfig,
    Neo4jGraph,
    Neo4jNode,
    Neo4jRelationship,
    TextChunk,
)
from neo4j_graphrag.experimental.pipeline.exceptions import InvalidJSONError
from neo4j_graphrag.llm import LLMInterface
from neo4j_graphrag.neo4j_queries import upsert_node_query, upsert_relationship_query
from neo4j_graphrag.utils.version_utils import (
    get_version,
    is_version_5_23_or_above,
    is_version_5_24_or_above,
)
from pydantic import ValidationError

from .clients import ensure_model_context, make_document_embedder, make_extraction_llm
from .config import Settings
from .loaders import MarkdownPdfLoader
from .model_log import call_context
from .prompts import RESERVED_LABELS, LegalERExtractionTemplate, LegalSchemaExtractionTemplate

logger = logging.getLogger(__name__)

# If this many extraction calls in a row time out, Ollama is stuck rather than one chunk
# being bad, so the job stops instead of crawling through every remaining chunk.
MAX_CONSECUTIVE_TIMEOUTS = 3

# Progress markers, present only while a document is unfinished (removed when it completes).
# The "__" prefix keeps them out of API responses (see utils.public_properties).
#   Document.__ingestStatus     "extracting" until every chunk has been processed
#   Document.__extractionSchema the schema as JSON, so a resumed run uses the same types
#   Chunk.__extracted           true once that chunk's entities are in the graph


class IngestionError(Exception):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resume_hint(extracted: int, total: int) -> str:
    return f"Entities extracted from {extracted} of {total} chunks. Upload the same PDF again to continue."


@dataclass
class Job:
    id: str
    file_name: str
    file_path: Path
    file_hash: str
    file_size: int
    uploaded_at: str = field(default_factory=_now)
    status: str = "queued"  # queued | processing | done | incomplete | failed
    stage: str = "Waiting in queue"
    error: Optional[str] = None
    warning: Optional[str] = None  # job finished, but some chunks timed out
    finished_at: Optional[str] = None

    def metadata(self) -> dict[str, str]:
        """Properties stored on the Document node (PdfLoader expects string values)."""
        return {
            "documentId": self.id,
            "fileName": self.file_name,
            "fileHash": self.file_hash,
            "fileSize": str(self.file_size),
            "uploadedAt": self.uploaded_at,
        }

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("file_path")
        d.pop("file_hash")
        return d


# --------------------------------------------------------------------------------------
# Schema extraction
# --------------------------------------------------------------------------------------

_EXISTING_LABELS = """
MATCH (n:__Entity__)
UNWIND [l IN labels(n) WHERE NOT l STARTS WITH '__'] AS label
RETURN label, count(*) AS c ORDER BY c DESC LIMIT 30
"""

_EXISTING_REL_TYPES = """
MATCH (:__Entity__)-[r]->(:__Entity__)
RETURN type(r) AS type, count(*) AS c ORDER BY c DESC LIMIT 30
"""


def existing_schema_hint(driver: neo4j.Driver, s: Settings) -> str:
    """Describe the types already in the graph so new documents reuse the same labels."""
    labels, _, _ = driver.execute_query(_EXISTING_LABELS, database_=s.neo4j_database)
    rels, _, _ = driver.execute_query(_EXISTING_REL_TYPES, database_=s.neo4j_database)
    if not labels and not rels:
        return ""
    return (
        "Types that already exist in the knowledge graph (reuse these exact labels when they fit):\n"
        f"Node types: {', '.join(r['label'] for r in labels) or 'none'}\n"
        f"Relationship types: {', '.join(r['type'] for r in rels) or 'none'}"
    )


def sample_text(text: str, limit: int) -> str:
    """Start, middle and end of the document, so the schema sees more than the preamble."""
    if len(text) <= limit:
        return text
    part = limit // 3
    middle = len(text) // 2 - part // 2
    return "\n[...]\n".join([text[:part], text[middle : middle + part], text[-part:]])


def tidy_schema(schema: GraphSchema) -> GraphSchema:
    """Make an LLM-proposed schema safe and forgiving for a small local model.

    - drops reserved labels (Document, Chunk, Session, Message)
    - guarantees a ``name`` property (used for display and entity resolution)
    - allows extra properties and unlisted patterns, so valid facts aren't pruned
    - drops constraints, so a missing property never deletes an entity
    """
    node_types = []
    for nt in schema.node_types:
        if nt.label in RESERVED_LABELS:
            continue
        props = [{"name": p.name, "type": p.type, "description": p.description} for p in nt.properties]
        if not any(p["name"] == "name" for p in props):
            props.insert(0, {"name": "name", "type": "STRING", "description": ""})
        node_types.append(
            {"label": nt.label, "description": nt.description, "properties": props, "additional_properties": True}
        )
    labels = {nt["label"] for nt in node_types}
    relationship_types = [
        {
            "label": rt.label,
            "description": rt.description,
            "properties": [{"name": p.name, "type": p.type, "description": p.description} for p in rt.properties],
            "additional_properties": True,
        }
        for rt in schema.relationship_types
    ]
    patterns = [
        {"source": p.source, "relationship": p.relationship, "target": p.target}
        for p in schema.patterns
        if p.source in labels and p.target in labels
    ]
    return GraphSchema.model_validate(
        {
            "node_types": node_types,
            "relationship_types": relationship_types,
            "patterns": patterns,
            "additional_node_types": False,
            "additional_relationship_types": False,
            "additional_patterns": True,
        }
    )


async def extract_schema(llm: LLMInterface, driver: neo4j.Driver, s: Settings, text: str) -> GraphSchema:
    """Automatic schema extraction on a sample of the document.

    SimpleKGPipeline's built-in ``schema="EXTRACTED"`` mode sends the *whole* document in
    one prompt, which overflows a local model's context window. We run the same library
    component on a sample instead, add legal guidance, and tell it which types the graph
    already has, so every new document fits the existing graph. On failure the result is an
    empty schema, which means schema-free extraction (the library's ``"FREE"`` mode).
    """
    extractor = SchemaFromTextExtractor(llm=llm, prompt_template=LegalSchemaExtractionTemplate())
    try:
        hint = await asyncio.to_thread(existing_schema_hint, driver, s)
        schema = await extractor.run(text=sample_text(text, s.schema_sample_chars), examples=hint)
        schema = tidy_schema(schema)
    except Exception as exc:  # malformed JSON from the model, validation errors, ...
        logger.warning("Schema extraction failed (%s); continuing with schema-free extraction", exc)
        return GraphSchema.create_empty()
    if not schema.node_types:
        return GraphSchema.create_empty()
    logger.info(
        "Schema: nodes=%s relationships=%s",
        [n.label for n in schema.node_types],
        [r.label for r in schema.relationship_types],
    )
    return schema


# --------------------------------------------------------------------------------------
# Entity extraction
# --------------------------------------------------------------------------------------

# Property values the model may emit. Arrays are left out: Neo4j only stores arrays whose
# items share one type, so a mixed array would fail the chunk's write transaction.
_PROPERTY_VALUE = {"anyOf": [{"type": "string"}, {"type": "number"}, {"type": "boolean"}]}

# The shape of one chunk's answer, sent to Ollama as ``format``. With plain ``"json"`` the
# model sometimes added keys next to "properties" (e.g. "description", or
# "additional_properties" copied from the schema in the prompt), which the library's
# Neo4jGraph model (extra="forbid") rejects. Constrained decoding rules that out.
GRAPH_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "label": {"type": "string"},
                    "properties": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"],  # used for display and entity resolution
                        "additionalProperties": _PROPERTY_VALUE,
                    },
                },
                "required": ["id", "label", "properties"],
                "additionalProperties": False,
            },
        },
        "relationships": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string"},
                    "start_node_id": {"type": "string"},
                    "end_node_id": {"type": "string"},
                    "properties": {"type": "object", "additionalProperties": _PROPERTY_VALUE},
                },
                "required": ["type", "start_node_id", "end_node_id", "properties"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["nodes", "relationships"],
    "additionalProperties": False,
}

_Item = TypeVar("_Item", Neo4jNode, Neo4jRelationship)


def _valid_items(items: Any, model: type[_Item], kind: str, chunk_index: int) -> list[_Item]:
    """The items that validate as ``model``. The others are logged and dropped."""
    if not isinstance(items, list):
        items = []
    valid: list[_Item] = []
    rejected: list[tuple[Any, str]] = []
    for item in items:
        try:
            valid.append(model.model_validate(item))
        except ValidationError as exc:
            err = exc.errors()[0]
            rejected.append((item, f"{'.'.join(map(str, err['loc'])) or kind}: {err['msg']}"))
    if rejected:
        logger.warning(
            "Chunk %d: dropped %d of %d %s with an invalid format (first: %s)",
            chunk_index, len(rejected), len(items), kind, rejected[0][1],
        )
        logger.debug("Chunk %d: dropped %s: %s", chunk_index, kind, [item for item, _ in rejected])
    return valid


class LegalEntityRelationExtractor(LLMEntityRelationExtractor):
    """Entity extractor that keeps the valid part of an answer.

    The library validates a chunk's whole answer as one ``Neo4jGraph``, so one malformed
    node or relationship discards every entity of the chunk. That can still happen with
    constrained decoding when an answer is cut off at ``EXTRACTION_MAX_TOKENS``: json_repair
    closes the brackets, but the last object is incomplete. Here each node and relationship
    is validated on its own. Bad output never raises; it only drops entities.
    """

    async def extract_for_chunk(self, schema: GraphSchema, examples: str, chunk: TextChunk) -> Neo4jGraph:
        prompt = self.prompt_template.format(
            text=chunk.text, schema=schema.model_dump(exclude_none=True), examples=examples
        )
        with call_context(chunk=chunk.index):
            result = await self.llm.ainvoke(prompt)
        try:
            data = json.loads(fix_invalid_json(result.content))
        except (ValueError, InvalidJSONError):
            logger.warning("Chunk %d: the model's answer is not JSON; no entities kept", chunk.index)
            logger.debug("Chunk %d answer: %s", chunk.index, result.content)
            return Neo4jGraph()
        if not isinstance(data, dict):
            data = {}
        return Neo4jGraph(
            nodes=_valid_items(data.get("nodes"), Neo4jNode, "nodes", chunk.index),
            relationships=_valid_items(
                data.get("relationships"), Neo4jRelationship, "relationships", chunk.index
            ),
        )


# --------------------------------------------------------------------------------------
# Writing to Neo4j
# --------------------------------------------------------------------------------------

_LEXICAL_LABELS = LexicalGraphConfig().lexical_graph_node_labels

_CLEAR_TMP_IDS = """
UNWIND $ids AS id
MATCH (n:__KGBuilder__ {__tmp_internal_id: id})
SET n.__tmp_internal_id = NULL
"""

# Runs in the same transaction as a chunk's entities: links them to their chunk and marks
# the chunk as done, so the entities and the "done" flag are committed together or not at all.
_LINK_TO_CHUNK = """
MATCH (:Document {documentId: $documentId})<-[:FROM_DOCUMENT]-(c:Chunk {index: $index})
SET c.__extracted = true
WITH c
UNWIND $ids AS id
MATCH (e:__KGBuilder__ {__tmp_internal_id: id})
MERGE (e)-[:FROM_CHUNK]->(c)
"""


class GraphWriter:
    """Writes one ``Neo4jGraph`` in a single transaction, using the library's own Cypher.

    The library's ``Neo4jWriter`` commits nodes and relationships in separate transactions
    and then clears the temporary ids of every node in the database. Writing chunk by chunk
    needs each write to be all-or-nothing, so a crash never leaves a chunk half written or
    marked done without its entities.
    """

    def __init__(self, driver: neo4j.Driver, database: str) -> None:
        self._driver = driver
        self._database = database
        version, _, _ = get_version(driver, database)
        self._node_query = upsert_node_query(
            support_variable_scope_clause=is_version_5_23_or_above(version),
            support_dynamic_labels=is_version_5_24_or_above(version),
        )
        self._rel_query = upsert_relationship_query(
            support_variable_scope_clause=is_version_5_23_or_above(version)
        )
        driver.execute_query(
            "CREATE INDEX __entity__tmp_internal_id IF NOT EXISTS "
            "FOR (n:__KGBuilder__) ON (n.__tmp_internal_id)",
            database_=database,
        )

    @staticmethod
    def _node_row(node: Neo4jNode) -> dict[str, Any]:
        """Same row shape as Neo4jWriter: extracted entities also get the __Entity__ label."""
        row = node.model_dump()
        row["labels"] = [node.label] if node.label in _LEXICAL_LABELS else [node.label, "__Entity__"]
        return row

    def write(self, graph: Neo4jGraph, link_to_chunk: Optional[dict[str, Any]] = None) -> None:
        """Write ``graph`` in one transaction. With ``link_to_chunk`` ({documentId, index}),
        also link its nodes to that chunk and mark the chunk done."""
        with self._driver.session(database=self._database) as session:
            session.execute_write(self.write_in, graph, link_to_chunk)

    def write_in(
        self, tx: neo4j.ManagedTransaction, graph: Neo4jGraph, link_to_chunk: Optional[dict[str, Any]] = None
    ) -> None:
        """The writes of :meth:`write`, inside the caller's transaction."""
        ids = [n.id for n in graph.nodes]
        if graph.nodes:
            tx.run(self._node_query, rows=[self._node_row(n) for n in graph.nodes]).consume()
        if graph.relationships:
            tx.run(self._rel_query, rows=[r.model_dump() for r in graph.relationships]).consume()
        if link_to_chunk is not None:
            tx.run(_LINK_TO_CHUNK, ids=ids, **link_to_chunk).consume()
        if ids:
            tx.run(_CLEAR_TMP_IDS, ids=ids).consume()


# --------------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------------

_PROGRESS = """
MATCH (d:Document {documentId: $id})
WHERE NOT d:__Entity__
OPTIONAL MATCH (d)<-[:FROM_DOCUMENT]-(c:Chunk)
WITH d, c ORDER BY c.index
RETURN d.__ingestStatus AS status, d.__extractionSchema AS schema, count(c) AS total,
       [x IN collect(c) WHERE x.__extracted IS NULL | {index: x.index, text: x.text}] AS pending
"""

_FINISH = """
MATCH (d:Document {documentId: $id})
REMOVE d.__ingestStatus, d.__extractionSchema
WITH d
MATCH (d)<-[:FROM_DOCUMENT]-(c:Chunk)
REMOVE c.__extracted
"""

_DOCUMENT_COUNTS = """
MATCH (d:Document {documentId: $id})
OPTIONAL MATCH (d)<-[:FROM_DOCUMENT]-(c:Chunk)
OPTIONAL MATCH (c)<-[:FROM_CHUNK]-(e:__Entity__)
RETURN count(DISTINCT c) AS chunks, count(DISTINCT e) AS entities
"""


def _read_progress(
    driver: neo4j.Driver, s: Settings, doc_id: str
) -> Optional[tuple[GraphSchema, list[TextChunk], int]]:
    """Schema, chunks still to process and total chunks of a stored document, or None if new."""
    records, _, _ = driver.execute_query(_PROGRESS, id=doc_id, database_=s.neo4j_database)
    if not records:
        return None
    r = records[0]
    if r["status"] is None:  # already complete
        return GraphSchema.create_empty(), [], r["total"]
    schema = GraphSchema.model_validate_json(r["schema"]) if r["schema"] else GraphSchema.create_empty()
    pending = [TextChunk(text=c["text"], index=c["index"]) for c in r["pending"]]
    return schema, pending, r["total"]


async def _start_document(
    path: Path,
    metadata: dict[str, str],
    s: Settings,
    driver: neo4j.Driver,
    writer: GraphWriter,
    on_stage: Callable[[str], None],
) -> tuple[GraphSchema, list[TextChunk], int]:
    """Read, split and embed a new PDF, then write its Document and Chunk nodes.

    After this the document is already searchable by text. Entities are added afterwards.
    """
    on_stage("Reading PDF")
    loaded = await MarkdownPdfLoader().run(filepath=str(path), metadata=metadata)
    if not loaded.text.strip():
        raise IngestionError("No text found in the PDF. Scanned (image-only) PDFs need OCR first.")

    on_stage("Loading model")
    await asyncio.to_thread(ensure_model_context, s)
    on_stage("Extracting schema")
    schema = await extract_schema(make_extraction_llm(s, purpose="schema"), driver, s, loaded.text)

    on_stage("Splitting into chunks")
    splitter = FixedSizeSplitter(chunk_size=s.chunk_size, chunk_overlap=s.chunk_overlap)
    chunks = await splitter.run(text=loaded.text)
    on_stage(f"Embedding {len(chunks.chunks)} chunks")
    chunks = await TextChunkEmbedder(embedder=make_document_embedder(s)).run(text_chunks=chunks)

    on_stage("Writing chunks to Neo4j")
    document_info = loaded.document_info.model_copy(
        update={
            "metadata": {
                **(loaded.document_info.metadata or {}),
                "__ingestStatus": "extracting",
                "__extractionSchema": schema.model_dump_json(),
            }
        }
    )
    lexical = await LexicalGraphBuilder().run(text_chunks=chunks, document_info=document_info)
    await asyncio.to_thread(writer.write, lexical.graph)
    return schema, chunks.chunks, len(chunks.chunks)


async def _extract_chunks(
    chunks: list[TextChunk],
    total: int,
    schema: GraphSchema,
    doc_id: str,
    s: Settings,
    writer: GraphWriter,
    on_stage: Callable[[str], None],
) -> int:
    """Extract entities from each chunk and commit them as soon as that chunk is done.

    Returns how many chunks timed out. They are not marked done, so the next run retries them.
    """
    extractor = LegalEntityRelationExtractor(
        llm=make_extraction_llm(s, output_schema=GRAPH_OUTPUT_SCHEMA),
        prompt_template=LegalERExtractionTemplate(),
    )
    pruner = GraphPruning()
    done, timed_out, in_a_row = total - len(chunks), 0, 0
    remaining = iter(chunks)
    on_stage(f"Extracting entities: {done} of {total} chunks")

    async def worker() -> None:
        nonlocal done, timed_out, in_a_row
        for chunk in remaining:  # shared iterator: each chunk goes to exactly one worker
            try:
                graph = await extractor.extract_for_chunk(schema, "", chunk)
            except httpx.TimeoutException:
                # A local model can loop on one chunk; skip it instead of failing the document.
                timed_out += 1
                in_a_row += 1
                if in_a_row >= MAX_CONSECUTIVE_TIMEOUTS:
                    logger.error("%d model calls in a row timed out; stopping this document", in_a_row)
                    raise
                logger.warning("Chunk %d timed out; it will be retried on the next run", chunk.index)
                continue
            in_a_row = 0
            extractor.update_ids(graph, chunk)  # node ids unique across chunks, as the library does
            if graph.nodes:
                graph = (await pruner.run(graph=graph, schema=schema)).graph
            await asyncio.to_thread(writer.write, graph, {"documentId": doc_id, "index": chunk.index})
            done += 1
            on_stage(f"Extracting entities: {done} of {total} chunks")
            if done % 25 == 0:
                logger.info("Extracted %d of %d chunks", done, total)

    try:
        async with asyncio.TaskGroup() as group:
            for _ in range(max(1, s.extraction_concurrency)):
                group.create_task(worker())
    except ExceptionGroup as eg:  # report the real error, not "unhandled errors in a TaskGroup"
        raise eg.exceptions[0] from None
    return timed_out


async def ingest_pdf(
    path: Path,
    metadata: dict[str, str],
    s: Settings,
    driver: neo4j.Driver,
    on_stage: Callable[[str], None] = lambda _stage: None,
) -> dict[str, int]:
    """Parse one PDF and merge its entities and relationships into the graph.

    Chunks and embeddings are written first. Entities are then written chunk by chunk, each
    in its own transaction, so an interruption loses at most the chunks being processed at
    that moment. If ``metadata["documentId"]`` names an unfinished document, this resumes it.
    """
    # Tasks and threads started below inherit this, so the model call log names the document.
    with call_context(document=metadata.get("fileName", path.name)):
        return await _ingest_pdf(path, metadata, s, driver, on_stage)


async def _ingest_pdf(
    path: Path,
    metadata: dict[str, str],
    s: Settings,
    driver: neo4j.Driver,
    on_stage: Callable[[str], None],
) -> dict[str, int]:
    doc_id = metadata["documentId"]
    writer = await asyncio.to_thread(GraphWriter, driver, s.neo4j_database)
    progress = await asyncio.to_thread(_read_progress, driver, s, doc_id)
    if progress is None:
        schema, pending, total = await _start_document(path, metadata, s, driver, writer, on_stage)
    else:
        schema, pending, total = progress
        logger.info("Resuming %s: %d of %d chunks left", path.name, len(pending), total)
        on_stage("Loading model")
        await asyncio.to_thread(ensure_model_context, s)

    timed_out = await _extract_chunks(pending, total, schema, doc_id, s, writer, on_stage)

    on_stage("Merging duplicate entities")
    await SinglePropertyExactMatchResolver(driver=driver, neo4j_database=s.neo4j_database).run()
    if not timed_out:
        await asyncio.to_thread(driver.execute_query, _FINISH, id=doc_id, database_=s.neo4j_database)

    records, _, _ = driver.execute_query(_DOCUMENT_COUNTS, id=doc_id, database_=s.neo4j_database)
    counts = {"chunks": records[0]["chunks"], "entities": records[0]["entities"]} if records else {}
    counts["timed_out"] = timed_out
    if timed_out:
        logger.warning(
            "%s: %d of %d chunks timed out; upload the same PDF again to retry them",
            path.name, timed_out, total,
        )
    if not counts.get("chunks"):
        raise IngestionError("The pipeline finished but no chunks were written to Neo4j.")
    return counts


# --------------------------------------------------------------------------------------
# Background queue
# --------------------------------------------------------------------------------------

_DOCUMENTS = """
MATCH (d:Document)
WHERE d.documentId IS NOT NULL AND NOT d:__Entity__
OPTIONAL MATCH (d)<-[:FROM_DOCUMENT]-(c:Chunk)
OPTIONAL MATCH (c)<-[:FROM_CHUNK]-(e:__Entity__)
RETURN d.documentId AS id, d.fileName AS fileName, d.uploadedAt AS uploadedAt,
       d.fileSize AS fileSize, d.__ingestStatus IS NULL AS complete,
       count(DISTINCT c) AS chunks, count(DISTINCT e) AS entities,
       count(DISTINCT CASE WHEN c.__extracted THEN c END) AS extracted
"""

_FIND_BY_HASH = """
MATCH (d:Document {fileHash: $hash})
WHERE NOT d:__Entity__
RETURN d.documentId AS id, d.fileName AS fileName, d.uploadedAt AS uploadedAt,
       d.__ingestStatus IS NULL AS complete
ORDER BY complete DESC
LIMIT 1
"""


class IngestionService:
    """Queues uploaded PDFs and ingests them one at a time.

    One at a time keeps the local GPU from being overloaded and avoids two entity
    resolution passes merging the same nodes concurrently. Each job runs in a worker
    thread with its own event loop, because the pipeline makes blocking driver calls.
    """

    def __init__(self, settings: Settings, driver: neo4j.Driver) -> None:
        self._s = settings
        self._driver = driver
        self._jobs: dict[str, Job] = {}
        self._queue: Optional[asyncio.Queue[str]] = None
        self._worker: Optional[asyncio.Task[None]] = None

    async def start(self) -> None:
        self._s.upload_dir.mkdir(parents=True, exist_ok=True)
        self._queue = asyncio.Queue()
        self._worker = asyncio.create_task(self._run_worker())

    async def stop(self) -> None:
        if self._worker:
            self._worker.cancel()

    # ---- submission -------------------------------------------------------------------

    def _find_by_hash(self, file_hash: str) -> Optional[dict[str, Any]]:
        records, _, _ = self._driver.execute_query(
            _FIND_BY_HASH, hash=file_hash, database_=self._s.neo4j_database
        )
        return dict(records[0]) if records else None

    def find_duplicate(self, file_hash: str) -> Optional[str]:
        """Name of a finished, queued or running document with the same content.

        An unfinished document in the graph is not a duplicate: uploading it again resumes it.
        """
        for job in self._jobs.values():
            if job.file_hash == file_hash and job.status in ("queued", "processing", "done"):
                return job.file_name
        found = self._find_by_hash(file_hash)
        return found["fileName"] if found and found["complete"] else None

    def find_incomplete(self, file_hash: str) -> Optional[dict[str, Any]]:
        """The unfinished document with this content ({id, fileName, uploadedAt}), if any."""
        found = self._find_by_hash(file_hash)
        return found if found and not found["complete"] else None

    def submit(self, file_name: str, data: bytes, file_hash: str) -> Job:
        assert self._queue is not None, "IngestionService.start() was not called"
        resume = self.find_incomplete(file_hash)
        doc_id = resume["id"] if resume else uuid.uuid4().hex
        path = self._s.upload_dir / f"{doc_id}.pdf"
        path.write_bytes(data)
        job = Job(id=doc_id, file_name=file_name, file_path=path, file_hash=file_hash, file_size=len(data))
        if resume:  # keep the stored document's name and date, so the list shows one entry
            job.file_name = resume["fileName"] or file_name
            job.uploaded_at = resume["uploadedAt"] or job.uploaded_at
            job.stage = "Waiting in queue (resuming)"
        self._jobs[doc_id] = job
        self._queue.put_nowait(doc_id)
        return job

    # ---- status -----------------------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        jobs = list(self._jobs.values())
        current = next((j for j in jobs if j.status == "processing"), None)
        return {
            "queued": sum(j.status == "queued" for j in jobs),
            "processing": sum(j.status == "processing" for j in jobs),
            "current": {"file_name": current.file_name, "stage": current.stage} if current else None,
        }

    def list_documents(self) -> list[dict[str, Any]]:
        """Documents stored in Neo4j merged with in-memory job state."""
        records, _, _ = self._driver.execute_query(_DOCUMENTS, database_=self._s.neo4j_database)
        docs: dict[str, dict[str, Any]] = {
            r["id"]: {
                "id": r["id"],
                "file_name": r["fileName"],
                "file_size": int(r["fileSize"] or 0),
                "uploaded_at": r["uploadedAt"],
                "status": "done" if r["complete"] else "incomplete",
                "stage": None,
                "error": None,
                "warning": None if r["complete"] else _resume_hint(r["extracted"], r["chunks"]),
                "chunks": r["chunks"],
                "entities": r["entities"],
            }
            for r in records
        }
        # The graph is the source of truth for finished and unfinished documents. Jobs add
        # what the graph cannot know: queued or running work, and why a run failed.
        for job in self._jobs.values():
            entry = docs.get(job.id)
            if entry is None:  # nothing written yet (queued, early stages, or failed early)
                docs[job.id] = {**job.to_dict(), "chunks": 0, "entities": 0}
            elif job.status in ("queued", "processing"):
                entry.update(status=job.status, stage=job.stage, warning=None)
            elif job.status == "failed":
                entry["error"] = job.error  # its saved progress keeps it "incomplete"
        return sorted(docs.values(), key=lambda d: d.get("uploaded_at") or "", reverse=True)

    # ---- worker -----------------------------------------------------------------------

    async def _run_worker(self) -> None:
        assert self._queue is not None
        while True:
            doc_id = await self._queue.get()
            try:
                await asyncio.to_thread(self._process, self._jobs[doc_id])
            finally:
                self._queue.task_done()

    def _process(self, job: Job) -> None:
        job.status = "processing"

        def set_stage(stage: str) -> None:
            job.stage = stage

        logger.info("Ingesting %s (%s)", job.file_name, job.id)
        try:
            counts = asyncio.run(ingest_pdf(job.file_path, job.metadata(), self._s, self._driver, set_stage))
        except Exception as exc:
            logger.exception("Ingestion failed for %s", job.file_name)
            job.status, job.stage, job.error = "failed", None, f"{type(exc).__name__}: {exc}"
        else:
            logger.info("Ingested %s: %s", job.file_name, counts)
            job.stage = None
            if counts.get("timed_out"):
                job.status = "incomplete"
                job.warning = (
                    f"{counts['timed_out']} chunk(s) timed out. "
                    "Upload the same PDF again to retry them."
                )
            else:
                job.status = "done"
        job.finished_at = _now()
