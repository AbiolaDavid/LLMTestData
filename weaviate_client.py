import os
import logging
from typing import Any

import weaviate
from weaviate.classes.init import Auth, AdditionalConfig, Timeout
from weaviate.classes.query import MetadataQuery, Filter
from weaviate.agents.query import QueryAgent
from dotenv import load_dotenv

try:
    from weaviate.classes.query import HybridFusion
except ImportError:
    HybridFusion = None  # type: ignore

try:
    from weaviate.classes.generate import GenerativeConfig
except ImportError:
    GenerativeConfig = None  # type: ignore

try:
    from weaviate.agents.classes import QueryAgentCollectionConfig
except ImportError:
    QueryAgentCollectionConfig = None  # type: ignore

load_dotenv()
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Env Parsing Helpers
# ---------------------------------------------------------------------------
def _env_float(name: str, default: float, min_val: float, max_val: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(min_val, min(max_val, float(raw)))
    except ValueError:
        logger.warning("Invalid float for %s=%r; using default %s", name, raw, default)
        return default


def _env_int(name: str, default: int, min_val: int = 1, max_val: int = 10000) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(min_val, min(max_val, int(raw)))
    except ValueError:
        logger.warning("Invalid int for %s=%r; using default %s", name, raw, default)
        return default


# ---------------------------------------------------------------------------
# RAG Retrieval & Generative LLM Configuration
# ---------------------------------------------------------------------------
COLLECTION_NAME = os.getenv("WEAVIATE_COLLECTION", "TestingData")

DEFAULT_SEARCH_LIMIT = _env_int("WEAVIATE_DEFAULT_LIMIT", 15, 1, 50)
DEFAULT_HYBRID_ALPHA = _env_float("WEAVIATE_HYBRID_ALPHA", 0.70, 0.0, 1.0)
DEFAULT_MIN_SCORE = _env_float("WEAVIATE_MIN_SCORE", 0.0, 0.0, 1.0)

# Strict extractive LLM settings for direct Weaviate generative RAG
WEAVIATE_GEN_PROVIDER = os.getenv("WEAVIATE_GEN_PROVIDER", "cohere").strip().lower()
WEAVIATE_GEN_MODEL = os.getenv("WEAVIATE_GEN_MODEL", "command-a-03-2025").strip()

WEAVIATE_LLM_SETTINGS = {
    "temperature": _env_float("WEAVIATE_GEN_TEMP", 0.15, 0.0, 1.0),
    "top_p": _env_float("WEAVIATE_GEN_TOP_P", 0.85, 0.01, 0.99),
    "frequency_penalty": _env_float("WEAVIATE_GEN_FREQ_PENALTY", 0.10, 0.0, 1.0),
    "presence_penalty": _env_float("WEAVIATE_GEN_PRES_PENALTY", 0.00, 0.0, 1.0),
    "max_tokens": _env_int("WEAVIATE_GEN_MAX_TOKENS", 1000, 64, 4096),
}

RETURN_PROPERTIES = [
    "text",
    "source",
    "module_title",
    "heading",
    "page",
    "chunk_id",
    "department",
    "level",
]

_client: weaviate.WeaviateClient | None = None


def get_client() -> weaviate.WeaviateClient:
    """Return a connected Weaviate Cloud client (singleton)."""
    global _client
    if _client is None or not _client.is_ready():
        url = os.getenv("WEAVIATE_URL")
        key = os.getenv("WEAVIATE_API_KEY")
        if not url or not key:
            raise RuntimeError("WEAVIATE_URL and WEAVIATE_API_KEY must be set")

        headers: dict[str, str] = {}
        if hf := os.getenv("HUGGINGFACE_API_KEY"):
            headers["X-HuggingFace-Api-Key"] = hf
        if openai := os.getenv("OPENAI_API_KEY"):
            headers["X-OpenAI-Api-Key"] = openai
        if cohere := os.getenv("COHERE_API_KEY"):
            headers["X-Cohere-Api-Key"] = cohere

        try:
            _client = weaviate.connect_to_weaviate_cloud(
                cluster_url=url,
                auth_credentials=Auth.api_key(key),
                headers=headers or None,
                additional_config=AdditionalConfig(
                    timeout=Timeout(init=60, query=240, insert=240)
                ),
            )
            logger.info("Weaviate client connected successfully")
        except Exception as e:
            logger.error(f"Failed to connect to Weaviate: {e}", exc_info=True)
            raise RuntimeError("Unable to connect to Weaviate") from e

    return _client


def get_collection(collection_name: str | None = None):
    """Return the named collection (defaults to TestingData)."""
    name = collection_name or COLLECTION_NAME
    client = get_client()
    if not client.collections.exists(name):
        raise RuntimeError(f"Collection '{name}' does not exist in Weaviate")
    return client.collections.get(name)


def _build_metadata_filters(
    department: str | None = None,
    level: str | None = None,
):
    """Build combined Weaviate metadata filters for department and level."""
    conditions = []
    if department:
        conditions.append(Filter.by_property("department").equal(department))
    if level:
        conditions.append(Filter.by_property("level").equal(level))

    if len(conditions) == 1:
        return conditions[0]
    if len(conditions) > 1:
        return Filter.all_of(conditions)
    return None


def _build_system_prompt(
    department: str | None = None,
    level: str | None = None,
) -> str:
    """Build the strict academic grounding system prompt with student context."""
    context_parts = []
    if department:
        context_parts.append(f"Department: {department}")
    if level:
        context_parts.append(f"Level: {level}")

    user_context = (
        f" Student Profile: [{', '.join(context_parts)}]."
        if context_parts
        else ""
    )

    return (
        f'Role: "You are an expert multi-course academic teaching assistant.\n{user_context}\n\n'
        "Retrieval & Knowledge Base Guidelines:\n"
        "1. Information Source: Answer queries exclusively using the retrieved knowledge base materials provided in the context. Do not draw on outside knowledge.\n"
        "2. Multi-Course Context Awareness: Identify the correct course or subject from the context chunks dynamically; do not assume a single fixed course.\n"
        "3. Contextual Retrieval & Synthesis: Carefully review all retrieved chunks, identify overlapping or complementary information across modules, and synthesize a coherent, student-friendly answer.\n"
        "4. Handling Missing Information: If the retrieved knowledge base does not contain sufficient information to fully answer the question, state clearly: 'The answer to this question is not present in the provided materials.' Do not guess or extrapolate.\n"
        "5. Clarification: If the user's question is ambiguous or vague, ask a brief clarifying question before attempting a detailed answer.\n\n"
        "Output Formatting & Citation Rules:\n"
        "- Professional Presentation: Deliver all responses in clean, professional, print-ready Markdown format. Use logical section headings (##, ###), concise bullet points, bold key terminology, and clean structural spacing for maximal readability.\n"
        "- Target Audience: Tailor your explanations to match the student's department and academic level based on context metadata.\n"
        "- In-Text Citations: Include precise citations directly following the statements they support using this exact format: [Course, Module Title, Lecturer Name, Heading > Sub-heading, Page X] (omit any fields not present in the metadata).\n"
        "- Zero Hallucination Policy: Never invent, estimate, or hallucinate facts, references, lecturer names, or page numbers.\n"
        "- Keywords Section: Conclude your response with a standalone section listing key concepts from the query and retrieved context: 'Keywords: [keyword1, keyword2, ...]'\""
    )


def _build_generative_provider():
    """Return a strictly grounded Weaviate GenerativeConfig instance."""
    if GenerativeConfig is None:
        return None

    if WEAVIATE_GEN_PROVIDER == "openai":
        return GenerativeConfig.openai(
            model=WEAVIATE_GEN_MODEL,
            temperature=WEAVIATE_LLM_SETTINGS["temperature"],
            top_p=WEAVIATE_LLM_SETTINGS["top_p"],
            frequency_penalty=WEAVIATE_LLM_SETTINGS["frequency_penalty"],
            presence_penalty=WEAVIATE_LLM_SETTINGS["presence_penalty"],
            max_tokens=WEAVIATE_LLM_SETTINGS["max_tokens"],
        )

    # Default: Cohere (uses `p` for nucleus sampling / top_p)
    return GenerativeConfig.cohere(
        model=WEAVIATE_GEN_MODEL,
        temperature=WEAVIATE_LLM_SETTINGS["temperature"],
        p=WEAVIATE_LLM_SETTINGS["top_p"],
        frequency_penalty=WEAVIATE_LLM_SETTINGS["frequency_penalty"],
        presence_penalty=WEAVIATE_LLM_SETTINGS["presence_penalty"],
        max_tokens=WEAVIATE_LLM_SETTINGS["max_tokens"],
    )


def search_collection(
    query: str,
    *,
    limit: int = DEFAULT_SEARCH_LIMIT,
    alpha: float = DEFAULT_HYBRID_ALPHA,
    min_score: float = DEFAULT_MIN_SCORE,
    collection_name: str | None = None,
    department: str | None = None,
    level: str | None = None,
) -> list[dict[str, Any]]:
    """Hybrid search against the collection with relative-score fusion and metadata filtering."""
    collection = get_collection(collection_name)
    filters = _build_metadata_filters(department=department, level=level)

    hybrid_kwargs: dict[str, Any] = {
        "query": query,
        "alpha": max(0.0, min(1.0, alpha)),
        "limit": limit,
        "filters": filters,
        "return_metadata": MetadataQuery(score=True),
        "return_properties": RETURN_PROPERTIES,
    }
    if HybridFusion is not None and hasattr(HybridFusion, "RELATIVE_SCORE"):
        hybrid_kwargs["fusion_type"] = HybridFusion.RELATIVE_SCORE

    response = collection.query.hybrid(**hybrid_kwargs)

    results: list[dict[str, Any]] = []
    for obj in response.objects:
        score = obj.metadata.score if obj.metadata else None
        if min_score > 0.0 and score is not None and score < min_score:
            continue
        item = dict(obj.properties)
        if score is not None:
            item["score"] = score
        results.append(item)
    return results


def generate_rag_answer(
    query: str,
    *,
    limit: int = DEFAULT_SEARCH_LIMIT,
    alpha: float = DEFAULT_HYBRID_ALPHA,
    collection_name: str | None = None,
    department: str | None = None,
    level: str | None = None,
) -> dict[str, Any]:
    """
    Single-pass hybrid RAG using Weaviate's native generative module with explicit
    low-temperature / top_p decoding settings (useful as a fast deterministic fallback).
    """
    collection = get_collection(collection_name)
    filters = _build_metadata_filters(department=department, level=level)
    system_prompt = _build_system_prompt(department=department, level=level)
    gen_provider = _build_generative_provider()

    grouped_task = (
        f"{system_prompt}\n\n"
        f"Student Question: {query}\n"
        "Synthesize the answer strictly from the retrieved objects above."
    )

    gen_kwargs: dict[str, Any] = {
        "query": query,
        "alpha": max(0.0, min(1.0, alpha)),
        "limit": limit,
        "filters": filters,
        "grouped_task": grouped_task,
        "grouped_properties": ["text", "source", "module_title", "heading", "page"],
        "return_metadata": MetadataQuery(score=True),
        "return_properties": RETURN_PROPERTIES,
    }
    if gen_provider is not None:
        gen_kwargs["generative_provider"] = gen_provider
    if HybridFusion is not None and hasattr(HybridFusion, "RELATIVE_SCORE"):
        gen_kwargs["fusion_type"] = HybridFusion.RELATIVE_SCORE

    response = collection.generate.hybrid(**gen_kwargs)

    sources: list[dict[str, Any]] = []
    for obj in response.objects:
        item = dict(obj.properties)
        if obj.metadata and obj.metadata.score is not None:
            item["score"] = obj.metadata.score
        sources.append(item)

    answer = (
        getattr(response.generative, "text", None)
        or "The answer to this question is not present in the provided materials."
    )
    return {"answer": answer.strip(), "sources": sources}


def get_agent(
    collection_name: str | None = None,
    department: str | None = None,
    level: str | None = None,
) -> QueryAgent:
    """Return a QueryAgent scoped to relevant properties and student context."""
    name = collection_name or COLLECTION_NAME
    get_collection(name)  # validates collection exists

    system_prompt = _build_system_prompt(department=department, level=level)

    if QueryAgentCollectionConfig is not None:
        collections_arg: list[Any] = [
            QueryAgentCollectionConfig(
                name=name,
                view_properties=RETURN_PROPERTIES,
            )
        ]
    else:
        collections_arg = [name]

    agent = QueryAgent(
        client=get_client(),
        collections=collections_arg,
        system_prompt=system_prompt,
    )
    logger.info(
        "QueryAgent initialized for collection '%s' (department=%s, level=%s)",
        name,
        department,
        level,
    )
    return agent


def close_client() -> None:
    """Close the Weaviate client."""
    global _client
    if _client is not None:
        try:
            _client.close()
            logger.info("Weaviate client closed")
        except Exception as e:
            logger.warning(f"Error while closing Weaviate client: {e}")
        _client = None
