import json
import time
import hashlib
import sys

from pathlib import Path
from datetime import datetime, timezone

import chromadb

from sqlalchemy import text

# 1. PATH CONFIGURATION

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

from scripts.database import engine

from genai.embeddings import (
    generate_embedding,
    generate_batch_embeddings,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_DIMENSION
)

CHROMA_DIR = BASE_DIR / "chroma_db"

REPORT_DIR = BASE_DIR / "reports"

COLLECTION_NAME = "monitoring_incidents_minilm_v1"

TOP_K = 5

SYNC_BATCH_SIZE = 100

# 2. INITIALIZE CHROMADB

def initialize_vector_store():

    CHROMA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_or_create_collection(

        name=COLLECTION_NAME,

        embedding_function=None,

        metadata={

            "hnsw:space": "cosine",

            "embedding_model":
                EMBEDDING_MODEL_NAME,

            "embedding_dimension":
                EMBEDDING_DIMENSION
        }
    )

    metadata = collection.metadata or {}

    if metadata.get("embedding_model") != (
        EMBEDDING_MODEL_NAME
    ):

        raise ValueError(
            "Collection uses a different embedding model."
        )

    print("ChromaDB initialized successfully.")

    print(f"Collection: {COLLECTION_NAME}")

    print(f"Existing vectors: {collection.count()}")

    return collection

# 3. FETCH INCIDENTS FROM POSTGRESQL

def fetch_historical_incidents():

    query = text("""
        SELECT
            incident_id,
            run_id,
            title,
            severity,
            status,
            model_name,
            condition,
            description,
            alert_count,
            root_cause,
            resolution,
            details,
            detected_at,
            resolved_at,
            created_at
        FROM incidents
        ORDER BY created_at ASC
    """)

    with engine.connect() as connection:

        results = connection.execute(
            query
        ).mappings().all()

    incidents = [
        dict(row)
        for row in results
    ]

    print(
        f"PostgreSQL incidents retrieved: "
        f"{len(incidents)}"
    )

    return incidents

# 4. FETCH ASSOCIATED ALERTS

def fetch_incident_alerts(run_id):

    query = text("""
        SELECT
            category,
            severity,
            title,
            description,
            feature,
            metric,
            observed_value,
            recommendation,
            evidence
        FROM alerts
        WHERE run_id = :run_id
        ORDER BY
            CASE severity
                WHEN 'CRITICAL' THEN 1
                WHEN 'WARNING' THEN 2
                ELSE 3
            END,
            alert_id
    """)

    with engine.connect() as connection:

        results = connection.execute(

            query,

            {"run_id": run_id}

        ).mappings().all()

    return [
        dict(row)
        for row in results
    ]

# 5. SAFE VALUE FORMATTING

def safe_value(value, default="Unknown"):

    if value is None:
        return default

    return str(value)


def format_timestamp(value):

    if value is None:
        return ""

    if hasattr(value, "isoformat"):
        return value.isoformat()

    return str(value)

# 6. EXTRACT PERFORMANCE INFORMATION

def extract_performance_context(details):

    context = details.get(
        "monitoring_context",
        {}
    )

    performance = context.get(
        "performance_metrics",
        {}
    )

    lines = []

    for dataset in [

        "validation",

        "original_production",

        "drifted_production"
    ]:

        metrics = performance.get(dataset)

        if not metrics:
            continue

        values = []

        for metric in [

            "accuracy",

            "precision",

            "recall",

            "f1_score",

            "auc"
        ]:

            value = metrics.get(metric)

            if isinstance(value, (int, float)):

                values.append(
                    f"{metric}={value:.4f}"
                )

        if values:

            lines.append(
                f"{dataset}: " + ", ".join(values)
            )

    return lines

# 7. CONVERT INCIDENT INTO DOCUMENT

def create_incident_document(incident, alerts):

    details = incident.get("details") or {}

    if isinstance(details, str):

        details = json.loads(details)

    affected_features = details.get(
        "affected_features",
        []
    )

    anomaly_categories = details.get(
        "anomaly_categories",
        []
    )

    # Put the most important semantic information
    # first because MiniLM has a limited input length.
    lines = [

        f"Incident: {safe_value(incident['title'])}",

        f"Model: {safe_value(incident['model_name'])}",

        f"Severity: {safe_value(incident['severity'])}",

        f"Condition: {safe_value(incident['condition'])}",

        "Affected features: "
        + ", ".join(affected_features),

        "Anomaly categories: "
        + ", ".join(anomaly_categories),

        f"Description: "
        f"{safe_value(incident['description'])}",

        f"Root cause: "
        f"{safe_value(incident.get('root_cause'), 'Unconfirmed')}",

        f"Resolution: "
        f"{safe_value(incident.get('resolution'), 'Not recorded')}"
    ]

    lines.append("\nDetected anomalies:")

    for alert in alerts:

        lines.append(

            f"{alert['severity']} - "

            f"{alert['category']} - "

            f"{alert['title']}. "

            f"Metric: {safe_value(alert['metric'])}. "

            f"Value: {safe_value(alert['observed_value'])}. "

            f"{safe_value(alert['description'], '')}"
        )

    performance_lines = (
        extract_performance_context(details)
    )

    if performance_lines:

        lines.append("\nModel performance:")

        lines.extend(performance_lines)

    lines.append(

        f"\nIncident status: "
        f"{safe_value(incident['status'])}"
    )

    return "\n".join(lines)

# 8. CREATE COMPACT EMBEDDING TEXT

def create_embedding_text(incident, alerts):

    details = incident.get("details") or {}

    if isinstance(details, str):

        details = json.loads(details)

    features = details.get(
        "affected_features",
        []
    )

    categories = details.get(
        "anomaly_categories",
        []
    )

    alert_titles = [

        alert["title"]

        for alert in alerts[:6]
    ]

    parts = [

        safe_value(incident["title"]),

        f"Model: {safe_value(incident['model_name'])}",

        f"Condition: {safe_value(incident['condition'])}",

        f"Severity: {safe_value(incident['severity'])}",

        "Features: " + ", ".join(features),

        "Anomalies: " + ", ".join(categories),

        safe_value(incident["description"], ""),

        "Alerts: " + "; ".join(alert_titles),

        "Root cause: "
        + safe_value(
            incident.get("root_cause"),
            "Unconfirmed"
        )
    ]

    return ". ".join(parts)

# 9. CREATE CHROMADB METADATA

def create_incident_metadata(incident):

    details = incident.get("details") or {}

    if isinstance(details, str):

        details = json.loads(details)

    return {

        "incident_id":
            str(incident["incident_id"]),

        "run_id":
            str(incident["run_id"]),

        "model":
            safe_value(incident["model_name"]),

        "severity":
            safe_value(incident["severity"]),

        "status":
            safe_value(incident["status"]),

        "condition":
            safe_value(incident["condition"]),

        "alert_count":
            int(incident.get("alert_count") or 0),

        "affected_features":
            ", ".join(
                details.get("affected_features", [])
            ),

        "detected_at":
            format_timestamp(
                incident.get("detected_at")
            ),

        "resolved_at":
            format_timestamp(
                incident.get("resolved_at")
            ),

        "created_at":
            format_timestamp(
                incident.get("created_at")
            ),

        "has_resolution":
            bool(incident.get("resolution")),

        "embedding_model":
            EMBEDDING_MODEL_NAME
    }


# 10. GENERATE DOCUMENT HASH

def generate_document_hash(
    document,
    embedding_text,
    metadata
):

    payload = json.dumps(

        {
            "document": document,
            "embedding_text": embedding_text,
            "metadata": metadata
        },

        sort_keys=True,

        ensure_ascii=False
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

# 11. SYNCHRONIZE POSTGRESQL WITH CHROMADB

def synchronize_incidents(collection):

    incidents = fetch_historical_incidents()

    inserted = 0

    updated = 0

    skipped = 0

    pending = []

    for incident in incidents:

        incident_id = str(
            incident["incident_id"]
        )

        alerts = fetch_incident_alerts(
            incident["run_id"]
        )

        document = create_incident_document(
            incident,
            alerts
        )

        embedding_text = create_embedding_text(
            incident,
            alerts
        )

        metadata = create_incident_metadata(
            incident
        )

        document_hash = generate_document_hash(

            document,

            embedding_text,

            metadata
        )

        metadata["document_hash"] = (
            document_hash
        )

        existing = collection.get(

            ids=[incident_id],

            include=["metadatas"]
        )

        exists = bool(existing["ids"])

        if exists:

            existing_metadata = (
                existing["metadatas"][0] or {}
            )

            if existing_metadata.get(
                "document_hash"
            ) == document_hash:

                skipped += 1

                continue

        pending.append({

            "id": incident_id,

            "document": document,

            "embedding_text": embedding_text,

            "metadata": metadata,

            "exists": exists
        })

    # Generate and store embeddings in batches.

    for start in range(
        0,
        len(pending),
        SYNC_BATCH_SIZE
    ):

        batch = pending[
            start:start + SYNC_BATCH_SIZE
        ]

        embeddings = generate_batch_embeddings([

            item["embedding_text"]

            for item in batch
        ])

        collection.upsert(

            ids=[
                item["id"]
                for item in batch
            ],

            documents=[
                item["document"]
                for item in batch
            ],

            embeddings=embeddings,

            metadatas=[
                item["metadata"]
                for item in batch
            ]
        )

        for item in batch:

            if item["exists"]:
                updated += 1

            else:
                inserted += 1

    # Remove stale vectors if their incidents
    # have been deleted from PostgreSQL.

    postgres_ids = {

        str(incident["incident_id"])

        for incident in incidents
    }

    chroma_ids = set(
        collection.get(include=[])["ids"]
    )

    stale_ids = sorted(
        chroma_ids - postgres_ids
    )

    for start in range(
        0,
        len(stale_ids),
        SYNC_BATCH_SIZE
    ):

        collection.delete(

            ids=stale_ids[
                start:start + SYNC_BATCH_SIZE
            ]
        )

    summary = {

        "postgresql_incidents": len(incidents),

        "inserted": inserted,

        "updated": updated,

        "skipped": skipped,

        "deleted_stale_vectors": len(stale_ids),

        "total_vectors": collection.count()
    }

    print("\nSYNCHRONIZATION SUMMARY")

    for key, value in summary.items():

        print(f"{key}: {value}")

    return summary

# 12. BUILD SEARCH FILTERS

def build_search_filter(
    severity=None,
    model=None,
    resolved_only=False,
    exclude_incident_id=None,
    before_timestamp=None
):

    filters = []

    if severity:

        filters.append({
            "severity": {"$eq": severity.upper()}
        })

    if model:

        filters.append({
            "model": {"$eq": model}
        })

    if resolved_only:

        filters.append({
            "status": {"$eq": "RESOLVED"}
        })

        filters.append({
            "has_resolution": {"$eq": True}
        })

    if exclude_incident_id:

        filters.append({

            "incident_id": {
                "$ne": str(exclude_incident_id)
            }
        })

    if not filters:
        return None

    if len(filters) == 1:
        return filters[0]

    return {"$and": filters}

# 13. SEMANTIC INCIDENT SEARCH

def search_similar_incidents(
    collection,
    query,
    top_k=TOP_K,
    severity=None,
    model=None,
    resolved_only=False,
    exclude_incident_id=None,
    before_timestamp=None,
    min_similarity=None
):

    if not isinstance(query, str) or not query.strip():

        raise ValueError(
            "Search query cannot be empty."
        )

    if top_k <= 0:

        raise ValueError(
            "top_k must be positive."
        )

    if collection.count() == 0:

        print("No historical incidents available.")

        return []

    where_filter = build_search_filter(

        severity=severity,

        model=model,

        resolved_only=resolved_only,

        exclude_incident_id=exclude_incident_id
    )

    # Count eligible documents before querying.

    filter_arguments = {
        "include": ["metadatas"]
    }

    if where_filter:

        filter_arguments["where"] = (
            where_filter
        )

    eligible = collection.get(
        **filter_arguments
    )

    eligible_ids = []

    cutoff = None

    if before_timestamp:

        cutoff = datetime.fromisoformat(
            before_timestamp.replace("Z", "+00:00")
        )

        if cutoff.tzinfo is None:

            cutoff = cutoff.replace(
                tzinfo=timezone.utc
            )

    for incident_id, metadata in zip(

        eligible["ids"],

        eligible["metadatas"]
    ):

        if cutoff is not None:

            created_at = metadata.get(
                "created_at"
            )

            if not created_at:
                continue

            created = datetime.fromisoformat(
                created_at.replace("Z", "+00:00")
            )

            if created.tzinfo is None:

                created = created.replace(
                    tzinfo=timezone.utc
                )

            if created >= cutoff:
                continue

        eligible_ids.append(incident_id)

    if not eligible_ids:

        print("No matching historical incidents.")

        return []

    query_embedding = generate_embedding(query)

    results = collection.query(

        query_embeddings=[query_embedding],

        n_results=min(
            top_k,
            len(eligible_ids)
        ),

        where={
            "incident_id": {
                "$in": eligible_ids
            }
        },

        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved = []

    for index, incident_id in enumerate(
        results["ids"][0]
    ):

        distance = float(
            results["distances"][0][index]
        )

        similarity = max(
            -1.0,
            min(1.0, 1.0 - distance)
        )

        if (
            min_similarity is not None
            and similarity < min_similarity
        ):

            continue

        retrieved.append({

            "rank": len(retrieved) + 1,

            "incident_id": incident_id,

            "similarity": similarity,

            "cosine_distance": distance,

            "metadata":
                results["metadatas"][0][index],

            "document":
                results["documents"][0][index]
        })

    return retrieved

# 14. RETRIEVE HISTORY FOR CURRENT INCIDENT

def retrieve_history_for_incident(
    collection,
    incident_id,
    top_k=TOP_K,
    resolved_only=False
):

    current = collection.get(

        ids=[str(incident_id)],

        include=[
            "documents",
            "metadatas",
            "embeddings"
        ]
    )

    if not current["ids"]:

        raise ValueError(
            f"Incident not found: {incident_id}"
        )

    metadata = current["metadatas"][0]

    # Use the stored incident embedding directly
    # to avoid re-encoding the full document.

    embedding = current["embeddings"][0]

    where_filter = build_search_filter(

        exclude_incident_id=incident_id,

        resolved_only=resolved_only
    )

    candidates = collection.get(

        where=where_filter,

        include=["metadatas"]
    )

    current_created = datetime.fromisoformat(
        metadata["created_at"]
    )

    historical_ids = []

    for candidate_id, candidate_metadata in zip(

        candidates["ids"],

        candidates["metadatas"]
    ):

        created_at = candidate_metadata.get(
            "created_at"
        )

        if not created_at:
            continue

        candidate_created = (
            datetime.fromisoformat(created_at)
        )

        if candidate_created < current_created:

            historical_ids.append(candidate_id)

    if not historical_ids:

        return []

    results = collection.query(

        query_embeddings=[
            embedding.tolist()
            if hasattr(embedding, "tolist")
            else embedding
        ],

        n_results=min(
            top_k,
            len(historical_ids)
        ),

        where={

            "incident_id": {
                "$in": historical_ids
            }
        },

        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved = []

    for index, result_id in enumerate(
        results["ids"][0]
    ):

        distance = float(
            results["distances"][0][index]
        )

        retrieved.append({

            "rank": index + 1,

            "incident_id": result_id,

            "similarity": max(
                -1.0,
                min(1.0, 1.0 - distance)
            ),

            "cosine_distance": distance,

            "metadata":
                results["metadatas"][0][index],

            "document":
                results["documents"][0][index]
        })

    return retrieved

# 15. DISPLAY SEARCH RESULTS

def display_search_results(results):

    if not results:

        print("\nNo similar incidents found.")

        return

    print("\n" + "=" * 65)

    print("SEMANTIC SEARCH RESULTS")

    print("=" * 65)

    for result in results:

        metadata = result["metadata"]

        print(f"\nRank: {result['rank']}")

        print(
            f"Incident ID: {result['incident_id']}"
        )

        print(
            f"Cosine similarity: "
            f"{result['similarity']:.4f}"
        )

        print(
            f"Severity: {metadata['severity']}"
        )

        print(
            f"Condition: {metadata['condition']}"
        )

        print(
            f"Model: {metadata['model']}"
        )

        print(
            f"Status: {metadata['status']}"
        )

        print(
            f"Affected features: "
            f"{metadata['affected_features']}"
        )

        print("\nDocument preview:")

        print(
            result["document"][:600]
        )

        print("-" * 65)

# 16. SAVE VECTOR STORE SUMMARY

def save_vector_store_summary(
    synchronization,
    search_results,
    query,
    historical_results,
    execution_time
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary = {

        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "embedding_model":
            EMBEDDING_MODEL_NAME,

        "embedding_dimension":
            EMBEDDING_DIMENSION,

        "collection":
            COLLECTION_NAME,

        "distance_metric":
            "cosine",

        "synchronization":
            synchronization,

        "test_query":
            query,

        "retrieved_incidents":
            len(search_results),

        "historical_incidents_retrieved":
            len(historical_results),

        "execution_time_seconds":
            execution_time
    }

    with open(

        REPORT_DIR / "vector_store_summary.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            allow_nan=False
        )

    with open(

        REPORT_DIR / "similar_incidents.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            search_results,
            file,
            indent=4,
            allow_nan=False
        )

    with open(

        REPORT_DIR / "historical_incidents.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            historical_results,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nVector store reports saved.")

# 17. MAIN FUNCTION
def main():

    start_time = time.perf_counter()

    print("=" * 65)

    print("CHROMADB INCIDENT VECTOR STORE")

    print("=" * 65)

    print("\n[1] Initializing vector database...")

    collection = initialize_vector_store()

    print("\n[2] Synchronizing historical incidents...")

    synchronization = synchronize_incidents(
        collection
    )

    print("\n[3] Testing semantic search...")

    query = (

        "Critical data drift in credit limit and age "

        "with prediction instability and model "

        "performance degradation."
    )

    search_results = search_similar_incidents(

        collection,

        query=query,

        top_k=5
    )

    display_search_results(
        search_results
    )

    print("\n[4] Testing historical incident retrieval...")

    incidents = fetch_historical_incidents()

    historical_results = []

    if incidents:

        latest_incident = incidents[-1]

        historical_results = (
            retrieve_history_for_incident(

                collection,

                latest_incident["incident_id"],

                top_k=5
            )
        )

        display_search_results(
            historical_results
        )

    elapsed_time = round(

        time.perf_counter() - start_time,

        2
    )

    print("\n[5] Saving vector store reports...")

    save_vector_store_summary(

        synchronization,

        search_results,

        query,

        historical_results,

        elapsed_time
    )

    print("\n" + "=" * 65)

    print("PHASE 9 COMPLETE")

    print("=" * 65)

    print(
        f"Embedding model: {EMBEDDING_MODEL_NAME}"
    )

    print(
        f"Embedding dimension: {EMBEDDING_DIMENSION}"
    )

    print(
        f"Total stored vectors: {collection.count()}"
    )

    print(
        f"Search results: {len(search_results)}"
    )

    print(
        f"Historical results: {len(historical_results)}"
    )

    print(
        f"Execution time: {elapsed_time} seconds"
    )

    print(
        f"Vector database directory: {CHROMA_DIR}"
    )

    print(
        "\nVector database integration completed."
    )


if __name__ == "__main__":

    main()
