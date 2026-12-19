
import json
import uuid
import time
import hashlib
import argparse

from pathlib import Path
from datetime import datetime, timezone

from sqlalchemy import text

from scripts.database import engine

from genai.rag_engine import (
    build_rag_payload,
    serialize_json
)

from genai.llm_service import (
    generate_analysis,
    LLM_PROVIDER,
    LLM_MODEL,
    TEMPERATURE,
    MAX_OUTPUT_TOKENS
)



# 1. CONFIGURATION


BASE_DIR = Path(__file__).resolve().parent.parent

REPORT_DIR = BASE_DIR / "reports"

ANALYSIS_VERSION = "1.1"



# 2. UTILITY FUNCTIONS

def current_timestamp():

    return datetime.now(
        timezone.utc
    ).isoformat()


def save_json(data, filename):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    path = REPORT_DIR / filename

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary_path.write_text(

        serialize_json(data),

        encoding="utf-8"
    )

    temporary_path.replace(path)

    print(f"Saved: {path}")



# 3. GENERATE ANALYSIS FINGERPRINT


def generate_analysis_hash(payload):

    content = {

        "incident_id":
            payload["incident_id"],

        "system_prompt":
            payload["system_prompt"],

        "user_prompt":
            payload["user_prompt"],

        "provider":
            LLM_PROVIDER,

        "model":
            LLM_MODEL,

        "temperature":
            TEMPERATURE,

        "max_output_tokens":
            MAX_OUTPUT_TOKENS,

        "analysis_version":
            ANALYSIS_VERSION
    }

    serialized = json.dumps(

        content,

        sort_keys=True,

        ensure_ascii=False
    )

    return hashlib.sha256(

        serialized.encode("utf-8")

    ).hexdigest()



# 4. CHECK EXISTING AI REPORT


def fetch_existing_report(
    incident_id,
    analysis_hash
):

    query = text("""
        SELECT full_report
        FROM ai_reports
        WHERE incident_id = :incident_id
        AND full_report ->> 'analysis_hash'
            = :analysis_hash
        ORDER BY created_at DESC
        LIMIT 1
    """)

    with engine.connect() as connection:

        result = connection.execute(

            query,

            {
                "incident_id": incident_id,

                "analysis_hash": analysis_hash
            }

        ).scalar_one_or_none()

    if isinstance(result, str):

        return json.loads(result)

    return result



# 5. VALIDATE HISTORICAL REFERENCES


def validate_historical_references(analysis, payload):
    history = payload.get("historical_context", [])
    valid_sources = {item["source_id"] for item in history}
    historical = analysis["historical_analysis"]
    invalid = set(historical["relevant_sources"]) - valid_sources
    if invalid:
        raise ValueError("Unavailable historical sources: " + ", ".join(sorted(invalid)))
    if historical["history_available"] != bool(history):
        raise ValueError("Historical availability must match retrieved evidence.")
    if not history:
        fields = ("relevant_sources", "similarities", "differences", "applicable_lessons")
        nonempty = [field for field in fields if historical[field]]
        if nonempty:
            raise ValueError("Historical arrays must be empty: " + ", ".join(nonempty))
        limitation = "No sufficiently similar historical incidents were available for retrieval."
        if limitation not in analysis["limitations"]:
            analysis["limitations"].append(limitation)
    print("Historical reference validation passed.")


def generate_validated_analysis(payload, max_attempts=3):
    from pydantic import ValidationError

    prompt = payload["user_prompt"]
    history = payload.get("historical_context", [])
    if not history:
        empty_history = dict(history_available=False, relevant_sources=[],
                             similarities=[], differences=[], applicable_lessons=[])
        prompt += "\nMANDATORY historical_analysis value: " + json.dumps(empty_history)
        prompt += "\nAll historical arrays must be empty. Explain missing history only in limitations."
    prompt += "\nRequired severity: " + payload["severity"].upper()
    correction = ""
    for attempt in range(1, max_attempts + 1):
        print(f"Analysis validation attempt {attempt}/{max_attempts}")
        try:
            result = generate_analysis(payload["system_prompt"], prompt + correction)
            validate_historical_references(result["analysis"], payload)
            validate_monitoring_consistency(result["analysis"], payload)
            return result
        except (ValidationError, ValueError) as error:
            reason = ("Response did not match the required JSON schema."
                      if isinstance(error, ValidationError) else str(error))
            print(f"Analysis rejected: {reason}")
            if attempt == max_attempts:
                raise RuntimeError("Analysis failed validation after three attempts; no report stored.") from error
            correction = "\nRegenerate the complete JSON response. Correct this validation failure: " + reason


# ============================================================
# 6. VALIDATE MONITORING CONSISTENCY


def validate_monitoring_consistency(
    analysis,
    payload
):

    expected_severity = payload[
        "severity"
    ].upper()

    generated_severity = analysis[
        "severity"
    ]

    if generated_severity != expected_severity:

        raise ValueError(

            "LLM severity does not match "

            "the monitoring incident severity."
        )

    if not analysis["root_cause_analysis"]:

        raise ValueError(
            "Root cause hypotheses are missing."
        )

    if not analysis["recommendations"]:

        raise ValueError(
            "Remediation recommendations are missing."
        )

    # Recommendations are advisory.
    # Require human approval before applying them.

    for recommendation in analysis[
        "recommendations"
    ]:

        recommendation[
            "requires_human_approval"
        ] = True

    print(
        "Monitoring consistency validation passed."
    )


# 7. BUILD COMPLETE AI REPORT


def build_ai_report(
    payload,
    llm_result,
    analysis_hash
):

    analysis = llm_result["analysis"]

    return {

        "status": "SUCCESS",

        "report_id": str(uuid.uuid4()),

        "rag_id": payload["rag_id"],

        "incident_id":
            payload["incident_id"],

        "run_id":
            payload["run_id"],

        "timestamp":
            current_timestamp(),

        "analysis_version":
            ANALYSIS_VERSION,

        "analysis_hash":
            analysis_hash,

        "llm_provider":
            llm_result["provider"],

        "llm_model":
            llm_result["model"],

        "temperature":
            llm_result["temperature"],

        "severity":
            payload["severity"],

        "risk_level":

            analysis["risk_assessment"][
                "risk_level"
            ],

        "retrieval_summary":
            payload["retrieval_summary"],

        "retrieved_incidents": [

            {

                "source_id":
                    incident["source_id"],

                "incident_id":
                    incident["incident_id"],

                "similarity":
                    incident["similarity"],

                "recorded_resolution_available":

                    incident[
                        "recorded_resolution_available"
                    ]
            }

            for incident in payload[
                "historical_context"
            ]
        ],

        "analysis":
            analysis,

        "token_usage":
            llm_result["token_usage"],

        "llm_execution_time_seconds":

            llm_result[
                "execution_time_seconds"
            ],

        "llm_attempts":
            llm_result["attempts"],

        "validation": {

            "schema_validated": True,

            "historical_references_validated": True,

            "severity_validated": True,

            "human_review_required": True,

            "factual_accuracy_verified": False
        }
    }



# 8. STORE AI REPORT IN POSTGRESQL


def store_ai_report(report):

    analysis = report["analysis"]

    root_causes = "\n".join(

        item["hypothesis"]

        for item in analysis[
            "root_cause_analysis"
        ]
    )

    query = text("""
        INSERT INTO ai_reports (
            report_id,
            incident_id,
            llm_provider,
            llm_model,
            root_cause,
            risk_assessment,
            recommendations,
            retrieved_incidents,
            full_report
        )
        VALUES (
            :report_id,
            :incident_id,
            :llm_provider,
            :llm_model,
            :root_cause,
            :risk_assessment,
            CAST(:recommendations AS JSONB),
            CAST(:retrieved_incidents AS JSONB),
            CAST(:full_report AS JSONB)
        )
    """)

    parameters = {

        "report_id":
            report["report_id"],

        "incident_id":
            report["incident_id"],

        "llm_provider":
            report["llm_provider"],

        "llm_model":
            report["llm_model"],

        "root_cause":
            root_causes,

        "risk_assessment":

            serialize_json(
                analysis["risk_assessment"]
            ),

        "recommendations":

            serialize_json(
                analysis["recommendations"]
            ),

        "retrieved_incidents":

            serialize_json(
                report["retrieved_incidents"]
            ),

        "full_report":
            serialize_json(report)
    }

    with engine.begin() as connection:

        connection.execute(
            query,
            parameters
        )

    print(
        "AI report stored successfully "
        "in PostgreSQL."
    )

    print(
        f"Report ID: {report['report_id']}"
    )


# 9. DISPLAY GENERATED INSIGHTS


def display_ai_analysis(report):

    analysis = report["analysis"]

    print("\n" + "=" * 70)

    print("GENAI INCIDENT ANALYSIS")

    print("=" * 70)

    print(
        f"\nIncident ID: {report['incident_id']}"
    )

    print(
        f"Severity: {report['severity']}"
    )

    print(
        f"Risk level: {report['risk_level']}"
    )

    print("\n1. INCIDENT SUMMARY")

    print("-" * 60)

    print(
        analysis["incident_summary"]
    )

    print("\n2. ROOT CAUSE HYPOTHESES")

    print("-" * 60)

    for index, cause in enumerate(

        analysis["root_cause_analysis"],

        start=1
    ):

        print(
            f"\n{index}. {cause['hypothesis']}"
        )

        print(
            f"Confidence: {cause['confidence']}"
        )

        print("Supporting evidence:")

        for evidence in cause[
            "supporting_evidence"
        ]:

            print(f"  - {evidence}")

        print(

            "Verification required: "

            + cause["verification_required"]
        )

    print("\n3. RISK ASSESSMENT")

    print("-" * 60)

    for key, value in analysis[
        "risk_assessment"
    ].items():

        label = key.replace(
            "_", " "
        ).title()

        print(f"{label}: {value}")

    print("\n4. HISTORICAL ANALYSIS")

    print("-" * 60)

    history = analysis[
        "historical_analysis"
    ]

    print(
        f"History available: "
        f"{history['history_available']}"
    )

    print(

        "Relevant sources: "

        + ", ".join(
            history["relevant_sources"]
        )
    )

    for lesson in history[
        "applicable_lessons"
    ]:

        print(f"  - {lesson}")

    print("\n5. REMEDIATION RECOMMENDATIONS")

    print("-" * 60)

    for index, recommendation in enumerate(

        analysis["recommendations"],

        start=1
    ):

        print(

            f"\n{index}. "

            f"[{recommendation['priority']}] "

            f"{recommendation['action']}"
        )

        print(
            f"Reason: {recommendation['reason']}"
        )

        print(

            "Expected outcome: "

            + recommendation["expected_outcome"]
        )

        print(
            "Human approval required: True"
        )

    print("\n6. RETRAINING ASSESSMENT")

    print("-" * 60)

    retraining = analysis[
        "retraining_assessment"
    ]

    print(

        "Recommendation: "

        + retraining["recommendation"]
    )

    print(
        f"Reason: {retraining['reason']}"
    )

    for validation in retraining[
        "validation_required"
    ]:

        print(f"  - {validation}")

    print("\n7. LIMITATIONS")

    print("-" * 60)

    for limitation in analysis[
        "limitations"
    ]:

        print(f"  - {limitation}")

    print("\n8. OVERALL EXPLANATION")

    print("-" * 60)

    print(
        analysis["overall_explanation"]
    )

    print("\n9. TOKEN USAGE")

    print("-" * 60)

    for key, value in report[
        "token_usage"
    ].items():

        print(f"{key}: {value}")

    print("\nHuman review required before action.")



# 10. GENERATE EXECUTION SUMMARY


def generate_summary(
    report,
    execution_time,
    cached=False
):

    analysis = report["analysis"]

    return {

        "status": "SUCCESS",

        "timestamp": current_timestamp(),

        "report_id":
            report["report_id"],

        "incident_id":
            report["incident_id"],

        "llm_provider":
            report["llm_provider"],

        "llm_model":
            report["llm_model"],

        "severity":
            report["severity"],

        "risk_level":
            report["risk_level"],

        "root_cause_hypotheses":

            len(
                analysis["root_cause_analysis"]
            ),

        "total_recommendations":

            len(
                analysis["recommendations"]
            ),

        "high_priority_recommendations":

            sum(

                item["priority"] == "HIGH"

                for item in analysis[
                    "recommendations"
                ]
            ),

        "historical_incidents_used":

            len(
                analysis[
                    "historical_analysis"
                ]["relevant_sources"]
            ),

        "retraining_recommendation":

            analysis[
                "retraining_assessment"
            ]["recommendation"],

        "token_usage":
            report["token_usage"],

        "cached_report": cached,

        "llm_executed": not cached,

        "database_stored": True,

        "human_review_required": True,

        "execution_time_seconds":
            execution_time
    }



# 11. MAIN GENAI ANALYSIS FUNCTION


def run_genai_analysis(
    incident_id=None,
    force=False
):

    start_time = time.perf_counter()

    print("=" * 70)

    print("GENAI ROOT CAUSE ANALYSIS ENGINE")

    print("=" * 70)

    print("\n[1] Building RAG context...")

    payload = build_rag_payload(
        incident_id=incident_id
    )

    if payload["status"] != "READY":

        result = {

            "status": "NO_INCIDENT",

            "timestamp":
                current_timestamp(),

            "message":
                payload.get("message"),

            "llm_executed": False
        }

        save_json(
            result,
            "genai_summary.json"
        )

        save_json(
            result,
            "genai_analysis.json"
        )

        (REPORT_DIR / "ai_recommendations.json").unlink(missing_ok=True)

        print(result["message"])

        return result

    analysis_hash = generate_analysis_hash(
        payload
    )

    print("\n[2] Checking existing AI reports...")

    existing = None

    if not force:

        existing = fetch_existing_report(

            payload["incident_id"],

            analysis_hash
        )

    cached = existing is not None

    if cached:

        print(
            "Matching AI report found. "
            "Reusing stored analysis."
        )

        report = existing

    else:

        print("\n[3] Calling Gemini LLM...")

        llm_result = generate_validated_analysis(payload)

        report = build_ai_report(

            payload,

            llm_result,

            analysis_hash
        )

        print("\n[5] Storing AI report...")

        store_ai_report(report)

    print("\n[6] Displaying AI insights...")

    display_ai_analysis(report)

    execution_time = round(

        time.perf_counter() - start_time,

        2
    )

    summary = generate_summary(

        report,

        execution_time,

        cached=cached
    )

    print("\n[7] Saving output reports...")

    save_json(

        report,

        "genai_analysis.json"
    )

    save_json(

        summary,

        "genai_summary.json"
    )

    save_json(

        report["analysis"]["recommendations"],

        "ai_recommendations.json"
    )

    print("\n" + "=" * 70)

    print("PHASE 11 COMPLETE")

    print("=" * 70)

    print(
        f"Report ID: {report['report_id']}"
    )

    print(
        f"LLM model: {report['llm_model']}"
    )

    print(
        f"Severity: {report['severity']}"
    )

    print(
        f"Risk level: {report['risk_level']}"
    )

    print(
        f"Cached report: {cached}"
    )

    print(
        f"Execution time: {execution_time} seconds"
    )

    print(
        "\nGenAI analysis completed successfully."
    )

    return report



# 12. COMMAND-LINE EXECUTION


if __name__ == "__main__":

    parser = argparse.ArgumentParser(

        description=(
            "Generate AI monitoring incident analysis"
        )
    )

    parser.add_argument(

        "--incident-id",

        type=str,

        default=None,

        help="Analyze a specific incident UUID"
    )

    parser.add_argument(

        "--force",

        action="store_true",

        help="Generate a new report instead of using cache"
    )

    args = parser.parse_args()

    try:

        run_genai_analysis(

            incident_id=args.incident_id,

            force=args.force
        )

    except Exception as error:

        failure = {

            "status": "FAILED",

            "timestamp":
                current_timestamp(),

            "error_type":
                type(error).__name__,

            "message":
                "GenAI analysis failed. "
                "Check local terminal logs."
        }

        save_json(

            failure,

            "genai_summary.json"
        )

        raise
