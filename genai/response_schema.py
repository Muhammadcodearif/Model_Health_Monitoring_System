
from typing import Literal

from pydantic import BaseModel, ConfigDict

# 1. BASE SCHEMA


class StrictModel(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )



# 2. ROOT CAUSE ANALYSIS


class RootCause(StrictModel):

    hypothesis: str

    supporting_evidence: list[str]

    confidence: Literal[
        "LOW", "MEDIUM", "HIGH"
    ]

    verification_required: str


# 3. RISK ASSESSMENT


class RiskAssessment(StrictModel):

    risk_level: Literal[
        "LOW", "MEDIUM", "HIGH"
    ]

    model_performance_impact: str

    prediction_impact: str

    business_impact: str

    fairness_considerations: str



# 4. HISTORICAL ANALYSIS


class HistoricalAnalysis(StrictModel):

    history_available: bool

    relevant_sources: list[str]

    similarities: list[str]

    differences: list[str]

    applicable_lessons: list[str]



# 5. REMEDIATION RECOMMENDATIONS


class Recommendation(StrictModel):

    priority: Literal[
        "HIGH", "MEDIUM", "LOW"
    ]

    action: str

    reason: str

    expected_outcome: str

    requires_human_approval: bool



# 6. RETRAINING ASSESSMENT


class RetrainingAssessment(StrictModel):

    recommendation: Literal[
        "NOT_REQUIRED",
        "INVESTIGATE",
        "EVALUATE_RETRAINING"
    ]

    reason: str

    validation_required: list[str]


# 7. COMPLETE GENAI RESPONSE


class AIAnalysisResponse(StrictModel):

    incident_summary: str

    severity: Literal[
        "NORMAL",
        "WARNING",
        "CRITICAL"
    ]

    root_cause_analysis: list[RootCause]

    risk_assessment: RiskAssessment

    historical_analysis: HistoricalAnalysis

    recommendations: list[Recommendation]

    retraining_assessment: RetrainingAssessment

    limitations: list[str]

    overall_explanation: str


# 8. VALIDATE GENERATED RESPONSE


def validate_analysis(response_text):

    validated = (
        AIAnalysisResponse.model_validate_json(
            response_text
        )
    )

    return validated.model_dump()
