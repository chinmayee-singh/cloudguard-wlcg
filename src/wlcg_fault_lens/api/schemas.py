
from typing import Any, Literal

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    target: Literal[
        "will_degrade_15m",
        "will_degrade_30m",
        "will_degrade_60m",
    ] = "will_degrade_15m"

    features: list[dict[str, Any]] = Field(min_length=1)


class SecurityDetectionRequest(BaseModel):
    events: list[dict[str, Any]] = Field(min_length=1)


class ImpactRequest(BaseModel):
    affected_service: str = Field(min_length=1)
    max_hops: int = Field(default=2, ge=0, le=10)


class MitigationRequest(BaseModel):
    affected_service: str = Field(min_length=1)

    strategy: Literal[
        "no_mitigation",
        "host_isolation",
        "service_isolation",
    ]

    max_hops: int = Field(default=2, ge=0, le=10)


class CorrelationRequest(BaseModel):
    security_alerts: list[dict[str, Any]] = Field(min_length=1)
    operational_alerts: list[dict[str, Any]] = Field(min_length=1)

    time_window_minutes: int = Field(default=5, ge=0, le=1440)
    max_graph_hops: int = Field(default=2, ge=0, le=10)
