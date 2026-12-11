
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from prometheus_client import make_asgi_app

from wlcg_fault_lens.api.metrics import (
    HTTP_REQUESTS,
    HTTP_REQUEST_DURATION,
)

from wlcg_fault_lens.api.schemas import (
    CorrelationRequest,
    ImpactRequest,
    MitigationRequest,
    PredictionRequest,
    SecurityDetectionRequest,
)

from wlcg_fault_lens.api.services import (
    analyze_impact,
    correlate_alerts,
    detect_security_anomalies,
    get_topology_summary,
    initialize_security_detector,
    initialize_topology,
    predict_operational_degradation,
    run_mitigation,
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared resources once at application startup."""

    app.state.infrastructure = initialize_topology()
    app.state.security_detector = initialize_security_detector()

    yield

    app.state.infrastructure = None
    app.state.security_detector = None

app = FastAPI(
    title="CloudGuard-WLCG API",
    description=(
        "Research API for synthetic distributed scientific "
        "computing infrastructure. Provides operational degradation "
        "prediction, security anomaly detection, incident correlation, "
        "graph impact analysis, and mitigation simulation. "
        "This is a research prototype and is not connected to "
        "production WLCG infrastructure."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

@app.middleware("http")
async def prometheus_metrics_middleware(
    request: Request,
    call_next,
):
    """Record HTTP request counts and processing durations."""

    # Avoid counting Prometheus scrapes as application traffic.
    if request.url.path in {"/metrics", "/metrics/"}:
        return await call_next(request)

    start_time = perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response

    finally:
        duration = perf_counter() - start_time

        # Use the registered route template rather than raw URLs.
        # This prevents unbounded metric-label cardinality.
        route = request.scope.get("route")
        endpoint = getattr(route, "path", "__unmatched__")

        HTTP_REQUESTS.labels(
            method=request.method,
            endpoint=endpoint,
            http_status=str(status_code),
        ).inc()

        HTTP_REQUEST_DURATION.labels(
            method=request.method,
            endpoint=endpoint,
        ).observe(duration)

# Expose Prometheus metrics at /metrics.
app.mount("/metrics", make_asgi_app())

@app.exception_handler(ValueError)
async def value_error_handler(
    request: Request,
    exc: ValueError,
):
    return JSONResponse(
        status_code=422,
        content={"detail": str(exc)},
    )

@app.get("/")
def root():
    return {
        "project": "CloudGuard-WLCG",
        "version": "0.1.0",
        "status": "running",
        "documentation": "/docs",
    }

@app.get("/health")
def health(request: Request):
    infrastructure = getattr(
        request.app.state,
        "infrastructure",
        None,
    )

    detector = getattr(
        request.app.state,
        "security_detector",
        None,
    )

    return {
        "status": "healthy",
        "topology_initialized": infrastructure is not None,
        "security_detector_initialized": detector is not None,
    }

@app.get("/topology")
def topology(request: Request):
    return get_topology_summary(
        request.app.state.infrastructure
    )

@app.post("/predict")
def predict(payload: PredictionRequest):
    try:
        return predict_operational_degradation(
            features=payload.features,
            target=payload.target,
        )

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc

    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

@app.post("/security/detect")
def security_detect(
    payload: SecurityDetectionRequest,
    request: Request,
):
    try:
        return detect_security_anomalies(
            events=payload.events,
            detector=request.app.state.security_detector,
        )

    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

@app.post("/impact")
def impact(
    payload: ImpactRequest,
    request: Request,
):
    try:
        return analyze_impact(
            infrastructure=request.app.state.infrastructure,
            affected_service=payload.affected_service,
            max_hops=payload.max_hops,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

@app.post("/mitigation")
def mitigation(
    payload: MitigationRequest,
    request: Request,
):
    try:
        return run_mitigation(
            infrastructure=request.app.state.infrastructure,
            affected_service=payload.affected_service,
            strategy=payload.strategy,
            max_hops=payload.max_hops,
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

@app.post("/correlate")
def correlate(
    payload: CorrelationRequest,
    request: Request,
):
    try:
        return correlate_alerts(
            security_alerts=payload.security_alerts,
            operational_alerts=payload.operational_alerts,
            infrastructure=request.app.state.infrastructure,
            time_window_minutes=payload.time_window_minutes,
            max_graph_hops=payload.max_graph_hops,
        )

    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc