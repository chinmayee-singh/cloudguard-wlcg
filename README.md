# CloudGuard-WLCG

**A reproducible research prototype for fault prediction, security anomaly detection, incident correlation, and graph-based resilience analysis in WLCG-inspired distributed infrastructure.**

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.13-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Docker](https://img.shields.io/badge/Deployment-Docker-2496ED)
![Kubernetes](https://img.shields.io/badge/Orchestration-Kubernetes-326CE5)
![Prometheus](https://img.shields.io/badge/Monitoring-Prometheus-E6522C)
![Grafana](https://img.shields.io/badge/Dashboards-Grafana-F46800)
![Tests](https://img.shields.io/badge/Tests-183%20passed-brightgreen)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)

> **Research disclaimer:** CloudGuard-WLCG is an independent research prototype evaluated using synthetic, WLCG-inspired infrastructure and telemetry. It is not an official CERN or WLCG project, is not connected to production WLCG infrastructure, and has not been validated using operational WLCG data.

---

## 1. Overview

Large-scale scientific computing infrastructures depend on interconnected computing sites, storage systems, and network links. Failures or degradation in one component can affect dependent services and infrastructure.

CloudGuard-WLCG explores how topology-aware analysis can support:

- Early prediction of network-link degradation.
- Detection of unusual security events.
- Correlation of operational and security alerts.
- Analysis of infrastructure impact using dependency graphs.
- Evaluation of infrastructure isolation and mitigation strategies.
- Monitoring of API and Kubernetes infrastructure metrics.

The project combines synthetic infrastructure simulation, machine-learning baselines, graph analysis, reproducible experiments, containerisation, orchestration, and monitoring.

### Research question

**How can topology-aware prediction, anomaly detection, and graph-based analysis help evaluate fault propagation and resilience in WLCG-inspired distributed infrastructure?**

---

## 2. System Architecture

```mermaid
flowchart TD
    A[Synthetic Infrastructure] --> B[Topology Generation]

    B --> C[Network Telemetry]
    B --> D[Security Events]

    C --> E[Feature Engineering]
    E --> F[Fault Prediction]

    D --> G[Security Anomaly Detection]

    F --> H[Incident Correlation]
    G --> H

    H --> I[Graph Impact Analysis]
    I --> J[Mitigation Evaluation]

    J --> K[FastAPI Service]
    K --> L[Docker Deployment]

    L --> M[Kubernetes Deployment]
    K --> N[Prometheus]
    M --> O[Metrics Server]
    M --> P[kube-state-metrics]

    P --> N
    N --> Q[Grafana Dashboard]
```

The architecture separates the research pipeline from the service and infrastructure monitoring layers.

---

## 3. Key Components

| Component | Description |
|---|---|
| Topology generation | Generates a synthetic hierarchical network of Tier-0, Tier-1, and Tier-2 sites. |
| Telemetry simulation | Produces time-series network telemetry and synthetic fault events. |
| Fault prediction | Evaluates XGBoost models for predicting degradation at multiple forecasting horizons. |
| Security detection | Uses rule-based detection and Isolation Forest anomaly detection. |
| Incident correlation | Compares graph-aware correlation with a time-only baseline. |
| Graph impact analysis | Estimates infrastructure and service reachability after an incident. |
| Mitigation evaluation | Compares host isolation and service isolation strategies. |
| REST API | Exposes the system's main capabilities through FastAPI. |
| Containerisation | Packages the API using Docker. |
| Orchestration | Deploys and manages API replicas using Kubernetes. |
| Monitoring | Collects API and Kubernetes metrics using Prometheus and Grafana. |

---

## 4. Synthetic Infrastructure

The primary topology contains:

| Property | Value |
|---|---:|
| Total sites | 150 |
| Tier-0 sites | 1 |
| Tier-1 sites | 10 |
| Tier-2 sites | 139 |
| Network links | 298 |
| Telemetry interval | 5 minutes |

The topology includes backbone, peer, and access links.

A heterogeneous graph representation additionally models infrastructure entities such as sites, network links, and storage endpoints, together with their relationships.

The project also evaluates alternative synthetic topology families, including scale-free, small-world, and random networks.

All topology and telemetry data used in these experiments are synthetic.

---

## 5. Fault Prediction

The fault prediction pipeline evaluates whether a network link will experience degradation within a future forecasting window.

Three prediction horizons are considered:

- 15 minutes
- 30 minutes
- 60 minutes

The primary model is XGBoost, evaluated using chronological train, validation, and test splits.

### Primary evaluation results

The following results correspond to the primary seed-42 experiment.

| Forecast horizon | PR-AUC | F1-score |
|---|---:|---:|
| 15 minutes | 0.9966 | 0.9736 |
| 30 minutes | 0.8420 | 0.8293 |
| 60 minutes | 0.4525 | 0.5070 |

The results indicate stronger predictive performance at shorter forecasting horizons, with performance declining as the prediction window increases.

These results are specific to the synthetic data-generation and evaluation setup. They should not be interpreted as expected performance on real WLCG telemetry.

---

## 6. Cross-Seed and Cross-Topology Evaluation

An independent evaluation was conducted using a second synthetic topology and telemetry realization.

- Training and validation: seed 42.
- Independent evaluation: seed 43.
- Both realizations contain 150 sites and 298 links.
- The edge configurations differ between the two topologies.
- The evaluation dataset contains 600,768 records.

### Independent evaluation results

| Horizon | PR-AUC | ROC-AUC | F1-score |
|---|---:|---:|---:|
| 15 minutes | 0.9945 | 0.9999 | 0.9675 |
| 30 minutes | 0.8338 | 0.9668 | 0.8189 |
| 60 minutes | 0.4462 | 0.7284 | 0.4966 |

The results show similar performance across these two synthetic realizations.

However, this is an initial robustness check, not evidence of generalisation to real WLCG infrastructure. Both evaluations use the same simulator and fault-generation assumptions, and only two random seeds have been evaluated in this experiment.

See [CROSS_SEED_EVALUATION.md](CROSS_SEED_EVALUATION.md) for the detailed evaluation methodology, results, interpretation, and limitations.

---

## 7. Security Anomaly Detection

The security pipeline generates synthetic security events representing:

- Brute-force activity.
- Unusual access patterns.
- Abnormal traffic spikes.

Isolation Forest is trained using normal-only training events to evaluate unsupervised anomaly detection.

### Multi-seed evaluation

For the combined detector with contamination set to 0.01, the five-seed experiment reported:

| Metric | Mean |
|---|---:|
| Precision | 0.7757 |
| Recall | 0.6200 |
| F1-score | 0.6848 |
| PR-AUC | 0.7626 |
| False-positive rate | 0.0095 |

These results illustrate the trade-off between anomaly detection coverage and false-positive rates.

The evaluation uses synthetic security events and does not establish effectiveness against real-world attacks.

---

## 8. Incident Correlation

The incident correlation component compares:

1. Graph-aware correlation using infrastructure relationships.
2. A time-only baseline using temporal proximity.

A circular-shift permutation experiment with 999 shifts was used to evaluate whether observed associations exceeded the selected null baseline.

Neither approach showed statistically significant evidence of above-null association at the 0.05 significance level.

This is an important negative result: graph-aware correlation was more selective in the experiment, but the evaluation did not establish statistically significant improvement.

The experiment is exploratory and subject to the assumptions of its synthetic event generator, matching procedure, and permutation-based null model. It does not establish causal relationships.

---

## 9. Graph Impact and Mitigation Analysis

The impact-analysis component models infrastructure dependencies and estimates reachability after simulated incidents.

The mitigation experiments compare:

- No mitigation.
- Host isolation.
- Service isolation.

### Resilience benchmark

A five-seed benchmark evaluated eight services across three mitigation strategies.

| Strategy | Mean blast-radius reduction |
|---|---:|
| No mitigation | 0% |
| Host isolation | 79.28% |
| Service isolation | 100%* |

\*The service-isolation result reflects the benchmark's reachability definition: isolating the affected service removes its reachable impact by construction. It should not be interpreted as proof that service isolation is universally the best operational strategy.

Host isolation reduced the measured infrastructure blast radius while potentially affecting connectivity. The experiments also examine service availability and collateral effects.

These are graph-based simulation results, not measurements of real infrastructure availability or recovery time.

---

## 10. Containerisation and Kubernetes

CloudGuard-WLCG includes a containerised API and a local Kubernetes deployment workflow.

### Docker

The project provides:

- A Dockerfile for building the API image.
- Docker Compose configuration for running the API and monitoring services.
- Health checks through the API health endpoint.

### Kubernetes

The local Kubernetes environment uses Kind and includes:

- API deployment with multiple replicas.
- Kubernetes service exposure.
- Replica scaling.
- Pod self-healing verification.
- Metrics Server for resource metrics.
- kube-state-metrics for Kubernetes object-state metrics.

The deployment was tested in a local Kind cluster. It is not a production Kubernetes deployment.

### Example Kubernetes commands

Apply the monitoring components:

```powershell
kubectl apply -f k8s/metrics-server.yaml
kubectl apply -f k8s/kube-state-metrics.yaml
```

Check cluster nodes and pods:

```powershell
kubectl get nodes
kubectl get pods -A
```

Check resource metrics:

```powershell
kubectl top nodes
kubectl top pods -A
```

---

## 11. Monitoring and Observability

The project integrates Prometheus and Grafana for infrastructure and API observability.

### Prometheus

Prometheus collects:

- API request counts.
- HTTP response status metrics.
- API request latency.
- Kubernetes object-state metrics through kube-state-metrics.

The API exposes Prometheus metrics through:

```text
/metrics
```

Kubernetes resource metrics are collected separately through Metrics Server.

### Grafana

A provisioned Grafana dashboard named **CloudGuard-WLCG Overview** provides API monitoring panels:

1. Total API Requests.
2. HTTP Requests per Second.
3. HTTP Status Codes.
4. API Request Latency (p95).
5. Request Count by Endpoint.

The current dashboard focuses on API observability. Kubernetes state metrics are collected by Prometheus separately and are not represented as panels in this dashboard.

### Start the monitoring stack

```powershell
docker compose up --build -d
```

Check running services:

```powershell
docker compose ps
```

Access the services:

| Service | Local URL |
|---|---|
| FastAPI | http://localhost:8000 |
| Swagger UI | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

**Important:** The Docker Compose configuration uses the external Docker network `kind`. Create and start the local Kind cluster before starting the full monitoring stack.

The Grafana development credentials are configured for local use. Change the default credentials and secure the deployment before exposing Grafana beyond your local machine.

The Metrics Server manifest includes a kubelet TLS verification workaround intended only for the local Kind environment. It should not be copied into a production cluster configuration without appropriate security review.

---

## 12. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.13 | Core implementation |
| NetworkX | Infrastructure and dependency graphs |
| NumPy and Pandas | Data processing |
| PyArrow | Parquet datasets |
| XGBoost | Fault prediction |
| Scikit-learn | Anomaly detection and evaluation |
| Matplotlib | Research visualisations |
| FastAPI | REST API |
| Uvicorn | API server |
| Docker | Containerisation |
| Kubernetes | Container orchestration |
| Kind | Local Kubernetes environment |
| Prometheus | Metrics collection |
| Grafana | Monitoring dashboards |
| Pytest | Automated testing |
| GitHub Actions | Continuous integration |

---

## 13. Project Structure

```text
wlcg-fault-lens/
|
|-- .github/
|   `-- workflows/
|       `-- ci.yml
|
|-- src/
|   `-- wlcg_fault_lens/
|       |-- api/
|       |-- evaluation/
|       |-- features/
|       |-- fault_injection/
|       |-- impact_analysis/
|       |-- incident_correlation/
|       |-- models/
|       |-- security/
|       |-- simulation/
|       |-- telemetry/
|       |-- topology/
|       `-- visualization/
|
|-- data/
|   |-- raw/
|   |-- processed/
|   `-- synthetic/
|
|-- experiments/
|-- models/
|   `-- xgboost/
|
|-- reports/
|-- tests/
|
|-- k8s/
|   |-- kube-state-metrics.yaml
|   `-- metrics-server.yaml
|
|-- monitoring/
|   |-- grafana/
|   |   |-- dashboards/
|   |   `-- provisioning/
|   `-- prometheus/
|
|-- Dockerfile
|-- docker-compose.yml
|-- .dockerignore
|-- pyproject.toml
`-- README.md
```

Generated datasets, model artefacts, and experiment reports are maintained separately from the source code where appropriate.

---

## 14. Installation and Local Execution

### Requirements

- Python 3.13
- Git
- Docker Desktop (for containerised execution)
- Kind and kubectl (for Kubernetes deployment)

### Clone the repository

```bash
git clone https://github.com/chinmayee-singh/wlcg-gnn-fault-predictor.git wlcg-fault-lens
cd wlcg-fault-lens
```

### Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install the project

```powershell
python -m pip install --upgrade pip
pip install -e .
```

### Run the API

```powershell
uvicorn wlcg_fault_lens.api.main:app --host 127.0.0.1 --port 8000
```

Open:

- API documentation: http://localhost:8000/docs
- OpenAPI schema: http://localhost:8000/openapi.json
- Health check: http://localhost:8000/health
- Prometheus metrics: http://localhost:8000/metrics

---

## 15. Docker Deployment

The project includes a Dockerfile and Docker Compose configuration.

### Build and start

```powershell
docker compose up --build
```

To run in detached mode:

```powershell
docker compose up --build -d
```

### Check container status

```powershell
docker compose ps
```

### View API logs

```powershell
docker compose logs -f api
```

### Stop the application

```powershell
docker compose down
```

The API is available at:

- http://localhost:8000
- http://localhost:8000/docs

Docker health checks use the `/health` endpoint.

For the complete monitoring stack, ensure the local Kind cluster and its external Docker network are available before starting Compose.

---

## 16. API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health status |
| GET | `/topology` | Topology information |
| GET | `/metrics` | Prometheus metrics |
| POST | `/predict` | Fault prediction |
| POST | `/security/detect` | Security anomaly detection |
| POST | `/impact` | Graph-based impact analysis |
| POST | `/mitigation` | Mitigation evaluation |
| POST | `/correlate` | Incident correlation |

Interactive request and response schemas are available through the Swagger UI at `/docs`.

---

## 17. Testing and Continuous Integration

The project uses Pytest for automated testing.

Run the complete test suite:

```powershell
pytest -v
```

Latest recorded full local test result:

```text
183 passed, 1 warning
```

The warning was related to a Starlette test-client dependency deprecation and did not cause test failures.

### Continuous Integration

GitHub Actions runs the automated test suite across:

- Python 3.11
- Python 3.13

The workflow runs on pushes and pull requests targeting the `main` branch.

[View GitHub Actions](https://github.com/chinmayee-singh/wlcg-gnn-fault-predictor/actions)

---

## 18. Research Limitations

The following limitations are important when interpreting the results:

1. **Synthetic data:** The infrastructure, telemetry, faults, and security events are generated by simulation.
2. **No production integration:** The project has not been deployed on or connected to real WLCG infrastructure.
3. **Limited independent seeds:** Some robustness experiments use only a small number of random realizations.
4. **Simulator assumptions:** Results depend on the topology generator, fault-generation process, and event distributions.
5. **Graph-based impact proxies:** Reachability and blast-radius measurements do not fully represent operational service health.
6. **Correlation is not causation:** Incident associations do not establish causal relationships.
7. **No operational validation:** Performance and mitigation results require validation against realistic operational data before practical deployment.
8. **Local infrastructure testing:** Docker, Kind, and monitoring integrations have been tested in a local environment, not at production scale.

The project should therefore be interpreted as a reproducible experimental framework for investigating infrastructure reliability concepts, rather than a production-ready monitoring or security system.

---

## 19. Future Work

Potential extensions include:

- Expand cross-seed evaluation and report mean and standard deviation across more independent runs.
- Evaluate fault prediction across different topology families.
- Investigate temporal and graph-based forecasting approaches.
- Improve incident matching and statistical validation.
- Evaluate mitigation under more realistic service-dependency and recovery models.
- Incorporate realistic operational datasets where access and permissions allow.
- Extend Grafana dashboards with Kubernetes resource and workload panels.
- Improve API input validation, observability, and deployment documentation.

---

## 20. Acknowledgements

This project is an independent portfolio and research prototype inspired by the scale and distributed nature of the Worldwide LHC Computing Grid (WLCG).

It is not affiliated with, endorsed by, or an official contribution to CERN or WLCG.

---

## License

No license has been specified in this README. Add an appropriate `LICENSE` file before explicitly granting others permission to reuse, modify, or distribute the project.