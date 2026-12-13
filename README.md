# CloudGuard-WLCG

**A reproducible research prototype for fault prediction, security anomaly detection, incident correlation, and graph-based resilience analysis in WLCG-inspired distributed infrastructure.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Docker](https://img.shields.io/badge/Deployment-Docker-2496ED)
![Kubernetes](https://img.shields.io/badge/Orchestration-Kubernetes-326CE5)
![Prometheus](https://img.shields.io/badge/Monitoring-Prometheus-E6522C)
![Grafana](https://img.shields.io/badge/Dashboards-Grafana-F46800)
![Tests](https://img.shields.io/badge/Tests-195%20passed-brightgreen)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)

**Repository:** https://github.com/chinmayee-singh/wlcg-gnn-fault-predictor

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

    C --> E[Historical Feature Engineering]
    E --> F[Fault Prediction]

    C --> G[Graph Neighbour Feature Engineering]
    G --> F

    D --> H[Security Anomaly Detection]

    F --> I[Incident Correlation]
    H --> I

    I --> J[Graph Impact Analysis]
    J --> K[Mitigation Evaluation]

    K --> L[FastAPI Service]
    L --> M[Docker Deployment]

    M --> N[Kubernetes Deployment]
    L --> O[Prometheus]

    N --> P[Metrics Server]
    N --> Q[kube-state-metrics]

    Q --> O
    O --> R[Grafana Dashboard]
```

The architecture separates the research pipeline from the service and infrastructure monitoring layers.

Graph-derived neighbour telemetry features are evaluated as additional XGBoost inputs. The implementation does not use a graph neural network.

---

## Project Screenshots

The following figures and screenshots illustrate the synthetic infrastructure, experimental results, deployment, and monitoring components.

### Research and evaluation

![WLCG-inspired topology](docs/screenshots/06-wlcg-topology.png)

![Heterogeneous topology](docs/screenshots/07-heterogeneous-topology.png)

![Degree bias analysis](docs/screenshots/08-degree-bias-analysis.png)

![Cascade root-degree analysis](docs/screenshots/09-root-degree-cascade-analysis.png)

![Fault prediction performance](docs/screenshots/10-fault-prediction-performance.png)

![Security multi-seed evaluation](docs/screenshots/11-security-multiseed-evaluation.png)

![Mitigation by service](docs/screenshots/12-mitigation-by-service.png)

### Deployment and monitoring

![CloudGuard API](<docs/screenshots/cloudguard api.png>)

![Kubernetes deployment](<docs/screenshots/kubernates.png>)

![Kubernetes deployment details](<docs/screenshots/kubernates 2.png>)

![Prometheus monitoring](<docs/screenshots/prometheus.png>)

---

## 3. Key Components

| Component | Description |
|---|---|
| Topology generation | Generates a synthetic hierarchical network of Tier-0, Tier-1, and Tier-2 sites. |
| Telemetry simulation | Produces time-series network telemetry and synthetic fault events. |
| Fault prediction | Evaluates XGBoost models for predicting degradation at multiple forecasting horizons. |
| Graph feature engineering | Calculates neighbour-link telemetry features from network topology. |
| Security detection | Uses rule-based detection and Isolation Forest anomaly detection. |
| Incident correlation | Compares graph-aware correlation with a time-only baseline. |
| Graph impact analysis | Estimates infrastructure and service reachability after an incident. |
| Mitigation evaluation | Compares host isolation and service isolation strategies. |
| REST API | Exposes the system's main capabilities through FastAPI. |
| Containerisation | Packages the API and supporting services using Docker. |
| Orchestration | Deploys the API on a local Kubernetes cluster using Kind. |
| Monitoring | Collects application and Kubernetes metrics using Prometheus and Grafana. |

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

A heterogeneous graph representation additionally models:

| Entity or relationship | Count |
|---|---:|
| Site nodes | 150 |
| Network-link nodes | 298 |
| Storage-endpoint nodes | 150 |
| Total graph nodes | 598 |
| INCIDENT_TO relationships | 1,192 |
| HAS_ENDPOINT relationships | 150 |
| BELONGS_TO relationships | 150 |
| Total relationships | 1,492 |

The project also evaluates alternative synthetic topology families, including:

- WLCG-inspired hierarchical topology.
- Scale-free topology.
- Small-world topology.
- Random topology.

All topology and telemetry data used in these experiments are synthetic.

---

## 5. Fault Prediction

The fault prediction pipeline evaluates whether a network link will experience degradation within a future forecasting window.

Three prediction horizons are considered:

- 15 minutes
- 30 minutes
- 60 minutes

The primary model is XGBoost, evaluated using chronological train, validation, and test splits.

The feature-engineering pipeline includes historical and rolling telemetry features. Features that would reveal future fault state are excluded from model inputs.

### Primary evaluation results

The following results correspond to the primary seed-42 experiment.

| Forecast horizon | PR-AUC | ROC-AUC | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|
| 15 minutes | 0.9966 | 0.9999 | 0.9800 | 0.9672 | 0.9736 |
| 30 minutes | 0.8420 | 0.9689 | 0.9602 | 0.7298 | 0.8293 |
| 60 minutes | 0.4525 | 0.7283 | 0.8304 | 0.3649 | 0.5070 |

The results indicate stronger predictive performance at shorter forecasting horizons, with performance declining as the prediction window increases.

These results are specific to the synthetic data-generation and evaluation setup. They should not be interpreted as expected performance on real WLCG telemetry.

---

## 6. Graph-Derived Neighbour Telemetry Features

The project evaluates whether local network topology provides additional predictive information beyond the target link's own telemetry.

Five graph-derived features are calculated from measurements on links sharing either endpoint site:

- Neighbour link count.
- Mean neighbour latency.
- Mean neighbour packet loss.
- Mean neighbour bandwidth utilisation.
- Mean neighbour throughput.

The target link is excluded from its own neighbour aggregates.

Features use measurements from the same timestamp and do not access future telemetry, fault labels, fault state, or cascade metadata.

### Experimental methodology

A paired comparison was performed between:

1. Telemetry-only features.
2. Telemetry plus graph-derived neighbour features.

Both feature sets use the same generated datasets, chronological partitions, and seed-specific model configuration.

The evaluation covers 15 random seeds (42–56) across independent and cascade-70c synthetic fault scenarios.

### Mean PR-AUC comparison

| Dataset | Horizon | Telemetry only | Telemetry + graph | Mean change |
|---|---:|---:|---:|---:|
| Independent | 15 min | 0.99642 | 0.99622 | -0.00020 |
| Independent | 30 min | 0.84052 | 0.83807 | -0.00245 |
| Independent | 60 min | 0.44987 | 0.44522 | -0.00465 |
| Cascade 70c | 15 min | 0.99859 | 0.99853 | -0.00006 |
| Cascade 70c | 30 min | 0.83381 | 0.84413 | +0.01033 |
| Cascade 70c | 60 min | 0.43614 | 0.44480 | +0.00867 |

### Interpretation

Graph-derived features did not consistently improve prediction across all scenarios.

The clearest improvement occurred in the 30-minute cascade scenario: PR-AUC improved in 14 of 15 seeds.

The 60-minute cascade scenario improved in 12 of 15 seeds, although the paired differences were more variable.

In the independent scenario, graph features did not improve mean PR-AUC at any evaluated horizon.

Consequently, telemetry-only features remain the default baseline, while graph-enhanced features are retained as an experimental option.

This experiment evaluates graph-derived telemetry features with XGBoost. It is not a graph neural network (GNN).

The 15 seeds represent different random realisations within the same synthetic topology family. They do not represent 15 independent topology families or real WLCG deployments. No formal statistical significance claim is made from these comparisons.

**Feature availability assumption:** Neighbour measurements from the same timestamp are assumed to be available when the prediction is made. Operational deployment would require validating telemetry arrival times and feature availability.

---

## 7. Cross-Seed and Cross-Topology Evaluation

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

However, this is an initial robustness check, not evidence of generalisation to real WLCG infrastructure. Both evaluations use the same simulator and fault-generation assumptions, and only two random seeds have been evaluated in this prediction experiment.

See [CROSS_SEED_EVALUATION.md](CROSS_SEED_EVALUATION.md) for the detailed evaluation methodology, results, interpretation, and limitations.

### Fault propagation and degree bias

The project also evaluates fault propagation under different propagation models:

- Independent propagation.
- Degree-normalised propagation.

The experiments investigate whether highly connected root endpoints disproportionately influence simulated cascade size.

In the WLCG-inspired topology, degree-normalised propagation reduces the observed association between root endpoint degree and cascade size compared with independent propagation.

These results demonstrate sensitivity to the propagation assumptions and should not be interpreted as measurements of real-world failure propagation.

---

## 8. Security Anomaly Detection

The security pipeline generates synthetic security events representing:

- Brute-force activity.
- Unusual access patterns.
- Abnormal traffic spikes.

Isolation Forest is trained using normal-only training events to evaluate unsupervised anomaly detection.

The combined detector integrates rule-based signals and anomaly detection.

### Multi-seed evaluation

For the combined detector with contamination set to 0.01, the five-seed experiment reported:

| Metric | Mean ± Standard Deviation |
|---|---:|
| Precision | 0.7757 ± 0.0344 |
| Recall | 0.6200 ± 0.1096 |
| F1-score | 0.6848 ± 0.0712 |
| PR-AUC | 0.7626 ± 0.0550 |
| False-positive rate | 0.0095 ± 0.0022 |

These results illustrate the trade-off between anomaly detection coverage and false-positive rates.

The evaluation uses synthetic security events and does not establish effectiveness against real-world attacks.

---

## 9. Incident Correlation

The incident correlation component compares:

1. Graph-aware correlation using infrastructure relationships.
2. A time-only baseline using temporal proximity.

A circular-shift permutation experiment with 999 shifts was used to evaluate whether observed associations exceeded the selected null baseline.

Neither approach showed statistically significant evidence of above-null association at the 0.05 significance level.

This is an important negative result: graph-aware correlation was more selective in the experiment, but the evaluation did not establish statistically significant improvement.

The experiment is exploratory and subject to the assumptions of its synthetic event generator, matching procedure, and permutation-based null model. It does not establish causal relationships.

---

## 10. Graph Impact and Mitigation Analysis

The impact-analysis component models infrastructure dependencies and estimates reachability after simulated incidents.

The mitigation experiments compare:

- No mitigation.
- Host isolation.
- Service isolation.

### Resilience benchmark

A five-seed benchmark evaluated three mitigation strategies.

| Strategy | Mean blast-radius reduction |
|---|---:|
| No mitigation | 0% |
| Host isolation | 79.28% |
| Service isolation | 100%* |

\*The service-isolation result reflects the benchmark's reachability definition: isolating the affected service removes its reachable impact by construction. It should not be interpreted as proof that service isolation is universally the best operational strategy.

Host isolation reduced the measured infrastructure blast radius while potentially affecting connectivity. The experiments also examine service availability and collateral effects.

These are graph-based simulation results, not measurements of real infrastructure availability or recovery time.

---

## 11. Containerisation and Kubernetes

The project includes Docker-based packaging and a local Kubernetes deployment using Kind.

### Docker

The Docker configuration packages the FastAPI application and its runtime dependencies.

Docker Compose manages the API, Prometheus, and Grafana services.

### Kubernetes

The Kubernetes deployment uses a local Kind cluster.

The deployment configuration includes:

- CloudGuard API deployment.
- Kubernetes service exposure.
- Multiple API replicas.
- Health checks and readiness monitoring.
- Metrics Server.
- kube-state-metrics.

The local deployment was used to verify:

- Pod startup and readiness.
- Deployment rollout.
- Replica scaling.
- Pod recovery behaviour.
- Kubernetes resource metrics.

These tests were performed in a local development environment and do not establish production-scale reliability.

### Example Kubernetes commands

Check cluster nodes:

```powershell
kubectl get nodes
```

Check deployments:

```powershell
kubectl get deployments
```

Check pods:

```powershell
kubectl get pods -A
```

Check services:

```powershell
kubectl get services
```

Check resource usage:

```powershell
kubectl top nodes
kubectl top pods -A
```

Check deployment rollout:

```powershell
kubectl rollout status deployment/cloudguard-wlcg-api
```

---

## 12. Monitoring and Observability

CloudGuard-WLCG integrates Prometheus and Grafana for application and infrastructure monitoring.

### Prometheus

Prometheus collects application metrics exposed by the FastAPI service through:

```text
/metrics
```

The API exposes HTTP request counters and request-duration metrics.

The standard Prometheus configuration monitors the API application.

A separate Kubernetes-aware configuration also scrapes Kubernetes state metrics from kube-state-metrics.

### Grafana

Grafana provides a dashboard for observing API activity and application performance.

The current dashboard focuses on application observability, including HTTP request and duration metrics.

Kubernetes state metrics are collected separately and can support future dashboard extensions.

### Monitoring configurations

The default Docker Compose configuration starts the API, Prometheus, and Grafana. It monitors application metrics exposed by the API.

The Kubernetes-aware configuration additionally requires a running Kind cluster and its Docker network.

#### Configure Grafana credentials

Create a local environment file:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set a strong local Grafana administrator password.

Do not commit `.env` or real credentials to the repository.

#### Standard monitoring

Ensure Docker Desktop is running.

Start the standard monitoring stack:

```powershell
docker compose up --build -d
```

#### Kubernetes-aware monitoring

First ensure the local Kind cluster is running and its Docker network is available.

Start the Kubernetes-aware monitoring configuration:

```powershell
docker compose -f docker-compose.yml -f docker-compose.kind.yml up --build -d
```

This overlay uses `monitoring/prometheus/prometheus-k8s.yml` to collect both application and Kubernetes state metrics.

### Check service status

```powershell
docker compose ps
```

### Service endpoints

| Service | URL |
|---|---|
| CloudGuard API | http://localhost:8000 |
| API documentation | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

### Verify application health

```powershell
Invoke-RestMethod http://localhost:8000/health
```

### Verify application metrics

```powershell
Invoke-WebRequest http://localhost:8000/metrics
```

### Verify Prometheus health

```powershell
Invoke-RestMethod http://localhost:9090/-/healthy
```

### Verify Grafana health

```powershell
Invoke-RestMethod http://localhost:3000/api/health
```

### Check Prometheus target health

```powershell
$targets = Invoke-RestMethod http://localhost:9090/api/v1/targets

$targets.data.activeTargets |
    Select-Object @{N="Job";E={$_.labels.job}},
                  @{N="Health";E={$_.health}},
                  @{N="Error";E={$_.lastError}} |
    Format-Table -AutoSize
```

The application metrics target was verified in the standard Compose configuration. Kubernetes-state metrics are available through the separate Kind-aware monitoring configuration.

**Security note:** Configure a strong Grafana administrator password before exposing the monitoring stack beyond a local development environment. Do not commit credentials to the repository.

---

## 13. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| NetworkX | Infrastructure and dependency graphs |
| NumPy and Pandas | Data processing |
| PyArrow | Parquet datasets |
| XGBoost | Fault prediction |
| Scikit-learn | Anomaly detection and evaluation |
| Matplotlib | Research visualisations |
| FastAPI | REST API |
| Uvicorn | API server |
| Docker | Containerisation |
| Docker Compose | Local service orchestration |
| Kubernetes | Container orchestration |
| Kind | Local Kubernetes cluster |
| Prometheus | Metrics collection |
| Grafana | Monitoring dashboards |
| Pytest | Automated testing |
| GitHub Actions | Continuous integration |

---

## 14. Project Structure

```text
wlcg-fault-lens/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── src/
│   └── wlcg_fault_lens/
│       ├── api/
│       ├── evaluation/
│       │   ├── graph_feature_comparison.py
│       │   ├── graph_feature_multiseed.py
│       │   └── graph_feature_multiseed_extend.py
│       ├── features/
│       │   └── graph.py
│       ├── fault_injection/
│       ├── impact_analysis/
│       ├── incident_correlation/
│       ├── models/
│       ├── security/
│       ├── simulation/
│       ├── telemetry/
│       ├── topology/
│       └── visualization/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── synthetic/
│
├── experiments/
│
├── k8s/
│   ├── metrics-server.yaml
│   └── kube-state-metrics.yaml
│
├── models/
│   └── xgboost/
│
├── monitoring/
│   ├── prometheus/
│   │   ├── prometheus.yml
│   │   └── prometheus-k8s.yml
│   └── grafana/
│       ├── dashboards/
│       └── provisioning/
│
├── reports/
│   └── graph_feature_comparison/
│       └── multi_seed/
│
├── docs/
│   └── screenshots/
│
├── tests/
│
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── docker-compose.kind.yml
├── .dockerignore
├── .gitignore
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
├── CROSS_SEED_EVALUATION.md
└── README.md
```

The repository contains source code, experiment scripts, selected model artefacts, evaluation reports, deployment configurations, and documentation. Generated datasets and intermediate outputs are managed separately where appropriate.

---

## 15. Installation and Local Execution

### Requirements

- Python 3.10 or newer (CI tested on Python 3.11 and 3.13).
- Git.
- Docker Desktop (for containerised execution).
- Kind and kubectl (for Kubernetes deployment).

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

For development and testing dependencies:

```powershell
python -m pip install -r requirements-dev.txt
```

### Run the API

```powershell
uvicorn wlcg_fault_lens.api.main:app --host 127.0.0.1 --port 8000
```

Open:

- API documentation: http://localhost:8000/docs
- OpenAPI schema: http://localhost:8000/openapi.json
- Health check: http://localhost:8000/health

---

## 16. Docker Deployment

The project includes a Dockerfile and Docker Compose configuration.

### Configure environment variables

```powershell
Copy-Item .env.example .env
```

Set a strong Grafana administrator password in `.env`.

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

The default Compose configuration does not require a Kind cluster.

For Kubernetes-aware Prometheus monitoring, use the separate Kind overlay described in Section 12.

---

## 17. API Endpoints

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

## 18. Testing and Continuous Integration

The project uses Pytest for automated testing.

Run the complete test suite:

```powershell
python -m pytest -v
```

Latest recorded full local test result:

```text
195 passed, 1 warning
```

The warning was related to a Starlette test-client dependency deprecation and did not cause test failures.

### Continuous Integration

GitHub Actions runs the automated test suite across:

- Python 3.11
- Python 3.13

The workflow runs on pushes and pull requests targeting the `main` branch.

[View GitHub Actions](https://github.com/chinmayee-singh/wlcg-gnn-fault-predictor/actions)

---

## 19. Research Limitations

The following limitations are important when interpreting the results:

1. **Synthetic data:** The infrastructure, telemetry, faults, and security events are generated by simulation.
2. **No production integration:** The project has not been deployed on or connected to real WLCG infrastructure.
3. **Experiment-specific evaluation coverage:** The graph-feature comparison uses 15 seeds, while other experiments use different seed counts. The two-seed prediction cross-seed experiment remains an initial robustness check, not broad evidence of generalisation.
4. **Simulator assumptions:** Results depend on the topology generator, fault-generation process, and event distributions.
5. **Graph-based impact proxies:** Reachability and blast-radius measurements do not fully represent operational service health.
6. **Correlation is not causation:** Incident associations do not establish causal relationships.
7. **No operational validation:** Performance and mitigation results require validation against realistic operational data before practical deployment.
8. **Local infrastructure testing:** Docker, Kind, and monitoring integrations have been tested in a local environment, not at production scale.
9. **Graph-feature availability:** Same-timestamp neighbour telemetry is assumed to be available at prediction time. Operational telemetry delays have not been evaluated.

The project should therefore be interpreted as a reproducible experimental framework for investigating infrastructure reliability concepts, rather than a production-ready monitoring or security system.

---

## 20. Future Work

Potential extensions include:

- Expand independent-seed evaluation for security detection and mitigation.
- Evaluate fault prediction across held-out topology families.
- Investigate temporal and graph-based forecasting approaches.
- Improve incident matching and statistical validation.
- Evaluate mitigation under more realistic service-dependency and recovery models.
- Incorporate realistic operational datasets where access and permissions allow.
- Extend Grafana dashboards with Kubernetes resource and workload panels.
- Improve API input validation, observability, and deployment documentation.
- Evaluate telemetry arrival delays and missing-neighbour measurements.

---

## 21. Acknowledgements

This project is an independent portfolio and research prototype inspired by the scale and distributed nature of the Worldwide LHC Computing Grid (WLCG).

It is not affiliated with, endorsed by, or an official contribution to CERN or WLCG.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for the full license text.
