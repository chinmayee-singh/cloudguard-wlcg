
# CloudGuard-WLCG

**A reproducible research prototype for fault prediction, security anomaly detection, incident correlation, and graph-based resilience analysis in WLCG-inspired distributed infrastructure.**

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Docker](https://img.shields.io/badge/Deployment-Docker-2496ED)
![Kubernetes](https://img.shields.io/badge/Orchestration-Kubernetes-326CE5)
![Prometheus](https://img.shields.io/badge/Monitoring-Prometheus-E6522C)
![Grafana](https://img.shields.io/badge/Dashboards-Grafana-F46800)
![Tests](https://img.shields.io/badge/Tests-195%20passed-brightgreen)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)

**Repository:** https://github.com/chinmayee-singh/cloudguard-wlcg

> **Research disclaimer:** CloudGuard-WLCG is an independent research prototype evaluated using synthetic, WLCG-inspired infrastructure and telemetry. It is not an official CERN or WLCG project, is not connected to production WLCG infrastructure, and has not been validated using operational WLCG data.

---

## Table of Contents

1. [Overview](#1-overview)
2. [System Architecture](#2-system-architecture)
3. [Key Components](#3-key-components)
4. [Synthetic Infrastructure](#4-synthetic-infrastructure)
5. [Fault Prediction](#5-fault-prediction)
6. [Graph-Derived Neighbour Telemetry Features](#6-graph-derived-neighbour-telemetry-features)
7. [Cross-Seed and Cross-Topology Evaluation](#7-cross-seed-and-cross-topology-evaluation)
8. [Security Anomaly Detection](#8-security-anomaly-detection)
9. [Incident Correlation](#9-incident-correlation)
10. [Graph Impact and Mitigation Analysis](#10-graph-impact-and-mitigation-analysis)
11. [Containerisation and Kubernetes](#11-containerisation-and-kubernetes)
12. [Monitoring and Observability](#12-monitoring-and-observability)
13. [Technology Stack](#13-technology-stack)
14. [Project Structure](#14-project-structure)
15. [Installation and Local Execution](#15-installation-and-local-execution)
16. [Docker Deployment](#16-docker-deployment)
17. [API Endpoints](#17-api-endpoints)
18. [Testing and Continuous Integration](#18-testing-and-continuous-integration)
19. [Research Limitations](#19-research-limitations)
20. [Future Work](#20-future-work)
21. [Acknowledgements](#21-acknowledgements)
22. [License](#license)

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

### Project objectives

1. Construct a reproducible synthetic representation of a hierarchical distributed computing infrastructure.
2. Evaluate multi-horizon network degradation prediction.
3. Investigate whether graph-derived neighbour telemetry features provide additional predictive information.
4. Evaluate security anomaly detection using synthetic security events.
5. Compare graph-aware incident correlation with a time-only baseline.
6. Estimate infrastructure impact and evaluate mitigation strategies using dependency graphs.
7. Expose core functionality through a REST API.
8. Demonstrate containerisation, orchestration, autoscaling, and observability in a local environment.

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

### Research and evaluation screenshots

The following figures illustrate the synthetic infrastructure, experimental results, and evaluation components.

![WLCG-inspired topology](docs/screenshots/06-wlcg-topology.png)

![Heterogeneous topology](docs/screenshots/07-heterogeneous-topology.png)

![Degree bias analysis](docs/screenshots/08-degree-bias-analysis.png)

![Cascade root-degree analysis](docs/screenshots/09-root-degree-cascade-analysis.png)

![Fault prediction performance](docs/screenshots/10-fault-prediction-performance.png)

![Security multi-seed evaluation](docs/screenshots/11-security-multiseed-evaluation.png)

![Mitigation by service](docs/screenshots/12-mitigation-by-service.png)

### Deployment screenshots

![CloudGuard API](docs/screenshots/cloudguard-api.png)

![Kubernetes deployment](docs/screenshots/kubernetes.png)

![Kubernetes deployment details](docs/screenshots/kubernetes-details.png)

![Prometheus monitoring](docs/screenshots/prometheus.png)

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

### Interpretation of prediction results

The high 15-minute PR-AUC reflects the relationship between the generated telemetry signals and the synthetic fault labels in this experiment.

The chronological evaluation split and exclusion of future-state information from model inputs are intended to reduce temporal leakage.

However, strong performance on this synthetic dataset does not establish equivalent predictive performance on real infrastructure. The model's effectiveness would need to be evaluated using representative operational telemetry and independently validated fault labels.

### Operational prediction API

The trained XGBoost models are exposed through the FastAPI `/predict` endpoint.

The endpoint supports:

- `will_degrade_15m`
- `will_degrade_30m`
- `will_degrade_60m`

It accepts feature records directly in the request and returns prediction probabilities, decision thresholds, operational alert status, and severity.

The live endpoint was tested successfully for all three forecasting horizons, with HTTP 200 responses.

A prediction below its configured threshold is classified as normal rather than generating an operational alert.

The API response explicitly identifies the synthetic-data limitation. These predictions are not validated for production WLCG operations.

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

### Impact analysis assumptions

The current impact-analysis implementation uses an undirected, unweighted connectivity representation to estimate reachability and infrastructure impact.

It does not model directional routing, link capacity, bandwidth constraints, routing policies, failure probabilities, recovery time, or measured operational service health.

Consequently, affected-node counts and blast-radius measurements are graph-based simulation estimates. They should not be interpreted as predictions of real service outages or recovery behaviour.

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

CloudGuard-WLCG provides Docker-based packaging and a reproducible local Kubernetes deployment using [Kind](https://kind.sigs.k8s.io/).

The Kubernetes setup demonstrates application deployment, health monitoring, resource metrics, service discovery, and CPU-based horizontal autoscaling.

### Docker

The Dockerfile packages the FastAPI application, runtime dependencies, selected model artefacts, and baseline metrics.

Docker Compose manages three services:

- CloudGuard API
- Prometheus
- Grafana

### Kubernetes architecture

The local Kubernetes deployment includes:

- A single-node Kind cluster.
- A CloudGuard API Deployment with two default replicas.
- A ClusterIP Service for internal API access.
- Startup, readiness, and liveness probes using `/health`.
- CPU and memory requests and limits.
- Metrics Server for resource metrics.
- kube-state-metrics for Kubernetes object-state metrics.
- Horizontal Pod Autoscaler (HPA), configured for CPU utilization.

The API image is built locally and loaded into Kind. It is not pulled from a public container registry.

### Reproduce the Kubernetes deployment

#### Prerequisites

Install and start Docker Desktop, kubectl, and Kind.

Verify the installations:

```powershell
docker version
kubectl version --client
kind version
```

Run the following commands from the repository root.

#### 1. Create the Kind cluster

```powershell
kind create cluster --config k8s/kind-config.yaml
```

Verify:

```powershell
kubectl get nodes
```

#### 2. Build and load the API image

```powershell
docker build -t wlcg-fault-lens-api:latest .
kind load docker-image wlcg-fault-lens-api:latest --name cloudguard-wlcg
```

#### 3. Deploy the API

```powershell
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

Wait for the Deployment:

```powershell
kubectl rollout status deployment/cloudguard-wlcg-api --timeout=180s
```

Verify:

```powershell
kubectl get deployments
kubectl get pods -l app=cloudguard-wlcg-api -o wide
kubectl get services cloudguard-wlcg-api
```

The default configuration requests two available API replicas.

#### 4. Access the API

Start port forwarding:

```powershell
kubectl port-forward service/cloudguard-wlcg-api 8000:8000
```

The command must remain running while accessing the API.

Available endpoints:

- API: http://localhost:8000
- API documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/health

#### 5. Verify deployment recovery and manual scaling

Before enabling HPA, manual scaling can be demonstrated:

```powershell
kubectl scale deployment/cloudguard-wlcg-api --replicas=3
kubectl rollout status deployment/cloudguard-wlcg-api
kubectl get pods -l app=cloudguard-wlcg-api
```

Return to two replicas:

```powershell
kubectl scale deployment/cloudguard-wlcg-api --replicas=2
```

To demonstrate pod recovery, delete one API pod:

```powershell
$pod = kubectl get pods -l app=cloudguard-wlcg-api -o jsonpath='{.items[0].metadata.name}'
kubectl delete pod $pod
kubectl get pods -l app=cloudguard-wlcg-api -w
```

The Deployment controller should create a replacement pod. Stop watching with `Ctrl+C`.

#### 6. Install Kubernetes metrics components

```powershell
kubectl apply -f k8s/metrics-server.yaml
kubectl apply -f k8s/kube-state-metrics.yaml
```

Wait for Metrics Server:

```powershell
kubectl rollout status deployment/metrics-server -n kube-system --timeout=180s
```

Verify resource metrics:

```powershell
kubectl top nodes
kubectl top pods -A
```

Metrics may take some time to become available after installation.

**Local development security note:** The Metrics Server configuration uses `--kubelet-insecure-tls` and the APIService uses `insecureSkipTLSVerify: true` to simplify the local Kind setup. These are testing shortcuts, not recommended production security settings.

#### 7. Configure Horizontal Pod Autoscaling

Apply the HPA:

```powershell
kubectl apply -f k8s/hpa.yaml
```

Inspect its configuration and current status:

```powershell
kubectl get hpa
kubectl describe hpa cloudguard-wlcg-api
```

The configured policy is:

| Parameter | Value |
|---|---:|
| Minimum replicas | 2 |
| Maximum replicas | 4 |
| CPU utilization target | 70% |
| Scale-up stabilization | 30 seconds |
| Scale-down stabilization | 120 seconds |
| Scale-up policy | At most 1 pod per 60 seconds |
| Scale-down policy | At most 1 pod per 60 seconds |

The HPA requires Metrics Server to provide CPU utilization metrics.

Observe autoscaling:

```powershell
kubectl get hpa -w
```

HPA controls the Deployment replica count while it is active. Avoid running manual `kubectl scale` tests simultaneously.

The local demonstration verified scaling from two to four replicas under CPU load, followed by a return to two replicas after the load was removed.

Autoscaling behaviour depends on workload and available CPU metrics; ordinary health-check traffic does not necessarily trigger scaling.

#### 8. Kubernetes monitoring with Prometheus

The repository provides a separate Kubernetes-aware Prometheus configuration.

After creating the Kind cluster, start the Compose services using the Kind overlay:

```powershell
docker compose -f docker-compose.yml -f docker-compose.kind.yml up -d
```

The overlay connects Prometheus to both the Compose network and the Kind Docker network.

The Kubernetes-aware Prometheus configuration scrapes:

- The CloudGuard API at `api:8000`.
- kube-state-metrics at `cloudguard-wlcg-control-plane:30080`.

The standard Compose configuration uses the application-only Prometheus configuration. The Kind overlay switches Prometheus to the Kubernetes-aware configuration.

Grafana is available at http://localhost:3000.

#### Cleanup

To remove the local Kind cluster:

```powershell
kind delete cluster --name cloudguard-wlcg
```

To stop the Compose services:

```powershell
docker compose down
```

These deployment, recovery, monitoring, and autoscaling checks demonstrate local orchestration behaviour. They do not establish production-scale availability, multi-node resilience, or operational validation against real WLCG infrastructure.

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

The current dashboard focuses on application observability, including:

- HTTP request rate.
- API request latency.
- Request count by endpoint.
- HTTP status codes.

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
│   ├── deployment.yaml
│   ├── service.yaml
│   ├── hpa.yaml
│   ├── kind-config.yaml
│   ├── metrics-server.yaml
│   └── kube-state-metrics.yaml
│
├── models/
│   └── xgboost/
│       ├── will_degrade_15m_xgboost.json
│       ├── will_degrade_30m_xgboost.json
│       └── will_degrade_60m_xgboost.json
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
│   ├── graph_feature_comparison/
│   │   └── multi_seed/
│   └── api_demo/
│       ├── 01_prediction.json
│       ├── 02_security.json
│       ├── 03_impact.json
│       ├── 04_mitigation.json
│       └── 05_correlation.json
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
├── demo_api.py
├── CROSS_SEED_EVALUATION.md
└── README.md
```

The repository contains source code, experiment scripts, selected model artefacts, evaluation reports, deployment configurations, and documentation. Generated datasets and intermediate outputs are managed separately where appropriate.

---

## 15. Installation and Local Execution

### Requirements

- Python 3.11 or newer (CI tested on Python 3.11 and 3.13; this matches the `requires-python` setting in `pyproject.toml`).
- Git.
- Docker Desktop (for containerised execution).
- Kind and kubectl (for Kubernetes deployment).

### Clone the repository

```powershell
git clone https://github.com/chinmayee-singh/cloudguard-wlcg.git wlcg-fault-lens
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

### Runtime artefacts and offline research data

The repository tracks the three trained XGBoost model files and the baseline metrics CSV required by the live `/predict` endpoint. The endpoint receives feature records in the request; it does not load `test_features.parquet` for live inference.

Generated telemetry datasets and intermediate Parquet files are not committed to the repository. The offline feature-preparation module, `wlcg_fault_lens.evaluation.prepare_dataset`, expects the input file `data/synthetic/link_telemetry_7d.parquet` to exist before it is run. It then creates chronological train, validation, and test feature datasets under `data/processed/`. This module prepares features; it does not generate the raw telemetry input.

The standalone batch operational-alert workflow also expects `data/processed/test_features.parquet`. These generated datasets are not required to start the API or to use live `/predict` requests, but they are required for the corresponding offline evaluation and batch workflows.

The raw telemetry-generation workflow must be run separately to create the seven-day input dataset. Do not interpret the feature-preparation command as a complete end-to-end data-generation pipeline.

To prepare feature datasets after the raw input has been generated, run from the repository root:

```powershell
python -m wlcg_fault_lens.evaluation.prepare_dataset
```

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

### Live API verification

The `/predict` endpoint was tested using feature records from the processed test dataset.

All three supported forecasting horizons returned successful HTTP 200 responses:

- `will_degrade_15m`
- `will_degrade_30m`
- `will_degrade_60m`

The test confirmed that the API could load the corresponding model, process the supplied feature record, and return prediction probabilities and decision thresholds.

The observed sample returned no operational alert because its predicted probabilities were below the respective decision thresholds. This is a sample-level API demonstration, not an estimate of overall model performance.

The API also exposes synthetic security detection, graph impact analysis, mitigation evaluation, and incident correlation through separate endpoints.

### Reproducible end-to-end API demonstration

The repository includes `demo_api.py`, a script that exercises the main API workflows and saves their responses as JSON files.

The demonstration covers:

1. Operational fault prediction through `/predict`.
2. Security anomaly detection through `/security/detect`.
3. Infrastructure impact analysis through `/impact`.
4. Mitigation evaluation through `/mitigation`.
5. Incident correlation through `/correlate`.

The resulting API responses are stored under:

```text
reports/api_demo/
├── 01_prediction.json
├── 02_security.json
├── 03_impact.json
├── 04_mitigation.json
└── 05_correlation.json
```

#### Run the demonstration

First, ensure the required processed test dataset and synthetic security inputs are available.

Start the API from the repository root:

```powershell
uvicorn wlcg_fault_lens.api.main:app --host 127.0.0.1 --port 8000
```

Open a second PowerShell terminal, activate the project environment, and run:

```powershell
python demo_api.py
```

The script sends requests to the running API and writes the corresponding JSON responses to `reports/api_demo/`.

#### Important interpretation of prediction results

The demonstration deliberately selects the 100 records with the highest predicted degradation probabilities from the processed test dataset.

This creates a high-risk sample for demonstrating API alert handling. It is not a representative sample of the complete test population.

Consequently, the alert count in this demonstration must not be interpreted as:

- The overall alert rate.
- Model precision or recall.
- A false-positive rate.
- Expected production alert volume.
- Evidence of real WLCG operational performance.

The demonstration verifies the end-to-end API workflow and response generation. It is separate from the model evaluation results reported in Section 5.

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

[View GitHub Actions](https://github.com/chinmayee-singh/cloudguard-wlcg/actions)

The repository also underwent a fresh-clone installation audit, including editable installation, dependency validation, and automated test execution.

---

## 19. Research Limitations

The following limitations are important when interpreting the results:

1. **Synthetic data:** The infrastructure, telemetry, faults, and security events are generated by simulation.
2. **No production integration:** The project has not been deployed on or connected to real WLCG infrastructure.
3. **Experiment-specific evaluation coverage:** The graph-feature comparison uses 15 seeds, while other experiments use different seed counts. The two-seed prediction cross-seed experiment remains an initial robustness check, not broad evidence of generalisation.
4. **Simulator assumptions:** Results depend on the topology generator, fault-generation process, and event distributions.
5. **Graph-based impact proxies:** Impact analysis uses an undirected, unweighted connectivity abstraction. Reachability and blast-radius measurements do not model routing direction, link capacity, bandwidth, recovery time, or measured operational service health.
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
