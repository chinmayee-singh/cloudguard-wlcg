# CloudGuard-WLCG

**A reproducible research prototype for fault prediction, security anomaly detection, incident correlation, and graph-based resilience analysis in WLCG-inspired distributed infrastructure.**

![Python](https://img.shields.io/badge/Python-3.13-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Docker](https://img.shields.io/badge/Deployment-Docker-2496ED)
![Tests](https://img.shields.io/badge/Tests-182%20passed-brightgreen)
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

The project combines synthetic infrastructure simulation, machine-learning baselines, graph analysis, reproducible experiments, and a REST API.

### Research question

**How can topology-aware prediction, anomaly detection, and graph-based analysis help evaluate fault propagation and resilience in WLCG-inspired distributed infrastructure?**

---

## 2. System Architecture

```text
              Synthetic Infrastructure
                         |
                         v
                Topology Generation
                         |
             +-----------+-----------+
             |                       |
             v                       v
      Network Telemetry        Security Events
             |                       |
             v                       v
      Feature Engineering      Anomaly Detection
             |                       |
             v                       |
      Fault Prediction               |
             |                       |
             +-----------+-----------+
                         |
                         v
               Incident Correlation
                         |
                         v
              Graph Impact Analysis
                         |
                         v
               Mitigation Evaluation
                         |
                         v
                  FastAPI Service
                         |
                         v
                 Docker Deployment
```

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

## 10. Technology Stack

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
| Pytest | Automated testing |

---

## 11. Project Structure

```text
wlcg-fault-lens/
│
├── src/
│   └── wlcg_fault_lens/
│       ├── api/
│       ├── evaluation/
│       ├── features/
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
├── models/
│   └── xgboost/
│
├── reports/
├── tests/
│
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── pyproject.toml
└── README.md
```

Generated datasets, model artefacts, and experiment reports are maintained separately from the source code where appropriate.

---

## 12. Installation and Local Execution

### Requirements

- Python 3.13
- Git
- Docker Desktop (for containerised execution)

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

---

## 13. Docker Deployment

The project includes a Dockerfile and Docker Compose configuration.

### Build and start

```bash
docker compose up --build
```

To run in detached mode:

```bash
docker compose up --build -d
```

### Check container status

```bash
docker compose ps
```

### View logs

```bash
docker compose logs -f api
```

### Stop the application

```bash
docker compose down
```

The API is available at:

- http://localhost:8000
- http://localhost:8000/docs

Docker health checks use the `/health` endpoint.

---

## 14. API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health status |
| GET | `/topology` | Topology information |
| POST | `/predict` | Fault prediction |
| POST | `/security/detect` | Security anomaly detection |
| POST | `/impact` | Graph-based impact analysis |
| POST | `/mitigation` | Mitigation evaluation |
| POST | `/correlate` | Incident correlation |

Interactive request and response schemas are available through the Swagger UI at `/docs`.

---

## 15. Testing

The project uses Pytest for automated testing.

Run the complete test suite:

```bash
pytest -v
```

Latest recorded test result:

```text
182 passed, 1 warning
```

The warning was related to a Starlette test-client dependency deprecation and did not cause test failures.

---

## 16. Research Limitations

The following limitations are important when interpreting the results:

1. **Synthetic data:** The infrastructure, telemetry, faults, and security events are generated by simulation.
2. **No production integration:** The project has not been deployed on or connected to real WLCG infrastructure.
3. **Limited independent seeds:** Some robustness experiments use only a small number of random realizations.
4. **Simulator assumptions:** Results depend on the topology generator, fault-generation process, and event distributions.
5. **Graph-based impact proxies:** Reachability and blast-radius measurements do not fully represent operational service health.
6. **Correlation is not causation:** Incident associations do not establish causal relationships.
7. **No operational validation:** Performance and mitigation results require validation against realistic operational data before practical deployment.

The project should therefore be interpreted as a reproducible experimental framework for investigating infrastructure reliability concepts, rather than a production-ready monitoring or security system.

---

## 17. Future Work

Potential extensions include:

- Expand cross-seed evaluation and report mean and standard deviation across more independent runs.
- Evaluate fault prediction across different topology families.
- Investigate temporal and graph-based forecasting approaches.
- Improve incident matching and statistical validation.
- Evaluate mitigation under more realistic service-dependency and recovery models.
- Incorporate realistic operational datasets where access and permissions allow.
- Improve API input validation, observability, and deployment documentation.

---

## 18. Acknowledgements

This project is an independent portfolio and research prototype inspired by the scale and distributed nature of the Worldwide LHC Computing Grid (WLCG).

It is not affiliated with, endorsed by, or an official contribution to CERN or WLCG.

---

## License

Add the appropriate license information here once the repository license has been selected.