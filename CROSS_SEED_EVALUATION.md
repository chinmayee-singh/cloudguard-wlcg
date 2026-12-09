# Cross-Seed and Cross-Topology Evaluation

## Objective

Evaluate whether the XGBoost fault prediction models remain effective when tested on an independently generated synthetic network topology and telemetry dataset.

## Experimental Setup

- Training and validation dataset: synthetic seed 42
- Independent evaluation dataset: synthetic seed 43
- Sites per topology: 150
- Network links per topology: 298
- Telemetry interval: 5 minutes
- Independent evaluation records: 600,768
- Prediction horizons: 15, 30 and 60 minutes

The two generated topologies have the same number of nodes and edges but different edge configurations.

## Results

| Horizon | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| 15 min | 0.9945 | 0.9999 | 0.9832 | 0.9523 | 0.9675 |
| 30 min | 0.8338 | 0.9668 | 0.9413 | 0.7246 | 0.8189 |
| 60 min | 0.4462 | 0.7284 | 0.8031 | 0.3594 | 0.4966 |

## Interpretation

The models retained similar performance across the two independently generated seeds and network topologies.

Performance decreased as the prediction horizon increased. The 15-minute model achieved the strongest results, while the 60-minute model showed substantially weaker ranking and recall performance.

These findings demonstrate robustness across two random realisations of the current simulator.

## Limitations

- Both datasets were generated using the same simulation methodology.
- Fault-generation rules and telemetry-generation assumptions were unchanged.
- The experiment does not establish generalisation to real WLCG network telemetry.
- Only two random seeds have been evaluated.
- The current experiment does not yet model realistic cascading fault propagation.

## Conclusion

The cross-seed experiment provides an initial robustness check for the synthetic prediction pipeline. Further evaluation across additional seeds, different fault-generation mechanisms, and real or experimentally collected network telemetry is required before making claims about operational applicability.