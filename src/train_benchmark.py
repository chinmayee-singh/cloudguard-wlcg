import os
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

from dataset import build_wlcg_topology, generate_snapshots
from model import WLCGFaultGNN


def compute_metrics(y_true: np.ndarray, y_probs: np.ndarray, threshold: float = 0.5):
    y_pred = (y_probs >= threshold).astype(int)
    f1 = f1_score(y_true, y_pred)
    pr_auc = average_precision_score(y_true, y_probs)
    tn, fp, _, _ = confusion_matrix(y_true, y_pred).ravel()
    fpr = fp / max(tn + fp, 1)
    return f1, pr_auc, fpr


def main():
    torch.manual_seed(42)
    adj_norm = build_wlcg_topology(num_sites=40, seed=42)
    X, y = generate_snapshots(adj_norm, num_snapshots=600, seed=42)

    X_train, y_train = X[:480], y[:480]
    X_test, y_test = X[480:], y[480:]

    adj_tensor = torch.tensor(adj_norm, dtype=torch.float32)
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)

    model = WLCGFaultGNN(in_features=5, hidden_dim=32)
    pos_weight = torch.tensor([(y_train == 0).sum() / max((y_train == 1).sum(), 1)])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)

    model.train()
    for _ in range(45):
        optimizer.zero_grad()
        logits = model(X_train_t, adj_tensor)
        loss = criterion(logits, y_train_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        start = time.perf_counter()
        for i in range(len(X_test_t)):
            _ = torch.sigmoid(model(X_test_t[i], adj_tensor))
        gnn_latency_ms = ((time.perf_counter() - start) / len(X_test_t)) * 1000
        gnn_probs = torch.sigmoid(model(X_test_t, adj_tensor)).numpy().ravel()

    rng = np.random.default_rng(99)
    perm = rng.permutation(adj_norm.shape[0])
    adj_shuffled = torch.tensor(adj_norm[perm][:, perm], dtype=torch.float32)
    with torch.no_grad():
        shuf_probs = torch.sigmoid(model(X_test_t, adj_shuffled)).numpy().ravel()

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train.reshape(-1, 5), y_train.ravel())
    start = time.perf_counter()
    for i in range(len(X_test)):
        _ = rf.predict_proba(X_test[i])[:, 1]
    rf_latency_ms = ((time.perf_counter() - start) / len(X_test)) * 1000
    rf_probs = rf.predict_proba(X_test.reshape(-1, 5))[:, 1]

    y_flat = y_test.ravel()
    print("\n=== WLCG Fault Propagation Benchmark (120 Test Snapshots / 4,800 Site States) ===")
    for name, probs, lat in [
        ("Random Forest (No Topology)", rf_probs, rf_latency_ms),
        ("GraphSAGE (Shuffled Topology)", shuf_probs, gnn_latency_ms),
        ("GraphSAGE (True WLCG Topology)", gnn_probs, gnn_latency_ms),
    ]:
        f1, pr_auc, fpr = compute_metrics(y_flat, probs)
        print(f"{name:32s} | F1: {f1:.4f} | PR-AUC: {pr_auc:.4f} | FPR: {fpr:.4f} | Latency: {lat:.3f} ms")

    os.makedirs("artifacts", exist_ok=True)
    torch.save(model.state_dict(), "artifacts/gnn_model.pt")
    np.save("artifacts/topology.npy", adj_norm)
    print("\nSaved model artifacts to artifacts/gnn_model.pt")


if __name__ == "__main__":
    main()