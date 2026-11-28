import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.model import WLCGFaultGNN

app = FastAPI(title="WLCG Cascading Fault Predictor API", version="1.0.0")

adj_norm = np.load("artifacts/topology.npy")
adj_tensor = torch.tensor(adj_norm, dtype=torch.float32)

model = WLCGFaultGNN(in_features=5, hidden_dim=32)
model.load_state_dict(torch.load("artifacts/gnn_model.pt", map_location="cpu", weights_only=True))
model.eval()


class TelemetrySnapshot(BaseModel):
    node_features: list[list[float]]
    threshold: float = 0.5


@app.get("/health")
def health():
    return {"status": "ok", "num_wlcg_sites": int(adj_norm.shape[0])}


@app.post("/predict")
def predict_faults(payload: TelemetrySnapshot):
    arr = np.array(payload.node_features, dtype=np.float32)
    if arr.shape != (adj_norm.shape[0], 5):
        raise HTTPException(
            status_code=400,
            detail=f"Expected shape ({adj_norm.shape[0]}, 5), got {arr.shape}",
        )

    with torch.no_grad():
        probs = torch.sigmoid(model(torch.tensor(arr), adj_tensor)).numpy().tolist()

    flagged = [idx for idx, p in enumerate(probs) if p >= payload.threshold]
    return {
        "flagged_site_ids": flagged,
        "site_fault_probabilities": [round(p, 4) for p in probs],
    }