import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
import json
import numpy as np
import os

# === File Paths ===
EDGE_PATH = "output/method_graphapollo.json"
INDEX_PATH = "output/method_indexapollo.json"
EMBEDDING_PATH = "output/graphsage_embeddingsapollo.json"

# === Load method indices ===
with open(INDEX_PATH, 'r', encoding='utf-8') as f:
    method_index = json.load(f)

num_nodes = len(method_index)

# === Load edge list ===
with open(EDGE_PATH, 'r', encoding='utf-8') as f:
    raw_edges = json.load(f)

edges = [(e['source'], e['target']) for e in raw_edges]
edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

# === Dummy features (e.g., one-hot identity) ===
x = torch.eye(num_nodes, dtype=torch.float)

# === Build data object for PyG ===
data = Data(x=x, edge_index=edge_index)

# === GraphSAGE Model ===
class GraphSAGE(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GraphSAGE, self).__init__()
        self.sage1 = SAGEConv(in_channels, hidden_channels)
        self.sage2 = SAGEConv(hidden_channels, out_channels)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.sage1(x, edge_index)
        x = F.relu(x)
        x = self.sage2(x, edge_index)
        return x

# === Train the model ===
model = GraphSAGE(in_channels=num_nodes, hidden_channels=64, out_channels=32)
optimizer = optim.Adam(model.parameters(), lr=0.01)

model.train()
for epoch in range(100):
    optimizer.zero_grad()
    out = model(data)
    loss = torch.mean(out**2)  # Dummy unsupervised loss
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

# === Save embeddings ===
model.eval()
with torch.no_grad():
    embeddings = model(data).cpu().numpy()

output_embeddings = {}
for method_name, idx in method_index.items():
    output_embeddings[method_name] = embeddings[idx].tolist()

with open(EMBEDDING_PATH, "w", encoding="utf-8") as f:
    json.dump(output_embeddings, f, indent=2)

print("GraphSAGE embeddings saved to:", EMBEDDING_PATH)
