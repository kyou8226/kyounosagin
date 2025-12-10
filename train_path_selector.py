# train_path_selector.py
"""
GNN Path Selector - Supervised (Behavior Cloning) trainer
- Generates K candidate paths per task (dynamic weighted KSP + de-dup)
- Uses a GNN to encode graph state -> path attention pooling -> policy logits over K
- Trains by labeling each candidate set with simulator.evaluate_path(...) (min latency)
- Visualizes loss and accuracy
"""

import os
import math
import time
import random
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import networkx as nx
import matplotlib.pyplot as plt
from tqdm import tqdm

# PyG conv (GATv2)
try:
    from torch_geometric.nn import GATv2Conv
except Exception as e:
    raise RuntimeError("Requires torch_geometric and GATv2Conv. Install PyG first.") from e

# -------------------------
# 1) Path Candidate Generator
# -------------------------
class PathCandidateGenerator:
    def __init__(self, simulator, K=5, redundancy=3, overlap_thresh=0.6):
        """
        simulator: your Simulator instance (we read edges from it)
        K: desired number of final candidates
        redundancy: compute up to redundancy*K simple paths then filter
        overlap_thresh: path overlap ratio threshold to remove similar paths
        """
        self.sim = simulator
        self.K = K
        self.redundancy = redundancy
        self.overlap_thresh = overlap_thresh

    def _build_nx_graph(self, use_dynamic_weights=True, alpha=1.0, beta=1.0, gamma=0.5):
        """
        Build a directed networkx graph from simulator.edges.
        If use_dynamic_weights, combine edge attributes into a single weight.
        """
        G = nx.DiGraph()
        for e in self.sim.edges:
            src, dst = e.src, e.dst
            # read attributes, fallback to defaults
            bw = getattr(e, "bandwidth", 1.0)
            prop_delay = getattr(e, "delay", 1.0)
            queue_delay = getattr(e, "queue_delay", 0.0)
            visibility = getattr(e, "visibility", 1.0)  # 0 or 1
            # weight: lower is better (like delay)
            if use_dynamic_weights:
                # combine propagation + queue; penalize low bandwidth
                # tune alpha/beta/gamma as needed
                weight = alpha * (prop_delay + queue_delay) + beta * (1.0 / (bw + 1e-6)) + gamma * (1.0 - visibility)
            else:
                weight = prop_delay
            G.add_edge(src, dst, weight=weight, bw=bw, prop_delay=prop_delay, queue_delay=queue_delay, visibility=visibility)
        return G

    @staticmethod
    def path_overlap_ratio(p1, p2):
        set1, set2 = set(p1), set(p2)
        inter = len(set1 & set2)
        return inter / min(len(set1), len(set2))

    def generate(self, src, dst):
        """
        Return up to K candidate paths (each path is list of node ids).
        """
        G = self._build_nx_graph()
        max_paths = max(10, self.redundancy * self.K)
        try:
            # networkx.shortest_simple_paths yields increasing weight paths
            paths_gen = nx.shortest_simple_paths(G, source=src, target=dst, weight="weight")
            all_paths = []
            for i, p in enumerate(paths_gen):
                all_paths.append(p)
                if i + 1 >= max_paths:
                    break
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

        # de-duplicate by overlap
        filtered = []
        for p in all_paths:
            too_similar = False
            for q in filtered:
                if self.path_overlap_ratio(p, q) > self.overlap_thresh:
                    too_similar = True
                    break
            if not too_similar:
                filtered.append(p)
            if len(filtered) >= self.K:
                break

        # if not enough, pad with the shortest ones
        if len(filtered) < self.K:
            for p in all_paths:
                if p not in filtered:
                    filtered.append(p)
                if len(filtered) >= self.K:
                    break

        # final truncate
        return filtered[:self.K]

# -------------------------
# 2) GNN + PathEncoder + Policy
# -------------------------
class GNNEncoder(nn.Module):
    def __init__(self, node_in_dim, hidden_dim, heads=2, n_layers=2):
        super().__init__()
        self.convs = nn.ModuleList()
        # first layer
        self.convs.append(GATv2Conv(node_in_dim, hidden_dim, heads=heads))
        for _ in range(n_layers - 1):
            self.convs.append(GATv2Conv(hidden_dim * heads, hidden_dim, heads=heads))
        # final embedding dimension = hidden_dim * heads
        self.out_dim = hidden_dim * heads

    def forward(self, x, edge_index):
        # x: [N, node_in_dim], edge_index: [2, E]
        h = x
        for conv in self.convs:
            h = F.elu(conv(h, edge_index))
        return h  # [N, out_dim]

class PathEncoder(nn.Module):
    def __init__(self, node_emb_dim):
        super().__init__()
        self.attn = nn.Linear(node_emb_dim, 1)

    def forward(self, node_emb, path_list, node_to_idx):
        """
        node_emb: [N, D]
        path_list: list of K paths where each path is list of node ids
        node_to_idx: mapping node_id -> row index in node_emb
        returns: [K, D]
        """
        out = []
        device = node_emb.device
        for path in path_list:
            idx = torch.tensor([node_to_idx[n] for n in path], dtype=torch.long, device=device)
            h = node_emb[idx]               # [L, D]
            w = F.softmax(self.attn(h).squeeze(-1), dim=0).unsqueeze(-1)  # [L,1]
            p = (w * h).sum(dim=0)         # [D]
            out.append(p)
        return torch.stack(out, dim=0)     # [K, D]

class PolicyNet(nn.Module):
    def __init__(self, path_emb_dim, hidden=128):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(path_emb_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, path_embs):
        logits = self.fc(path_embs).squeeze(-1)  # [K]
        probs = F.softmax(logits, dim=0)
        return probs, logits

class PathSelectorGNN(nn.Module):
    def __init__(self, node_in_dim, hidden_dim, gat_heads=2):
        super().__init__()
        self.encoder = GNNEncoder(node_in_dim, hidden_dim, heads=gat_heads, n_layers=2)
        self.path_encoder = PathEncoder(self.encoder.out_dim)
        self.policy = PolicyNet(self.encoder.out_dim)

    def forward(self, x, edge_index, path_list, node_to_idx):
        """
        x: [N, node_in_dim] (torch)
        edge_index: [2, E] (torch.long)
        path_list: list[K] of node_id lists
        node_to_idx: mapping node_id->index
        """
        node_emb = self.encoder(x, edge_index)  # [N, D]
        path_embs = self.path_encoder(node_emb, path_list, node_to_idx)  # [K, D]
        probs, logits = self.policy(path_embs)  # [K], [K]
        return probs, logits

# -------------------------
# 3) Utilities: convert simulator -> tensors
# -------------------------
def build_node_mapping(sim):
    """
    Return node_to_idx dict and list idx_to_node
    Handles if sim.nodes is dict keyed by node id strings, or list-like objects.
    """
    if isinstance(sim.nodes, dict):
        node_ids = list(sim.nodes.keys())
    else:
        # assume iterable of node objects with .node_id property
        try:
            node_ids = [n.node_id for n in sim.nodes]
        except Exception:
            node_ids = list(sim.nodes)
    node_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    idx_to_node = node_ids
    return node_to_idx, idx_to_node

def extract_graph_tensors(sim, node_to_idx, node_dim=6, edge_dim=5):
    """
    Build node feature matrix x [N, node_dim] and edge_index [2,E]
    - You must adapt fields to match your simulator Node and Edge classes.
    """
    N = len(node_to_idx)
    # node features: example [queue_len, compute_load, buffer_rate, type_sat, type_ground, energy]
    x = torch.zeros((N, node_dim), dtype=torch.float)
    for nid, idx in node_to_idx.items():
        node = sim.nodes[nid]
        # please adapt these attribute names to your node class
        queue_len = getattr(node, "queue_len", 0.0)
        compute_load = getattr(node, "compute_load", 0.0)
        buffer_rate = getattr(node, "buffer_rate", 0.0)
        node_type = getattr(node, "node_type", "ground")
        energy = getattr(node, "energy", 1.0)
        # type one-hot: satellite, ground, gateway (adjust)
        type_vec = [0,0,0]
        if node_type == "satellite": type_vec[0]=1
        elif node_type == "ground": type_vec[1]=1
        else: type_vec[2]=1
        feat = [queue_len, compute_load, buffer_rate] + type_vec + [energy]
        # trim/pad to node_dim
        feat = feat[:node_dim] + [0.0]*max(0, node_dim - len(feat))
        x[idx] = torch.tensor(feat, dtype=torch.float)
    # build edge_index
    edge_pairs = []
    for e in sim.edges:
        src, dst = e.src, e.dst
        if src in node_to_idx and dst in node_to_idx:
            edge_pairs.append([node_to_idx[src], node_to_idx[dst]])
    if len(edge_pairs) == 0:
        edge_index = torch.zeros((2,0), dtype=torch.long)
    else:
        edge_index = torch.tensor(edge_pairs, dtype=torch.long).T.contiguous()
    return x, edge_index

# -------------------------
# 4) Training loop (BC)
# -------------------------
def train_bc(simulator,
             model,
             generator,
             device,
             epochs=10,
             lr=1e-3,
             node_dim=6,
             verbose=True):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    node_to_idx, idx_to_node = build_node_mapping(simulator)
    history = {"loss": [], "acc": []}

    # check simulator evaluation function
    eval_fn = None
    if hasattr(simulator.algorithm, "evaluate_path"):
        eval_fn = simulator.algorithm.evaluate_path
    elif hasattr(simulator, "calculate_path_schedule"):
        # wrapper: simulator.calculate_path_schedule(task, path) expected
        eval_fn = lambda task, path: simulator.calculate_path_schedule(task, path)
    else:
        raise RuntimeError("Simulator must expose evaluate_path or calculate_path_schedule")

    for epoch in range(1, epochs+1):
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        # iterate tasks (you can also sample random tasks or seeds)
        tasks = list(simulator.tasks)
        random.shuffle(tasks)
        pbar = tqdm(tasks, desc=f"Epoch {epoch}/{epochs}")
        for task in pbar:
            src, dst = task.src, task.dst
            # 1) generate candidates
            cand_paths = generator.generate(src, dst)
            if not cand_paths:
                continue

            # 2) build graph tensors (fresh, reflecting dynamic state if you wish)
            x, edge_index = extract_graph_tensors(simulator, node_to_idx, node_dim=node_dim)
            x = x.to(device); edge_index = edge_index.to(device)

            # 3) evaluate latencies via simulator (oracle)
            latencies = []
            for p in cand_paths:
                try:
                    lat = eval_fn(task, p)
                except Exception:
                    # fallback: if evaluation fails, assign large latency
                    lat = 1e9
                latencies.append(lat)

            # 4) label: index of min latency
            best_idx = int(min(range(len(latencies)), key=lambda i: latencies[i]))

            # 5) forward model
            model.train()
            probs, logits = model(x, edge_index, cand_paths, node_to_idx)  # logits [K]
            # logits shape -> (K,) but CrossEntropy expects (N,C) where N=batch
            logits_batch = logits.unsqueeze(0)   # [1, K]
            labels_batch = torch.tensor([best_idx], dtype=torch.long, device=device)

            loss = criterion(logits_batch, labels_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pred = torch.argmax(logits).item()
            total_correct += 1 if pred == best_idx else 0
            total_samples += 1

            if verbose:
                pbar.set_postfix(loss=total_loss/total_samples, acc=total_correct/total_samples)

        avg_loss = total_loss / total_samples if total_samples else 0.0
        acc = total_correct / total_samples if total_samples else 0.0
        history["loss"].append(avg_loss)
        history["acc"].append(acc)
        if verbose:
            print(f"Epoch {epoch} done. avg_loss={avg_loss:.4f}, acc={acc*100:.2f}%")

    return model, history

# -------------------------
# 5) Run script
# -------------------------
def main():
    # === user should replace this block to load actual network/tasks/algorithm ===
    # Example: from main_sim_setup import network, tasks, algorithm_instance, Td, time_step, total_time
    try:
        from main_sim_setup import network, tasks, algorithm_instance  # your loader
    except Exception:
        # placeholder: try to import simulator module, and instantiate
        try:
            from simulator import Simulator
            # You must supply network, tasks, algorithm_instance externally.
            raise RuntimeError("Please provide network, tasks, algorithm_instance in main_sim_setup.py")
        except Exception:
            raise RuntimeError("Provide your environment loader: see top of script.")
    # ===================================================================

    # create simulator instance (your constructor may differ)
    sim = Simulator(network, tasks, algorithm_instance, Td=60, time_step=1, total_time=3600)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    node_dim = 6
    hidden_dim = 32
    gat_heads = 2

    model = PathSelectorGNN(node_in_dim=node_dim, hidden_dim=hidden_dim, gat_heads=gat_heads)
    generator = PathCandidateGenerator(sim, K=5, redundancy=3, overlap_thresh=0.6)

    trained_model, history = train_bc(sim, model, generator, device, epochs=10, lr=1e-3, node_dim=node_dim)

    # save model
    save_path = "./models/path_selector_gnn.pt"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(trained_model.state_dict(), save_path)
    print("Saved model to", save_path)

    # plot training curves
    plt.figure(figsize=(8,3))
    plt.subplot(1,2,1)
    plt.plot(history["loss"], label="loss"); plt.xlabel("epoch"); plt.legend()
    plt.subplot(1,2,2)
    plt.plot(history["acc"], label="acc"); plt.xlabel("epoch"); plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
