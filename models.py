"""Models: Two-Tower, MMoE, Intent, MMR, ABR Prototype."""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import C
import faiss

class TwoTower(nn.Module):
    def __init__(self, user_dim=C.USER_FEAT_DIM, item_dim=C.ITEM_FEAT_DIM, emb_dim=C.EMB_DIM, hidden=C.HIDDEN):
        super().__init__()
        self.user_tower = nn.Sequential(nn.Linear(user_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, emb_dim))
        self.item_tower = nn.Sequential(nn.Linear(item_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, emb_dim))
    def encode_user(self, x): return F.normalize(self.user_tower(x), dim=-1)
    def encode_item(self, x): return F.normalize(self.item_tower(x), dim=-1)

# FIX 1: Accept all_item_feats_np to sample true catalog negatives
def train_two_tower(model, pt_u, pt_i, all_item_feats_np, epochs=C.EPOCHS):
    opt = torch.optim.Adam(model.parameters(), lr=C.LR)
    n = len(pt_u)
    
    for epoch in range(epochs):
        idx = np.random.permutation(n)
        total = 0.0
        for b in range(0, n, C.BATCH_SIZE):
            bi = idx[b:b+C.BATCH_SIZE]
            u = torch.tensor(pt_u[bi])
            i = torch.tensor(pt_i[bi])
            u_emb, i_emb = model.encode_user(u), model.encode_item(i)
            
            B = u_emb.size(0)
            neg_idx = torch.randint(0, all_item_feats_np.shape[0], (B, C.NEG_PER_POS))
            neg_feats = all_item_feats_np[neg_idx.numpy().flatten()]
            neg_emb = model.encode_item(torch.tensor(neg_feats).view(B, C.NEG_PER_POS, -1))
            
            pos_logits = (u_emb * i_emb).sum(dim=1, keepdim=True) / 0.07
            neg_logits = torch.bmm(neg_emb, u_emb.unsqueeze(2)).squeeze(2) / 0.07
            logits = torch.cat([pos_logits, neg_logits], dim=1)
            labels = torch.zeros(B, dtype=torch.long)
            
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * B
        print(f"  TwoTower epoch {epoch+1}/{epochs}  loss={total/n:.4f}")

class MMoERanker(nn.Module):
    def __init__(self, user_dim=C.USER_FEAT_DIM, item_dim=C.ITEM_FEAT_DIM, context_dim=C.CONTEXT_DIM, hidden=C.HIDDEN, num_experts=3):
        super().__init__()
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(user_dim+item_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU()) for _ in range(num_experts)])
        self.gate = nn.Sequential(nn.Linear(user_dim+item_dim+context_dim, hidden), nn.ReLU(), nn.Linear(hidden, num_experts))
        self.click_head = nn.Linear(hidden, 1); self.watch_head = nn.Linear(hidden, 1); self.complete_head = nn.Linear(hidden, 1)

    def forward(self, u, i, ctx):
        x = torch.cat([u, i], dim=-1)
        expert_outs = torch.stack([exp(x) for exp in self.experts], dim=1)
        gate_weights = F.softmax(self.gate(torch.cat([u, i, ctx], dim=-1)), dim=1)
        h = torch.einsum("be,beh->bh", gate_weights, expert_outs)
        return {"click": torch.sigmoid(self.click_head(h)).squeeze(-1), "watch": torch.sigmoid(self.watch_head(h)).squeeze(-1), "complete": torch.sigmoid(self.complete_head(h)).squeeze(-1)}

def train_ranker(model, pt_u, pt_i, pt_ctx, pt_yc, pt_yw, pt_ycomp, epochs=C.EPOCHS):
    opt = torch.optim.Adam(model.parameters(), lr=C.LR); bce = nn.BCELoss()
    n = len(pt_u)
    for epoch in range(epochs):
        idx = np.random.permutation(n); total = 0.0
        for b in range(0, n, C.BATCH_SIZE):
            bi = idx[b:b+C.BATCH_SIZE]
            u, i, ctx = torch.tensor(pt_u[bi]), torch.tensor(pt_i[bi]), torch.tensor(pt_ctx[bi])
            out = model(u, i, ctx)
            loss = bce(out["click"], torch.tensor(pt_yc[bi], dtype=torch.float32)) + \
                   bce(out["watch"], torch.tensor(pt_yw[bi], dtype=torch.float32)) + \
                   bce(out["complete"], torch.tensor(pt_ycomp[bi], dtype=torch.float32))
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(bi)
        print(f"  MMoE Ranker epoch {epoch+1}/{epochs}  loss={total/n:.4f}")

class FMIntent(nn.Module):
    def __init__(self, feat_dim=C.USER_FEAT_DIM, k=8):
        super().__init__()
        self.w0 = nn.Parameter(torch.zeros(1)); self.w = nn.Linear(feat_dim, 1, bias=False)
        self.V = nn.Parameter(torch.randn(feat_dim, k)*0.01)
    def forward(self, x):
        linear = self.w(x).squeeze(-1) + self.w0
        sum_v = x @ self.V; sum_sq = (x**2) @ (self.V**2)
        return torch.sigmoid(linear + 0.5*((sum_v**2) - sum_sq).sum(-1))

def train_intent(model, pt_u, pt_yw, epochs=C.EPOCHS):
    opt = torch.optim.Adam(model.parameters(), lr=C.LR); bce = nn.BCELoss()
    n = len(pt_u); y = (pt_yw > 0.6).astype(np.float32)
    for epoch in range(epochs):
        idx = np.random.permutation(n); total = 0.0
        for b in range(0, n, C.BATCH_SIZE):
            bi = idx[b:b+C.BATCH_SIZE]
            x = torch.tensor(pt_u[bi]); yh = model(x)
            loss = bce(yh, torch.tensor(y[bi]))
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(bi)
        print(f"  Intent epoch {epoch+1}/{epochs}  loss={total/n:.4f}")

def mmr_rerank(scores, embs, lambda_=C.MMR_LAMBDA, k=15):
    n = len(scores)
    if n == 0: return []
    selected, remaining, max_sim = [], list(range(n)), np.full(n, -np.inf, dtype=np.float32)
    while remaining and len(selected) < k:
        mmr_scores = lambda_ * scores[remaining] - (1 - lambda_) * np.maximum(max_sim[remaining], 0.0)
        best = remaining[int(np.argmax(mmr_scores))]; selected.append(best); remaining.remove(best)
        if remaining: max_sim[remaining] = np.maximum(max_sim[remaining], embs[remaining] @ embs[best])
    return selected

class ABRQoEOptimizer:
    def __init__(self, seed=42):
        self.net = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 5))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self._rng = np.random.default_rng(seed)
        self.LADDER = [(0, 0.3), (1, 0.7), (2, 1.5), (3, 3.0), (4, 6.0)]

    def train_mock(self, episodes=100):
        print("  Training ABR QoE Optimizer (Prototype)...")
        loss = torch.tensor(0.0)
        for _ in range(episodes):
            state = torch.tensor(self._rng.random((4, 4)).astype(np.float32))
            q_vals = self.net(state); action = q_vals.argmax(dim=1)
            rewards = [-10.0 if float(state[i,0])*6.0 < self.LADDER[act.item()][1] else self.LADDER[act.item()][1] for i, act in enumerate(action)]
            loss = F.mse_loss(q_vals.max(dim=1)[0], torch.tensor(rewards, dtype=torch.float32))
            self.opt.zero_grad(); loss.backward(); self.opt.step()
        print(f"    ABR training complete. Final loss: {loss.item():.4f}")

    def select(self, tput, buf):
        state = torch.tensor([[tput/6.0, buf/30.0, tput/6.0, 1.0]], dtype=torch.float32)
        with torch.no_grad(): act = self.net(state).argmax().item()
        return {"bitrate_level": act, "bitrate_mbps": self.LADDER[act][1]}

class GenRecLLMStub:
    def generate_rail_title(self, ctx, meta):
        if not meta: return "Top Picks For You"
        g = meta[0].get("genre", "Drama"); d = ctx.get("device", "WEB")
        return f"Epic {g} For Your TV Tonight" if d == "TV" else f"Quick {g} Bites" if d == "MOBILE" else f"Top {g} Picks Just For You"
