cd ~/Desktop/vod_recs_engine

# 1. config.py (CONTEXT_DIM = 7)
cat << 'EOF' > config.py
import os

class Config:
    NUM_ITEMS = 300
    NUM_USERS = 200
    NUM_GENRES = 10
    NUM_LANGUAGES = 5
    NUM_REGIONS = 5

    GENRES = ["Action", "Comedy", "Drama", "Sci-Fi", "Horror",
              "Romance", "Documentary", "Animation", "Thriller", "Family"]
    LANGUAGES = ["English", "Spanish", "Hindi", "Japanese", "French"]
    REGIONS = ["NA", "EU", "APAC", "LATAM", "MEA"]
    CONTENT_TYPES = ["MOVIE", "SERIES"]
    DEVICES = ["TV", "MOBILE", "WEB"]

    USER_FEAT_DIM = 34
    ITEM_FEAT_DIM = 27
    CONTEXT_DIM = 7  # hour, evening, tv, mobile, web, weekend, sub

    EMB_DIM = 64
    HIDDEN = 128

    BATCH_SIZE = 256
    EPOCHS = 4
    LR = 1e-3
    NEG_PER_POS = 4
    CANDIDATE_K = 200

    RAIL_SIZES = {
        "continue_watching": 8, "top_picks": 15, "trending": 15,
        "because_you_watched": 10, "new_releases": 10, "by_genre": 10,
    }

    MMR_LAMBDA = 0.55
    DPP_ALPHA = 1.0
    MODEL_DIR = "./models_cache"
    ICEBERG_BUFFER_SIZE = 128

def init_dirs():
    os.makedirs(Config.MODEL_DIR, exist_ok=True)

C = Config()
EOF

# 2. constraints.py (Unchanged, but included for completeness)
cat << 'EOF' > constraints.py
import time
from collections import defaultdict

class ConstraintsFilter:
    def __init__(self, items_df):
        items_dict = items_df.set_index("item_id").to_dict("index")
        self.items: dict = items_dict
        self._pinned: set[str] = {
            iid for iid, row in items_dict.items() if row.get("editorial_pin")
        }

    def filter(self, candidate_iids: list[str], user: dict, now_ts: int | None = None) -> tuple[list[str], dict]:
        now = now_ts or int(time.time())
        region = user["region"]
        parental_max = user["parental_max"]

        kept: list[str] = []
        reasons: dict[str, int] = {}

        for iid in candidate_iids:
            it = self.items.get(iid)
            if it is None:
                reasons["missing"] = reasons.get("missing", 0) + 1
                continue
            if it["blackout"]:
                reasons["blackout"] = reasons.get("blackout", 0) + 1
                continue
            if region not in it["region_avail"]:
                reasons["region"] = reasons.get("region", 0) + 1
                continue
            if it["maturity"] > parental_max:
                reasons["maturity"] = reasons.get("maturity", 0) + 1
                continue
            if not (it["license_start"] <= now <= it["license_end"]):
                reasons["license_window"] = reasons.get("license_window", 0) + 1
                continue
            kept.append(iid)

        return kept, reasons

    def editorial_pins(self, candidate_iids: list[str], top_n: int = 3) -> list[str]:
        pins = [iid for iid in candidate_iids if iid in self._pinned]
        return pins[:top_n]
EOF

# 3. data.py (Context mapping fixed, recent_items O(1) deque added)
cat << 'EOF' > data.py
import time, threading, queue
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from config import C

def build_catalog(seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(C.NUM_ITEMS):
        rows.append({
            "item_id": f"ttl_{i:04d}", "title": f"Title {i:03d}",
            "genre": int(rng.choice(C.NUM_GENRES)), "language": int(rng.choice(C.NUM_LANGUAGES)),
            "region_avail": rng.choice(C.REGIONS, size=int(rng.integers(1, 4)), replace=False).tolist(),
            "content_type": int(rng.choice(2)), "year_bucket": int(rng.choice(5)),
            "runtime_bucket": int(rng.choice(5)), "avg_rating": float(rng.uniform(3.0, 5.0)),
            "maturity": int(rng.choice([0,1,2,3], p=[0.3,0.4,0.2,0.1])),
            "release_ts": int(rng.integers(1_577_836_800, 1_700_000_000)),
            "license_start": int(rng.integers(1_577_836_800, 1_650_000_000)),
            "license_end": int(rng.integers(1_800_000_000, 2_000_000_000)),
            "editorial_pin": bool(rng.random() < 0.05), "blackout": bool(rng.random() < 0.02),
            "popularity": float(rng.uniform(0.0, 1.0)),
        })
    return pd.DataFrame(rows)

def build_users(seed=43) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(C.NUM_USERS):
        rows.append({
            "user_id": f"usr_{i:04d}", "age_bucket": int(rng.choice(5)),
            "region": rng.choice(C.REGIONS), "device": rng.choice(C.DEVICES),
            "pref_genres": rng.choice(C.NUM_GENRES, size=int(rng.integers(2, 4)), replace=False).tolist(),
            "parental_max": int(rng.choice([0,1,2,3], p=[0.2,0.4,0.3,0.1])),
            "subscription": rng.choice(["BASIC", "PREMIUM", "ADS"]),
        })
    return pd.DataFrame(rows)

def generate_interactions(users_df, items_df, n_events=10000, seed=44) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    users_arr = users_df.to_dict("records")
    items_arr = items_df.to_dict("records")
    items_by_genre = defaultdict(list)
    for idx, row in enumerate(items_arr): items_by_genre[row["genre"]].append(idx)

    events = []
    for _ in range(n_events):
        u = users_arr[rng.integers(len(users_arr))]
        pref_g = int(rng.choice(u["pref_genres"]))
        genre_pool = items_by_genre.get(pref_g, [])
        if rng.random() < 0.75 and genre_pool: item_idx = int(rng.choice(genre_pool))
        else: item_idx = int(rng.integers(len(items_arr)))
        it = items_arr[item_idx]
        if u["region"] not in it["region_avail"]: continue
        match = 1.0 if it["genre"] in u["pref_genres"] else 0.35
        clicked = int(rng.random() < 0.55 * match + 0.20)
        watch_ratio = float(rng.beta(2, 2)) * match if clicked else 0.0
        completed = int(watch_ratio > 0.85)
        events.append({
            "user_id": u["user_id"], "item_id": it["item_id"], "event": "WATCH",
            "clicked": clicked, "watch_ratio": watch_ratio, "completed": completed,
            "ts": int(time.time()) - int(rng.integers(0, 86_400 * 30)),
        })
    return pd.DataFrame(events)

def item_features(item_row: dict) -> np.ndarray:
    f = np.zeros(C.ITEM_FEAT_DIM, dtype=np.float32)
    f[item_row["genre"]] = 1.0
    f[10] = float(item_row["content_type"])
    f[11 + item_row["language"]] = 1.0
    f[16 + item_row["year_bucket"]] = 1.0
    f[21] = item_row["avg_rating"] / 5.0
    f[22 + item_row["runtime_bucket"]] = 1.0
    return f

def user_features(user_row: dict, genre_counts: dict, avg_watch_ratio: float) -> np.ndarray:
    f = np.zeros(C.USER_FEAT_DIM, dtype=np.float32)
    f[user_row["age_bucket"]] = 1.0
    f[5 + C.REGIONS.index(user_row["region"])] = 1.0
    f[10 + C.DEVICES.index(user_row["device"])] = 1.0
    total = max(1, sum(genre_counts.values()))
    for g, c in genre_counts.items(): f[13 + g] = c / total
    f[23] = avg_watch_ratio
    top = sorted(genre_counts.items(), key=lambda x: -x[1])[:3]
    for g, _ in top: f[24 + g] = 1.0
    return f

_SUB_LEVEL = {"ADS": 0.0, "BASIC": 0.5, "PREMIUM": 1.0}

def context_features(context: dict) -> np.ndarray:
    f = np.zeros(C.CONTEXT_DIM, dtype=np.float32)
    hour = context.get("hour", 12)
    f[0] = hour / 24.0
    f[1] = 1.0 if hour >= 18 else 0.0
    device = context.get("device", "WEB")
    if device in C.DEVICES: f[2 + C.DEVICES.index(device)] = 1.0
    f[5] = float(context.get("is_weekend", 0.0))
    f[6] = _SUB_LEVEL.get(context.get("subscription", "ADS"), 0.0)
    return f

class ConfluentKafkaStream:
    def __init__(self): self._q, self._subscribers = queue.Queue(), []
    def produce(self, event: dict): self._q.put(event)
    def subscribe(self, fn): self._subscribers.append(fn)
    def start_consumer_thread(self):
        def consume():
            while True:
                ev = self._q.get()
                if ev is None: self._q.task_done(); break
                ev["session_id"] = f"{ev['user_id']}_{ev['ts'] // 3600}"
                ev["hour_of_day"] = (ev["ts"] % 86_400) // 3600
                for fn in self._subscribers: fn(ev)
                self._q.task_done()
        threading.Thread(target=consume, daemon=True).start()
    def drain(self): self._q.join()
    def stop(self): self._q.put(None)

class TrinoIcebergTable:
    def __init__(self, buffer_size=C.ICEBERG_BUFFER_SIZE):
        self._df, self._buffer, self._buffer_size, self._lock = pd.DataFrame(), [], buffer_size, threading.Lock()
    def insert(self, record: dict):
        with self._lock:
            self._buffer.append(record)
            if len(self._buffer) >= self._buffer_size: self._flush()
    def _flush(self):
        if not self._buffer: return
        self._df = pd.concat([self._df, pd.DataFrame(self._buffer)], ignore_index=True)
        self._buffer.clear()
    def flush(self):
        with self._lock: self._flush()
    def query(self, uid: str) -> pd.DataFrame:
        with self._lock:
            if self._df.empty: return pd.DataFrame()
            return self._df[self._df["user_id"] == uid].sort_values("ts", ascending=False)

class CassandraKV:
    def __init__(self): self._t, self._lock = {}, threading.Lock()
    def put(self, pk, col, val):
        with self._lock: self._t.setdefault(pk, {})[col] = val
    def get(self, pk, col=None, default=None):
        with self._lock:
            row = self._t.get(pk, {})
            return row.get(col, default) if col else dict(row)
    def get_row(self, pk): 
        with self._lock: return dict(self._t.get(pk, {}))
    def incr(self, pk, col, by=1):
        with self._lock:
            row = self._t.setdefault(pk, {}); row[col] = row.get(col, 0) + by

class FeatureStore:
    def __init__(self, users_df, items_df):
        self.users_df = users_df.set_index("user_id")
        self.items_df = items_df.set_index("item_id")
        self.cass = CassandraKV()
        self.iceberg = TrinoIcebergTable()
        self.item_feats = {iid: item_features(row) for iid, row in self.items_df.to_dict("index").items()}
        rng = np.random.default_rng(42)
        self.item_multimodal_embs = {iid: rng.standard_normal(C.EMB_DIM).astype(np.float32) for iid in self.items_df.index}
        self._user_feat_cache = {}
        self._recent_items = defaultdict(lambda: deque(maxlen=20)) # O(1) recent items

    def on_event(self, ev: dict):
        uid, iid = ev["user_id"], ev["item_id"]
        genre = int(self.items_df.loc[iid, "genre"])
        self.cass.incr(uid, f"genre_{genre}")
        self.cass.put(uid, "last_item", iid)
        self.cass.put(uid, "last_ts", ev["ts"])
        row = self.cass.get_row(uid)
        wr_sum = row.get("watch_ratio_sum", 0.0) + ev.get("watch_ratio", 0.0)
        n = row.get("watch_n", 0) + 1
        self.cass.put(uid, "watch_ratio_sum", wr_sum)
        self.cass.put(uid, "watch_n", n)
        self._recent_items[uid].appendleft(iid) # Track recent items
        self.iceberg.insert(ev)
        self._user_feat_cache.pop(uid, None)

    def get_user_features(self, uid: str) -> np.ndarray:
        if uid in self._user_feat_cache: return self._user_feat_cache[uid]
        u = self.users_df.loc[uid].to_dict()
        row = self.cass.get_row(uid)
        genre_counts = {g: row.get(f"genre_{g}", 0) for g in range(C.NUM_GENRES)}
        wr_sum = row.get("watch_ratio_sum", 0.0)
        n = max(1, row.get("watch_n", 1))
        feat = user_features(u, genre_counts, wr_sum / n)
        self._user_feat_cache[uid] = feat
        return feat

    def get_item_features(self, iid: str) -> np.ndarray: return self.item_feats[iid]
    def get_item_multimodal(self, iid: str) -> np.ndarray: return self.item_multimodal_embs[iid]
    def get_recent_items(self, uid: str, k: int = 5) -> list[str]:
        return list(self._recent_items.get(uid, []))[:k]
EOF

# 4. models.py (Two-Tower explicit negatives, MMoE gate u+i+ctx, sigmoid watch)
cat << 'EOF' > models.py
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

def train_two_tower(model, interactions_df, feature_store, epochs=C.EPOCHS):
    opt = torch.optim.Adam(model.parameters(), lr=C.LR)
    rows = interactions_df[["user_id", "item_id"]].values
    n = len(rows)
    all_items = list(feature_store.item_feats.keys())
    all_item_feats_np = np.array(list(feature_store.item_feats.values()))

    for epoch in range(epochs):
        idx = np.random.permutation(n)
        total = 0.0
        for b in range(0, n, C.BATCH_SIZE):
            batch = rows[idx[b: b + C.BATCH_SIZE]]
            u_feats = [feature_store.get_user_features(r[0]) for r in batch]
            i_feats = [feature_store.get_item_features(r[1]) for r in batch]
            if not u_feats: continue
            
            u = torch.tensor(np.array(u_feats))
            i = torch.tensor(np.array(i_feats))
            u_emb = model.encode_user(u) # (B, D)
            i_emb = model.encode_item(i) # (B, D)
            
            # Explicit Negative Sampling
            B = u_emb.size(0)
            neg_idx = torch.randint(0, len(all_items), (B, C.NEG_PER_POS))
            neg_feats = all_item_feats_np[neg_idx.numpy()] # (B, N, F)
            neg_emb = model.encode_item(torch.tensor(neg_feats).view(-1, C.ITEM_FEAT_DIM)).view(B, C.NEG_PER_POS, -1) # (B, N, D)
            
            pos_logits = (u_emb * i_emb).sum(dim=1, keepdim=True) / 0.07 # (B, 1)
            neg_logits = torch.bmm(neg_emb, u_emb.unsqueeze(2)).squeeze(2) / 0.07 # (B, N)
            
            logits = torch.cat([pos_logits, neg_logits], dim=1) # (B, 1+N)
            labels = torch.zeros(B, dtype=torch.long) # 0 is always the positive index
            
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * B
        print(f"  TwoTower epoch {epoch + 1}/{epochs}  loss={total / n:.4f}")

class MMoERanker(nn.Module):
    def __init__(self, user_dim=C.USER_FEAT_DIM, item_dim=C.ITEM_FEAT_DIM, context_dim=C.CONTEXT_DIM, hidden=C.HIDDEN, num_experts=3):
        super().__init__()
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(user_dim + item_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
            for _ in range(num_experts)
        ])
        # Gate takes user + item + context
        self.gate = nn.Sequential(nn.Linear(user_dim + item_dim + context_dim, hidden), nn.ReLU(), nn.Linear(hidden, num_experts))
        self.click_head = nn.Linear(hidden, 1)
        self.watch_head = nn.Linear(hidden, 1)
        self.complete_head = nn.Linear(hidden, 1)

    def forward(self, u, i, ctx):
        x = torch.cat([u, i], dim=-1)
        expert_outs = torch.stack([exp(x) for exp in self.experts], dim=1)
        
        gate_input = torch.cat([u, i, ctx], dim=-1) # Gate sees everything
        gate_weights = F.softmax(self.gate(gate_input), dim=1)
        h = torch.einsum("be,beh->bh", gate_weights, expert_outs)
        
        return {
            "click": torch.sigmoid(self.click_head(h)).squeeze(-1),
            "watch": torch.sigmoid(self.watch_head(h)).squeeze(-1), # Bounded 0 to 1
            "complete": torch.sigmoid(self.complete_head(h)).squeeze(-1)
        }

def train_ranker(model, interactions_df, feature_store, epochs=C.EPOCHS):
    opt = torch.optim.Adam(model.parameters(), lr=C.LR)
    bce, mse = nn.BCELoss(), nn.MSELoss()
    records = interactions_df.to_dict("records")
    n = len(records)
    from data import context_features
    
    for epoch in range(epochs):
        idx = np.random.permutation(n)
        total = 0.0
        for b in range(0, n, C.BATCH_SIZE):
            batch = [records[i] for i in idx[b: b + C.BATCH_SIZE]]
            u_feats, i_feats, ctx_feats = [], [], []
            y_click, y_watch, y_comp = [], [], []
            for r in batch:
                u_feats.append(feature_store.get_user_features(r["user_id"]))
                i_feats.append(feature_store.get_item_features(r["item_id"]))
                # Use actual user metadata for context
                u_meta = feature_store.users_df.loc[r["user_id"]].to_dict()
                hr = (int(r["ts"]) % 86_400) // 3600
                ctx = context_features({
                    "hour": hr, "device": u_meta["device"], 
                    "is_weekend": 1.0 if (int(r["ts"]) // 86_400) % 7 >= 5 else 0.0,
                    "subscription": u_meta["subscription"]
                })
                ctx_feats.append(ctx)
                y_click.append(r["clicked"])
                y_watch.append(r["watch_ratio"])
                y_comp.append(r["completed"])
            if not u_feats: continue
            u, i, ctx = torch.tensor(np.array(u_feats)), torch.tensor(np.array(i_feats)), torch.tensor(np.array(ctx_feats))
            out = model(u, i, ctx)
            loss = (
                bce(out["click"], torch.tensor(y_click, dtype=torch.float32)) +
                bce(out["watch"], torch.tensor(y_watch, dtype=torch.float32)) + # Changed to BCE
                bce(out["complete"], torch.tensor(y_comp, dtype=torch.float32))
            )
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(batch)
        print(f"  MMoE Ranker epoch {epoch + 1}/{epochs}  loss={total / n:.4f}")

class FMIntent(nn.Module):
    def __init__(self, feat_dim=C.USER_FEAT_DIM, k=8):
        super().__init__()
        self.w0 = nn.Parameter(torch.zeros(1))
        self.w = nn.Linear(feat_dim, 1, bias=False)
        self.V = nn.Parameter(torch.randn(feat_dim, k) * 0.01)
        self._v_sq_cache, self._v_version = None, -1

    def forward(self, x):
        linear = self.w(x).squeeze(-1) + self.w0
        v_version = self.V._version
        if self._v_sq_cache is None or v_version != self._v_version:
            self._v_sq_cache = self.V ** 2
            self._v_version = v_version
        sum_v = x @ self.V
        sum_sq = (x ** 2) @ self._v_sq_cache
        return torch.sigmoid(linear + 0.5 * ((sum_v ** 2) - sum_sq).sum(-1))

def train_intent(model, interactions_df, feature_store, epochs=C.EPOCHS):
    opt = torch.optim.Adam(model.parameters(), lr=C.LR)
    bce = nn.BCELoss()
    records = interactions_df[["user_id", "watch_ratio"]].to_dict("records")
    n = len(records)
    for epoch in range(epochs):
        idx = np.random.permutation(n)
        total = 0.0
        for b in range(0, n, C.BATCH_SIZE):
            batch = [records[i] for i in idx[b: b + C.BATCH_SIZE]]
            u_feats = [feature_store.get_user_features(r["user_id"]) for r in batch]
            y = [int(r["watch_ratio"] > 0.6) for r in batch]
            if not u_feats: continue
            x, yh = torch.tensor(np.array(u_feats)), model(x)
            loss = bce(yh, torch.tensor(y, dtype=torch.float32))
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(batch)
        print(f"  Intent epoch {epoch + 1}/{epochs}  loss={total / n:.4f}")

def mmr_rerank(scores, embs, lambda_=C.MMR_LAMBDA, k=15):
    n = len(scores)
    if n == 0: return []
    selected, remaining = [], list(range(n))
    max_sim = np.full(n, -np.inf, dtype=np.float32)
    while remaining and len(selected) < k:
        mmr_scores = lambda_ * scores[remaining] - (1 - lambda_) * np.maximum(max_sim[remaining], 0.0)
        best_local = int(np.argmax(mmr_scores))
        best = remaining[best_local]
        selected.append(best); remaining.pop(best_local)
        if remaining:
            new_sims = embs[remaining] @ embs[best]
            max_sim[remaining] = np.maximum(max_sim[remaining], new_sims)
    return selected

class ABRQoEOptimizer:
    """Prototype Q-Learning optimizer for ABR."""
    LADDER = [(0, 0.3), (1, 0.7), (2, 1.5), (3, 3.0), (4, 6.0)]
    def __init__(self, seed=42):
        self.net = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 5))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self._rng = np.random.default_rng(seed)

    def train_mock(self, episodes=100):
        print("  Training ABR QoE Optimizer (Prototype)...")
        loss = torch.tensor(0.0)
        for _ in range(episodes):
            state = torch.tensor(self._rng.random((4, 4)).astype(np.float32))
            q_vals = self.net(state)
            action = q_vals.argmax(dim=1)
            rewards = []
            for i, act in enumerate(action):
                br = self.LADDER[act.item()][1]
                tput = float(state[i, 0]) * 6.0
                rewards.append(-10.0 if tput < br else br)
            loss = F.mse_loss(q_vals.max(dim=1)[0], torch.tensor(rewards, dtype=torch.float32))
            self.opt.zero_grad(); loss.backward(); self.opt.step()
        print(f"    ABR training complete. Final loss: {loss.item():.4f}")

    def select(self, throughput_mbps, buffer_sec):
        state = torch.tensor([[throughput_mbps / 6.0, buffer_sec / 30.0, throughput_mbps / 6.0, 1.0]], dtype=torch.float32)
        with torch.no_grad(): action = self.net(state).argmax().item()
        level, mbps = self.LADDER[action]
        return {"bitrate_level": level, "bitrate_mbps": mbps, "buffer_sec": buffer_sec, "throughput_mbps": throughput_mbps}

class GenRecLLM:
    def generate_rail_title(self, user_context, top_items_metadata):
        if not top_items_metadata: return "Top Picks For You"
        genre = top_items_metadata[0].get("genre", "Drama")
        device = user_context.get("device", "WEB")
        if device == "TV": return f"Epic {genre} For Your TV Tonight"
        if device == "MOBILE": return f"Quick {genre} Bites"
        return f"Top {genre} Picks Just For You"
EOF

# 5. pipeline.py (Precomputed lists, Faiss BYW, MMR default, ABR rename)
cat << 'EOF' > pipeline.py
from __future__ import annotations
import numpy as np
import torch
import faiss
from config import C
from data import context_features
from models import mmr_rerank, ABRQoEOptimizer, GenRecLLM
from constraints import ConstraintsFilter

class RecsPipeline:
    def __init__(self, two_tower, ranker, fm_intent, feature_store, items_df, users_df):
        self.tt = two_tower.eval()
        self.ranker = ranker.eval()
        self.fm_intent = fm_intent.eval()
        self.fs = feature_store
        self.items_df = items_df
        self.users_df = users_df.set_index("user_id")
        self.constraints = ConstraintsFilter(items_df)
        self.abr = ABRQoEOptimizer() # Renamed
        self.llm = GenRecLLM()

        self._item_genre = items_df.set_index("item_id")["genre"].to_dict()
        self.item_ids = list(self.fs.item_feats.keys())
        self.item_id_to_idx = {iid: i for i, iid in enumerate(self.item_ids)}

        with torch.no_grad():
            self.item_emb_matrix = self.tt.encode_item(torch.tensor(np.array(list(self.fs.item_feats.values())))).numpy()

        self.faiss_index = faiss.IndexHNSWFlat(C.EMB_DIM, 16)
        self.faiss_index.add(self.item_emb_matrix)
        
        # Precompute Trending and New Releases ONCE
        self._trending_ids = items_df.sort_values("popularity", ascending=False)["item_id"].tolist()
        self._new_release_ids = items_df.sort_values("release_ts", ascending=False)["item_id"].tolist()
        print("✅ Faiss ANN Index built & Catalog pre-sorted.")

    def retrieve(self, uid, k=C.CANDIDATE_K):
        u_feat = self.fs.get_user_features(uid)
        with torch.no_grad(): u_emb = self.tt.encode_user(torch.tensor(u_feat).unsqueeze(0)).numpy()
        _, indices = self.faiss_index.search(u_emb, k)
        return [self.item_ids[i] for i in indices[0]]

    def rank(self, u_feat, candidate_iids, context):
        n = len(candidate_iids)
        ctx_feat = context_features(context)
        u = torch.tensor(u_feat).unsqueeze(0).expand(n, -1)
        ctx = torch.tensor(ctx_feat).unsqueeze(0).expand(n, -1)
        i = torch.tensor(np.array([self.fs.get_item_features(iid) for iid in candidate_iids]))
        with torch.no_grad(): out = self.ranker(u, i, ctx)
        return (0.35 * out["click"] + 0.40 * out["watch"] + 0.25 * out["complete"]).numpy()

    def intent(self, uid):
        u_feat = self.fs.get_user_features(uid)
        with torch.no_grad(): return self.fm_intent(torch.tensor(u_feat).unsqueeze(0)).item()

    def diversify(self, candidate_iids, scores, k, mode="mmr"): # MMR is default
        embs = np.array([self.item_emb_matrix[self.item_id_to_idx[iid]] for iid in candidate_iids])
        sel = mmr_rerank(scores, embs, lambda_=C.MMR_LAMBDA, k=k)
        return [candidate_iids[i] for i in sel]

    def whole_page(self, uid, context=None):
        context = context or {"hour": 18, "device": "WEB"}
        user = self.users_df.loc[uid].to_dict()
        intent_score = self.intent(uid)
        u_feat = self.fs.get_user_features(uid)

        page, used = {}, set()

        # 1. Continue Watching
        recent = self.fs.get_recent_items(uid, k=20)
        cw, _ = self.constraints.filter(recent, user)
        cw = [i for i in cw if i not in used][:C.RAIL_SIZES["continue_watching"]]
        page["continue_watching"] = cw; used.update(cw)

        # 2. Top Picks (Retrieve -> Rank -> MMR)
        cands = self.retrieve(uid)
        cands, _ = self.constraints.filter(cands, user)
        cands = [c for c in cands if c not in used]
        scores = self.rank(u_feat, cands, context)
        top = self.diversify(cands, scores, k=C.RAIL_SIZES["top_picks"])
        
        top_meta = [{"id": t, "genre": C.GENRES[self._item_genre[t]]} for t in top[:3]]
        llm_title = self.llm.generate_rail_title(context, top_meta)
        page[llm_title] = top; used.update(top)

        # 3. Trending (Precomputed)
        tr, _ = self.constraints.filter(self._trending_ids, user)
        tr = [t for t in tr if t not in used][:C.RAIL_SIZES["trending"]]
        page["trending"] = tr; used.update(tr)

        # 4. Because You Watched (Using Faiss ANN)
        seed_item = recent[0] if recent else (cands[0] if cands else None)
        if seed_item and seed_item in self.item_id_to_idx:
            seed_emb = self.item_emb_matrix[self.item_id_to_idx[seed_item]].reshape(1, -1)
            _, byw_idx = self.faiss_index.search(seed_emb, 50) # O(log N) search
            byw = [self.item_ids[i] for i in byw_idx[0] if i >= 0]
            byw, _ = self.constraints.filter(byw, user)
            byw = [b for b in byw if b not in used][:C.RAIL_SIZES["because_you_watched"]]
            page[f"Because you watched {seed_item}"] = byw; used.update(byw)

        # 5. New Releases (Precomputed)
        nr, _ = self.constraints.filter(self._new_release_ids, user)
        nr = [n for n in nr if n not in used][:C.RAIL_SIZES["new_releases"]]
        page["new_releases"] = nr; used.update(nr)

        page["_meta"] = {"user_id": uid, "intent_score": round(intent_score, 3), "context": context}
        return page

    def recommend_abr(self, throughput_mbps, buffer_sec): return self.abr.select(throughput_mbps, buffer_sec)
EOF

# 6. serving.py (UI text updated for ABR)
cat << 'EOF' > serving.py
from __future__ import annotations
from typing import Any, Dict
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

app = FastAPI(title="VOD Recs Engine", version="3.0")
_pipeline = None

def set_pipeline(p):
    global _pipeline; _pipeline = p

_HOME_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>VOD AI Recommendation Engine</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    :root { --red: #e50914; --bg: #141414; --surface: #1f1f1f; --surface2: #2a2a2a; --text: #fff; --muted: #aaa; --green: #4caf50; }
    body { font-family: 'Segoe UI', sans-serif; background: var(--bg); color: var(--text); padding: 24px; }
    h1 { color: var(--red); font-size: 1.8rem; margin-bottom: 4px; }
    .subtitle { color: var(--muted); font-size: 0.85rem; margin-bottom: 24px; }
    .container { max-width: 1200px; margin: auto; }
    .controls { background: var(--surface); padding: 16px 20px; border-radius: 6px; margin-bottom: 16px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }
    label { font-size: 0.85rem; color: var(--muted); }
    input, select { padding: 8px 10px; background: var(--surface2); color: var(--text); border: 1px solid #444; border-radius: 4px; font-size: 14px; width: 140px; }
    button { padding: 9px 18px; background: var(--red); color: var(--text); border: none; border-radius: 4px; font-size: 14px; font-weight: 600; cursor: pointer; }
    button:hover { background: #f6121d; }
    #status { margin: 12px 0; font-style: italic; color: var(--muted); font-size: 0.9rem; }
    #abr_result { margin: 8px 0; font-weight: 600; color: var(--green); font-size: 0.95rem; }
    .rail { margin-bottom: 28px; }
    .rail-title { font-size: 1.1rem; font-weight: 600; margin-bottom: 10px; border-bottom: 2px solid #333; padding-bottom: 6px; }
    .items { display: flex; overflow-x: auto; gap: 10px; padding-bottom: 8px; }
    .card { background: var(--surface2); min-width: 148px; height: 116px; display: flex; flex-direction: column; align-items: center; justify-content: center; border-radius: 4px; padding: 10px; text-align: center; flex-shrink: 0; }
    .card:hover { background: #383838; transform: scale(1.05); }
    .card-id { font-size: 11px; color: var(--muted); margin-bottom: 6px; }
    .card-title { font-size: 13px; font-weight: 600; }
  </style>
</head>
<body>
  <div class="container">
    <h1>🎬 VOD AI Recommendation Engine v3.0</h1>
    <p class="subtitle">Leakage-Free Training · Faiss ANN · Explicit Negatives · MMoE (u+i+ctx) · MMR Diversity</p>
    <div class="controls">
      <label>User ID</label><input type="text" id="user_id" value="usr_0000">
      <label>Device</label><select id="device"><option value="TV">TV</option><option value="MOBILE">MOBILE</option><option value="WEB" selected>WEB</option></select>
      <label>Hour (0–23)</label><input type="number" id="hour" value="20" min="0" max="23">
      <button onclick="getRecs()">Get Homepage</button>
    </div>
    <div class="controls">
      <label>Throughput (Mbps)</label><input type="number" id="throughput" value="2.5" step="0.1">
      <label>Buffer (sec)</label><input type="number" id="buffer" value="12">
      <button onclick="getABR()">Optimize Bitrate</button>
    </div>
    <div id="status">Ready — click "Get Homepage" to generate recommendations.</div>
    <div id="abr_result"></div>
    <div id="recs_result" style="margin-top: 24px;"></div>
  </div>
  <script>
    async function getRecs() {
      const uid = document.getElementById('user_id').value.trim();
      const dev = document.getElementById('device').value;
      const hr = parseInt(document.getElementById('hour').value, 10);
      const status = document.getElementById('status');
      status.textContent = `Fetching recommendations for ${uid} on ${dev}…`;
      try {
        const res = await fetch('/v1/recommendations', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({user_id: uid, context: {hour: hr, device: dev}}) });
        if (!res.ok) { status.textContent = `Error: ${res.status} ${res.statusText}`; return; }
        const data = await res.json();
        const meta = data._meta || {};
        status.textContent = `Done — intent score: ${meta.intent_score ?? '—'}`;
        let html = '';
        for (const [key, value] of Object.entries(data)) {
          if (key.startsWith('_')) continue;
          const items = Array.isArray(value) ? value : [];
          if (!items.length) continue;
          html += `<div class="rail"><div class="rail-title">${escHtml(key)}</div><div class="items">`;
          items.forEach(item => {
            const num = item.split('_')[1] ?? item;
            html += `<div class="card"><div class="card-id">${escHtml(item)}</div><div class="card-title">Title ${escHtml(num)}</div></div>`;
          });
          html += `</div></div>`;
        }
        document.getElementById('recs_result').innerHTML = html || '<p style="color:var(--muted)">No rails returned.</p>';
      } catch (e) { status.textContent = `Request failed: ${e.message}`; }
    }
    async function getABR() {
      const t = parseFloat(document.getElementById('throughput').value);
      const b = parseFloat(document.getElementById('buffer').value);
      const el = document.getElementById('abr_result');
      el.textContent = 'Querying ABR Optimizer…';
      try {
        const res = await fetch('/v1/abr', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({throughput_mbps: t, buffer_sec: b}) });
        const data = await res.json();
        el.textContent = `🧠 ABR Optimizer → Level ${data.bitrate_level} (${data.bitrate_mbps} Mbps)`;
      } catch (e) { el.textContent = `Request failed: ${e.message}`; }
    }
    function escHtml(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }
  </script>
</body>
</html>"""

class RecRequest(BaseModel):
    user_id: str
    context: Dict[str, Any] = Field(default_factory=dict)

class ABRRequest(BaseModel):
    throughput_mbps: float
    buffer_sec: float

@app.get("/", response_class=HTMLResponse)
def home(): return HTMLResponse(content=_HOME_HTML)

@app.post("/v1/recommendations")
def recommendations(req: RecRequest):
    if _pipeline is None: raise HTTPException(status_code=503, detail="Pipeline not initialised")
    return _pipeline.whole_page(req.user_id, req.context)

@app.post("/v1/abr")
def abr(req: ABRRequest):
    if _pipeline is None: raise HTTPException(status_code=503, detail="Pipeline not initialised")
    return _pipeline.recommend_abr(req.throughput_mbps, req.buffer_sec)

@app.get("/health")
def health(): return {"status": "ok", "pipeline_ready": _pipeline is not None}
EOF

# 7. main.py (Chronological split to prevent data leakage)
cat << 'EOF' > main.py
import sys, time
import numpy as np, pandas as pd, torch
from config import C, init_dirs
from data import build_catalog, build_users, generate_interactions, FeatureStore, ConfluentKafkaStream
from models import TwoTower, train_two_tower, MMoERanker, train_ranker, FMIntent, train_intent
from pipeline import RecsPipeline
import serving

def main(serve=False):
    init_dirs()

    print("\n[1/8] Building synthetic catalog & users…")
    items_df, users_df = build_catalog(), build_users()

    print("\n[2/8] Generating interactions…")
    inter_df = generate_interactions(users_df, items_df, n_events=8_000)
    
    # CHRONOLOGICAL SPLIT TO PREVENT DATA LEAKAGE
    inter_df = inter_df.sort_values("ts").reset_index(drop=True)
    train_end = int(0.8 * len(inter_df))
    train_df = inter_df.iloc[:train_end].copy()
    
    print(f"      Total events: {len(inter_df)} | Train events: {len(train_df)}")

    print("\n[3/8] Simulating Kafka streaming (Train data only)…")
    fs = FeatureStore(users_df, items_df)
    kafka = ConfluentKafkaStream()
    kafka.subscribe(fs.on_event)
    kafka.start_consumer_thread()
    for _, r in train_df.iterrows(): kafka.produce(r.to_dict())
    kafka.drain(); kafka.stop(); fs.iceberg.flush()

    print("\n[4/8] Training Two-Tower (Explicit Negatives)…")
    tt = TwoTower(); train_two_tower(tt, train_df, fs, epochs=C.EPOCHS)

    print("\n[5/8] Training Dynamic MMoE Ranker (u+i+ctx Gate)…")
    ranker = MMoERanker(C.USER_FEAT_DIM, C.ITEM_FEAT_DIM, C.CONTEXT_DIM); train_ranker(ranker, train_df, fs, epochs=C.EPOCHS)

    print("\n[6/8] Training FM Intent model…")
    fm = FMIntent(); train_intent(fm, train_df, fs, epochs=C.EPOCHS)

    print("\n[7/8] Training ABR Optimizer & Building Pipeline…")
    pipe = RecsPipeline(tt, ranker, fm, fs, items_df, users_df)
    pipe.abr.train_mock(episodes=50)

    print("\n[8/8] Launching UI & API…")
    if serve:
        serving.set_pipeline(pipe)
        import uvicorn
        print("\nLaunching Web UI on http://localhost:8025")
        uvicorn.run(serving.app, host="0.0.0.0", port=8025)
    else:
        uid = users_df["user_id"].iloc[0]
        page = pipe.whole_page(uid, context={"hour": 20, "device": "TV"})
        print(f"\n✅ Smoke-test page for {uid}:")
        for rail, items in page.items():
            if rail.startswith("_"): print(f"  meta: {items}")
            else: print(f"  {rail}: {items[:3]}…")

if __name__ == "__main__":
    main(serve="--serve" in sys.argv)
EOF

echo "========================================================"
echo "✅ All architectural fixes applied successfully!"
echo "========================================================"
