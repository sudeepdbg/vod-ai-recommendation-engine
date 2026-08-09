"""Data Layer: Catalog, Users, Interactions, and simulated Infrastructure."""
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
            "item_id": f"ttl_{i:04d}", "title": f"Title {i:03d}", "genre": int(rng.choice(C.NUM_GENRES)),
            "language": int(rng.choice(C.NUM_LANGUAGES)), "region_avail": rng.choice(C.REGIONS, size=int(rng.integers(1, 4)), replace=False).tolist(),
            "content_type": int(rng.choice(2)), "year_bucket": int(rng.choice(5)), "runtime_bucket": int(rng.choice(5)),
            "avg_rating": float(rng.uniform(3.0, 5.0)), "maturity": int(rng.choice([0,1,2,3], p=[0.3,0.4,0.2,0.1])),
            "release_ts": int(rng.integers(1_577_836_800, 1_700_000_000)), "license_start": int(rng.integers(1_577_836_800, 1_650_000_000)),
            "license_end": int(rng.integers(1_800_000_000, 2_000_000_000)), "editorial_pin": bool(rng.random() < 0.05),
            "blackout": bool(rng.random() < 0.02), "popularity": float(rng.uniform(0.0, 1.0)),
        })
    return pd.DataFrame(rows)

def build_users(seed=43) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(C.NUM_USERS):
        rows.append({
            "user_id": f"usr_{i:04d}", "age_bucket": int(rng.choice(5)), "region": rng.choice(C.REGIONS),
            "device": rng.choice(C.DEVICES), "pref_genres": rng.choice(C.NUM_GENRES, size=int(rng.integers(2, 4)), replace=False).tolist(),
            "parental_max": int(rng.choice([0,1,2,3], p=[0.2,0.4,0.3,0.1])), "subscription": rng.choice(["BASIC", "PREMIUM", "ADS"]),
        })
    return pd.DataFrame(rows)

def generate_interactions(users_df, items_df, n_events=10000, seed=44) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    users_arr, items_arr = users_df.to_dict("records"), items_df.to_dict("records")
    items_by_genre = defaultdict(list)
    for idx, row in enumerate(items_arr): items_by_genre[row["genre"]].append(idx)
    events = []
    for _ in range(n_events):
        u = users_arr[rng.integers(len(users_arr))]
        pref_g = int(rng.choice(u["pref_genres"]))
        item_idx = int(rng.choice(items_by_genre.get(pref_g, []))) if rng.random() < 0.75 and items_by_genre.get(pref_g) else int(rng.integers(len(items_arr)))
        it = items_arr[item_idx]
        if u["region"] not in it["region_avail"]: continue
        match = 1.0 if it["genre"] in u["pref_genres"] else 0.35
        clicked = int(rng.random() < 0.55 * match + 0.20)
        watch_ratio = float(rng.beta(2, 2)) * match if clicked else 0.0
        events.append({
            "user_id": u["user_id"], "item_id": it["item_id"], "event": "WATCH",
            "clicked": clicked, "watch_ratio": watch_ratio, "completed": int(watch_ratio > 0.85),
            "ts": int(time.time()) - int(rng.integers(0, 86_400 * 30)),
        })
    return pd.DataFrame(events)

def item_features(item_row: dict) -> np.ndarray:
    f = np.zeros(C.ITEM_FEAT_DIM, dtype=np.float32)
    f[item_row["genre"]] = 1.0; f[10] = float(item_row["content_type"])
    f[11 + item_row["language"]] = 1.0; f[16 + item_row["year_bucket"]] = 1.0
    f[21] = item_row["avg_rating"] / 5.0; f[22 + item_row["runtime_bucket"]] = 1.0
    return f

def user_features(user_row: dict, genre_counts: dict, avg_watch_ratio: float) -> np.ndarray:
    f = np.zeros(C.USER_FEAT_DIM, dtype=np.float32)
    f[user_row["age_bucket"]] = 1.0
    f[5 + C.REGIONS.index(user_row["region"])] = 1.0
    f[10 + C.DEVICES.index(user_row["device"])] = 1.0
    total = max(1, sum(genre_counts.values()))
    for g, c in genre_counts.items(): f[13 + g] = c / total
    f[23] = avg_watch_ratio
    for g, _ in sorted(genre_counts.items(), key=lambda x: -x[1])[:3]: f[24 + g] = 1.0
    return f

_SUB_LEVEL = {"ADS": 0.0, "BASIC": 0.5, "PREMIUM": 1.0}

def context_features(context: dict) -> np.ndarray:
    f = np.zeros(C.CONTEXT_DIM, dtype=np.float32)
    hour = context.get("hour", 12)
    f[0] = hour / 24.0; f[1] = 1.0 if hour >= 18 else 0.0
    if context.get("device", "WEB") in C.DEVICES: f[2 + C.DEVICES.index(context["device"])] = 1.0
    f[5] = float(context.get("is_weekend", 0.0)); f[6] = _SUB_LEVEL.get(context.get("subscription", "ADS"), 0.0)
    return f

class KafkaStreamStub:
    def __init__(self): self._q, self._subs = queue.Queue(), []
    def produce(self, ev): self._q.put(ev)
    def subscribe(self, fn): self._subs.append(fn)
    def start(self):
        def consume():
            while True:
                ev = self._q.get()
                if ev is None: break
                ev["session_id"] = f"{ev['user_id']}_{ev['ts']//3600}"
                for fn in self._subs: fn(ev)
        threading.Thread(target=consume, daemon=True).start()
    def drain(self): self._q.join()
    def stop(self): self._q.put(None)

class IcebergTableStub:
    def __init__(self): self._df, self._buf, self._lock = pd.DataFrame(), [], threading.Lock()
    def insert(self, r):
        with self._lock:
            self._buf.append(r)
            if len(self._buf) >= 128: self._flush()
    def _flush(self):
        if not self._buf: return
        self._df = pd.concat([self._df, pd.DataFrame(self._buf)], ignore_index=True)
        self._buf.clear()
    def flush(self): 
        with self._lock: self._flush()
    def query(self, uid):
        with self._lock:
            return self._df[self._df["user_id"] == uid].sort_values("ts", ascending=False) if not self._df.empty else pd.DataFrame()

class CassandraKVStub:
    def __init__(self): self._t, self._lock = {}, threading.Lock()
    def put(self, pk, col, val):
        with self._lock: self._t.setdefault(pk, {})[col] = val
    def get_row(self, pk):
        with self._lock: return dict(self._t.get(pk, {}))
    def incr(self, pk, col):
        with self._lock: 
            row = self._t.setdefault(pk, {}); row[col] = row.get(col, 0) + 1

class FeatureStore:
    def __init__(self, users_df, items_df):
        self.users_df = users_df.set_index("user_id")
        self.items_df = items_df.set_index("item_id")
        self.cass = CassandraKVStub()
        self.iceberg = IcebergTableStub()
        self.item_feats = {iid: item_features(row) for iid, row in self.items_df.to_dict("index").items()}
        
        # FIX 1: Precompute global item features array for true catalog negative sampling
        self.all_item_feats_np = np.array(list(self.item_feats.values()))
        
        rng = np.random.default_rng(42)
        self.synthetic_multimodal_embs = {iid: rng.standard_normal(C.EMB_DIM).astype(np.float32) for iid in self.items_df.index}
        self._recent_items = defaultdict(lambda: deque(maxlen=20))

    def reset_state(self):
        self.cass._t.clear(); self._recent_items.clear()

    def on_event(self, ev: dict):
        uid, iid = ev["user_id"], ev["item_id"]
        self.cass.incr(uid, f"genre_{self.items_df.loc[iid, 'genre']}")
        self.cass.put(uid, "last_item", iid)
        row = self.cass.get_row(uid)
        self.cass.put(uid, "watch_ratio_sum", row.get("watch_ratio_sum", 0.0) + ev.get("watch_ratio", 0.0))
        self.cass.put(uid, "watch_n", row.get("watch_n", 0) + 1)
        self._recent_items[uid].appendleft(iid)
        self.iceberg.insert(ev)

    def get_user_features(self, uid: str) -> np.ndarray:
        u = self.users_df.loc[uid].to_dict()
        row = self.cass.get_row(uid)
        counts = {g: row.get(f"genre_{g}", 0) for g in range(C.NUM_GENRES)}
        wr_sum = row.get("watch_ratio_sum", 0.0)
        n = max(1, row.get("watch_n", 1))
        return user_features(u, counts, wr_sum / n)

    def get_item_features(self, iid: str) -> np.ndarray: return self.item_feats[iid]
    def get_recent_items(self, uid: str, k: int = 5) -> list[str]: return list(self._recent_items.get(uid, []))[:k]

def precompute_point_in_time_features(train_df, fs):
    fs.reset_state()
    pt_u, pt_i, pt_ctx, pt_yc, pt_yw, pt_ycomp = [], [], [], [], [], []
    
    for r in train_df.to_dict("records"):
        uid, iid = r["user_id"], r["item_id"]
        pt_u.append(fs.get_user_features(uid))
        pt_i.append(fs.get_item_features(iid))
        
        u_meta = fs.users_df.loc[uid].to_dict()
        hr = (int(r["ts"]) % 86_400) // 3600
        pt_ctx.append(context_features({
            "hour": hr, "device": u_meta["device"],
            "is_weekend": 1.0 if (int(r["ts"]) // 86_400) % 7 >= 5 else 0.0,
            "subscription": u_meta["subscription"]
        }))
        
        pt_yc.append(r["clicked"]); pt_yw.append(r["watch_ratio"]); pt_ycomp.append(r["completed"])
        fs.on_event(r)
        
    return np.array(pt_u), np.array(pt_i), np.array(pt_ctx), np.array(pt_yc), np.array(pt_yw), np.array(pt_ycomp)
