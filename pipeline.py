"""Pipeline: Retrieval, Ranking, Diversity, Page Assembly, and Evaluation."""
from __future__ import annotations
import numpy as np
import torch
import faiss
from config import C
from data import context_features
from models import mmr_rerank, ABRQoEOptimizer, GenRecLLMStub
from constraints import ConstraintsFilter

class RecsPipeline:
    def __init__(self, two_tower, ranker, fm_intent, fs, items_df, users_df):
        self.tt, self.ranker, self.fm_intent = two_tower.eval(), ranker.eval(), fm_intent.eval()
        self.fs = fs; self.items_df = items_df; self.users_df = users_df.set_index("user_id")
        self.constraints = ConstraintsFilter(items_df)
        self.abr = ABRQoEOptimizer(); self.llm = GenRecLLMStub()
        
        self.item_ids = list(self.fs.item_feats.keys())
        self.item_id_to_idx = {iid: i for i, iid in enumerate(self.item_ids)}
        with torch.no_grad():
            self.item_emb_matrix = self.tt.encode_item(torch.tensor(np.array(list(self.fs.item_feats.values())))).numpy()
        
        self.faiss_index = faiss.IndexHNSWFlat(C.EMB_DIM, 16)
        self.faiss_index.add(self.item_emb_matrix)
        self._trending = items_df.sort_values("popularity", ascending=False)["item_id"].tolist()
        self._new_releases = items_df.sort_values("release_ts", ascending=False)["item_id"].tolist()
        print("✅ Pipeline initialized.")

    def retrieve(self, uid, k=C.CANDIDATE_K):
        u_feat = self.fs.get_user_features(uid)
        with torch.no_grad(): u_emb = self.tt.encode_user(torch.tensor(u_feat).unsqueeze(0)).numpy()
        _, idx = self.faiss_index.search(u_emb, k)
        return [self.item_ids[i] for i in idx[0]]

    def rank(self, u_feat, iids, ctx):
        n = len(iids)
        u = torch.tensor(u_feat).unsqueeze(0).expand(n, -1)
        c = torch.tensor(context_features(ctx)).unsqueeze(0).expand(n, -1)
        i = torch.tensor(np.array([self.fs.get_item_features(iid) for iid in iids]))
        with torch.no_grad(): out = self.ranker(u, i, c)
        return (0.35*out["click"] + 0.40*out["watch"] + 0.25*out["complete"]).numpy()

    # FIX 4: Context is now passed through dynamically
    def get_recs(self, uid, context=None, k=10):
        context = context or {"hour": 20, "device": "WEB"}
        u_feat = self.fs.get_user_features(uid)
        cands = self.retrieve(uid)
        user = self.users_df.loc[uid].to_dict()
        cands, _ = self.constraints.filter(cands, user)
        if not cands: return []
        scores = self.rank(u_feat, cands, context)
        embs = np.array([self.item_emb_matrix[self.item_id_to_idx[i]] for i in cands])
        sel_idx = mmr_rerank(scores, embs, k=k)
        return [cands[i] for i in sel_idx]

    # FIX 2: Chronological Evaluation (Predict -> Compare -> Update State)
    def evaluate(self, eval_df, k=C.EVAL_K, phase="Test"):
        hit, total = 0, 0
        for r in eval_df.to_dict("records"):
            uid = r["user_id"]; iid = r["item_id"]
            u_meta = self.fs.users_df.loc[uid].to_dict()
            ctx = {"hour": (int(r["ts"]) % 86_400) // 3600, "device": u_meta["device"]}
            
            pred = self.get_recs(uid, context=ctx, k=k)
            if iid in pred: hit += 1
            total += 1
            self.fs.on_event(r)
            
        print(f"\n📊 {phase} Set Evaluation (K={k}):")
        print(f"  Hit Rate@{k}: {hit/total:.4f} ({hit}/{total})")

    def recommend_abr(self, tput, buf): return self.abr.select(tput, buf)
