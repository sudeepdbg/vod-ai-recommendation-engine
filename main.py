"""Main Entry Point: Trains models with Point-in-Time features and evaluates them."""
import sys
import torch
import pandas as pd
import numpy as np
from config import C, init_dirs
from data import build_catalog, build_users, generate_interactions, FeatureStore, precompute_point_in_time_features
from models import TwoTower, train_two_tower, MMoERanker, train_ranker, FMIntent, train_intent
from pipeline import RecsPipeline
import serving

def main(serve=False):
    init_dirs()
    torch.set_num_threads(1) # Prevents macOS OpenMP segfaults
    
    print("\n[1/8] Building synthetic catalog & users...")
    items_df, users_df = build_catalog(), build_users()

    # FIX 3: Explicit 80/10/10 split with Validation set
    print("\n[2/8] Generating interactions & chronological split (80/10/10)...")
    inter_df = generate_interactions(users_df, items_df, n_events=10_000).sort_values("ts").reset_index(drop=True)
    train_end = int(0.8 * len(inter_df))
    val_end = int(0.9 * len(inter_df))
    train_df = inter_df.iloc[:train_end]
    val_df = inter_df.iloc[train_end:val_end]
    test_df = inter_df.iloc[val_end:]
    print(f"      Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    print("\n[3/8] Precomputing Point-in-Time features (Prevents Temporal Leakage)...")
    fs = FeatureStore(users_df, items_df)
    pt_u, pt_i, pt_ctx, pt_yc, pt_yw, pt_ycomp = precompute_point_in_time_features(train_df, fs)

    print("\n[4/8] Training Two-Tower (Catalog Negatives)...")
    tt = TwoTower()
    # FIX 1: Pass the global item array for negative sampling
    train_two_tower(tt, pt_u, pt_i, fs.all_item_feats_np, epochs=C.EPOCHS)

    print("\n[5/8] Training MMoE Ranker (u+i+ctx Gate)...")
    ranker = MMoERanker(C.USER_FEAT_DIM, C.ITEM_FEAT_DIM, C.CONTEXT_DIM); train_ranker(ranker, pt_u, pt_i, pt_ctx, pt_yc, pt_yw, pt_ycomp, epochs=C.EPOCHS)

    print("\n[6/8] Training FM Intent model...")
    fm = FMIntent(); train_intent(fm, pt_u, pt_yw, epochs=C.EPOCHS)

    print("\n[7/8] Training ABR Optimizer & Building Pipeline...")
    pipe = RecsPipeline(tt, ranker, fm, fs, items_df, users_df)
    pipe.abr.train_mock(episodes=50)

    print("\n[8/8] Evaluating Model (Chronological)...")
    # FIX 2: Evaluate on both Val and Test sets chronologically
    pipe.evaluate(val_df, k=C.EVAL_K, phase="Validation")
    pipe.evaluate(test_df, k=C.EVAL_K, phase="Test")

    if serve:
        print("\nLaunching Web UI on http://localhost:8025")
        serving.set_pipeline(pipe)
        import uvicorn
        uvicorn.run(serving.app, host="0.0.0.0", port=8025)

if __name__ == "__main__":
    main(serve="--serve" in sys.argv)
