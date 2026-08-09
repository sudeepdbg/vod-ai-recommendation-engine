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
    CONTEXT_DIM = 7

    EMB_DIM = 64
    HIDDEN = 128

    BATCH_SIZE = 256
    EPOCHS = 4
    LR = 1e-3
    NEG_PER_POS = 4
    CANDIDATE_K = 200
    EVAL_K = 10

    RAIL_SIZES = {
        "continue_watching": 8, "top_picks": 15, "trending": 15,
        "because_you_watched": 10, "new_releases": 10, "by_genre": 10,
    }

    MMR_LAMBDA = 0.55
    MODEL_DIR = "./models_cache"
    ICEBERG_BUFFER_SIZE = 128

def init_dirs():
    os.makedirs(Config.MODEL_DIR, exist_ok=True)

C = Config()
