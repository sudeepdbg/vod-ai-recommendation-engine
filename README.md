# VOD AI Recommendation Engine

A small, self-contained recommendation-system prototype for video-on-demand
(VOD) catalogs. It generates a synthetic catalog, users, and viewing events;
trains ranking models; evaluates them using a chronological split; and can
start a FastAPI demo for recommendations and adaptive-bitrate (ABR) selection.

This repository is an educational prototype, not a production recommender.
Its Kafka, Cassandra, and Iceberg integrations are in-memory stubs, the catalog
and interactions are synthetic, and no trained model or user state is
persisted.

## How it works

1. `data.py` generates a 300-title catalog, 200 users, and synthetic watch
   events, then builds point-in-time user/item/context features.
2. `main.py` sorts the events chronologically and splits them 80/10/10 into
   train, validation, and test sets.
3. `models.py` trains a two-tower retrieval model, an MMoE multi-task ranking
   model (click, watch ratio, completion), and an FM intent model.
4. `pipeline.py` builds a FAISS HNSW candidate index, applies availability,
   license, blackout, region, and maturity filters, ranks candidates, and
   diversifies results with MMR. It also includes a prototype ABR optimizer.
5. `serving.py` exposes a small HTML demo and JSON endpoints after the pipeline
   has been trained and initialized.

`config.py` contains dataset sizes, model dimensions, training settings, and
evaluation parameters. The current pipeline uses synthetic data and training
from scratch on every run.

## Requirements

- Python 3.9 or newer.
- Dependencies in [`requirements.txt`](requirements.txt).
- `faiss-cpu`, which is imported by the recommender code but is **not** listed
  in `requirements.txt`.

## Install and run

```bash
git clone https://github.com/sudeepdbg/vod-ai-recommendation-engine.git
cd vod-ai-recommendation-engine
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install faiss-cpu
```

Run training and evaluation in the terminal:

```bash
python main.py
```

Train the pipeline, then start the web demo on port `8025`:

```bash
python main.py --serve
```

Startup trains all models and evaluates validation and test data before
starting the server, so it can take a while. Open <http://localhost:8025> and
try the sample user `usr_0000`. `START_WEB_UI.command` is a macOS-style helper
that expects a pre-existing `venv/` directory; the commands above do not
create that directory, so using the activated `.venv` and `python main.py
--serve` is the portable option.

## HTTP endpoints

The FastAPI app is initialized by `main.py --serve`; running `serving.py` on
its own does not train or initialize the recommendation pipeline.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | Minimal browser-based recommendation demo |
| `POST` | `/v1/recs` | Get up to 10 recommendations for a known synthetic user |
| `POST` | `/v1/abr` | Select an ABR bitrate level from throughput and buffer inputs |

Example request:

```bash
curl -X POST http://localhost:8025/v1/recs \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"usr_0000","context":{"device":"WEB","hour":20}}'
```

ABR request shape:

```json
{"throughput_mbps": 5.0, "buffer_sec": 12.0}
```

The recommendation response contains the requested `user_id` and an array of
synthetic item IDs. Unknown user IDs are not handled as a not-found response
and may produce a server error.

The demo API has no authentication or authorization. Keep it local or place
appropriate access controls in front of it before exposing it to a network.

## Tests

No automated tests are included in the repository. A successful `python
main.py` run exercises the synthetic training/evaluation pipeline; it is not a
substitute for production data, ranking, or serving validation.

## Project files

```text
config.py       Training and feature configuration
constraints.py  Availability, license, region, blackout, and maturity filters
data.py         Synthetic data, feature store, and in-memory infrastructure stubs
models.py       Retrieval, ranking, intent, and ABR prototype models
pipeline.py     Candidate retrieval, ranking, filtering, diversity, evaluation
main.py         Data generation, chronological split, training, and startup
serving.py      FastAPI routes and embedded demo page
requirements.txt
```
