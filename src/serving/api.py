import os
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.data.preprocess_criteo import (
    NUMERIC_COLS,
    CATEGORICAL_COLS,
)


DEFAULT_MODEL_PATH = "reports/lr_hashing_65536_fe.joblib"


class CandidateRequest(BaseModel):
    """
    Request body for CTR ranking.

    candidates:
        A list of candidate items/ads.
        Each candidate is a dictionary containing Criteo-style features.

    top_k:
        Number of top-ranked candidates to return.
    """

    candidates: list[dict[str, Any]] = Field(
        ...,
        description="List of candidate ads/items with Criteo-style features.",
    )

    top_k: int = Field(
        default=10,
        ge=1,
        description="Number of top-ranked candidates to return.",
    )


class RankedCandidate(BaseModel):
    """
    One ranked candidate in the response.
    """

    rank: int
    candidate_id: str
    predicted_ctr: float


class RankingResponse(BaseModel):
    """
    Response returned by the ranking API.
    """

    model_path: str
    num_candidates: int
    top_k: int
    results: list[RankedCandidate]


def get_model_path() -> str:
    """
    Get model path from environment variable.

    If CTR_MODEL_PATH is not set, use DEFAULT_MODEL_PATH.
    """
    return os.getenv("CTR_MODEL_PATH", DEFAULT_MODEL_PATH)


def load_model(model_path: str):
    """
    Load a trained sklearn CTR model pipeline.

    The model must support:
        predict_proba(X)[:, 1]
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    model = joblib.load(model_path)

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "Loaded model does not support predict_proba()."
        )

    return model


def prepare_candidate_dataframe(
    candidates: list[dict[str, Any]],
) -> tuple[pd.DataFrame, list[str]]:
    """
    Convert JSON candidates into a clean DataFrame.

    The API expects Criteo-style features:
        I1-I13
        C1-C26

    If candidate_id is missing, generate one automatically.

    Missing numerical features are filled by 0.
    Missing categorical features are filled by "__MISSING__".
    """
    if len(candidates) == 0:
        raise ValueError("Candidate list is empty.")

    df = pd.DataFrame(candidates)

    if "candidate_id" in df.columns:
        candidate_ids = df["candidate_id"].astype(str).tolist()
    else:
        candidate_ids = [
            f"candidate_{i}" for i in range(len(df))
        ]

    for col in NUMERIC_COLS:
        if col not in df.columns:
            df[col] = 0.0

        numeric_series = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        numeric_series = numeric_series.replace(
            [float("inf"), float("-inf")],
            pd.NA,
        )

        numeric_series = numeric_series.clip(lower=0, upper=1e12)
        df[col] = numeric_series.fillna(0.0)

    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            df[col] = "__MISSING__"

        df[col] = df[col].astype(str)
        df[col] = df[col].replace("nan", "__MISSING__")
        df[col] = df[col].replace("None", "__MISSING__")
        df[col] = df[col].fillna("__MISSING__")

    feature_df = df[NUMERIC_COLS + CATEGORICAL_COLS].copy()

    return feature_df, candidate_ids


def rank_candidates(
    model,
    feature_df: pd.DataFrame,
    candidate_ids: list[str],
    top_k: int,
) -> list[RankedCandidate]:
    """
    Score candidates and return Top-K ranked results.
    """
    predicted_ctr = model.predict_proba(feature_df)[:, 1]

    scored_df = pd.DataFrame(
        {
            "candidate_id": candidate_ids,
            "predicted_ctr": predicted_ctr,
        }
    )

    ranked_df = scored_df.sort_values(
        by="predicted_ctr",
        ascending=False,
    ).reset_index(drop=True)

    ranked_df = ranked_df.head(top_k)

    results = []

    for i, row in ranked_df.iterrows():
        results.append(
            RankedCandidate(
                rank=i + 1,
                candidate_id=str(row["candidate_id"]),
                predicted_ctr=float(row["predicted_ctr"]),
            )
        )

    return results


app = FastAPI(
    title="CTR Ranking Service",
    description="A simple CTR-based Top-K ranking service for search/ads/recommendation scenarios.",
    version="0.1.0",
)


MODEL_PATH = get_model_path()
MODEL = None


@app.on_event("startup")
def startup_event():
    """
    Load the CTR model once when the API service starts.
    """
    global MODEL

    try:
        MODEL = load_model(MODEL_PATH)
        print(f"[Info] Model loaded from: {MODEL_PATH}")
    except Exception as exc:
        print(f"[Error] Failed to load model: {exc}")
        MODEL = None


@app.get("/health")
def health_check():
    """
    Health check endpoint.
    """
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "model_path": MODEL_PATH,
    }


@app.post("/rank", response_model=RankingResponse)
def rank(request: CandidateRequest):
    """
    Rank candidate ads/items by predicted CTR.
    """
    if MODEL is None:
        raise HTTPException(
            status_code=500,
            detail="CTR model is not loaded.",
        )

    try:
        feature_df, candidate_ids = prepare_candidate_dataframe(
            request.candidates
        )

        results = rank_candidates(
            model=MODEL,
            feature_df=feature_df,
            candidate_ids=candidate_ids,
            top_k=request.top_k,
        )

        return RankingResponse(
            model_path=MODEL_PATH,
            num_candidates=len(request.candidates),
            top_k=request.top_k,
            results=results,
        )

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )