import argparse
import json
import os

import requests


def parse_args():
    parser = argparse.ArgumentParser(
        description="Call CTR ranking API and save response."
    )

    parser.add_argument(
        "--api_url",
        type=str,
        default="http://127.0.0.1:8000/rank",
        help="Ranking API URL.",
    )

    parser.add_argument(
        "--request_path",
        type=str,
        default="reports/ranking/sample_rank_request_auto.json",
        help="Path to request JSON file.",
    )

    parser.add_argument(
        "--output_path",
        type=str,
        default="reports/ranking/rank_response.json",
        help="Path to save API response JSON.",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Request timeout in seconds.",
    )

    return parser.parse_args()


def load_json(path: str) -> dict:
    """
    Load request JSON.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Request file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: dict, output_path: str):
    """
    Save response JSON.
    """
    output_dir = os.path.dirname(output_path)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def call_rank_api(
    api_url: str,
    request_body: dict,
    timeout: int,
) -> dict:
    """
    Send POST request to the ranking API.
    """
    response = requests.post(
        api_url,
        json=request_body,
        timeout=timeout,
    )

    response.raise_for_status()

    return response.json()


def print_top_results(response_json: dict):
    """
    Print returned Top-K ranking results.
    """
    print("\nRanking API Response")
    print("-" * 80)

    print(f"Model path    : {response_json.get('model_path')}")
    print(f"Num candidates: {response_json.get('num_candidates')}")
    print(f"Top-K         : {response_json.get('top_k')}")

    results = response_json.get("results", [])

    print("\nTop-K Results")
    print("-" * 80)

    for item in results:
        print(
            f"rank={item['rank']:>2} | "
            f"candidate_id={item['candidate_id']} | "
            f"predicted_ctr={item['predicted_ctr']:.6f}"
        )


def main():
    args = parse_args()

    print("=" * 80)
    print("CTR Ranking API Client")
    print("=" * 80)

    print(f"API URL      : {args.api_url}")
    print(f"Request path : {args.request_path}")
    print(f"Output path  : {args.output_path}")

    print("\n[1] Loading request JSON...")
    request_body = load_json(args.request_path)

    print("\n[2] Calling ranking API...")
    response_json = call_rank_api(
        api_url=args.api_url,
        request_body=request_body,
        timeout=args.timeout,
    )

    print_top_results(response_json)

    print("\n[3] Saving response JSON...")
    save_json(response_json, args.output_path)

    print(f"Response saved to: {args.output_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()