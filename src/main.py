import argparse
import asyncio
import json
import logging
from pathlib import Path
from typing import List

from dotenv import load_dotenv

from src.agent import build_enrichment_graph, run_for_domain

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

DEFAULT_DOMAINS = ["postman.com", "supabase.com", "vapi.ai"]


async def process_domains(domains: List[str], output_path: str) -> None:
    graph = build_enrichment_graph()
    results = []

    for domain in domains:
        try:
            res = await run_for_domain(graph, domain)
            results.append(res.model_dump())
        except Exception as exc:
            logger.error(f"Unhandled failure on {domain}: {exc}")
            results.append(
                {
                    "domain": domain,
                    "status": "failed",
                    "pages_crawled": [],
                    "data": None,
                    "error": str(exc),
                }
            )

    out_file = Path(output_path)
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Completed! Saved structured enrichment report to {out_file.resolve()}")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Autonomous Lead Enrichment Agent")
    parser.add_argument(
        "--domains",
        nargs="+",
        default=DEFAULT_DOMAINS,
        help="List of target company domains (default: postman.com supabase.com vapi.ai)",
    )
    parser.add_argument(
        "--output",
        default="output.json",
        help="Output JSON file path (default: output.json)",
    )
    args = parser.parse_args()
    asyncio.run(process_domains(args.domains, args.output))


if __name__ == "__main__":
    main()