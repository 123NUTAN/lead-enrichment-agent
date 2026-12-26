import logging
from typing import List, Optional
from duckduckgo_search import DDGS

logger = logging.getLogger(__name__)


def search_company_leadership(domain: str, existing_names: Optional[List[str]] = None) -> str:
    """
    Bonus fallback: Queries DuckDuckGo to find founders/executives and their LinkedIn URLs
    when direct website scraping does not expose leadership details.
    """
    company_slug = domain.split(".")[0]
    queries = [f'"{company_slug}" founder OR CEO site:linkedin.com/in']
    if existing_names:
        for name in existing_names[:3]:
            queries.append(f'"{name}" "{company_slug}" site:linkedin.com/in')

    snippets: List[str] = []
    try:
        with DDGS() as ddgs:
            for q in queries:
                results = list(ddgs.text(q, max_results=4))
                for r in results:
                    snippets.append(
                        f"- Title: {r.get('title')} | URL: {r.get('href')} | Snippet: {r.get('body')}"
                    )
    except Exception as exc:
        logger.warning(f"[{domain}] External search fallback failed: {exc}")

    return "\n".join(snippets)