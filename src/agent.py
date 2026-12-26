import os
import logging
from typing import Any, Dict, List, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from src.schemas import ExtractedCompanyData, LeadEnrichmentResult, UsageMetrics
from src.scraper import crawl_domain
from src.search_tool import search_company_leadership

logger = logging.getLogger(__name__)

# OpenAI gpt-4o-mini pricing ($0.15 / 1M input tokens, $0.60 / 1M output tokens)
INPUT_COST_PER_1M = 0.15
OUTPUT_COST_PER_1M = 0.60


class AgentState(TypedDict):
    domain: str
    pages_crawled: List[str]
    markdown: str
    emails: List[str]
    linkedin_urls: List[str]
    search_context: str
    extracted: Optional[ExtractedCompanyData]
    prompt_tokens: int
    completion_tokens: int
    error: Optional[str]


def _get_llm() -> ChatOpenAI:
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")
    return ChatOpenAI(model=model_name, temperature=0)


async def node_crawl(state: AgentState) -> Dict[str, Any]:
    domain = state["domain"]
    logger.info(f"[{domain}] Step 1: Crawling website...")
    crawl_res = await crawl_domain(domain)
    return {
        "pages_crawled": crawl_res["pages_crawled"],
        "markdown": crawl_res["markdown"],
        "emails": crawl_res["emails"],
        "linkedin_urls": crawl_res["linkedin_urls"],
        "error": crawl_res["error"],
    }


def node_extract(state: AgentState) -> Dict[str, Any]:
    domain = state["domain"]
    if state.get("error") or not state.get("markdown"):
        return {}

    logger.info(f"[{domain}] Step 2: Running structured LLM extraction...")
    llm = _get_llm().with_structured_output(
        ExtractedCompanyData, method="json_schema", include_raw=True
    )

    system_prompt = (
        "You are an expert B2B Lead Enrichment Analyst. Extract accurate, grounded company "
        "intelligence strictly from the provided website content and supplementary search snippets.\n"
        "Rules:\n"
        "1. company_overview MUST be a clear, concise 2-sentence summary.\n"
        "2. target_audience must specify the primary Ideal Customer Profile (ICP).\n"
        "3. Never fabricate emails or LinkedIn URLs; only include verified ones from context.\n"
        "4. Score data_confidence_score honestly from 0.0 to 1.0 based on completeness."
    )

    user_prompt = (
        f"Target Domain: {domain}\n"
        f"Regex-Discovered Emails: {state.get('emails', [])}\n"
        f"On-Site LinkedIn Links: {state.get('linkedin_urls', [])}\n\n"
        f"--- WEBSITE CONTENT ---\n{state['markdown']}\n\n"
        f"--- EXTERNAL SEARCH CONTEXT (IF ANY) ---\n{state.get('search_context', 'None')}"
    )

    try:
        response = llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        parsed: ExtractedCompanyData = response["parsed"]
        raw_msg = response["raw"]
        usage_meta = getattr(raw_msg, "usage_metadata", {}) or {}

        merged_emails = sorted(set(parsed.contact_points) | set(state.get("emails", [])))
        parsed.contact_points = merged_emails

        return {
            "extracted": parsed,
            "prompt_tokens": state.get("prompt_tokens", 0) + usage_meta.get("input_tokens", 0),
            "completion_tokens": state.get("completion_tokens", 0)
            + usage_meta.get("output_tokens", 0),
        }
    except Exception as exc:
        logger.error(f"[{domain}] LLM extraction error: {exc}")
        return {"error": f"LLM extraction failed: {exc}"}


def node_enrich_search(state: AgentState) -> Dict[str, Any]:
    domain = state["domain"]
    logger.info(f"[{domain}] Bonus Step: Enriching missing leadership LinkedIn profiles via search...")
    extracted = state.get("extracted")
    existing_names = [leader.name for leader in extracted.key_leadership] if extracted else []
    snippets = search_company_leadership(domain, existing_names=existing_names)
    return {"search_context": snippets or "No additional external results found."}


def should_enrich_leadership(state: AgentState) -> str:
    if state.get("error") or not state.get("extracted"):
        return "end"
    if state.get("search_context"):
        return "end"

    leaders = state["extracted"].key_leadership
    if not leaders or any(not l.linkedin_url for l in leaders):
        return "enrich"
    return "end"


def build_enrichment_graph():
    workflow = StateGraph(AgentState)
    workflow.add_node("crawl", node_crawl)
    workflow.add_node("extract", node_extract)
    workflow.add_node("enrich_search", node_enrich_search)

    workflow.set_entry_point("crawl")
    workflow.add_edge("crawl", "extract")
    workflow.add_conditional_edges(
        "extract",
        should_enrich_leadership,
        {"enrich": "enrich_search", "end": END},
    )
    workflow.add_edge("enrich_search", "extract")
    return workflow.compile()


async def run_for_domain(graph, domain: str) -> LeadEnrichmentResult:
    initial_state: AgentState = {
        "domain": domain,
        "pages_crawled": [],
        "markdown": "",
        "emails": [],
        "linkedin_urls": [],
        "search_context": "",
        "extracted": None,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "error": None,
    }

    final_state = await graph.ainvoke(initial_state)

    p_tok = final_state.get("prompt_tokens", 0)
    c_tok = final_state.get("completion_tokens", 0)
    cost = round(
        (p_tok / 1_000_000) * INPUT_COST_PER_1M + (c_tok / 1_000_000) * OUTPUT_COST_PER_1M,
        6,
    )

    status = "success" if final_state.get("extracted") else "failed"
    return LeadEnrichmentResult(
        domain=domain,
        status=status,
        pages_crawled=final_state.get("pages_crawled", []),
        data=final_state.get("extracted"),
        usage=UsageMetrics(
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            estimated_cost_usd=cost,
        ),
        error=final_state.get("error"),
    )