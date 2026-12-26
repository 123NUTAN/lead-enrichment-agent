# Autonomous Lead Enrichment Agent

A modular, resilient LangGraph-powered lead enrichment pipeline that crawls target company domains using headless Chromium (Playwright), cleans and compresses DOM content into token-optimized Markdown, extracts structured B2B intelligence via Pydantic schemas, and enriches missing founder LinkedIn profiles via search fallback.

## Features
- **JS-Rendered Crawling:** Uses async Playwright to hydrate modern SPA/Next.js sites and discover high-signal routes (`/about`, `/company`, `/team`, `/contact`, `/pricing`).
- **Token Optimization:** Strips `<script>`, `<style>`, `<svg>`, `<nav>`, and `<header>` tags, deduplicates repeated boilerplate, and caps token budgets (~5.5k tokens/domain).
- **Agentic LangGraph Workflow:** Conditional enrichment edge triggers a DuckDuckGo search fallback (`site:linkedin.com/in`) if founder/leadership LinkedIn URLs aren't listed directly on the website.
- **Fault Tolerance & Cost Tracking:** Per-page timeout/HTTP error isolation ensures one failed site never halts the batch, while logging exact prompt/completion token usage and USD cost per domain.

## Setup & Local Execution

1. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate        # On Windows PowerShell: .\venv\Scripts\Activate.ps1