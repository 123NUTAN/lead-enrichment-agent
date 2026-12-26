import logging
import re
from typing import Dict, List, Set, Tuple
from urllib.parse import urljoin, urlparse

import html2text
from bs4 import BeautifulSoup
from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeoutError

logger = logging.getLogger(__name__)

HIGH_SIGNAL_KEYWORDS = (
    "about",
    "company",
    "team",
    "leadership",
    "founder",
    "contact",
    "pricing",
    "enterprise",
    "customers",
    "careers",
)

EMAIL_REGEX = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")


def clean_html_to_markdown(html: str, max_chars: int = 12000) -> Tuple[str, Set[str], Set[str]]:
    """
    Strips boilerplate DOM nodes, extracts emails & LinkedIn links before stripping,
    and converts clean content to compact Markdown to optimize LLM tokens.
    """
    soup = BeautifulSoup(html, "html.parser")

    raw_text = soup.get_text(" ", strip=True)
    emails = {
        e.lower()
        for e in EMAIL_REGEX.findall(raw_text)
        if not e.lower().endswith((".png", ".jpg", ".svg", ".webp", ".gif", "sentry.io"))
    }
    linkedin_links = {
        a["href"].split("?")[0]
        for a in soup.find_all("a", href=True)
        if "linkedin.com/in/" in a["href"].lower()
    }

    for tag in soup(["script", "style", "svg", "noscript", "iframe", "canvas", "header", "nav"]):
        tag.decompose()

    converter = html2text.HTML2Text()
    converter.ignore_links = False
    converter.ignore_images = True
    converter.ignore_emphasis = True
    converter.body_width = 0

    markdown = converter.handle(str(soup))

    seen_lines = set()
    cleaned_lines = []
    for line in markdown.splitlines():
        stripped = line.strip()
        if not stripped or len(stripped) < 3:
            continue
        if stripped not in seen_lines:
            seen_lines.add(stripped)
            cleaned_lines.append(stripped)

    compact_md = "\n".join(cleaned_lines)[:max_chars]
    return compact_md, emails, linkedin_links


def discover_relevant_subpages(html: str, base_url: str, max_pages: int = 4) -> List[str]:
    """Finds internal links matching high-value routes like /about, /team, /contact, /pricing."""
    soup = BeautifulSoup(html, "html.parser")
    base_netloc = urlparse(base_url).netloc.replace("www.", "")
    scored_urls: Dict[str, int] = {}

    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue

        full_url = urljoin(base_url, href).split("#")[0].rstrip("/")
        parsed = urlparse(full_url)

        if parsed.scheme not in ("http", "https"):
            continue
        if parsed.netloc.replace("www.", "") != base_netloc:
            continue
        if full_url == base_url.rstrip("/"):
            continue

        path_lower = parsed.path.lower()
        score = sum(2 for kw in HIGH_SIGNAL_KEYWORDS if kw in path_lower)
        if score > 0 and path_lower.count("/") <= 2:
            scored_urls[full_url] = score

    sorted_urls = sorted(scored_urls.items(), key=lambda x: x[1], reverse=True)
    return [url for url, _ in sorted_urls[:max_pages]]


async def crawl_domain(domain: str, max_subpages: int = 4) -> Dict:
    """
    Launches headless Chromium via Playwright to crawl the homepage and relevant subpages.
    Handles timeouts, 404s, and anti-bot blocks gracefully without crashing.
    """
    clean_domain = domain.replace("https://", "").replace("http://", "").strip("/")
    base_url = f"https://{clean_domain}"

    crawled_pages: List[str] = []
    combined_sections: List[str] = []
    all_emails: Set[str] = set()
    all_linkedin: Set[str] = set()

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1280, "height": 800},
        )
        page = await context.new_page()

        await page.route(
            "**/*",
            lambda route: route.abort()
            if route.request.resource_type in ("image", "media", "font")
            else route.continue_(),
        )

        async def fetch_page(url: str) -> str:
            try:
                response = await page.goto(url, wait_until="domcontentloaded", timeout=20000)
                if response and response.status >= 400:
                    logger.warning(f"[{clean_domain}] HTTP {response.status} on {url}")
                    return ""
                await page.wait_for_timeout(1500)
                return await page.content()
            except PlaywrightTimeoutError:
                logger.warning(f"[{clean_domain}] Timeout loading {url}")
                return ""
            except Exception as exc:
                logger.warning(f"[{clean_domain}] Error loading {url}: {exc}")
                return ""

        homepage_html = await fetch_page(base_url)
        if not homepage_html:
            await browser.close()
            return {
                "domain": clean_domain,
                "pages_crawled": [],
                "markdown": "",
                "emails": [],
                "linkedin_urls": [],
                "error": f"Failed to load homepage for {clean_domain}",
            }

        crawled_pages.append(base_url)
        md, emails, li_urls = clean_html_to_markdown(homepage_html, max_chars=9000)
        combined_sections.append(f"### SOURCE: {base_url}\n{md}")
        all_emails.update(emails)
        all_linkedin.update(li_urls)

        subpages = discover_relevant_subpages(homepage_html, base_url, max_pages=max_subpages)
        for sub_url in subpages:
            sub_html = await fetch_page(sub_url)
            if sub_html:
                crawled_pages.append(sub_url)
                sub_md, sub_emails, sub_li = clean_html_to_markdown(sub_html, max_chars=6000)
                combined_sections.append(f"### SOURCE: {sub_url}\n{sub_md}")
                all_emails.update(sub_emails)
                all_linkedin.update(sub_li)

        await browser.close()

    full_corpus = "\n\n".join(combined_sections)[:22000]

    return {
        "domain": clean_domain,
        "pages_crawled": crawled_pages,
        "markdown": full_corpus,
        "emails": sorted(all_emails),
        "linkedin_urls": sorted(all_linkedin),
        "error": None,
    }