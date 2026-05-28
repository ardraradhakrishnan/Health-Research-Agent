"""
Web Guidelines Tool
Searches trusted health organisations for clinical guidelines and patient info.

In production: replace the mock results with a real web search API call
(Tavily, Brave Search, or SerpAPI all work well for this use case).
"""

import httpx
import asyncio
import json

# ── Trusted health sources to prioritise ──────────────────────────────────────

TRUSTED_SOURCES = [
    "site:mayoclinic.org",
    "site:nhs.uk",
    "site:cdc.gov",
    "site:who.int",
    "site:nih.gov",
    "site:webmd.com",
    "site:healthline.com",
    "site:medlineplus.gov",
]


async def search_web_guidelines(query: str) -> list[dict]:
    """
    Search for clinical guidelines and patient information.

    Production: plug in Tavily or Brave Search API here.
    The function signature and return format stay the same.
    """

    # ── Option A: Tavily API (recommended — health-aware search) ──────────────
    # Uncomment and add your TAVILY_API_KEY to .env to enable
    #
    # import os
    # api_key = os.getenv("TAVILY_API_KEY")
    # if api_key:
    #     return await _search_tavily(query, api_key)

    # ── Option B: Brave Search API ─────────────────────────────────────────────
    # import os
    # api_key = os.getenv("BRAVE_API_KEY")
    # if api_key:
    #     return await _search_brave(query, api_key)

    # ── Option C: Mock results (default for quick start) ──────────────────────
    return _mock_guidelines(query)


async def _search_tavily(query: str, api_key: str) -> list[dict]:
    """Real Tavily search implementation."""
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.tavily.com/search",
            json={
                "api_key": api_key,
                "query": f"{query} clinical guidelines treatment",
                "search_depth": "advanced",
                "include_domains": [
                    "mayoclinic.org", "nhs.uk", "cdc.gov",
                    "who.int", "nih.gov", "healthline.com",
                    "medlineplus.gov", "uptodate.com"
                ],
                "max_results": 6,
            }
        )
        resp.raise_for_status()
        data = resp.json()

    results = []
    for r in data.get("results", []):
        results.append({
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "snippet": r.get("content", "")[:500],
            "source": _extract_domain(r.get("url", "")),
            "trust_level": _assess_trust(r.get("url", "")),
        })
    return results


async def _search_brave(query: str, api_key: str) -> list[dict]:
    """Brave Search API implementation."""
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(
            "https://api.search.brave.com/res/v1/web/search",
            headers={"Accept": "application/json", "X-Subscription-Token": api_key},
            params={
                "q": f"{query} treatment guidelines",
                "count": 6,
                "freshness": "py"  # Past year
            }
        )
        resp.raise_for_status()
        data = resp.json()

    results = []
    for r in data.get("web", {}).get("results", []):
        results.append({
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "snippet": r.get("description", "")[:500],
            "source": _extract_domain(r.get("url", "")),
            "trust_level": _assess_trust(r.get("url", "")),
        })
    return results


def _mock_guidelines(query: str) -> list[dict]:
    """
    Mock results for development/testing without a search API key.
    Replace with real API call in production.
    """
    condition = query.split()[0].lower() if query else "condition"
    return [
        {
            "title": f"{query.title()} — Overview and Treatment Options",
            "url": f"https://www.mayoclinic.org/diseases-conditions/{condition}",
            "snippet": (
                "Comprehensive overview of causes, symptoms, diagnosis and treatment. "
                "Treatment options may include medication, physical therapy, and lifestyle changes. "
                "Consult your healthcare provider for personalised advice."
            ),
            "source": "Mayo Clinic",
            "trust_level": "high",
        },
        {
            "title": f"{query.title()} — NHS Patient Information",
            "url": f"https://www.nhs.uk/conditions/{condition.replace(' ', '-')}/",
            "snippet": (
                "NHS guidance on symptoms, diagnosis, and treatment. "
                "Self-care tips and when to seek medical advice included."
            ),
            "source": "NHS",
            "trust_level": "high",
        },
        {
            "title": f"MedlinePlus: {query.title()}",
            "url": f"https://medlineplus.gov/ency/article/{condition}.htm",
            "snippet": (
                "Evidence-based information from the National Library of Medicine. "
                "Includes overview, causes, symptoms, tests, and treatment sections."
            ),
            "source": "NIH MedlinePlus",
            "trust_level": "high",
        },
    ]


def _extract_domain(url: str) -> str:
    """Extract clean domain name from URL."""
    try:
        from urllib.parse import urlparse
        domain = urlparse(url).netloc
        return domain.replace("www.", "")
    except Exception:
        return url


def _assess_trust(url: str) -> str:
    """Rate the trustworthiness of a source URL."""
    high_trust = ["nih.gov", "cdc.gov", "who.int", "nhs.uk",
                  "mayoclinic.org", "medlineplus.gov", "uptodate.com"]
    medium_trust = ["healthline.com", "webmd.com", "medscape.com",
                    "hopkinsmedicine.org", "clevelandclinic.org"]

    url_lower = url.lower()
    if any(domain in url_lower for domain in high_trust):
        return "high"
    elif any(domain in url_lower for domain in medium_trust):
        return "medium"
    else:
        return "low"


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    async def test():
        results = await search_web_guidelines("chronic lower back pain")
        for r in results:
            print(f"\n[{r['trust_level'].upper()}] {r['source']}")
            print(f"  {r['title']}")
            print(f"  {r['url']}")

    asyncio.run(test())
