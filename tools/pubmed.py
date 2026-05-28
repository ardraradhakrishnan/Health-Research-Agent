"""
PubMed Tool — NCBI E-utilities (free, no API key required)
Searches for peer-reviewed clinical studies and fetches abstracts.
"""

import httpx
import asyncio
from xml.etree import ElementTree as ET

NCBI_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# Optional: add your email for NCBI's records (polite practice, not required)
NCBI_EMAIL = "your-email@example.com"


async def _get_with_retry(client: httpx.AsyncClient, url: str, params: dict, max_retries: int = 4) -> httpx.Response:
    """Make HTTP GET requests with exponential backoff on rate limits (429)."""
    backoff = 1.0
    for attempt in range(max_retries):
        try:
            resp = await client.get(url, params=params)
            if resp.status_code == 429:
                print(f"⚠️ NCBI PubMed Rate Limit (429). Retrying in {backoff}s... (Attempt {attempt+1}/{max_retries})")
                await asyncio.sleep(backoff)
                backoff *= 2.0
                continue
            resp.raise_for_status()
            return resp
        except (httpx.HTTPStatusError, httpx.RequestError) as e:
            # If HTTPStatusError is raised, check if it was a 429
            if hasattr(e, 'response') and e.response is not None and e.response.status_code == 429:
                print(f"⚠️ NCBI PubMed Rate Limit (429). Retrying in {backoff}s... (Attempt {attempt+1}/{max_retries})")
                await asyncio.sleep(backoff)
                backoff *= 2.0
                continue
            if attempt == max_retries - 1:
                raise e
            print(f"⚠️ NCBI PubMed request failed: {e}. Retrying in {backoff}s... (Attempt {attempt+1}/{max_retries})")
            await asyncio.sleep(backoff)
            backoff *= 2.0
    raise httpx.HTTPError("Max retries exceeded for PubMed request.")


async def search_pubmed(query: str, max_results: int = 8) -> list[dict]:
    """
    Search PubMed for articles matching the query.
    Returns a list of article summaries with PMIDs.
    """
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance",
        "datetype": "pdat",
        "reldate": 1825,  # Last 5 years
        "tool": "health-research-agent",
        "email": NCBI_EMAIL,
    }

    async with httpx.AsyncClient(timeout=30) as client:
        # Step 1: Search for PMIDs
        search_resp = await _get_with_retry(client, f"{NCBI_BASE}/esearch.fcgi", params=params)
        search_data = search_resp.json()

        pmids = search_data.get("esearchresult", {}).get("idlist", [])
        if not pmids:
            return []

        # Step 2: Fetch summaries for found PMIDs
        summary_params = {
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "json",
            "tool": "health-research-agent",
            "email": NCBI_EMAIL,
        }
        summary_resp = await _get_with_retry(client, f"{NCBI_BASE}/esummary.fcgi", params=summary_params)
        summary_data = summary_resp.json()

    articles = []
    result = summary_data.get("result", {})

    for pmid in pmids:
        article = result.get(pmid, {})
        if not article:
            continue

        # Extract publication types to determine evidence level
        pub_types = [p.get("value", "") for p in article.get("pubtype", [])]
        evidence_level = _classify_evidence(pub_types)

        articles.append({
            "pmid": pmid,
            "title": article.get("title", "Unknown title"),
            "authors": _format_authors(article.get("authors", [])),
            "journal": article.get("fulljournalname", article.get("source", "")),
            "year": article.get("pubdate", "")[:4],
            "pub_types": pub_types,
            "evidence_level": evidence_level,
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })

    return articles


async def fetch_abstract(pmid: str) -> dict:
    """
    Fetch the full abstract of a PubMed article.
    Returns title, abstract text, and metadata.
    """
    params = {
        "db": "pubmed",
        "id": pmid,
        "retmode": "xml",
        "rettype": "abstract",
        "tool": "health-research-agent",
        "email": NCBI_EMAIL,
    }

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await _get_with_retry(client, f"{NCBI_BASE}/efetch.fcgi", params=params)
        xml_content = resp.text

    return _parse_abstract_xml(xml_content, pmid)


def _parse_abstract_xml(xml_content: str, pmid: str) -> dict:
    """Parse PubMed XML response and extract abstract text."""
    try:
        root = ET.fromstring(xml_content)
        article = root.find(".//PubmedArticle")
        if not article:
            return {"pmid": pmid, "abstract": "Abstract not available", "title": ""}

        # Title
        title_el = article.find(".//ArticleTitle")
        title = title_el.text if title_el is not None else ""

        # Abstract (may have multiple sections)
        abstract_texts = []
        for ab in article.findall(".//AbstractText"):
            label = ab.get("Label", "")
            text = ab.text or ""
            if label:
                abstract_texts.append(f"{label}: {text}")
            else:
                abstract_texts.append(text)

        abstract = " ".join(abstract_texts) or "No abstract available."

        # MeSH terms (useful for understanding what the paper covers)
        mesh_terms = [
            m.find("DescriptorName").text
            for m in article.findall(".//MeshHeading")
            if m.find("DescriptorName") is not None
        ]

        return {
            "pmid": pmid,
            "title": title,
            "abstract": abstract[:3000],  # Cap at 3000 chars to save tokens
            "mesh_terms": mesh_terms[:10],
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        }

    except ET.ParseError:
        return {"pmid": pmid, "abstract": "Failed to parse abstract", "title": ""}


def _classify_evidence(pub_types: list[str]) -> str:
    """
    Classify evidence level based on publication type.
    Follows standard evidence-based medicine hierarchy.
    """
    pub_types_lower = [p.lower() for p in pub_types]

    if any(t in pub_types_lower for t in ["meta-analysis", "systematic review"]):
        return "strong"
    elif any(t in pub_types_lower for t in ["randomized controlled trial", "clinical trial"]):
        return "strong"
    elif any(t in pub_types_lower for t in ["cohort study", "controlled study", "comparative study"]):
        return "moderate"
    elif any(t in pub_types_lower for t in ["case reports", "case series"]):
        return "emerging"
    else:
        return "moderate"  # Default for review articles, observational studies


def _format_authors(authors: list[dict]) -> str:
    """Format author list, showing first 3 authors then et al."""
    names = [a.get("name", "") for a in authors if a.get("authtype") == "Author"]
    if not names:
        return "Unknown authors"
    if len(names) <= 3:
        return ", ".join(names)
    return f"{', '.join(names[:3])} et al."


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    async def test():
        print("Searching PubMed for 'chronic lower back pain'...")
        results = await search_pubmed("chronic lower back pain treatment", max_results=3)
        for r in results:
            print(f"\n{r['evidence_level'].upper()} | {r['year']} | {r['title'][:80]}...")
            print(f"  {r['url']}")

        if results:
            print(f"\nFetching abstract for {results[0]['pmid']}...")
            abstract = await fetch_abstract(results[0]["pmid"])
            print(f"Abstract (first 300 chars): {abstract['abstract'][:300]}...")

    asyncio.run(test())
