
import requests
import re
from html import unescape


def clean_html(text):
    """Remove HTML tags and decode HTML entities."""

    if not text:
        return ""

    text = re.sub(r"<[^>]+>", "", text)
    text = unescape(text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def retrieve_evidence(claim):
    url = "https://en.wikipedia.org/w/api.php"

    headers = {
        "User-Agent": "TrustworthyGenAI/1.0 (Academic Research Project)"
    }

    params = {
        "action": "query",
        "format": "json",
        "list": "search",
        "srsearch": claim,
        "srlimit": 3
    }

    response = requests.get(
        url,
        params=params,
        headers=headers,
        timeout=20
    )
    response.raise_for_status()

    data = response.json()
    results = data.get("query", {}).get("search", [])

    evidence = []

    for result in results:
        evidence.append({
            "title": result["title"],
            "snippet": clean_html(result["snippet"]),
            "source": "Wikipedia"
        })

    return evidence


if __name__ == "__main__":

    sample_claim = "The Earth revolves around the Sun."

    try:
        results = retrieve_evidence(sample_claim)

        print("Retrieved Evidence:")

        for index, item in enumerate(results, start=1):
            print(f"\n{index}. {item['title']}")
            print("Evidence:", item["snippet"])
            print("Source:", item["source"])

    except requests.exceptions.RequestException as error:
        print("Evidence retrieval failed:", error)
