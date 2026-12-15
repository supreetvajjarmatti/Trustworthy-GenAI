
import requests
import re
from html import unescape

BASE_URL = "https://en.wikipedia.org/w/api.php"

HEADERS = {
    "User-Agent": "TrustworthyGenAI/1.0 (Academic Research Project)"
}


def clean_html(text):
    """Clean HTML and unnecessary whitespace."""

    if not text:
        return ""

    text = re.sub(r"<[^>]+>", "", text)
    text = unescape(text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def retrieve_evidence(claim):

    params = {
        "action": "query",
        "format": "json",
        "list": "search",
        "srsearch": claim,
        "srlimit": 3
    }

    response = requests.get(
        BASE_URL,
        params=params,
        headers=HEADERS,
        timeout=20
    )

    response.raise_for_status()

    data = response.json()

    search_results = data.get("query", {}).get("search", [])

    evidence = []

    for result in search_results:

        title = result["title"]

        content_params = {
            "action": "query",
            "format": "json",
            "prop": "extracts",
            "exintro": True,
            "explaintext": True,
            "exchars": 1500,
            "titles": title
        }

        content_response = requests.get(
            BASE_URL,
            params=content_params,
            headers=HEADERS,
            timeout=20
        )

        content_response.raise_for_status()

        content_data = content_response.json()

        pages = content_data.get("query", {}).get("pages", {})

        page = next(iter(pages.values()), {})

        page_text = clean_html(page.get("extract", ""))

        if page_text:

            evidence.append({
                "title": title,
                "snippet": page_text,
                "source": "Wikipedia"
            })

    return evidence


if __name__ == "__main__":

    sample_claim = "The Earth revolves around the Sun."

    try:

        results = retrieve_evidence(sample_claim)

        print("\nRETRIEVED EVIDENCE")

        for index, item in enumerate(results, start=1):

            print(f"\nEvidence {index}")
            print("Title:", item["title"])
            print("Evidence:", item["snippet"])
            print("Source:", item["source"])

    except requests.exceptions.RequestException as error:

        print("Evidence retrieval failed:", error)
