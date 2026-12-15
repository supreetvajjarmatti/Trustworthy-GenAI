
import requests
import re
from html import unescape

import spacy
from sentence_transformers import SentenceTransformer, util


# Wikipedia API
BASE_URL = "https://en.wikipedia.org/w/api.php"

HEADERS = {
    "User-Agent": "TrustworthyGenAI/1.0 (Academic Research Project)"
}


# Load NLP models
nlp = spacy.load("en_core_web_sm")

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# Retrieval settings
TOP_SENTENCES = 5
MAX_PER_ARTICLE = 2


def clean_html(text):

    if not text:
        return ""

    text = re.sub(r"<[^>]+>", "", text)
    text = unescape(text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def split_sentences(text):

    doc = nlp(text)

    return [
        sentence.text.strip()
        for sentence in doc.sents
        if sentence.text.strip()
    ]


def retrieve_evidence(claim):

    # Step 1: Search Wikipedia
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

    search_results = data.get(
        "query", {}
    ).get("search", [])

    candidates = []

    # Step 2: Retrieve article introductions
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

        pages = content_data.get(
            "query", {}
        ).get("pages", {})

        page = next(iter(pages.values()), {})

        page_text = clean_html(
            page.get("extract", "")
        )

        if not page_text:
            continue

        # Step 3: Split article text into sentences
        sentences = split_sentences(page_text)

        for sentence in sentences:

            candidates.append({
                "title": title,
                "snippet": sentence,
                "source": "Wikipedia"
            })

    if not candidates:
        return []

    # Step 4: Calculate semantic similarity
    claim_embedding = embedding_model.encode(
        claim,
        convert_to_tensor=True
    )

    sentence_texts = [
        item["snippet"] for item in candidates
    ]

    sentence_embeddings = embedding_model.encode(
        sentence_texts,
        convert_to_tensor=True
    )

    similarity_scores = util.cos_sim(
        claim_embedding,
        sentence_embeddings
    )[0]

    # Step 5: Attach relevance scores
    for item, score in zip(
        candidates,
        similarity_scores
    ):

        item["relevance_score"] = round(
            float(score),
            4
        )

    # Step 6: Rank evidence by semantic relevance
    ranked_evidence = sorted(
        candidates,
        key=lambda item: item["relevance_score"],
        reverse=True
    )

    # Step 7: Limit repeated sentences from the same article
    selected_evidence = []
    article_counts = {}

    for item in ranked_evidence:

        title = item["title"]

        if article_counts.get(title, 0) >= MAX_PER_ARTICLE:
            continue

        selected_evidence.append(item)

        article_counts[title] = (
            article_counts.get(title, 0) + 1
        )

        if len(selected_evidence) >= TOP_SENTENCES:
            break

    # Step 8: Return selected evidence
    return selected_evidence


if __name__ == "__main__":

    sample_claim = "The Earth revolves around the Sun."

    try:

        results = retrieve_evidence(sample_claim)

        print("\nRANKED EVIDENCE")

        for index, item in enumerate(
            results,
            start=1
        ):

            print(f"\nEvidence {index}")
            print("Title:", item["title"])
            print("Sentence:", item["snippet"])
            print("Source:", item["source"])
            print("Relevance:", item["relevance_score"])

    except requests.exceptions.RequestException as error:

        print("\nEvidence retrieval failed:", error)
