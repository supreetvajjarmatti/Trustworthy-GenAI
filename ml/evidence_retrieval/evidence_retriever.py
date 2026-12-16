
import requests
import re
from html import unescape
import time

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
MAX_ARTICLES = 8
MAX_EXTRACT_CHARS = 8000
SEARCH_RESULTS_PER_QUERY = 5

RELEVANCE_THRESHOLD = 0.35
SUBJECT_BONUS = 0.05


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


def get_claim_subject(claim):

    doc = nlp(claim)

    for chunk in doc.noun_chunks:

        anchors = {
            token.lemma_.lower()
            for token in chunk
            if token.is_alpha and not token.is_stop
        }

        if anchors:
            return anchors

    return set()


def generate_search_queries(claim):

    doc = nlp(claim)

    content_words = []

    for token in doc:

        if (
            token.is_alpha
            and not token.is_stop
            and token.pos_ in {"NOUN", "PROPN", "ADJ"}
        ):

            word = token.text.strip()

            if word.lower() not in content_words:
                content_words.append(word.lower())

    queries = [claim]

    if content_words:

        focused_query = " ".join(content_words)

        if focused_query.lower() not in [
            query.lower() for query in queries
        ]:

            queries.append(focused_query)

    subject = get_claim_subject(claim)

    if subject and content_words:

        subject_query = " ".join(
            sorted(subject)
        )

        if subject_query.lower() not in [
            query.lower() for query in queries
        ]:

            queries.append(subject_query)

    return queries


def search_wikipedia(query):

    params = {
        "action": "query",
        "format": "json",
        "list": "search",
        "srsearch": query,
        "srlimit": SEARCH_RESULTS_PER_QUERY
    }

    response = requests.get(
        BASE_URL,
        params=params,
        headers=HEADERS,
        timeout=20
    )

    response.raise_for_status()

    data = response.json()

    return data.get(
        "query", {}
    ).get("search", [])


def retrieve_article_content(title):
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts",
        "explaintext": True,
        "exchars": MAX_EXTRACT_CHARS,
        "titles": title,
        "maxlag": 5
    }

    for attempt in range(4):
        try:
            response = requests.get(
                BASE_URL,
                params=params,
                headers=HEADERS,
                timeout=30
            )

            if response.status_code in (429, 503):
                retry_after = response.headers.get("Retry-After")

                try:
                    delay = float(retry_after) if retry_after else 5 * (attempt + 1)
                except ValueError:
                    delay = 5 * (attempt + 1)

                print(
                    f"Wikipedia rate limit reached. "
                    f"Retrying in {delay} seconds..."
                )

                if attempt < 3:
                    time.sleep(min(delay, 30))
                    continue

                return ""

            response.raise_for_status()

            data = response.json()
            pages = data.get("query", {}).get("pages", {})

            for page in pages.values():
                return page.get("extract", "")

            return ""

        except requests.exceptions.RequestException as error:
            print(f"Article retrieval error: {error}")

            if attempt < 3:
                time.sleep(5 * (attempt + 1))
            else:
                return ""

    return ""

    content_params = {
        "action": "query",
        "format": "json",
        "prop": "extracts",
        "explaintext": True,
        "exchars": MAX_EXTRACT_CHARS,
        "titles": title
    }

    response = requests.get(
        BASE_URL,
        params=content_params,
        headers=HEADERS,
        timeout=20
    )

    response.raise_for_status()

    content_data = response.json()

    pages = content_data.get(
        "query", {}
    ).get("pages", {})

    page = next(iter(pages.values()), {})

    return clean_html(
        page.get("extract", "")
    )


def retrieve_evidence(claim):

    # Step 1: Generate multiple search queries
    search_queries = generate_search_queries(claim)

    print("\nSearch queries:")

    for query in search_queries:
        print("-", query)

    # Step 2: Search Wikipedia using all queries
    article_titles = []
    seen_titles = set()

    for query in search_queries:

        search_results = search_wikipedia(query)

        for result in search_results:

            title = result["title"]

            if title not in seen_titles:

                seen_titles.add(title)
                article_titles.append(title)

    # Limit article retrieval
    article_titles = article_titles[:MAX_ARTICLES]

    candidates = []

    # Step 3: Retrieve expanded article content
    for title in article_titles:

        page_text = retrieve_article_content(title)

        if not page_text:
            continue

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

    # Step 5: Assess subject matching and relevance
    subject_anchors = get_claim_subject(claim)

    for item, score in zip(
        candidates,
        similarity_scores
    ):

        relevance = float(score)

        evidence_doc = nlp(item["snippet"])

        evidence_terms = {
            token.lemma_.lower()
            for token in evidence_doc
            if token.is_alpha
        }

        subject_match = bool(
            subject_anchors.intersection(evidence_terms)
        )

        item["relevance_score"] = round(
            relevance, 4
        )

        item["subject_match"] = subject_match

        # Subject matching is a ranking preference,
        # not proof that the evidence supports the claim.
        item["ranking_score"] = (
            relevance
            + SUBJECT_BONUS if subject_match
            else relevance
        )

    # Step 6: Filter weakly relevant evidence
    relevant_candidates = [
        item for item in candidates
        if item["relevance_score"] >= RELEVANCE_THRESHOLD
    ]

    if not relevant_candidates:
        return []

    # Step 7: Rank evidence
    ranked_evidence = sorted(
        relevant_candidates,
        key=lambda item: item["ranking_score"],
        reverse=True
    )

    # Step 8: Select top evidence with article diversity
    selected_evidence = []
    article_counts = {}
    seen_sentences = set()

    for item in ranked_evidence:

        title = item["title"]
        sentence_key = item["snippet"].lower()

        if sentence_key in seen_sentences:
            continue

        if article_counts.get(title, 0) >= MAX_PER_ARTICLE:
            continue

        selected_item = item.copy()

        selected_item.pop("ranking_score", None)

        selected_evidence.append(selected_item)

        seen_sentences.add(sentence_key)

        article_counts[title] = (
            article_counts.get(title, 0) + 1
        )

        if len(selected_evidence) >= TOP_SENTENCES:
            break

    return selected_evidence


if __name__ == "__main__":

    sample_claim = "Python is a low-level programming language."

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
            print("Subject Match:", item["subject_match"])

    except requests.exceptions.RequestException as error:

        print("\nEvidence retrieval failed:", error)
