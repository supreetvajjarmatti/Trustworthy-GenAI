
import requests
import re
import time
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
MAX_ARTICLES = 8
MAX_EXTRACT_CHARS = 8000
SEARCH_RESULTS_PER_QUERY = 5

RELEVANCE_THRESHOLD = 0.35
SUBJECT_BONUS = 0.05
COMPARISON_BONUS = 0.15


# Comparative expressions
COMPARATIVE_MARKERS = [
    "better than",
    "worse than",
    "faster than",
    "slower than",
    "more efficient than",
    "less efficient than",
    "more reliable than",
    "less reliable than",
    "more accurate than",
    "less accurate than",
    "cheaper than",
    "more expensive than"
]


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



def detect_comparison(claim):

    claim_lower = claim.lower()

    marker_found = None
    marker_position = None

    for marker in COMPARATIVE_MARKERS:

        match = re.search(
            r"\b" + re.escape(marker) + r"\b",
            claim_lower
        )

        if match:
            marker_found = marker
            marker_position = match
            break

    if not marker_found:
        return {
            "is_comparison": False,
            "marker": None,
            "entities": []
        }

    # Extract the text before and after the comparison.
    left_text = claim[:marker_position.start()].strip()
    right_text = claim[marker_position.end():].strip()

    # Remove auxiliary/copula verbs from the left side.
    auxiliary_words = {
        "is", "are", "was", "were",
        "be", "been", "being"
    }

    left_tokens = left_text.split()

    while (
        left_tokens
        and left_tokens[-1].lower() in auxiliary_words
    ):
        left_tokens.pop()

    left_entity = " ".join(left_tokens).strip(" ,.")

    right_entity = right_text.strip(" ,.!?")

    entities = []

    if left_entity:
        entities.append(left_entity)

    if right_entity:
        entities.append(right_entity)

    return {
        "is_comparison": True,
        "marker": marker_found,
        "entities": entities
    }


    claim_lower = claim.lower()

    marker_found = None

    for marker in COMPARATIVE_MARKERS:

        if marker in claim_lower:
            marker_found = marker
            break

    if not marker_found:
        return {
            "is_comparison": False,
            "marker": None,
            "entities": []
        }

    doc = nlp(claim)

    entities = []

    # Extract noun phrases representing both sides
    # of the comparison.
    for chunk in doc.noun_chunks:

        chunk_text = chunk.text.strip()

        if not chunk_text:
            continue

        # Avoid extracting the comparison expression itself.
        if any(
            word in chunk_text.lower()
            for word in marker_found.split()
        ):
            continue

        if chunk.root.pos_ in {"NOUN", "PROPN"}:

            if chunk_text.lower() not in [
                item.lower() for item in entities
            ]:
                entities.append(chunk_text)

    return {
        "is_comparison": True,
        "marker": marker_found,
        "entities": entities
    }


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

    comparison = detect_comparison(claim)

    queries = [claim]

    if comparison["is_comparison"]:

        entities = comparison["entities"]

        if len(entities) >= 2:

            first_entity = entities[0]
            second_entity = entities[1]

            comparison_queries = [
                f"{first_entity} programming language vs "
                f"{second_entity} programming language",

                f"{first_entity} vs {second_entity}",

                f"comparison between {first_entity} "
                f"and {second_entity} programming languages"
            ]

            queries.extend(comparison_queries)

        return list(dict.fromkeys(queries))

    content_words = []

    for token in doc:

        if (
            token.is_alpha
            and not token.is_stop
            and token.pos_ in {"NOUN", "PROPN", "ADJ"}
        ):

            word = token.text.strip().lower()

            if word not in content_words:
                content_words.append(word)

    if content_words:

        focused_query = " ".join(content_words)

        if focused_query.lower() not in [
            query.lower() for query in queries
        ]:
            queries.append(focused_query)

    subject = get_claim_subject(claim)

    if subject and content_words:

        subject_query = " ".join(sorted(subject))

        if subject_query.lower() not in [
            query.lower() for query in queries
        ]:
            queries.append(subject_query)

    return queries


    doc = nlp(claim)

    comparison = detect_comparison(claim)

    queries = [claim]

    # Special query generation for comparisons.
    if comparison["is_comparison"]:

        entities = comparison["entities"]

        if len(entities) >= 2:

            first_entity = entities[0]
            second_entity = entities[1]

            comparison_queries = [
                f"{first_entity} vs {second_entity}",
                f"{first_entity} {second_entity} comparison",
                f"comparison between {first_entity} and {second_entity}"
            ]

            queries.extend(comparison_queries)

        # Do not generate ordinary single-subject
        # queries for comparative claims.
        return list(dict.fromkeys(queries))

    # Normal claim query generation.
    content_words = []

    for token in doc:

        if (
            token.is_alpha
            and not token.is_stop
            and token.pos_ in {"NOUN", "PROPN", "ADJ"}
        ):

            word = token.text.strip().lower()

            if word not in content_words:
                content_words.append(word)

    if content_words:

        focused_query = " ".join(content_words)

        if focused_query.lower() not in [
            query.lower() for query in queries
        ]:
            queries.append(focused_query)

    subject = get_claim_subject(claim)

    if subject and content_words:

        subject_query = " ".join(sorted(subject))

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

                retry_after = response.headers.get(
                    "Retry-After"
                )

                try:
                    delay = (
                        float(retry_after)
                        if retry_after
                        else 5 * (attempt + 1)
                    )
                except ValueError:
                    delay = 5 * (attempt + 1)

                print(
                    "Wikipedia rate limit reached. "
                    f"Retrying in {delay} seconds..."
                )

                if attempt < 3:
                    time.sleep(min(delay, 30))
                    continue

                return ""

            response.raise_for_status()

            data = response.json()

            pages = data.get(
                "query", {}
            ).get("pages", {})

            for page in pages.values():
                return clean_html(
                    page.get("extract", "")
                )

            return ""

        except requests.exceptions.RequestException as error:

            print(
                f"Article retrieval error: {error}"
            )

            if attempt < 3:
                time.sleep(5 * (attempt + 1))
            else:
                return ""

    return ""


def retrieve_evidence(claim):

    # Step 1: Detect comparison structure.
    comparison = detect_comparison(claim)

    # Step 2: Generate search queries.
    search_queries = generate_search_queries(claim)

    print("\nComparison Analysis")
    print("-------------------")
    print("Is Comparison:", comparison["is_comparison"])
    print("Comparison Type:", comparison["marker"])
    print("Comparison Entities:", comparison["entities"])

    print("\nSearch queries:")

    for query in search_queries:
        print("-", query)

    # Step 3: Search Wikipedia.
    article_titles = []
    seen_titles = set()

    for query in search_queries:

        search_results = search_wikipedia(query)

        for result in search_results:

            title = result["title"]

            if title not in seen_titles:

                seen_titles.add(title)
                article_titles.append(title)

    article_titles = article_titles[:MAX_ARTICLES]

    print("\nRetrieved article titles:")

    for title in article_titles:
        print("-", title)

    candidates = []

    # Step 4: Retrieve article content.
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

    # Step 5: Calculate semantic similarity.
    claim_embedding = embedding_model.encode(
        claim,
        convert_to_tensor=True
    )

    sentence_texts = [
        item["snippet"]
        for item in candidates
    ]

    sentence_embeddings = embedding_model.encode(
        sentence_texts,
        convert_to_tensor=True
    )

    similarity_scores = util.cos_sim(
        claim_embedding,
        sentence_embeddings
    )[0]

    # Step 6: Assess subject and comparison matching.
    
    # Step 6: Assess subject and comparison matching.
    subject_anchors = get_claim_subject(claim)
    comparison_entities = comparison["entities"]

    for item, score in zip(candidates, similarity_scores):

        relevance = float(score)

        # Include the article title as context.
        # This helps distinguish programming-language
        # references from unrelated meanings of Java/Python.
        context_text = (
            item["title"] + " " + item["snippet"]
        )

        context_lower = context_text.lower()
        evidence_doc = nlp(context_text)

        evidence_terms = {
            token.lemma_.lower()
            for token in evidence_doc
            if token.is_alpha
        }

        subject_match = bool(
            subject_anchors.intersection(evidence_terms)
        )

        # Require programming-language context.
        language_context_terms = [
            "programming language",
            "programming languages",
            "programming",
            "compiler",
            "runtime environment",
            "programming syntax"
        ]

        language_context = any(
            term in context_lower
            for term in language_context_terms
        )

        matched_entities = []

        if (
            comparison["is_comparison"]
            and language_context
        ):

            for entity in comparison_entities:

                entity_doc = nlp(entity)

                entity_terms = {
                    token.lemma_.lower()
                    for token in entity_doc
                    if token.is_alpha and not token.is_stop
                }

                if (
                    entity_terms
                    and entity_terms.issubset(evidence_terms)
                ):
                    matched_entities.append(entity)

        # True only when one evidence item mentions
        # both entities in programming-language context.
        comparison_match = (
            comparison["is_comparison"]
            and len(matched_entities) >= 2
        )

        ranking_score = relevance

        if subject_match:
            ranking_score += SUBJECT_BONUS

        if language_context:
            ranking_score += 0.10

        if comparison_match:
            ranking_score += COMPARISON_BONUS

        item["relevance_score"] = round(relevance, 4)
        item["subject_match"] = subject_match
        item["language_context"] = language_context
        item["comparison_match"] = comparison_match
        item["matched_entities"] = matched_entities
        item["ranking_score"] = ranking_score


    # Step 7: Filter weakly relevant evidence.
    relevant_candidates = [
        item for item in candidates
        if item["relevance_score"] >= RELEVANCE_THRESHOLD
    ]

    if not relevant_candidates:
        return []

    # Step 8: Rank evidence.
    ranked_evidence = sorted(
        relevant_candidates,
        key=lambda item: item["ranking_score"],
        reverse=True
    )

    # Step 9: Select top evidence.
    
    # Step 9: Select top evidence.
    selected_evidence = []
    article_counts = {}
    seen_sentences = set()

    entity_counts = {
        entity: 0 for entity in comparison_entities
    }

    def add_evidence(item):

        title = item["title"]
        sentence_key = item["snippet"].lower()

        if sentence_key in seen_sentences:
            return False

        if article_counts.get(title, 0) >= MAX_PER_ARTICLE:
            return False

        selected_item = item.copy()
        selected_item.pop("ranking_score", None)

        selected_evidence.append(selected_item)
        seen_sentences.add(sentence_key)

        article_counts[title] = (
            article_counts.get(title, 0) + 1
        )

        for entity in item.get("matched_entities", []):
            if entity in entity_counts:
                entity_counts[entity] += 1

        return True

    if comparison["is_comparison"]:

        # First try to select evidence for both entities.
        for entity in comparison_entities:

            for item in ranked_evidence:

                if entity_counts[entity] >= 2:
                    break

                if entity not in item.get(
                    "matched_entities", []
                ):
                    continue

                add_evidence(item)

        # Fill remaining positions with other relevant evidence.
        for item in ranked_evidence:

            if len(selected_evidence) >= TOP_SENTENCES:
                break

            add_evidence(item)

    else:

        # Original selection behaviour for normal claims.
        for item in ranked_evidence:

            if len(selected_evidence) >= TOP_SENTENCES:
                break

            add_evidence(item)

    return selected_evidence



if __name__ == "__main__":

    sample_claim = "Java is better than Python."

    try:

        results = retrieve_evidence(sample_claim)

        print("\nRANKED EVIDENCE")
        print("=" * 60)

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
            print("Comparison Match:", item["comparison_match"])
            print("Matched Entities:", item["matched_entities"])

    except requests.exceptions.RequestException as error:

        print(
            "\nEvidence retrieval failed:",
            error
        )
