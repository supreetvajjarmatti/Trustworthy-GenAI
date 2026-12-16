
import spacy
from transformers import pipeline

MODEL_NAME = "cross-encoder/nli-deberta-v3-base"

nlp = spacy.load("en_core_web_sm")

classifier = pipeline(
    "text-classification",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME
)

SUPPORT_THRESHOLD = 0.80
CONTRADICTION_THRESHOLD = 0.80
RELEVANCE_THRESHOLD = 0.40


def split_sentences(text):
    doc = nlp(text)
    return [
        sentence.text.strip()
        for sentence in doc.sents
        if sentence.text.strip()
    ]


def extract_claim_components(claim):
    """
    Extract the subject and descriptive property
    using dependency parsing.
    """

    doc = nlp(claim)

    subject_tokens = set()
    property_tokens = set()

    for token in doc:

        if token.dep_ in {"nsubj", "nsubjpass"}:

            subject_tokens.add(token)

            subject_tokens.update(
                child for child in token.children
                if child.dep_ in {"compound", "amod", "nmod"}
            )

            # Include compound words in the subject.
            for child in token.children:
                if child.dep_ == "compound":
                    subject_tokens.update(child.children)

        if token.dep_ in {
            "attr", "acomp", "oprd", "dobj"
        }:

            property_tokens.add(token)

            property_tokens.update(
                child for child in token.children
                if child.dep_ in {
                    "compound", "amod", "nmod"
                }
            )

    subject = {
        token.lemma_.lower()
        for token in subject_tokens
        if token.is_alpha and not token.is_stop
    }

    property_terms = {
        token.lemma_.lower()
        for token in property_tokens
        if token.is_alpha and not token.is_stop
    }

    return {
        "subject": subject,
        "property": property_terms
    }


def check_subject_match(sentence, subject_terms):

    if not subject_terms:
        return False

    doc = nlp(sentence)

    evidence_terms = {
        token.lemma_.lower()
        for token in doc
        if token.is_alpha
    }

    return bool(subject_terms.intersection(evidence_terms))


def check_property_match(sentence, property_terms):

    if not property_terms:
        return False

    doc = nlp(sentence)

    evidence_terms = {
        token.lemma_.lower()
        for token in doc
        if token.is_alpha
    }

    return bool(property_terms.intersection(evidence_terms))


def verify_claim(claim, evidence):

    sentence_results = []

    components = extract_claim_components(claim)

    subject_terms = components["subject"]
    property_terms = components["property"]

    for item in evidence:

        sentences = split_sentences(item["snippet"])

        for sentence in sentences:

            predictions = classifier(
                {
                    "text": sentence,
                    "text_pair": claim
                },
                top_k=None
            )

            scores = {
                result["label"].lower(): result["score"]
                for result in predictions
            }

            relevance_score = float(
                item.get("relevance_score", 1.0)
            )

            subject_match = check_subject_match(
                sentence, subject_terms
            )

            property_match = check_property_match(
                sentence, property_terms
            )

            # Preliminary lexical alignment safeguard.
            # Both subject and property must appear.
            alignment_match = (
                subject_match and property_match
            )

            conflict_eligible = (
                alignment_match
                and relevance_score >= RELEVANCE_THRESHOLD
            )

            sentence_results.append({

                "sentence": sentence,

                "source": item.get("source", "Unknown"),

                "title": item.get("title", "Unknown"),

                "relevance_score": round(
                    relevance_score, 4
                ),

                "subject_match": subject_match,

                "property_match": property_match,

                "alignment_match": alignment_match,

                "conflict_eligible": conflict_eligible,

                "scores": {
                    "entailment": round(
                        scores.get("entailment", 0), 4
                    ),
                    "contradiction": round(
                        scores.get("contradiction", 0), 4
                    ),
                    "neutral": round(
                        scores.get("neutral", 0), 4
                    )
                }

            })

    if not sentence_results:

        return {
            "claim": claim,
            "decision": "Abstained",
            "reason": "No evidence sentences available.",
            "support_score": 0.0,
            "contradiction_score": 0.0,
            "best_supporting_sentence": None,
            "best_contradicting_sentence": None,
            "evidence": []
        }

    relevant_evidence = [
        item for item in sentence_results
        if item["relevance_score"] >= RELEVANCE_THRESHOLD
    ]

    if not relevant_evidence:

        return {
            "claim": claim,
            "decision": "Abstained",
            "reason": "Retrieved evidence has insufficient semantic relevance.",
            "support_score": 0.0,
            "contradiction_score": 0.0,
            "best_supporting_sentence": None,
            "best_contradicting_sentence": None,
            "evidence": sentence_results
        }

    # Support and contradiction must be assessed
    # using evidence that matches the claim components.
    aligned_evidence = [
        item for item in relevant_evidence
        if item["alignment_match"]
    ]

    if not aligned_evidence:

        return {
            "claim": claim,
            "decision": "Abstained",
            "reason": (
                "No sufficiently relevant evidence was found "
                "that matches both the claim subject and property."
            ),
            "support_score": 0.0,
            "contradiction_score": 0.0,
            "best_supporting_sentence": None,
            "best_contradicting_sentence": None,
            "evidence": sentence_results
        }

    # Identify strongest supporting evidence.
    best_support = max(
        aligned_evidence,
        key=lambda x: x["scores"]["entailment"]
    )

    support_score = best_support["scores"]["entailment"]

    # Identify strongest contradictory evidence.
    best_contradiction = max(
        aligned_evidence,
        key=lambda x: x["scores"]["contradiction"]
    )

    contradiction_score = (
        best_contradiction["scores"]["contradiction"]
    )

    # Make a conservative decision.
    if (
        support_score >= SUPPORT_THRESHOLD
        and contradiction_score >= CONTRADICTION_THRESHOLD
    ):

        decision = "Abstained"
        reason = (
            "Strong supporting and contradictory scores were "
            "identified. Further evidence assessment is required."
        )

    elif support_score >= SUPPORT_THRESHOLD:

        decision = "Supported"
        reason = (
            "Strong supporting evidence matching the claim "
            "subject and property was identified."
        )

    elif contradiction_score >= CONTRADICTION_THRESHOLD:

        decision = "Flagged"
        reason = (
            "Strong contradictory evidence matching the claim "
            "subject and property was identified."
        )

    else:

        decision = "Abstained"
        reason = (
            "Evidence is inconclusive or insufficient "
            "for a reliable decision."
        )

    return {

        "claim": claim,

        "decision": decision,

        "reason": reason,

        "support_score": round(support_score, 4),

        "contradiction_score": round(
            contradiction_score, 4
        ),

        "best_supporting_sentence": (
            best_support["sentence"]
        ),

        "best_contradicting_sentence": (
            best_contradiction["sentence"]
        ),

        "evidence": sentence_results

    }
