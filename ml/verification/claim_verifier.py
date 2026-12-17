
import re

import spacy
from transformers import pipeline


# ---------------------------------------------------------
# MODEL CONFIGURATION
# ---------------------------------------------------------

MODEL_NAME = "cross-encoder/nli-deberta-v3-base"

nlp = spacy.load("en_core_web_sm")

classifier = pipeline(
    "text-classification",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME
)


# ---------------------------------------------------------
# VERIFICATION THRESHOLDS
# ---------------------------------------------------------

SUPPORT_THRESHOLD = 0.80
CONTRADICTION_THRESHOLD = 0.80
RELEVANCE_THRESHOLD = 0.40


# ---------------------------------------------------------
# COMPARATIVE CLAIM DETECTION
# ---------------------------------------------------------

COMPARATIVE_MARKERS = (
    "more efficient than",
    "less efficient than",
    "more reliable than",
    "less reliable than",
    "more accurate than",
    "less accurate than",
    "more expensive than",
    "less expensive than",
    "faster than",
    "slower than",
    "better than",
    "worse than"
)

LINKING_WORDS = {
    "is", "are", "was", "were",
    "be", "been", "being"
}


def detect_comparative_claim(claim):
    """
    Detect comparative statements and identify
    the two entities being compared.

    Example:
        Java is better than Python.

    Returns:
        is_comparison
        comparison_type
        entities
    """

    claim_lower = claim.lower()

    for marker in COMPARATIVE_MARKERS:

        pattern = r"\b" + re.escape(marker) + r"\b"

        match = re.search(pattern, claim_lower)

        if not match:
            continue

        left_part = claim[:match.start()].strip()
        right_part = claim[match.end():].strip()

        # Remove linking verbs from the left side.
        left_tokens = left_part.split()

        while (
            left_tokens
            and left_tokens[-1].lower().strip(".,!?")
            in LINKING_WORDS
        ):
            left_tokens.pop()

        left_entity = " ".join(left_tokens).strip(
            " .,!?;:"
        )

        right_entity = right_part.strip(
            " .,!?;:"
        )

        entities = [
            entity
            for entity in [left_entity, right_entity]
            if entity
        ]

        return {
            "is_comparison": True,
            "comparison_type": marker,
            "entities": entities
        }

    return {
        "is_comparison": False,
        "comparison_type": None,
        "entities": []
    }


# ---------------------------------------------------------
# SENTENCE SPLITTING
# ---------------------------------------------------------

def split_sentences(text):

    doc = nlp(text)

    return [
        sentence.text.strip()
        for sentence in doc.sents
        if sentence.text.strip()
    ]


# ---------------------------------------------------------
# CLAIM COMPONENT EXTRACTION
# ---------------------------------------------------------

def extract_claim_components(claim):
    """
    Extract subject and property terms from a factual claim.

    Also identifies comparative claims separately so that
    ordinary subject-property matching is not incorrectly
    applied to comparisons.
    """

    comparison = detect_comparative_claim(claim)

    if comparison["is_comparison"]:

        return {
            "subject": set(),
            "property": set(),
            "property_phrase": [],
            "is_comparison": True,
            "comparison_type": comparison["comparison_type"],
            "comparison_entities": comparison["entities"]
        }

    doc = nlp(claim)

    subject_tokens = set()
    property_tokens = set()
    property_phrase = []

    nsubj_token = next(
        (
            token
            for token in doc
            if token.dep_ in {"nsubj", "nsubjpass"}
        ),
        None
    )

    attr_token = next(
        (
            token
            for token in doc
            if token.dep_ == "attr"
        ),
        None
    )

    # Handle claims such as:
    # The current Prime Minister of India is Narendra Modi.

    if (
        nsubj_token is not None
        and attr_token is not None
        and attr_token.pos_ == "PROPN"
    ):

        subject_tokens.update(attr_token.subtree)

        property_tokens.update(nsubj_token.subtree)

        property_phrase = [
            token.lemma_.lower()
            for token in nsubj_token.subtree
            if token.is_alpha
            and not token.is_stop
            and token.lemma_.lower() != "current"
        ]

    else:

        for token in doc:

            if token.dep_ in {"nsubj", "nsubjpass"}:

                subject_tokens.add(token)

                subject_tokens.update(
                    child
                    for child in token.children
                    if child.dep_ in {
                        "compound",
                        "amod",
                        "nmod"
                    }
                )

                for child in token.children:

                    if child.dep_ == "compound":
                        subject_tokens.update(child.children)

            if token.dep_ in {
                "attr",
                "acomp",
                "oprd",
                "dobj"
            }:

                property_tokens.add(token)

                property_tokens.update(
                    child
                    for child in token.children
                    if child.dep_ in {
                        "compound",
                        "amod",
                        "nmod"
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
        "property": property_terms,
        "property_phrase": property_phrase,
        "is_comparison": False,
        "comparison_type": None,
        "comparison_entities": []
    }


# ---------------------------------------------------------
# SUBJECT MATCHING
# ---------------------------------------------------------

def check_subject_match(sentence, subject_terms):

    if not subject_terms:
        return False

    doc = nlp(sentence)

    evidence_terms = {
        token.lemma_.lower()
        for token in doc
        if token.is_alpha
    }

    return bool(
        subject_terms.intersection(evidence_terms)
    )


# ---------------------------------------------------------
# PROPERTY MATCHING
# ---------------------------------------------------------

def check_property_match(
    sentence,
    property_terms,
    property_phrase=None
):

    doc = nlp(sentence)

    evidence_tokens = [
        token.lemma_.lower()
        for token in doc
        if token.is_alpha and not token.is_stop
    ]

    # Prefer complete phrase matching when available.
    if property_phrase:

        phrase_length = len(property_phrase)

        for i in range(
            len(evidence_tokens) - phrase_length + 1
        ):

            if (
                evidence_tokens[
                    i:i + phrase_length
                ] == property_phrase
            ):
                return True

        return False

    if not property_terms:
        return False

    return bool(
        property_terms.intersection(evidence_tokens)
    )


# ---------------------------------------------------------
# CLAIM VERIFICATION
# ---------------------------------------------------------

def verify_claim(claim, evidence):

    sentence_results = []

    # Extract claim components.
    components = extract_claim_components(claim)

    subject_terms = components["subject"]
    property_terms = components["property"]
    property_phrase = components["property_phrase"]

    # Diagnostic output.
    print("\nCLAIM COMPONENT ANALYSIS")
    print("------------------------")
    print("Claim:", claim)
    print("Subject terms:", subject_terms)
    print("Property terms:", property_terms)

    # -----------------------------------------------------
    # COMPARATIVE CLAIM HANDLING
    # -----------------------------------------------------

    if components["is_comparison"]:

        comparison_type = components["comparison_type"]
        comparison_entities = components["comparison_entities"]

        print("Comparison type:", comparison_type)
        print("Comparison entities:", comparison_entities)

        if comparison_type in {
            "better than",
            "worse than"
        }:

            reason = (
                "The comparison is subjective and no measurable "
                "evaluation criterion has been specified. "
                "The system abstains rather than making an "
                "unsupported comparison."
            )

        else:

            reason = (
                "A comparative claim was detected, but "
                "comparison-specific verification using an "
                "explicit measurable criterion is not yet "
                "implemented. The system abstains rather than "
                "applying ordinary factual-claim verification."
            )

        print("\nCOMPARISON VERIFICATION")
        print("-----------------------")
        print("Decision: Abstained")
        print("Reason:", reason)

        return {
            "claim": claim,
            "decision": "Abstained",
            "reason": reason,
            "support_score": 0.0,
            "contradiction_score": 0.0,
            "best_supporting_sentence": None,
            "best_contradicting_sentence": None,
            "evidence": []
        }

    # -----------------------------------------------------
    # NLI-BASED EVIDENCE VERIFICATION
    # -----------------------------------------------------

    for item in evidence:

        sentences = split_sentences(
            item.get("snippet", "")
        )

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
                sentence,
                subject_terms
            )

            property_match = check_property_match(
                sentence,
                property_terms,
                property_phrase
            )

            # Preliminary lexical alignment safeguard.
            alignment_match = (
                subject_match and property_match
            )

            conflict_eligible = (
                alignment_match
                and relevance_score >= RELEVANCE_THRESHOLD
            )

            result = {

                "sentence": sentence,

                "source": item.get(
                    "source", "Unknown"
                ),

                "title": item.get(
                    "title", "Unknown"
                ),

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
            }

            sentence_results.append(result)

            # Display matching diagnostics.
            print("\nEvidence:", sentence)
            print("Subject match:", subject_match)
            print("Property match:", property_match)
            print("Alignment match:", alignment_match)
            print("Conflict eligible:", conflict_eligible)

    # -----------------------------------------------------
    # EMPTY EVIDENCE CHECK
    # -----------------------------------------------------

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

    # -----------------------------------------------------
    # SEMANTIC RELEVANCE FILTERING
    # -----------------------------------------------------

    relevant_evidence = [
        item
        for item in sentence_results
        if item["relevance_score"] >= RELEVANCE_THRESHOLD
    ]

    if not relevant_evidence:

        return {
            "claim": claim,
            "decision": "Abstained",
            "reason": (
                "Retrieved evidence has insufficient "
                "semantic relevance."
            ),
            "support_score": 0.0,
            "contradiction_score": 0.0,
            "best_supporting_sentence": None,
            "best_contradicting_sentence": None,
            "evidence": sentence_results
        }

    # -----------------------------------------------------
    # SUBJECT-PROPERTY ALIGNMENT
    # -----------------------------------------------------

    aligned_evidence = [
        item
        for item in relevant_evidence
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

    # -----------------------------------------------------
    # SUPPORT AND CONTRADICTION SCORES
    # -----------------------------------------------------

    best_support = max(
        aligned_evidence,
        key=lambda x: x["scores"]["entailment"]
    )

    support_score = best_support["scores"]["entailment"]

    best_contradiction = max(
        aligned_evidence,
        key=lambda x: x["scores"]["contradiction"]
    )

    contradiction_score = (
        best_contradiction["scores"]["contradiction"]
    )

    # -----------------------------------------------------
    # VERIFICATION DECISION
    # -----------------------------------------------------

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

    # Only show a best sentence when it crosses the
    # corresponding threshold. This avoids displaying a
    # weak sentence as if it were meaningful evidence.

    best_supporting_sentence = (
        best_support["sentence"]
        if support_score >= SUPPORT_THRESHOLD
        else None
    )

    best_contradicting_sentence = (
        best_contradiction["sentence"]
        if contradiction_score >= CONTRADICTION_THRESHOLD
        else None
    )

    # -----------------------------------------------------
    # FINAL VERIFICATION REPORT
    # -----------------------------------------------------

    return {

        "claim": claim,

        "decision": decision,

        "reason": reason,

        "support_score": round(
            support_score, 4
        ),

        "contradiction_score": round(
            contradiction_score, 4
        ),

        "best_supporting_sentence": (
            best_supporting_sentence
        ),

        "best_contradicting_sentence": (
            best_contradicting_sentence
        ),

        "evidence": sentence_results

    }
