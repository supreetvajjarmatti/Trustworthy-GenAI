
import spacy
from transformers import pipeline


# NLI model
MODEL_NAME = "cross-encoder/nli-deberta-v3-base"

nlp = spacy.load("en_core_web_sm")

classifier = pipeline(
    "text-classification",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME
)


# Decision thresholds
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


def verify_claim(claim, evidence):

    sentence_results = []

    # Step 1: Evaluate every evidence sentence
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

            relevance_score = item.get(
                "relevance_score", 1.0
            )

            # Store complete sentence-level information
            sentence_results.append({

                "sentence": sentence,

                "source": item.get(
                    "source", "Unknown"
                ),

                "title": item.get(
                    "title", "Unknown"
                ),

                "relevance_score": round(
                    float(relevance_score), 4
                ),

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

    # Step 2: Handle missing evidence
    if not sentence_results:

        return {
            "claim": claim,
            "decision": "Abstained",
            "reason": "No evidence sentences available.",
            "support_score": 0.0,
            "contradiction_score": 0.0,
            "evidence": []
        }

    # Step 3: Filter evidence using relevance
    relevant_evidence = [
        item
        for item in sentence_results
        if item["relevance_score"] >= RELEVANCE_THRESHOLD
    ]

    if not relevant_evidence:

        return {
            "claim": claim,
            "decision": "Abstained",
            "reason": "Retrieved evidence has insufficient semantic relevance.",
            "support_score": 0.0,
            "contradiction_score": 0.0,
            "evidence": sentence_results
        }

    # Step 4: Find strongest supporting and contradicting evidence
    best_support = max(
        relevant_evidence,
        key=lambda x: x["scores"]["entailment"]
    )

    best_contradiction = max(
        relevant_evidence,
        key=lambda x: x["scores"]["contradiction"]
    )

    support_score = best_support["scores"]["entailment"]

    contradiction_score = best_contradiction["scores"]["contradiction"]

    # Step 5: Make a conservative claim-level decision
    if (
        support_score >= SUPPORT_THRESHOLD
        and contradiction_score >= CONTRADICTION_THRESHOLD
    ):

        decision = "Abstained"

        reason = (
            "Both supporting and contradictory evidence "
            "received strong NLI scores. Further evidence "
            "assessment is required."
        )

    elif support_score >= SUPPORT_THRESHOLD:

        decision = "Supported"

        reason = (
            "Strong supporting evidence was identified "
            "without equally strong contradictory evidence."
        )

    elif contradiction_score >= CONTRADICTION_THRESHOLD:

        decision = "Flagged"

        reason = (
            "Strong contradictory evidence was identified."
        )

    else:

        decision = "Abstained"

        reason = (
            "Evidence is inconclusive or insufficient "
            "for a reliable decision."
        )

    # Step 6: Return the verification report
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

        "best_supporting_sentence": best_support["sentence"],

        "best_contradicting_sentence": best_contradiction["sentence"],

        "evidence": sentence_results

    }
