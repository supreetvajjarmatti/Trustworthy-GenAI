
import spacy
from transformers import pipeline

MODEL_NAME = "cross-encoder/nli-deberta-v3-base"

nlp = spacy.load("en_core_web_sm")

classifier = pipeline(
    "text-classification",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME
)


def split_sentences(text):
    doc = nlp(text)

    return [
        sentence.text.strip()
        for sentence in doc.sents
        if sentence.text.strip()
    ]


def verify_claim(claim, evidence):

    results = []

    for item in evidence:

        sentences = split_sentences(item["snippet"])
        sentence_results = []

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

            sentence_results.append({
                "sentence": sentence,
                "scores": scores
            })

        if not sentence_results:
            continue

        best_entailment = max(
            sentence_results,
            key=lambda x: x["scores"].get("entailment", 0)
        )

        best_contradiction = max(
            sentence_results,
            key=lambda x: x["scores"].get("contradiction", 0)
        )

        best_neutral = max(
            sentence_results,
            key=lambda x: x["scores"].get("neutral", 0)
        )

        results.append({
            "claim": claim,
            "source": item["source"],

            "best_supporting_sentence":
                best_entailment["sentence"],

            "entailment_score": round(
                best_entailment["scores"].get("entailment", 0), 4
            ),

            "best_contradicting_sentence":
                best_contradiction["sentence"],

            "contradiction_score": round(
                best_contradiction["scores"].get("contradiction", 0), 4
            ),

            "best_neutral_sentence":
                best_neutral["sentence"],

            "neutral_score": round(
                best_neutral["scores"].get("neutral", 0), 4
            )
        })

    return results
