
from transformers import pipeline

# Load a pretrained Natural Language Inference model
MODEL_NAME = "cross-encoder/nli-deberta-v3-base"

classifier = pipeline(
    "text-classification",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME
)


def verify_claim(claim, evidence):

    results = []

    for item in evidence:

        premise = item["snippet"]

        prediction = classifier(
            {
                "text": premise,
                "text_pair": claim
            },
            top_k=None
        )

        prediction = sorted(
            prediction,
            key=lambda x: x["score"],
            reverse=True
        )

        best_result = prediction[0]

        results.append({
            "claim": claim,
            "evidence": premise,
            "source": item["source"],
            "label": best_result["label"],
            "confidence": round(best_result["score"], 4)
        })

    return results


if __name__ == "__main__":

    sample_claim = "The Earth revolves around the Sun."

    sample_evidence = [
        {
            "snippet": (
                "The heliocentric model describes "
                "Earth revolving around the Sun."
            ),
            "source": "Wikipedia"
        },
        {
            "snippet": (
                "The geocentric model places Earth "
                "at the center of the universe."
            ),
            "source": "Wikipedia"
        }
    ]

    results = verify_claim(sample_claim, sample_evidence)

    print("\nCLAIM VERIFICATION RESULTS")

    for index, result in enumerate(results, start=1):

        print(f"\nEvidence {index}")
        print("Claim:", result["claim"])
        print("Evidence:", result["evidence"])
        print("Result:", result["label"])
        print("Confidence:", result["confidence"])
