
def analyze_evidence_conflicts(verification_result):

    conflicts = []

    evidence_list = verification_result.get("evidence", [])

    for item in evidence_list:

        scores = item.get("scores", {})

        contradiction_score = scores.get("contradiction", 0.0)

        if contradiction_score < 0.80:
            continue

        sentence = item.get("sentence", "")
        sentence_lower = sentence.lower()

        # Identify observational or perspective-related statements
        contextual_indicators = [
            "appears to",
            "appear to",
            "from anywhere on earth",
            "from the perspective",
            "as observed from",
            "seem to",
            "seems to",
            "apparently"
        ]

        is_contextual = any(
            phrase in sentence_lower
            for phrase in contextual_indicators
        )

        if is_contextual:

            classification = "Contextual Difference"

            reason = (
                "The evidence contains observational or "
                "perspective-related language. It may describe "
                "an apparent phenomenon rather than directly "
                "contradicting the claim."
            )

        else:

            classification = "Potential Genuine Conflict"

            reason = (
                "The NLI model identified strong contradiction. "
                "Further semantic and factual assessment is "
                "required before treating it as a genuine conflict."
            )

        conflicts.append({
            "sentence": sentence,
            "source": item.get("source", "Unknown"),
            "title": item.get("title", "Unknown"),
            "contradiction_score": round(
                float(contradiction_score), 4
            ),
            "classification": classification,
            "reason": reason
        })

    return {
        "claim": verification_result.get("claim", ""),
        "potential_conflicts": conflicts,
        "conflict_count": len(conflicts)
    }


if __name__ == "__main__":

    sample_result = {
        "claim": "The Earth revolves around the Sun.",
        "evidence": [
            {
                "sentence": (
                    "From anywhere on Earth, the Sun appears "
                    "to revolve around Earth once per day."
                ),
                "source": "Wikipedia",
                "title": "Geocentrism",
                "scores": {
                    "entailment": 0.0424,
                    "contradiction": 0.9264,
                    "neutral": 0.0312
                }
            }
        ]
    }

    report = analyze_evidence_conflicts(sample_result)

    print("\nEVIDENCE CONFLICT ANALYSIS")
    print("=" * 55)

    print("Claim:", report["claim"])
    print("Potential Conflicts:", report["conflict_count"])

    for index, item in enumerate(
        report["potential_conflicts"], start=1
    ):

        print(f"\nConflict {index}")
        print("Sentence:", item["sentence"])
        print("Contradiction Score:", item["contradiction_score"])
        print("Classification:", item["classification"])
        print("Reason:", item["reason"])

    print("\n" + "=" * 55)
