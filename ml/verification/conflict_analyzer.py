
def analyze_evidence_conflicts(claim, evidence_analysis):
    """
    Preliminary, rule-based analysis of evidence
    identified as potentially contradictory by NLI.

    This module does not establish factual truth.
    It identifies contextual differences for further review.
    """

    results = []

    observation_indicators = [
        "appears to",
        "seems to",
        "as observed from",
        "as seen from",
        "from anywhere on earth",
        "once per day",
        "apparent motion"
    ]

    model_indicators = [
        "under most",
        "according to",
        "proposed that",
        "the model",
        "the theory",
        "geocentric model",
        "heliocentric model"
    ]

    for item in evidence_analysis:

        sentence = item.get("sentence", "")
        sentence_lower = sentence.lower()

        contradiction_score = item.get(
            "scores", {}
        ).get("contradiction", 0.0)

        if contradiction_score < 0.80:
            continue

        observation_match = [
            indicator
            for indicator in observation_indicators
            if indicator in sentence_lower
        ]

        model_match = [
            indicator
            for indicator in model_indicators
            if indicator in sentence_lower
        ]

        if observation_match:
            classification = "Contextual Difference"
            reason = (
                "The evidence contains observational or "
                "perspective-related language. It may describe "
                "an apparent phenomenon rather than directly "
                "contradicting the claim."
            )

        elif model_match:
            classification = "Model-Based Statement"
            reason = (
                "The evidence appears to describe a theory, "
                "model or attributed viewpoint. Its context "
                "must be considered before treating it as "
                "a factual contradiction."
            )

        else:
            classification = "Unresolved"
            reason = (
                "The NLI model identified a strong contradiction, "
                "but no recognised contextual indicator was found. "
                "Further analysis is required."
            )

        results.append({
            "sentence": sentence,
            "contradiction_score": round(
                contradiction_score, 4
            ),
            "classification": classification,
            "reason": reason
        })

    return {
        "claim": claim,
        "potential_conflicts": results,
        "conflict_count": len(results)
    }


if __name__ == "__main__":

    sample_claim = "The Earth revolves around the Sun."

    sample_evidence = [
        {
            "sentence": (
                "First, from anywhere on Earth, the Sun "
                "appears to revolve around Earth once per day."
            ),
            "scores": {
                "entailment": 0.0424,
                "contradiction": 0.9264,
                "neutral": 0.0312
            }
        }
    ]

    report = analyze_evidence_conflicts(
        sample_claim, sample_evidence
    )

    print("\nEVIDENCE CONFLICT ANALYSIS")
    print("=" * 55)
    print("Claim:", report["claim"])
    print("Potential Conflicts:", report["conflict_count"])

    for index, item in enumerate(
        report["potential_conflicts"], start=1
    ):
        print(f"\nConflict {index}")
        print("Sentence:", item["sentence"])
        print(
            "Contradiction Score:",
            item["contradiction_score"]
        )
        print("Classification:", item["classification"])
        print("Reason:", item["reason"])

    print("\n" + "=" * 55)

