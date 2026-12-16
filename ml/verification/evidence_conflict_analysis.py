
def analyze_evidence_conflicts(verification_result):

    conflicts = []

    evidence_list = verification_result.get("evidence", [])
    claim = verification_result.get("claim", "").lower()

    language_level_terms = [
        "high-level",
        "high level",
        "low-level",
        "low level"
    ]

    hardware_context_terms = [
        "low-level hardware",
        "low level hardware",
        "hardware access",
        "access to hardware",
        "hardware modules",
        "microcontroller"
    ]

    claim_has_language_level = any(
        term in claim for term in language_level_terms
    )

    for item in evidence_list:

        scores = item.get("scores", {})

        contradiction_score = float(
            scores.get("contradiction", 0.0)
        )

        sentence = item.get("sentence", "")
        sentence_lower = sentence.lower()

        if not item.get("conflict_eligible", False):
            continue

        if contradiction_score < 0.80:
            continue

        # Check whether evidence discusses language classification.
        has_language_classification = (
            "programming language" in sentence_lower
            and any(
                term in sentence_lower
                for term in language_level_terms
            )
        )

        # Check whether evidence discusses hardware access.
        has_hardware_context = any(
            term in sentence_lower
            for term in hardware_context_terms
        )

        # Exclude hardware-level statements that do not
        # classify the programming language itself.
        if (
            claim_has_language_level
            and has_hardware_context
            and not has_language_classification
        ):
            continue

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
                "Strong NLI contradiction and subject-property "
                "alignment were identified. Further factual "
                "assessment is required."
            )

        conflicts.append({
            "sentence": sentence,
            "source": item.get("source", "Unknown"),
            "title": item.get("title", "Unknown"),
            "contradiction_score": round(
                contradiction_score, 4
            ),
            "classification": classification,
            "reason": reason
        })

    return {
        "claim": verification_result.get("claim", ""),
        "potential_conflicts": conflicts,
        "conflict_count": len(conflicts)
    }
