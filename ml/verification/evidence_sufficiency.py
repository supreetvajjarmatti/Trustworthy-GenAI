
import re


SUBJECTIVE_COMPARISONS = [
    "better than",
    "worse than"
]


def assess_evidence_sufficiency(
    evidence,
    relevance_threshold=0.40,
    minimum_relevant_sentences=2,
    minimum_articles=2,
    claim=None
):
    """
    Preliminary evidence sufficiency assessment.

    Normal claims:
        Checks relevance and article diversity.

    Comparative claims:
        Checks whether evidence directly covers both
        comparison entities.

    Subjective comparisons without a defined criterion
    are considered insufficient.
    """

    if not evidence:
        return {
            "sufficient": False,
            "reason": "No evidence was retrieved.",
            "total_evidence": 0,
            "relevant_evidence": 0,
            "unique_articles": 0,
            "is_comparison": False,
            "direct_comparison_evidence": 0
        }

    claim_lower = (claim or "").lower()

    # Detect comparative claims.
    comparison_markers = [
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

    detected_marker = next(
        (
            marker for marker in comparison_markers
            if re.search(
                r"\b" + re.escape(marker) + r"\b",
                claim_lower
            )
        ),
        None
    )

    is_comparison = detected_marker is not None

    # Filter evidence by relevance.
    relevant_evidence = [
        item for item in evidence
        if item.get("relevance_score", 0.0)
        >= relevance_threshold
    ]

    article_titles = {
        item.get("title", "Unknown")
        for item in relevant_evidence
    }

    relevant_count = len(relevant_evidence)
    article_count = len(article_titles)

    # Handle comparative claims separately.
    if is_comparison:

        # "Better" and "worse" require a defined
        # evaluation criterion.
        if detected_marker in SUBJECTIVE_COMPARISONS:

            return {
                "sufficient": False,
                "reason": (
                    "The comparison is subjective. "
                    "A measurable criterion such as execution "
                    "speed, memory usage or developer "
                    "productivity must be specified."
                ),
                "total_evidence": len(evidence),
                "relevant_evidence": relevant_count,
                "unique_articles": article_count,
                "is_comparison": True,
                "comparison_marker": detected_marker,
                "direct_comparison_evidence": 0,
                "criterion_defined": False
            }

        # Check for evidence that explicitly covers
        # both comparison entities.
        direct_comparison_evidence = [
            item for item in relevant_evidence
            if item.get("comparison_match", False)
        ]

        sufficient = (
            len(direct_comparison_evidence) >= 1
            and article_count >= minimum_articles
        )

        if sufficient:
            reason = (
                "Direct comparison evidence and article "
                "diversity requirements were satisfied."
            )
        else:
            reason = (
                "Evidence does not adequately establish "
                "the comparison between both entities."
            )

        return {
            "sufficient": sufficient,
            "reason": reason,
            "total_evidence": len(evidence),
            "relevant_evidence": relevant_count,
            "unique_articles": article_count,
            "is_comparison": True,
            "comparison_marker": detected_marker,
            "direct_comparison_evidence": len(
                direct_comparison_evidence
            ),
            "criterion_defined": True
        }

    # Normal factual claim assessment.
    sufficient = (
        relevant_count >= minimum_relevant_sentences
        and article_count >= minimum_articles
    )

    if sufficient:
        reason = (
            "Minimum relevant evidence and article "
            "diversity requirements were satisfied."
        )
    else:
        reason = (
            "Retrieved evidence did not meet the "
            "minimum sufficiency requirements."
        )

    return {
        "sufficient": sufficient,
        "reason": reason,
        "total_evidence": len(evidence),
        "relevant_evidence": relevant_count,
        "unique_articles": article_count,
        "is_comparison": False,
        "direct_comparison_evidence": 0
    }


if __name__ == "__main__":

    sample_claim = "Java is better than Python."

    sample_evidence = [
        {
            "title": "Java programming language",
            "relevance_score": 0.85,
            "comparison_match": False
        },
        {
            "title": "Python programming language",
            "relevance_score": 0.72,
            "comparison_match": False
        },
        {
            "title": "Programming language design",
            "relevance_score": 0.65,
            "comparison_match": False
        }
    ]

    result = assess_evidence_sufficiency(
        sample_evidence,
        claim=sample_claim
    )

    print("\nEVIDENCE SUFFICIENCY REPORT")
    print("=" * 45)

    for key, value in result.items():
        print(f"{key}: {value}")
