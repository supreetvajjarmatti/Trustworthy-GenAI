
def assess_evidence_sufficiency(
    evidence,
    relevance_threshold=0.40,
    minimum_relevant_sentences=2,
    minimum_articles=2
):
    """
    Preliminary heuristic for assessing retrieved
    evidence sufficiency.
    """

    if not evidence:
        return {
            "sufficient": False,
            "reason": "No evidence was retrieved.",
            "total_evidence": 0,
            "relevant_evidence": 0,
            "unique_articles": 0
        }

    # Keep evidence above the relevance threshold
    relevant_evidence = [
        item for item in evidence
        if item.get("relevance_score", 0.0)
        >= relevance_threshold
    ]

    # Count distinct article titles
    article_titles = {
        item.get("title", "Unknown")
        for item in relevant_evidence
    }

    relevant_count = len(relevant_evidence)
    article_count = len(article_titles)

    # Apply preliminary sufficiency conditions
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
        "unique_articles": article_count
    }


if __name__ == "__main__":

    sample_evidence = [
        {
            "title": "Heliocentrism",
            "relevance_score": 0.85
        },
        {
            "title": "Geocentrism",
            "relevance_score": 0.72
        },
        {
            "title": "Astronomy",
            "relevance_score": 0.25
        }
    ]

    result = assess_evidence_sufficiency(sample_evidence)

    print("\nEVIDENCE SUFFICIENCY REPORT")
    print("=" * 45)

    print("Total Evidence:", result["total_evidence"])
    print("Relevant Evidence:", result["relevant_evidence"])
    print("Unique Articles:", result["unique_articles"])
    print("Sufficient:", result["sufficient"])
    print("Reason:", result["reason"])
