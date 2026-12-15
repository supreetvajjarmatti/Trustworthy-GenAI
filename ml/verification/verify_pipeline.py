
from ml.evidence_retrieval.evidence_retriever import retrieve_evidence
from ml.verification.claim_verifier import verify_claim


def run_verification(claim):

    # Step 1: Display claim
    print("\n" + "=" * 65)
    print("TRUSTWORTHY AND RELIABLE GENERATIVE AI")
    print("CLAIM VERIFICATION SYSTEM")
    print("=" * 65)

    print("\nCLAIM:", claim)

    # Step 2: Retrieve evidence
    print("\n[1] RETRIEVING EVIDENCE...")

    evidence = retrieve_evidence(claim)

    if not evidence:
        print("\nNo evidence found.")
        return

    print(f"Retrieved {len(evidence)} evidence results.")

    # Step 3: Verify claim
    print("\n[2] VERIFYING EVIDENCE USING NLI MODEL...")

    result = verify_claim(claim, evidence)

    # Step 4: Display final decision
    print("\n" + "=" * 65)
    print("FINAL VERIFICATION REPORT")
    print("=" * 65)

    print("\nClaim:", result["claim"])

    print("\nFinal Decision:", result["decision"])

    print("Reason:", result["reason"])

    print("\n" + "-" * 65)
    print("AGGREGATED VERIFICATION SCORES")
    print("-" * 65)

    print(
        "Support Score:",
        result.get("support_score", 0.0)
    )

    print(
        "Contradiction Score:",
        result.get("contradiction_score", 0.0)
    )

    # Step 5: Display strongest supporting evidence
    if "best_supporting_sentence" in result:

        print("\n" + "-" * 65)
        print("BEST SUPPORTING EVIDENCE")
        print("-" * 65)

        print(result["best_supporting_sentence"])

    # Step 6: Display strongest contradicting evidence
    if "best_contradicting_sentence" in result:

        print("\n" + "-" * 65)
        print("BEST CONTRADICTING EVIDENCE")
        print("-" * 65)

        print(result["best_contradicting_sentence"])

    # Step 7: Display individual evidence analysis
    print("\n" + "=" * 65)
    print("INDIVIDUAL EVIDENCE ANALYSIS")
    print("=" * 65)

    for index, item in enumerate(
        result.get("evidence", []),
        start=1
    ):

        scores = item["scores"]

        print(f"\nEvidence {index}")

        print("Source:", item["source"])
        print("Article:", item["title"])

        print(
            "Relevance Score:",
            item["relevance_score"]
        )

        print("Sentence:", item["sentence"])

        print("\nNLI Scores:")

        print(
            "  Entailment:",
            scores["entailment"]
        )

        print(
            "  Contradiction:",
            scores["contradiction"]
        )

        print(
            "  Neutral:",
            scores["neutral"]
        )

        print("-" * 65)

    # Step 8: Finish report
    print("\nVERIFICATION COMPLETED.")
    print("=" * 65)


if __name__ == "__main__":

    sample_claim = "The Earth revolves around the Sun."

    run_verification(sample_claim)
