
from ml.evidence_retrieval.evidence_retriever import retrieve_evidence
from ml.verification.claim_verifier import verify_claim


def run_verification(claim):

    print("\nCLAIM:", claim)

    print("\nRetrieving evidence...")
    evidence = retrieve_evidence(claim)

    if not evidence:
        print("No evidence found.")
        return

    print(f"Retrieved {len(evidence)} evidence results.")

    print("\nVerifying individual sentences...")
    results = verify_claim(claim, evidence)

    print("\n========== VERIFICATION REPORT ==========")

    for index, result in enumerate(results, start=1):

        print(f"\nEvidence {index}")
        print("Source:", result["source"])

        print("\nBest supporting sentence:")
        print(result["best_supporting_sentence"])
        print("Entailment score:", result["entailment_score"])

        print("\nBest contradicting sentence:")
        print(result["best_contradicting_sentence"])
        print("Contradiction score:", result["contradiction_score"])

        print("\nBest neutral sentence:")
        print(result["best_neutral_sentence"])
        print("Neutral score:", result["neutral_score"])

    print("\n=========================================")


if __name__ == "__main__":

    sample_claim = "The Earth revolves around the Sun."

    run_verification(sample_claim)
