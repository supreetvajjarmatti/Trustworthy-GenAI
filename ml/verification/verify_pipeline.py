
from ml.evidence_retrieval.evidence_retriever import retrieve_evidence

from ml.verification.claim_verifier import verify_claim

from ml.verification.evidence_sufficiency import (
    assess_evidence_sufficiency
)

from ml.verification.source_credibility import (
    assess_source_credibility
)

from ml.verification.temporal_validity import (
    assess_temporal_validity
)

from ml.verification.evidence_conflict_analysis import (
    analyze_evidence_conflicts
)


def run_verification(claim):

    print("\n" + "=" * 65)
    print("TRUSTWORTHY AND RELIABLE GENERATIVE AI")
    print("CLAIM VERIFICATION SYSTEM")
    print("=" * 65)

    print("\nCLAIM:", claim)

    # STEP 1: EVIDENCE RETRIEVAL

    print("\n[1] RETRIEVING EVIDENCE...")

    evidence = retrieve_evidence(claim)

    if not evidence:
        print("\nNo evidence found.")
        return

    print(f"Retrieved {len(evidence)} evidence results.")

    # STEP 2: EVIDENCE SUFFICIENCY

    print("\n[2] ASSESSING EVIDENCE SUFFICIENCY...")

    sufficiency = assess_evidence_sufficiency(evidence)

    print("\nEVIDENCE SUFFICIENCY REPORT")
    print("-" * 45)

    print("Total Evidence:", sufficiency["total_evidence"])
    print("Relevant Evidence:", sufficiency["relevant_evidence"])
    print("Unique Articles:", sufficiency["unique_articles"])
    print("Sufficient:", sufficiency["sufficient"])
    print("Reason:", sufficiency["reason"])

    # STEP 3: SOURCE CREDIBILITY

    print("\n[3] ASSESSING SOURCE CREDIBILITY...")

    credibility_results = assess_source_credibility(evidence)

    print("\nSOURCE CREDIBILITY REPORT")
    print("-" * 45)

    for index, item in enumerate(credibility_results, start=1):
        print(f"\nEvidence {index}")
        print("Article:", item["title"])
        print("Source:", item["source"])
        print("Credibility Score:", item["credibility_score"])
        print("Status:", item["status"])

    # STEP 4: TEMPORAL VALIDITY

    print("\n[4] ASSESSING TEMPORAL VALIDITY...")

    temporal_report = assess_temporal_validity(claim, evidence)

    print("\nTEMPORAL VALIDITY REPORT")
    print("-" * 45)

    print("Claim:", temporal_report["claim"])
    print("Time Sensitive:", temporal_report["time_sensitive"])

    for index, item in enumerate(
        temporal_report["evidence_analysis"], start=1
    ):
        print(f"\nEvidence {index}")
        print("Article:", item["title"])
        print("Detected Years:", item["detected_years"])
        print("Publication Date:", item["publication_date"])
        print("Status:", item["status"])
        print("Reason:", item["reason"])

    # STEP 5: NLI VERIFICATION

    print("\n[5] VERIFYING EVIDENCE USING NLI MODEL...")

    result = verify_claim(claim, evidence)

    # STEP 6: EVIDENCE CONFLICT ANALYSIS

    print("\n[6] ANALYZING POTENTIAL EVIDENCE CONFLICTS...")

    conflict_report = analyze_evidence_conflicts(result)

    print("\nEVIDENCE CONFLICT ANALYSIS")
    print("=" * 55)

    print("Claim:", conflict_report["claim"])
    print("Potential Conflicts:", conflict_report["conflict_count"])

    for index, item in enumerate(
        conflict_report["potential_conflicts"], start=1
    ):
        print(f"\nConflict {index}")
        print("Sentence:", item["sentence"])
        print("Source:", item["source"])
        print("Article:", item["title"])
        print("Contradiction Score:", item["contradiction_score"])
        print("Classification:", item["classification"])
        print("Reason:", item["reason"])

    # STEP 7: FINAL DECISION

    genuine_conflicts = [
        item for item in conflict_report["potential_conflicts"]
        if item["classification"] == "Potential Genuine Conflict"
    ]

    contextual_conflicts = [
        item for item in conflict_report["potential_conflicts"]
        if item["classification"] == "Contextual Difference"
    ]

    if not sufficiency["sufficient"]:

        result["decision"] = "Abstained"
        result["reason"] = (
            "Evidence sufficiency requirements were not met. "
            "The system abstains from making a reliable decision."
        )

    elif genuine_conflicts and result["decision"] == "Abstained":

        result["reason"] = (
            "Potential genuine conflicts were detected. "
            "Further evidence assessment is required."
        )

    elif contextual_conflicts and result["decision"] == "Abstained":

        result["reason"] = (
            "Potential contradictions were classified as contextual "
            "differences. The available evidence requires further "
            "assessment before making a reliable decision."
        )

    # STEP 8: FINAL VERIFICATION REPORT

    print("\n" + "=" * 65)
    print("FINAL VERIFICATION REPORT")
    print("=" * 65)

    print("\nClaim:", result["claim"])
    print("\nFinal Decision:", result["decision"])
    print("Reason:", result["reason"])

    print("\nEvidence Sufficient:", sufficiency["sufficient"])
    print("Time Sensitive:", temporal_report["time_sensitive"])
    print("Potential Conflicts:", conflict_report["conflict_count"])

    print("\n" + "-" * 65)
    print("AGGREGATED VERIFICATION SCORES")
    print("-" * 65)

    print(
    "Support Score:",
    f"{result['support_score'] * 100:.2f}%")

    print(
    "Contradiction Score:",
    f"{result['contradiction_score'] * 100:.2f}%")

    if "best_supporting_sentence" in result:
        print("\nBEST SUPPORTING EVIDENCE")
        print(result["best_supporting_sentence"])

    if "best_contradicting_sentence" in result:
        print("\nBEST CONTRADICTING EVIDENCE")
        print(result["best_contradicting_sentence"])

    # INDIVIDUAL EVIDENCE ANALYSIS

    print("\n" + "=" * 65)
    print("INDIVIDUAL EVIDENCE ANALYSIS")
    print("=" * 65)

    for index, item in enumerate(result.get("evidence", []), start=1):

        scores = item["scores"]

        print(f"\nEvidence {index}")
        print("Source:", item["source"])
        print("Article:", item["title"])
        print("Relevance Score:", item["relevance_score"])
        print("Sentence:", item["sentence"])

        print("\nNLI Scores:")
        print("  Entailment:", scores["entailment"])
        print("  Contradiction:", scores["contradiction"])
        print("  Neutral:", scores["neutral"])

        print("-" * 65)

    print("\nVERIFICATION COMPLETED.")
    print("=" * 65)


if __name__ == "__main__":

    sample_claim = "Python is a low-level programming language."

    run_verification(sample_claim)
