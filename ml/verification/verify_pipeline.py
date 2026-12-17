
from ml.claim_extraction.claim_extractor import extract_claims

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


def verify_single_claim(claim, claim_number):

    print("\n" + "=" * 70)
    print(f"VERIFYING ATOMIC CLAIM {claim_number}")
    print("=" * 70)

    print("\nCLAIM:", claim)

    # STEP 1: EVIDENCE RETRIEVAL

    print("\n[1] RETRIEVING EVIDENCE...")

    evidence = retrieve_evidence(claim)

    if not evidence:

        print("No evidence found.")

        return {
            "claim": claim,
            "decision": "Abstained",
            "reason": "No external evidence was retrieved.",
            "evidence_sufficient": False,
            "support_score": 0.0,
            "contradiction_score": 0.0,
            "conflict_count": 0,
            "evidence": []
        }

    print(f"Retrieved {len(evidence)} evidence results.")

    # STEP 2: EVIDENCE SUFFICIENCY

    print("\n[2] ASSESSING EVIDENCE SUFFICIENCY...")

    sufficiency = assess_evidence_sufficiency(
    evidence,
    claim=claim
)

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

    print("\n[5] VERIFYING INDIVIDUAL CLAIM USING NLI MODEL...")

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

    # STEP 7: FINAL DECISION FOR THIS CLAIM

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
            "differences. Further evidence assessment is required."
        )

    # STEP 8: INDIVIDUAL CLAIM REPORT

    print("\n" + "=" * 65)
    print(f"VERIFICATION RESULT FOR CLAIM {claim_number}")
    print("=" * 65)

    print("Claim:", claim)
    print("Decision:", result["decision"])
    print("Reason:", result["reason"])

    print("Evidence Sufficient:", sufficiency["sufficient"])
    print("Time Sensitive:", temporal_report["time_sensitive"])
    print("Potential Conflicts:", conflict_report["conflict_count"])

    print("\nSupport Score:",
          f"{result['support_score'] * 100:.2f}%")

    print("Contradiction Score:",
          f"{result['contradiction_score'] * 100:.2f}%")

    if result.get("best_supporting_sentence"):
        print("\nBEST SUPPORTING EVIDENCE")
        print(result["best_supporting_sentence"])

    if result.get("best_contradicting_sentence"):
        print("\nBEST CONTRADICTING EVIDENCE")
        print(result["best_contradicting_sentence"])

    print("\nINDIVIDUAL EVIDENCE ANALYSIS")

    for index, item in enumerate(
        result.get("evidence", []), start=1
    ):

        scores = item["scores"]

        print(f"\nEvidence {index}")
        print("Source:", item["source"])
        print("Article:", item["title"])
        print("Relevance:", item["relevance_score"])
        print("Sentence:", item["sentence"])

        print("Entailment:", scores["entailment"])
        print("Contradiction:", scores["contradiction"])
        print("Neutral:", scores["neutral"])

    # Return complete result for overall assessment.

    return {
        "claim": claim,
        "decision": result["decision"],
        "reason": result["reason"],
        "evidence_sufficient": sufficiency["sufficient"],
        "time_sensitive": temporal_report["time_sensitive"],
        "support_score": result["support_score"],
        "contradiction_score": result["contradiction_score"],
        "conflict_count": conflict_report["conflict_count"],
        "evidence": result.get("evidence", [])
    }


def run_verification(text):

    print("\n" + "=" * 70)
    print("TRUSTWORTHY AND RELIABLE GENERATIVE AI")
    print("CLAIM-LEVEL VERIFICATION SYSTEM")
    print("=" * 70)

    print("\nORIGINAL INPUT:")
    print(text)

    # STEP 1: CLAIM EXTRACTION

    print("\n[1] EXTRACTING ATOMIC CLAIMS...")

    claims = extract_claims(text)

    if not claims:

        print("No claims could be extracted.")
        return

    print("\nEXTRACTED CLAIMS")
    print("-" * 50)

    for index, claim in enumerate(claims, start=1):
        print(f"{index}. {claim}")

    # STEP 2: VERIFY EACH CLAIM INDEPENDENTLY

    claim_results = []

    for index, claim in enumerate(claims, start=1):

        result = verify_single_claim(claim, index)

        claim_results.append(result)

    # STEP 3: OVERALL DECISION

    decisions = [
        item["decision"] for item in claim_results
    ]

    if all(decision == "Supported" for decision in decisions):

        overall_decision = "Supported"

        overall_reason = (
            "All extracted claims received a Supported decision."
        )

    elif "Flagged" in decisions:

        overall_decision = "Flagged"

        overall_reason = (
            "At least one extracted claim was flagged due to "
            "contradicting evidence."
        )

    else:

        overall_decision = "Abstained"

        overall_reason = (
            "At least one extracted claim could not be verified "
            "with sufficient confidence."
        )

    # STEP 4: OVERALL VERIFICATION REPORT

    print("\n\n" + "=" * 70)
    print("OVERALL CLAIM VERIFICATION REPORT")
    print("=" * 70)

    print("\nOriginal Input:", text)

    print("\nTotal Extracted Claims:", len(claim_results))

    for index, item in enumerate(claim_results, start=1):

        print("\nClaim", index, ":", item["claim"])
        print("Decision:", item["decision"])
        print("Reason:", item["reason"])
        print("Evidence Sufficient:", item["evidence_sufficient"])

    print("\n" + "-" * 65)

    print("OVERALL DECISION:", overall_decision)
    print("OVERALL REASON:", overall_reason)

    # Diagnostic averages, not calibrated probabilities.

    average_support = sum(
        item["support_score"] for item in claim_results
    ) / len(claim_results)

    average_contradiction = sum(
        item["contradiction_score"] for item in claim_results
    ) / len(claim_results)

    print("\nAVERAGE DIAGNOSTIC SCORES")

    print("Support Score:",
          f"{average_support * 100:.2f}%")

    print("Contradiction Score:",
          f"{average_contradiction * 100:.2f}%")

    print("\n" + "=" * 70)
    print("VERIFICATION COMPLETED.")
    print("=" * 70)

    return {
        "original_input": text,
        "claims": claim_results,
        "overall_decision": overall_decision,
        "overall_reason": overall_reason
    }


if __name__ == "__main__":

    sample_text = "India is a country in Asia, and New Delhi is its capital."

    run_verification(sample_text)

  
