
import re


TIME_INDICATORS = [
    "currently",
    "currently serving",
    "today",
    "now",
    "latest",
    "recently",
    "present",
    "current",
    "this year",
    "at present",
    "population",
    "price",
    "president",
    "prime minister",
    "ceo",
    "weather",
    "stock market"
]


def assess_temporal_validity(claim, evidence):

    claim_lower = claim.lower()

    # Check whether the claim is time-sensitive
    time_sensitive = any(
        indicator in claim_lower
        for indicator in TIME_INDICATORS
    )

    results = []

    for item in evidence:

        sentence = item.get("snippet", "")

        # Detect explicit years in evidence
        years = re.findall(
            r"\b(?:19|20)\d{2}\b",
            sentence
        )

        # Retrieve publication date if available
        publication_date = item.get(
            "publication_date"
        )

        if not time_sensitive:

            status = "Generally stable claim"

            reason = (
                "The claim does not contain an obvious "
                "time-sensitive indicator."
            )

        elif publication_date:

            status = "Publication date available"

            reason = (
                "Publication date is available for "
                "further freshness evaluation."
            )

        else:

            status = "Temporal validity unknown"

            reason = (
                "The claim is time-sensitive, but "
                "publication-date metadata is unavailable."
            )

        results.append({

            "title": item.get("title", "Unknown"),

            "source": item.get("source", "Unknown"),

            "detected_years": years,

            "publication_date": publication_date,

            "status": status,

            "reason": reason

        })

    return {

        "claim": claim,

        "time_sensitive": time_sensitive,

        "evidence_analysis": results

    }


if __name__ == "__main__":

    sample_claim = "The Earth revolves around the Sun."

    sample_evidence = [

        {
            "title": "Heliocentrism",
            "source": "Wikipedia",
            "snippet": (
                "The idea that Earth revolves around "
                "the Sun was proposed in the 3rd century BC."
            )
        },

        {
            "title": "Astronomy",
            "source": "Wikipedia",
            "snippet": (
                "Modern astronomy developed significantly "
                "during the 20th century."
            )
        }

    ]

    report = assess_temporal_validity(
        sample_claim,
        sample_evidence
    )

    print("\nTEMPORAL VALIDITY REPORT")
    print("=" * 50)

    print("Claim:", report["claim"])

    print("Time Sensitive:", report["time_sensitive"])

    for index, item in enumerate(
        report["evidence_analysis"],
        start=1
    ):

        print(f"\nEvidence {index}")

        print("Article:", item["title"])

        print("Source:", item["source"])

        print("Detected Years:", item["detected_years"])

        print("Publication Date:", item["publication_date"])

        print("Status:", item["status"])

        print("Reason:", item["reason"])

    print("\n" + "=" * 50)
