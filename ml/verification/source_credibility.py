
def assess_source_credibility(evidence):

    # Preliminary heuristic scores.
    # These are not empirically validated credibility ratings.

    source_scores = {
        "wikipedia": 0.60
    }

    results = []

    for item in evidence:

        source = item.get("source", "Unknown")

        source_key = source.strip().lower()

        score = source_scores.get(source_key, 0.0)

        if source_key in source_scores:

            status = "Provisional assessment"

        else:

            status = "Unknown source - unassessed"

        results.append({

            "title": item.get("title", "Unknown"),

            "source": source,

            "credibility_score": score,

            "status": status

        })

    return results


if __name__ == "__main__":

    sample_evidence = [

        {
            "title": "Heliocentrism",
            "source": "Wikipedia"
        },

        {
            "title": "Example Article",
            "source": "Unknown"
        }

    ]

    results = assess_source_credibility(sample_evidence)

    print("\nSOURCE CREDIBILITY REPORT")
    print("=" * 45)

    for index, item in enumerate(results, start=1):

        print(f"\nEvidence {index}")

        print("Article:", item["title"])

        print("Source:", item["source"])

        print("Credibility Score:", item["credibility_score"])

        print("Status:", item["status"])

    print("\n" + "=" * 45)
