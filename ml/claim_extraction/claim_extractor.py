
import spacy

nlp = spacy.load("en_core_web_sm")


def extract_claims(text):
    """
    Extract individual factual claims from input text.

    Handles:
    1. Normal sentences.
    2. Basic coordinated clauses.
    3. Multiple sentences.
    4. Comparative sentences as one complete claim.

    Note:
    This is a preliminary rule-based extractor.
    Complex grammatical structures require further testing.
    """

    doc = nlp(text)
    claims = []

    for sentence in doc.sents:

        sentence_text = sentence.text.strip()

        if not sentence_text:
            continue

        sentence_claims = []

        split_position = None
        second_clause_start = None

        # Preserve comparative statements as one claim.
        comparative_markers = [
            "better than",
            "worse than",
            "faster than",
            "slower than",
            "more efficient than",
            "less efficient than"
        ]

        sentence_lower = sentence_text.lower()

        if any(
            marker in sentence_lower
            for marker in comparative_markers
        ):
            claims.append(sentence_text)
            continue

        # Identify coordinated independent clauses.
        for token in sentence:

            if (
                token.dep_ == "conj"
                and token.pos_ in ("VERB", "AUX")
            ):

                subjects = [
                    child for child in token.children
                    if child.dep_ in ("nsubj", "nsubjpass")
                ]

                if not subjects:
                    continue

                subject = subjects[0]

                conjunctions = [
                    child for child in token.head.children
                    if (
                        child.dep_ == "cc"
                        and child.i < subject.i
                        and child.i > token.head.i
                    )
                ]

                if conjunctions:
                    split_position = conjunctions[0].i
                    second_clause_start = subject.left_edge.i
                    break

        if split_position is not None:

            first_claim = doc[
                sentence.start:split_position
            ].text.strip(" ,")

            second_claim = doc[
                second_clause_start:sentence.end
            ].text.strip(" ,")

            if first_claim:
                sentence_claims.append(first_claim)

            if second_claim:
                sentence_claims.append(second_claim)

        else:
            sentence_claims.append(sentence_text)

        claims.extend(
            claim for claim in sentence_claims if claim
        )

    return claims


if __name__ == "__main__":

    test_cases = [
        "India is a country in Asia, and New Delhi is its capital.",
        "Python is an interpreted language.",
        "Java is better than Python.",
        "India is in Asia. Japan is in Asia.",
        "The Earth revolves around the Sun."
    ]

    for test_number, sample_text in enumerate(
        test_cases, start=1
    ):

        print("\n" + "=" * 60)
        print(f"TEST CASE {test_number}")
        print("INPUT:", sample_text)

        extracted_claims = extract_claims(sample_text)

        print("\nEXTRACTED CLAIMS:")

        for index, claim in enumerate(
            extracted_claims, start=1
        ):
            print(f"{index}. {claim}")
