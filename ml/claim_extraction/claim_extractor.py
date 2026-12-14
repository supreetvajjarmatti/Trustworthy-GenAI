
import spacy

# Load the English NLP model
nlp = spacy.load("en_core_web_sm")


def extract_claims(text):
    """
    Extract individual factual claims from an LLM-generated response.

    Currently supports:
    1. Individual sentences.
    2. Coordinated clauses joined by conjunctions.
    """

    if not text or not text.strip():
        return []

    doc = nlp(text)
    claims = []

    for sentence in doc.sents:

        # Find a coordinated clause
        second_clause = next(
            (
                token for token in sentence
                if token.dep_ == "conj"
                and token.i > sentence.start
            ),
            None
        )

        # If no coordinated clause is found,
        # keep the complete sentence as one claim.
        if second_clause is None:
            claims.append(sentence.text.strip())
            continue

        # Find the subject of the second clause
        subject = next(
            (
                token for token in sentence
                if token.dep_ in ("nsubj", "nsubjpass", "compound")
                and token.i < second_clause.i
                and token.head == second_clause
            ),
            None
        )

        # If the subject cannot be identified,
        # retain the original sentence.
        if subject is None:
            claims.append(sentence.text.strip())
            continue

        split_position = subject.left_edge.idx

        # Extract the first claim
        first_claim = text[
            sentence.start_char:split_position
        ].strip()

        first_claim = first_claim.removesuffix(", and").strip()
        first_claim = first_claim.removesuffix(",").strip()

        # Extract the second claim
        second_claim = text[
            split_position:sentence.end_char
        ].strip().lstrip(",;")

        if first_claim:
            claims.append(first_claim.rstrip(".") + ".")

        if second_claim:
            claims.append(second_claim.rstrip(".") + ".")

    # Capitalize the first letter of each claim
    claims = [
        claim[0].upper() + claim[1:]
        for claim in claims if claim
    ]

    return claims


if __name__ == "__main__":

    sample_response = """
    India is a country in Asia, and New Delhi is its capital.
    The Earth revolves around the Sun, and the Moon revolves around the Earth.
    Water boils at 100 degrees Celsius at sea level.
    """

    claims = extract_claims(sample_response)

    print("Extracted Atomic Claims:")

    for index, claim in enumerate(claims, start=1):
        print(f"{index}. {claim}")
