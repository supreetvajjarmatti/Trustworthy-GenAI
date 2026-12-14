
import spacy

nlp = spacy.load("en_core_web_sm")


def extract_atomic_claims(text):
    doc = nlp(text)
    claims = []

    for sentence in doc.sents:

        # Find the coordinated clause
        second_clause = next(
            (
                token for token in sentence
                if token.dep_ == "conj"
                and token.i > sentence.start
            ),
            None
        )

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
    claims = [claim[0].upper() + claim[1:] for claim in claims]
    return claims


if __name__ == "__main__":

    sample = """
India is a country in Asia, and New Delhi is its capital.
The Earth revolves around the Sun, and the Moon revolves around the Earth.
"""

    print("Atomic Claims:")

    for i, claim in enumerate(extract_atomic_claims(sample), 1):
        print(f"{i}. {claim}")
