
import spacy

nlp = spacy.load("en_core_web_sm")


def extract_claims(text):
    """
    Extract individual claims from input text.
    Handles sentence splitting and basic coordinated clauses.
    """

    doc = nlp(text)
    claims = []

    for sentence in doc.sents:

        sentence_claims = []
        split_position = None
        second_clause_start = None

        # Identify coordinated independent clauses
        for token in sentence:

            if token.dep_ == "conj" and token.pos_ in ("VERB", "AUX"):

                subjects = [
                    child for child in token.children
                    if child.dep_ in ("nsubj", "nsubjpass")
                ]

                if not subjects:
                    continue

                subject = subjects[0]

                conjunctions = [
                    child for child in token.head.children
                    if child.dep_ == "cc"
                    and child.i < subject.i
                    and child.i > token.head.i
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
            sentence_claims.append(sentence.text.strip())

        claims.extend(
            claim for claim in sentence_claims if claim
        )

    return claims


if __name__ == "__main__":

    sample_text = (
        "India is a country in Asia, "
        "and New Delhi is its capital."
    )

    extracted_claims = extract_claims(sample_text)

    print("\nEXTRACTED CLAIMS")

    for index, claim in enumerate(extracted_claims, start=1):
        print(f"{index}. {claim}")
