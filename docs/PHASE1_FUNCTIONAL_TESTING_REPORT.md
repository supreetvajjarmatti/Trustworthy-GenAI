# Phase 1 — Functional Testing Report

**Project:** Trustworthy and Reliable Generative AI  
**System:** Claim-Level Verification System  
**Testing date:** 19 December 2026

## 1. Testing Objective

The purpose of Phase 1 functional testing is to examine whether the proposed system can extract atomic claims, retrieve external evidence, assess evidence quality, perform Natural Language Inference (NLI), identify contradictions and produce claim-level verification decisions.

The system uses three possible decisions:

- **Supported:** Retrieved evidence provides sufficient support.
- **Flagged:** Strong contradictory evidence is identified.
- **Abstained:** Evidence is insufficient, conflicting or unsuitable for a reliable decision.

## 2. Test Cases and Results

| Test | Input category | Expected result | Actual result | Status |
|---|---|---|---|---|
| 1 | True factual claim | Supported | Supported | Partial |
| 2 | False factual claim | Flagged | Flagged | Passed |
| 3 | Time-sensitive claim | Supported, subject to freshness | Supported | Partial |
| 4 | Subjective comparison | Abstained | Abstained | Passed |
| 5 | Multiple atomic claims | Both Supported | Both Supported | Passed |

### Test 1 — True factual claim

**Input:** Python is an interpreted, high-level programming language.

**Actual decision:** Supported.

**Observations:**
- The system extracted one atomic claim.
- Evidence retrieval and NLI verification completed successfully.
- Strong entailment was identified for the interpreted-language property.
- The high-level-language evidence received a high neutral score rather than strong entailment.

**Limitation:** The system classified the complete claim as Supported even though strong support was not established for every property.

**Status:** Partial — multi-property verification needs improvement.

### Test 2 — False factual claim

**Input:** Python is a low-level programming language.

**Actual decision:** Flagged.

**Observations:**
- The system retrieved evidence identifying Python as a high-level programming language.
- The strongest contradictory evidence received a contradiction score of 99.97%.
- Conflict analysis identified one potential genuine conflict.
- The final decision was Flagged.

**Limitation:** Evidence diversity and diagnostic support scores need improvement.

**Status:** Passed — functional detection of a false claim.

### Test 3 — Time-sensitive claim

**Input:** The current Prime Minister of India is Narendra Modi.

**Actual decision:** Supported.

**Observations:**
- The temporal-validity module correctly identified the claim as time-sensitive.
- Retrieved evidence included statements describing Narendra Modi as the incumbent Prime Minister.
- Strong supporting NLI scores were obtained.
- The system identified that publication-date metadata was unavailable.

**Limitation:** The system could not establish the freshness of retrieved evidence. Therefore, the Supported decision does not independently demonstrate temporal validity.

**Status:** Partial — temporal freshness verification needs improvement.

### Test 4 — Subjective comparison

**Input:** Java is better than Python.

**Actual decision:** Abstained.

**Observations:**
- The system detected a comparative claim.
- It identified Java and Python as the comparison entities.
- It identified that the comparison lacked a measurable evaluation criterion.
- The system abstained instead of making an unsupported superiority decision.

**Limitation:** Dedicated metric-based comparison verification is not yet implemented.

**Status:** Passed — appropriate abstention for an undefined subjective comparison.

### Test 5 — Multiple atomic claims

**Input:** India is a country in Asia, and New Delhi is its capital.

**Actual decision:** Supported.

**Observations:**
- The system extracted two atomic claims.
- Each claim was independently processed through evidence retrieval and verification.
- Both claims received Supported decisions.
- The overall decision was correctly generated as Supported.

**Limitation:** Pronoun resolution for the word "its" is not explicitly implemented. Evidence independence also needs improvement.

**Status:** Passed — functional multi-claim processing.

## 3. Overall Testing Observations

The initial functional tests demonstrate that the prototype can:

1. Extract atomic factual claims from input text.
2. Retrieve relevant external evidence.
3. Apply NLI-based entailment and contradiction analysis.
4. Perform preliminary evidence sufficiency assessment.
5. Identify time-sensitive claims.
6. Detect certain potential evidence conflicts.
7. Abstain from unsupported subjective comparisons.
8. Generate individual and overall verification decisions.

## 4. Identified Limitations

The following limitations were observed during testing:

1. Multi-property claims are not yet verified independently at the property level.
2. Publication-date metadata is unavailable for temporal freshness assessment.
3. Source credibility scores are provisional and have not been empirically validated.
4. Evidence sufficiency relies on simple relevance and article-count thresholds.
5. Multiple articles from the same provider do not establish source independence.
6. Pronoun and contextual reference resolution is limited.
7. NLI scores are not calibrated probabilities of factual correctness.
8. Comparison verification requires measurable criteria and dedicated evaluation methods.

## 5. Conclusion of Functional Testing

The Phase 1 prototype successfully executed five initial functional test cases covering true factual claims, false factual claims, time-sensitive claims, subjective comparisons and multiple atomic claims.

Three tests achieved their intended functional outcomes without the major limitations identified in this testing stage. Two tests exposed important limitations requiring further investigation.

These results demonstrate preliminary functional feasibility. They do not establish scientific validity, generalization across datasets or reliable hallucination detection in all situations.

Further improvements and systematic evaluation using suitable benchmark datasets are required in the subsequent development phase.
