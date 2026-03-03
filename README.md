# Jira Complaint Classifier

**Author:** Avyuktha Mattupalli. All code in this repository is my own work.

**Model:** Claude 3.7 Sonnet (Anthropic) via internal API

**Attribution:** The underlying LLM is Anthropic's Claude. The API endpoint (`api.geneai.thermofisher.com`) is an internal Thermo Fisher wrapper. The HTML parsing, prompt design, classification logic, consensus mechanism, and evaluation framework are entirely my own work. The DistilBERT baseline in Phase 1 used Hugging Face's pretrained model fine-tuned on labeled ticket data I prepared.


## What This Is

This project automates QA complaint escalation decisions on Jira support tickets at Thermo Fisher Scientific. It went through 14 model iterations across three development phases over Summer 2025, starting from a DistilBERT keyword classifier and ending with a Claude-powered consensus classifier evaluated on 218 real tickets.

The final system achieves 91.3% precision, 95.5% recall, and 93.3% F1 on a ground-truth labeled dataset of 218 tickets (22 confirmed complaints). It reduces estimated analyst review time by roughly 73%, from 9.1 hours to 2.4 hours per batch.

The code in this repository is the Phase 3 final model (Model 14).


## The Problem

Thermo Fisher's QA team manually reviewed Jira tickets each week to identify formal complaint escalations, a regulated process with real compliance consequences if complaints are missed. A ticket qualifies only if it describes a confirmed software defect in a diagnostic product, or a confirmed cybersecurity vulnerability. LDT/RUO issues, customer questions about data interpretation, and KOL feedback are explicit non-complaints regardless of how they are worded.

The problem was not that the criteria were unclear. The problem was that applying them consistently across reviewers at scale was hard: different people reached different conclusions on borderline tickets, decisions were not auditable, and the manual process did not scale across thousands of tickets.


## How It Evolved

**Phase 1: Prototype (Model 1, June 2025)**

HTML parsing with BeautifulSoup and regex to extract ticket content, followed by a keyword heuristic to create training labels, and a fine-tuned DistilBERT binary classifier. This worked for catching urgent or frustrated language but had no understanding of the actual QA criteria. It produced false positives on anything that sounded like a complaint without being one under the formal definition.

**Phase 2: Intelligence (Models 2 to 8, Late June to July 2025)**

Replaced the ML classifier with Claude via the internal API. Introduced structured context building, JSON-formatted outputs, and the escalation criteria as an explicit prompt. Added category and urgency fields. This phase resolved the criteria-understanding problem but had consistency issues on borderline tickets.

**Phase 3: Reliability (Models 9 to 14, July to August 2025)**

Hardened the system around consistency and auditability. Added consensus voting across 3 to 5 runs per ticket, regex robustness improvements for the HTML parser, guardrails for parse failures, audit logging, and the confidence and rationale fields. The exclusion categories (LDT/RUO, KOL feedback, data interpretation) were made explicit in the prompt after Phase 2 produced false positives on research-only defects. This is the version in this repository.


## Results

Evaluated on 218 Jira tickets with QA-confirmed ground truth labels (22 actual complaints).

| Metric | Score |
|---|---|
| Precision | 91.3% (21/23) |
| Recall | 95.5% (21/22) |
| Accuracy | 98.2% (215/218) |
| F1 | 93.3% |

The confusion matrix: TP = 21, FP = 2, FN = 1, TN = 194.

Of the 218 tickets, 203 reached 5/5 consensus (fully unanimous), 12 reached 4/5, and 3 reached 3/5. The 15 low-consensus tickets (6.9%) were flagged for manual review. In a compliance context, surfacing that 6.9% is more valuable than silently deciding them. Those are exactly the edge cases a human should see.

Analyst time estimate: full manual review of 218 tickets at 2.5 minutes each is roughly 9.1 hours. With the classifier handling the 160 high-confidence tickets automatically and humans reviewing only the 58 flagged or uncertain ones, the estimate drops to about 2.4 hours, a 73% reduction.


## Project Structure

```
jira-complaint-classifier/
    complaint_classifier.py
    requirements.txt
    README.md
```

Everything lives in one file. This ran in Google Colab during development, and splitting across modules would have added friction without benefit for a single-script workflow. If adapted for production, the natural splits are a parser module, a classifier module, and a data models file.


## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Set your API key as an environment variable. Credentials are never hardcoded.

In a terminal:
```bash
export CLAUDE_API_KEY="your_key_here"
```

In Google Colab:
```python
import os
os.environ["CLAUDE_API_KEY"] = "your_key_here"
```

The API endpoint (`api.geneai.thermofisher.com`) is an internal Thermo Fisher endpoint and is not publicly accessible. To adapt this for a different setup, update `API_URL` and `HEADERS` at the top of `complaint_classifier.py`. Everything else is endpoint-agnostic.


## Running It

Open `complaint_classifier.py` in a Colab cell or use `%run complaint_classifier.py`. Upload a Jira HTML export when prompted and choose a classification mode.

Example output:

```
Classifying PROJ-4821 (312 words) [1/218]
  Consensus: 100%

Ticket    : PROJ-4821
Title     : Sequencing run fails on Dx software v3.2 after update
Result    : formal complaint
Confidence: high  |  Urgency: high  |  Category: Software Defect
Rationale : Confirmed defect in diagnostic software version affecting run integrity.
Consensus : 100% across 5 runs

Total tickets analyzed  : 218
Formal complaints       : 21
Flagged for review      : 15
```

**What is runnable without the internal API**

The HTML parsing, ticket data model, context builder, response parser, and output formatting all work independently. To test the parsing layer:

```python
parser = JiraHTMLParser()
ticket = parser._parse_block(sample_text, "PROJ-1234")
context = build_context(ticket)
print(context)
```

Mock `call_api()` to test the full classification pipeline without an endpoint.


## Key Design Choices

**Typed dataclasses over raw dicts**

`TicketData`, `ClassificationResult`, and `ConsensusResult` are all typed dataclasses rather than plain dicts. This means field access is explicit, typos fail loudly rather than returning None silently, and `__repr__` is available for free when debugging parse failures. `TicketData` has an `is_parseable()` method that checks whether a ticket has enough content to be worth classifying. Tickets that fail this check are logged and skipped rather than sent to the model.

**One prompt, one place**

Both `classify_single()` and `classify_consensus()` call `build_prompt()`, which wraps a single module-level template. An earlier version had the prompt duplicated in each function. During development the exclusion criteria were updated in one copy and not the other, which produced inconsistent results for a full day before the cause was found.

**Why consensus exists alongside temperature 0**

Temperature 0 makes the model very consistent. The purpose of running multiple calls is not to fix unreliability. It is that when runs do disagree at temperature 0, that disagreement is a meaningful signal: the ticket almost certainly sits on a real boundary in the criteria. The 15 tickets flagged in the evaluation (6.9%) were genuinely the hardest cases. Surfacing them rather than deciding quietly is the right behavior for a compliance tool.

**Explicit exclusions in the prompt**

Phase 2 produced false positives on LDT/RUO tickets. The model would correctly identify a software defect but classify it as a complaint without recognizing that the affected product was research-only. Adding the exclusion categories as a named section with examples, rather than leaving them implied by the positive criteria, resolved this entirely.

**API timeout**

A 30-second timeout is set on every API call. Without it, a single slow response blocks the rest of the batch indefinitely, which in practice happened once during development and required manually restarting the session.


## Limitations

The parser is written around Jira's specific HTML export format. A different Jira configuration will likely break the regex patterns in `_parse_block()`.

Comments are truncated to 1000 characters each. This keeps prompt length reasonable but long comment threads may lose context.

There is no file output. Results print to console only. A CSV export is the most obvious missing piece for a real deployment.

The 218-ticket evaluation was done on one division's tickets. Performance on tickets from other divisions with different terminology and issue types is not characterized.


## Next Steps

The most pressing addition is CSV export so results can be shared and reviewed without reading console output. After that, proper unit tests for the parser against anonymized HTML fixtures, and an accuracy measurement against tickets from a second division to check whether the model generalizes. The longer-term version of this plugs into the Jira API directly and runs on new tickets as they are created rather than on batch exports.
