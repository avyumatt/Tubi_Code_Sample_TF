"""
Jira Ticket Complaint Classifier
Author: Avyuktha Mattupalli

Built during an internship at Thermo Fisher Scientific to automate QA complaint escalation
decisions on Jira support tickets. The manual review process was slow and inconsistent:
different reviewers sometimes reached different conclusions on the same ticket, and there
was no audit trail explaining why any given call was made.

This tool encodes those criteria into a structured prompt, runs each ticket through Claude,
and flags anything ambiguous for human review rather than forcing a confident answer when
the evidence does not support one.

The criteria are binary. A ticket qualifies as a formal complaint only if it describes a
confirmed software defect in a diagnostic product, or a confirmed cybersecurity vulnerability.
LDT/RUO issues, customer questions, and KOL feedback do not qualify regardless of how they are worded.

Run in Google Colab. Set CLAUDE_API_KEY as an environment variable before starting. The API
endpoint is Thermo Fisher's internal Claude wrapper. To adapt this for a different provider,
update API_URL and HEADERS at the top.
"""

import os
import re
import time
import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import requests
from bs4 import BeautifulSoup

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# Configuration

CLAUDE_API_KEY = os.environ.get("CLAUDE_API_KEY", "")
if not CLAUDE_API_KEY:
    raise EnvironmentError(
        "CLAUDE_API_KEY is not set.\n"
        "Terminal: export CLAUDE_API_KEY='your_key'\n"
        "Colab:    import os; os.environ['CLAUDE_API_KEY'] = 'your_key'"
    )

API_URL = "https://api.geneai.thermofisher.com/dev/aws-claude-37/chat/completions"
MODEL   = "us.anthropic.claude-3-7-sonnet-20250219-v1:0"
HEADERS = {"api-key": CLAUDE_API_KEY, "Content-Type": "application/json"}

# Anything under 20 characters is almost certainly a parse failure rather than a genuinely sparse ticket. We skip these and log them rather than sending near-empty content to the model.
MIN_DESCRIPTION_LENGTH = 20


# Data model

@dataclass
class TicketData:
    """
    One parsed Jira ticket.

    A dataclass over a plain class because this is purely a container, and getting __repr__ for free is genuinely useful when a parse goes wrong and you need to see exactly what got extracted.
    """
    ticket_id:    str
    title:        str
    status:       str
    priority:     str
    project:      str
    component:    str
    description:  str
    comments:     List[Dict[str, str]]
    reporter:     str
    assignee:     str
    created_date: str
    updated_date: str
    severity:     str
    application:  str

    def is_parseable(self) -> bool:
        """Checks whether a ticket has enough content to be worth classifying. Sending the model a ticket with no description and no comments just produces noise, so we catch these early."""
        has_description = len(self.description.strip()) >= MIN_DESCRIPTION_LENGTH
        has_comments    = len(self.comments) > 0
        return has_description or has_comments

    def word_count(self) -> int:
        """Total words across description and comments. Used in progress logging."""
        all_text = self.description + " " + " ".join(c["content"] for c in self.comments)
        return len(all_text.split())


@dataclass
class ClassificationResult:
    """
    Output from a single model call.

    Typed fields over a raw dict so that accessing a field that does not exist fails loudly rather than silently returning None somewhere downstream.
    """
    is_complaint: str
    confidence:   str
    category:     str
    urgency:      str
    rationale:    str
    parse_error:  bool = False


@dataclass
class ConsensusResult:
    """
    Aggregated output across multiple classification runs.

    consensus_strength is the fraction of runs that agreed on is_complaint: 1.0 is unanimous, 0.67 means two of three agreed. A low score does not mean the answer is wrong — in practice it almost always means the ticket sits on a real boundary in the criteria, which is exactly what you want surfaced for human review rather than decided quietly.
    """
    is_complaint:       str
    confidence:         str
    category:           str
    urgency:            str
    rationale:          str
    consensus_strength: float
    run_count:          int
    individual_runs:    List[ClassificationResult] = field(default_factory=list)

    def needs_review(self, threshold: float = 1.0) -> bool:
        return self.consensus_strength < threshold


# Prompt

# Both classify_single() and classify_consensus() call build_prompt(), so any change to the criteria only needs to happen here. An earlier version had this duplicated in each function. I updated the exclusion list in one copy, missed the other, and spent a day confused about why results were inconsistent.
#
# The NEVER section was added midway through development after seeing false positives on LDT/RUO tickets. The model would correctly spot a software defect and call it a complaint without recognizing the affected product was research-only. Making the exclusions explicit, rather than leaving them implied by the positive criteria, fixed it.

PROMPT_TEMPLATE = """You are a quality analyst applying formal complaint escalation criteria for a regulated diagnostic software company.

FORMAL COMPLAINT (all must be true):
  1. Confirmed software defect: the product is not working as intended or not meeting requirements.
  2. The defect affects a diagnostic (Dx) software version, not just research or LDT/RUO use.
     OR: Confirmed cybersecurity vulnerability from a CIS scan or penetration test.

NEVER a formal complaint:
  - LDT/RUO issues (false positives, false negatives, variant calling, no-calls on research products)
  - Customer questions about data interpretation or workflow
  - KOL feedback (Key Opinion Leader) these follow PM escalation, not QA

Decision logic:
  Confirmed software defect?                   No  -> Not a Complaint
  Affects diagnostic software?                 No  -> Not a Complaint
  Confirmed cybersecurity vulnerability?       Yes -> Formal Complaint
  LDT/RUO or variant calling related?          Yes -> Not a Complaint

Respond in exactly this format, nothing else:
Classification: [Formal Complaint / Not a Complaint]
Confidence: [High / Medium / Low]
Category: [Software Defect / Cybersecurity / LDT-RUO / Customer Support / Data Interpretation]
Urgency: [Low / Medium / High]
Rationale: [One sentence citing the specific criterion that determined the outcome]

Ticket:
{ticket_context}
"""

def build_prompt(ticket_context: str) -> str:
    return PROMPT_TEMPLATE.format(ticket_context=ticket_context)


# Response parsing

def parse_response(text: str) -> ClassificationResult:
    """
    Pulls structured fields out of Claude's plain-text response.

    is_complaint tries several patterns before giving up because Claude occasionally varies its formatting slightly even at temperature=0 — sometimes 'Classification:' appears, sometimes the label just leads the line. The fallback chain handles both without touching the prompt or adding brittle post-processing elsewhere.
    """

    def extract(pattern: str) -> str:
        m = re.search(pattern, text, re.IGNORECASE)
        return m.group(1).strip() if m else ""

    is_complaint = ""
    for pattern in [
        r"classification\s*:?\s*(formal complaint|not a complaint)",
        r"result\s*:?\s*(formal complaint|not a complaint)",
        r"(formal complaint|not a complaint)",
    ]:
        is_complaint = extract(pattern)
        if is_complaint:
            break

    return ClassificationResult(
        is_complaint = is_complaint,
        confidence   = extract(r"confidence\s*:?\s*(high|medium|low)"),
        category     = extract(r"category\s*:?\s*([^\n]+)"),
        urgency      = extract(r"urgency\s*:?\s*(low|medium|high)"),
        rationale    = extract(r"rationale\s*:?\s*(.+)"),
        parse_error  = not is_complaint,
    )


# API

def call_api(ticket_context: str) -> Optional[ClassificationResult]:
    """
    Single API call. Returns None on any failure so callers handle it explicitly.

    temperature=0 keeps outputs consistent across tickets. The 30-second timeout is there because one slow response would otherwise stall the entire batch — that actually happened once during development and required restarting the session.
    """
    payload = {
        "model":       MODEL,
        "messages":    [{"role": "user", "content": build_prompt(ticket_context)}],
        "temperature": 0,
        "max_tokens":  512,
        "top_p":       1,
    }

    try:
        resp = requests.post(API_URL, headers=HEADERS, json=payload, timeout=30)
        if resp.status_code != 200:
            logger.warning(f"API returned {resp.status_code}")
            return None
        content = resp.json()["choices"][0]["message"]["content"]
        return parse_response(content)
    except requests.exceptions.Timeout:
        logger.error("API timed out after 30 seconds")
        return None
    except Exception as e:
        logger.error(f"API call failed: {e}")
        return None


# Classification

def classify_single(ticket_context: str) -> Optional[ClassificationResult]:
    """One call, one result. Fine for clear-cut tickets or quick testing."""
    return call_api(ticket_context)


def classify_consensus(ticket_context: str, num_runs: int = 3) -> ConsensusResult:
    """
    Calls the model multiple times on the same ticket and returns the majority answer.

    This is not about fixing an unreliable model — at temperature=0, Claude is very consistent. The value is in what disagreement between runs actually tells you: it almost always means the ticket is genuinely ambiguous under the criteria. In the final evaluation, every one of the 15 low-consensus tickets turned out to be a real edge case worth reviewing. Surfacing that is more useful than picking a winner and pretending confidence that was not earned.

    The 0.2-second pause between calls is enough to stay clear of rate limits.
    """
    runs: List[ClassificationResult] = []

    for i in range(num_runs):
        result = call_api(ticket_context)
        if result and not result.parse_error:
            runs.append(result)
        if i < num_runs - 1:
            time.sleep(0.2)

    if not runs:
        logger.error("All API calls failed or returned unparseable responses.")
        return ConsensusResult(
            is_complaint="unknown", confidence="", category="",
            urgency="", rationale="", consensus_strength=0.0, run_count=0,
        )

    return _aggregate(runs)


def _aggregate(runs: List[ClassificationResult]) -> ConsensusResult:
    """
    Takes the majority vote across runs, with consensus_strength tracking agreement on is_complaint specifically since that is what the downstream decision actually depends on.

    Rationale comes from the first run that matched the winning label — trying to merge multiple rationales just produces something incoherent, so we pick the clearest one.
    """
    def majority(values: List[str]) -> str:
        c = Counter(v.lower() for v in values if v)
        return c.most_common(1)[0][0] if c else ""

    complaint_values = [r.is_complaint for r in runs]
    winning_label    = majority(complaint_values)
    agreement_count  = Counter(v.lower() for v in complaint_values)[winning_label]

    rationale = next(
        (r.rationale for r in runs if r.is_complaint.lower() == winning_label), ""
    )

    return ConsensusResult(
        is_complaint       = winning_label,
        confidence         = majority([r.confidence for r in runs]),
        category           = majority([r.category for r in runs]),
        urgency            = majority([r.urgency for r in runs]),
        rationale          = rationale,
        consensus_strength = agreement_count / len(runs),
        run_count          = len(runs),
        individual_runs    = runs,
    )


# Ticket context builder

def build_context(ticket: TicketData) -> str:
    """
    Formats a ticket into the plain-text block that goes into the prompt.

    Comments are formatted with author and date rather than concatenated into a blob. A note from someone on the QA team carries different weight than a note from a customer, and that context is worth preserving.
    """
    if ticket.comments:
        comment_block = "\n".join(
            f"[{c['author']} on {c['date']}]: {c['content']}"
            for c in ticket.comments
        )
    else:
        comment_block = "No comments."

    return (
        f"ID: {ticket.ticket_id}\n"
        f"Title: {ticket.title}\n"
        f"Priority: {ticket.priority} | Status: {ticket.status} | Severity: {ticket.severity}\n"
        f"Application: {ticket.application}\n"
        f"Description: {ticket.description}\n"
        f"Comments:\n{comment_block}"
    )


# HTML parser

class JiraHTMLParser:
    """
    Parses a Jira HTML export and returns classified ticket results.

    Jira's export does not use a clean per-ticket HTML structure, so the approach is to strip all markup, find tickets by their [PROJECT-123] ID pattern, and treat the text between two consecutive IDs as one ticket's block. It is not elegant but it works consistently against the actual export format.

    The _extract_* methods use targeted regex rather than a general-purpose parser. Jira's export has enough inconsistencies that building something general would be more code, harder to debug, and probably less reliable in practice.
    """

    TICKET_PATTERN = re.compile(r"\[([A-Z]+-\d+)\]")

    def __init__(self, use_consensus: bool = True, num_runs: int = 3):
        self.use_consensus = use_consensus
        self.num_runs      = num_runs

    def parse_file(self, path: str) -> List[Dict]:
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()

        plain   = BeautifulSoup(raw, "html.parser").get_text()
        matches = list(self.TICKET_PATTERN.finditer(plain))

        if not matches:
            logger.warning("No ticket IDs found. Confirm this is a valid Jira HTML export.")
            return []

        results = []
        for i, match in enumerate(matches):
            ticket_id = match.group(1)
            start     = match.start()
            end       = matches[i + 1].start() if i + 1 < len(matches) else len(plain)

            ticket = self._parse_block(plain[start:end], ticket_id)
            if ticket is None:
                continue

            if not ticket.is_parseable():
                logger.warning(
                    f"{ticket_id}: too little content to classify "
                    f"({len(ticket.description)} char description, "
                    f"{len(ticket.comments)} comments). Skipping."
                )
                continue

            logger.info(f"Classifying {ticket_id} ({ticket.word_count()} words) [{i+1}/{len(matches)}]")
            context = build_context(ticket)

            if self.use_consensus:
                result = classify_consensus(context, self.num_runs)
                flag   = " needs review" if result.needs_review() else ""
                logger.info(f"  Consensus: {result.consensus_strength:.0%}{flag}")
            else:
                result = classify_single(context)
                if result is None:
                    logger.warning(f"  Classification failed for {ticket_id}, skipping.")
                    continue

            results.append({"ticket_id": ticket_id, "title": ticket.title, "result": result})

        return results

    def _extract(self, text: str, pattern: str) -> str:
        m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        return re.sub(r"\s+", " ", m.group(1).strip()) if m else ""

    def _extract_description(self, text: str) -> str:
        m = re.search(
            r"Description\s*\n(.*?)(?=\n\s*(?:Comments|Comment by)|\Z)",
            text, re.DOTALL | re.IGNORECASE,
        )
        return re.sub(r"\s+", " ", m.group(1).strip()) if m else ""

    def _extract_comments(self, text: str) -> List[Dict[str, str]]:
        section = re.search(r"Comments\s*\n(.*)", text, re.DOTALL | re.IGNORECASE)
        if not section:
            return []

        comments = []
        for author, date, content in re.findall(
            r"Comment by\s+([^[]+)\[\s*([^\]]+)\s*\]\s*\n(.*?)(?=Comment by|\Z)",
            section.group(1), re.DOTALL | re.IGNORECASE,
        ):
            body = re.sub(r"\s+", " ", content.strip())
            if body:
                comments.append({
                    "author":  author.strip(),
                    "date":    date.strip(),
                    "content": body[:1000],
                })
        return comments

    def _parse_block(self, block: str, ticket_id: str) -> Optional[TicketData]:
        try:
            title = ""
            for line in block.split("\n")[:5]:
                if ticket_id in line:
                    m = re.search(rf"\[{re.escape(ticket_id)}\]\s*(.+?)(?:Created:|$)", line)
                    if m:
                        title = m.group(1).strip()
                    break

            return TicketData(
                ticket_id    = ticket_id,
                title        = title or f"Ticket {ticket_id}",
                status       = self._extract(block, r"Status:\s*([^\n\r\t]+)"),
                priority     = self._extract(block, r"Priority:\s*([^\n\r\t]+)"),
                project      = self._extract(block, r"Project:\s*([^\n\r\t]+)"),
                component    = self._extract(block, r"Component/s:\s*([^\n\r\t]+)"),
                description  = self._extract_description(block),
                comments     = self._extract_comments(block),
                reporter     = self._extract(block, r"Reporter:\s*([^\n\r\t]+)"),
                assignee     = self._extract(block, r"Assignee:\s*([^\n\r\t]+)"),
                created_date = self._extract(block, r"Created:\s*([^\n\r\t]+)"),
                updated_date = self._extract(block, r"Updated:\s*([^\n\r\t]+)"),
                severity     = self._extract(block, r"Severity of Issue:\s*([^\n\r\t]+)"),
                application  = self._extract(block, r"Application:\s*([^\n\r\t]+)"),
            )
        except Exception as e:
            logger.error(f"Failed to parse block for {ticket_id}: {e}")
            return None


# Output

def print_results(results: List[Dict], use_consensus: bool) -> None:
    complaints   = []
    needs_review = []

    print("\n=== Results ===\n")

    for r in results:
        result = r["result"]
        print(f"Ticket    : {r['ticket_id']}")
        print(f"Title     : {r['title']}")
        print(f"Result    : {result.is_complaint}")
        print(f"Confidence: {result.confidence}  |  Urgency: {result.urgency}  |  Category: {result.category}")
        print(f"Rationale : {result.rationale}")

        if use_consensus and isinstance(result, ConsensusResult):
            print(f"Consensus : {result.consensus_strength:.0%} across {result.run_count} runs")
            if result.needs_review():
                print("  Flagged for manual review (low consensus)")
                needs_review.append(r)

        print()

        if result.is_complaint.lower() == "formal complaint":
            complaints.append(r)

    print("=== Summary ===")
    print(f"Tickets analyzed  : {len(results)}")
    print(f"Formal complaints : {len(complaints)}")

    if use_consensus and needs_review:
        print(f"Flagged for review: {len(needs_review)}")
        for r in needs_review:
            print(f"  {r['ticket_id']}  {r['title']}")


# Entry point

def get_mode() -> Tuple[bool, int]:
    print("\nClassification mode:")
    print("  1  Single run  (one API call per ticket, faster)")
    print("  2  Consensus   (multiple runs per ticket, flags cases where runs disagree)")
    choice = input("Choose 1 or 2: ").strip()

    if choice == "1":
        return False, 1
    elif choice == "2":
        runs = input("Runs per ticket (3 recommended): ").strip()
        n    = int(runs) if runs.isdigit() and int(runs) >= 2 else 3
        return True, n
    else:
        print("Defaulting to consensus mode, 3 runs.")
        return True, 3


if __name__ == "__main__":
    from google.colab import files

    uploaded            = files.upload()
    filename            = next(iter(uploaded))
    consensus, num_runs = get_mode()

    parser  = JiraHTMLParser(use_consensus=consensus, num_runs=num_runs)
    results = parser.parse_file(filename)
    print_results(results, consensus)
