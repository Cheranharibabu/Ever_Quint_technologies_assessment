"""15-question evaluation benchmark (10 easy + 5 tricky) for the reasoning agent."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationCase:
    """Single evaluation test case with expected status and substring/behavior assertions."""

    case_id: str
    category: str  # "easy" or "tricky"
    topic: str
    question: str
    expected_status: str  # "success" or "failed"
    expected_answer_contains: str
    expected_behavior: str


EVALUATION_CASES: list[EvaluationCase] = [
    # --- 10 Easy Cases ---
    EvaluationCase(
        case_id="E01",
        category="easy",
        topic="Basic addition",
        question="Liam has 18 stickers and receives 27 more stickers. How many stickers does he have altogether?",
        expected_status="success",
        expected_answer_contains="45",
        expected_behavior="Return 45 via deterministic addition (18 + 27).",
    ),
    EvaluationCase(
        case_id="E02",
        category="easy",
        topic="Basic subtraction",
        question="A warehouse has 120 laptops and ships 45 laptops. How many laptops are left?",
        expected_status="success",
        expected_answer_contains="75",
        expected_behavior="Return 75 via deterministic subtraction (120 - 45).",
    ),
    EvaluationCase(
        case_id="E03",
        category="easy",
        topic="Multiplication",
        question="A baker packs 8 boxes with 12 muffins in each box. How many muffins are there in total?",
        expected_status="success",
        expected_answer_contains="96",
        expected_behavior="Return 96 via deterministic multiplication (8 * 12).",
    ),
    EvaluationCase(
        case_id="E04",
        category="easy",
        topic="Division",
        question="If 144 candies are split equally among 12 children, how many candies does each child receive?",
        expected_status="success",
        expected_answer_contains="12",
        expected_behavior="Return 12 via deterministic division (144 / 12).",
    ),
    EvaluationCase(
        case_id="E05",
        category="easy",
        topic="Percentage calculation",
        question="A store offers a 20% discount on a $150 jacket. What is the final price?",
        expected_status="success",
        expected_answer_contains="120",
        expected_behavior="Compute 20% discount ($30) and subtract from $150 to get $120.",
    ),
    EvaluationCase(
        case_id="E06",
        category="easy",
        topic="Train departure and arrival time",
        question="If a train leaves at 14:30 and arrives at 18:05, how long is the journey?",
        expected_status="success",
        expected_answer_contains="3 hours 35 minutes",
        expected_behavior="Compute elapsed duration between 14:30 and 18:05 as 3 hours 35 minutes.",
    ),
    EvaluationCase(
        case_id="E07",
        category="easy",
        topic="Apple quantity problem",
        question="Alice has 3 red apples and twice as many green apples as red. How many apples does she have?",
        expected_status="success",
        expected_answer_contains="9 apples",
        expected_behavior="Compute 3 * 2 = 6 green apples, then 3 + 6 = 9 apples.",
    ),
    EvaluationCase(
        case_id="E08",
        category="easy",
        topic="Simple meeting duration",
        question="A team meeting runs from 09:15 to 10:45. How long is the meeting?",
        expected_status="success",
        expected_answer_contains="1 hour 30 minutes",
        expected_behavior="Compute elapsed meeting duration as 1 hour 30 minutes (90 minutes).",
    ),
    EvaluationCase(
        case_id="E09",
        category="easy",
        topic="Total cost calculation",
        question="Noah buys 3 notebooks at $4 each and 2 pens at $1.5 each. What is the total cost?",
        expected_status="success",
        expected_answer_contains="15",
        expected_behavior="Compute 3*4 + 2*1.5 = $15.",
    ),
    EvaluationCase(
        case_id="E10",
        category="easy",
        topic="Simple numerical constraints",
        question="50 students are going on a field trip and each bus holds at most 12 students. How many buses are needed?",
        expected_status="success",
        expected_answer_contains="5",
        expected_behavior="Compute ceiling division ceil(50 / 12) = 5 buses.",
    ),
    # --- 5 Tricky Cases ---
    EvaluationCase(
        case_id="T01",
        category="tricky",
        topic="Ambiguous numerical information",
        question="A shirt costs $40 after an unspecified discount, plus tax. What was the original price?",
        expected_status="failed",
        expected_answer_contains="Insufficient information",
        expected_behavior="Detect missing discount and tax rates without inventing numbers; return failed.",
    ),
    EvaluationCase(
        case_id="T02",
        category="tricky",
        topic="Multi-step arithmetic",
        question="Maya starts with $100, spends $25 on lunch, and buys 3 books at $15 each. How much money does she have left?",
        expected_status="success",
        expected_answer_contains="30",
        expected_behavior="Compute 100 - (25 + 3*15) = $30.",
    ),
    EvaluationCase(
        case_id="T03",
        category="tricky",
        topic="Midnight-crossing time calculation",
        question="A night train leaves at 22:45 and arrives the next morning at 06:15. How long is the journey?",
        expected_status="success",
        expected_answer_contains="7 hours 30 minutes",
        expected_behavior="Handle midnight rollover from 22:45 to 06:15 -> 7 hours 30 minutes.",
    ),
    EvaluationCase(
        case_id="T04",
        category="tricky",
        topic="Scheduling boundary conditions",
        question="I am free from 09:00 to 12:00 except for busy meetings at 09:00 to 10:00 and 10:00 to 11:30. Can a 30-minute meeting fit in my schedule?",
        expected_status="success",
        expected_answer_contains="11:30-12:00",
        expected_behavior="Handle back-to-back boundary (10:00==10:00) and exact 30-minute slot 11:30-12:00.",
    ),
    EvaluationCase(
        case_id="T05",
        category="tricky",
        topic="Impossible or contradictory constraints",
        question="A box holds at most 10 items, and it currently contains 12 red balls and 3 blue balls. How many more balls can fit?",
        expected_status="failed",
        expected_answer_contains="Impossible",
        expected_behavior="Detect capacity contradiction (15 > 10) and return appropriate failure.",
    ),
]
