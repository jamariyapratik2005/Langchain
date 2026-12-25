"""
Session 4 (LangChain GenAI Projects) | Task 3
Pure-Python fee calculator for Pragati Tech & Coaching Academy (no LLM arithmetic).
"""

CLASS_NAME = "Pragati Tech & Coaching Academy"

# 3 courses with monthly fee_inr and 3 batch timings (used across memory + fee tool chatbot)
COACHING_FACTS = {
    "class_name": CLASS_NAME,
    "courses": {
        "Python & SQL Foundation": {
            "monthly_fee_inr": 2500,
            "recommended_months": 3,
            "level": "Beginner",
        },
        "Data Analytics Bootcamp": {
            "monthly_fee_inr": 3500,
            "recommended_months": 4,
            "level": "Intermediate",
        },
        "Applied GenAI & LangChain": {
            "monthly_fee_inr": 4200,
            "recommended_months": 3,
            "level": "Advanced",
        },
    },
    "batch_timings": {
        "Morning Batch": "7:30 AM to 9:30 AM (Monday to Friday)",
        "Afternoon Batch": "2:00 PM to 4:00 PM (Monday to Friday)",
        "Evening Batch": "6:30 PM to 8:30 PM (Monday to Saturday)",
    },
    "discount_policy": (
        "10% discount if 1 or more siblings are enrolled, plus an additional 5% discount "
        "if enrolling for 3 or more months (discounts add up to at most 15% and apply once)."
    ),
}

_COURSE_LOOKUP = {name.lower(): name for name in COACHING_FACTS["courses"]}
_COURSE_ALIASES = {
    "python": "Python & SQL Foundation",
    "python and sql": "Python & SQL Foundation",
    "python & sql": "Python & SQL Foundation",
    "data analytics": "Data Analytics Bootcamp",
    "analytics": "Data Analytics Bootcamp",
    "genai": "Applied GenAI & LangChain",
    "langchain": "Applied GenAI & LangChain",
    "applied genai": "Applied GenAI & LangChain",
}


def resolve_course_name(course: str) -> str:
    """Resolve a course name (case-insensitive) against COACHING_FACTS['courses']."""
    if not isinstance(course, str) or not course.strip():
        raise ValueError("Course name must be a non-empty string.")
    key = " ".join(course.strip().lower().split())
    if key in _COURSE_LOOKUP:
        return _COURSE_LOOKUP[key]
    if key in _COURSE_ALIASES:
        return _COURSE_ALIASES[key]
    for canonical_low, canonical in _COURSE_LOOKUP.items():
        if key in canonical_low or canonical_low in key:
            return canonical
    valid = ", ".join(COACHING_FACTS["courses"].keys())
    raise ValueError(f"Unknown course '{course}'. Available courses: {valid}.")


def calculate_fee(course: str, months: int, siblings_enrolled: int) -> int:
    """
    Calculate the total tuition fee in whole INR rupees (pure Python arithmetic; no LLM).
    Rules:
      - Look up monthly fee_inr for `course` and multiply by `months`.
      - Give a 10% discount if `siblings_enrolled` >= 1.
      - Give a further 5% discount if `months` >= 3.
      - Discounts add up (e.g., 10% + 5% = 15%) and apply once to the gross total.
      - Return the final total rounded to the nearest whole rupee (int).
    """
    canonical_course = resolve_course_name(course)

    if isinstance(months, bool) or int(months) <= 0:
        raise ValueError(f"months must be a positive integer (got {months}).")
    if isinstance(siblings_enrolled, bool) or int(siblings_enrolled) < 0:
        raise ValueError(f"siblings_enrolled must be >= 0 (got {siblings_enrolled}).")

    m = int(months)
    s = int(siblings_enrolled)

    monthly_fee = COACHING_FACTS["courses"][canonical_course]["monthly_fee_inr"]
    gross_total = monthly_fee * m

    discount_pct = 0
    if s >= 1:
        discount_pct += 10
    if m >= 3:
        discount_pct += 5

    net_total = gross_total * (100 - discount_pct) / 100.0
    return int(round(net_total))


def _calculate_fee_for_agent(course: str, months: int, siblings_enrolled: int = 0) -> str:
    """Wrapper returning a formatted string with the exact calculate_fee() integer result."""
    try:
        canonical = resolve_course_name(course)
        monthly_fee = COACHING_FACTS["courses"][canonical]["monthly_fee_inr"]
        total_inr = calculate_fee(canonical, int(months), int(siblings_enrolled))
        discount_pct = (10 if int(siblings_enrolled) >= 1 else 0) + (5 if int(months) >= 3 else 0)
        return (
            f"Course: {canonical} | Monthly Fee: Rs {monthly_fee} | Months: {int(months)} | "
            f"Siblings Enrolled: {int(siblings_enrolled)} | Total Discount: {discount_pct}% | "
            f"Final Total Fee: Rs {total_inr}"
        )
    except Exception as exc:
        return f"Fee calculation error: {exc}"


def get_calculate_fee_tool():
    """Return the registered LangChain StructuredTool named 'calculate_fee'."""
    from langchain_core.tools import StructuredTool

    return StructuredTool.from_function(
        func=_calculate_fee_for_agent,
        name="calculate_fee",
        description=(
            "Calculate the exact total course fee in INR for a given course "
            "('Python & SQL Foundation', 'Data Analytics Bootcamp', or 'Applied GenAI & LangChain'), "
            "number of months (int), and siblings_enrolled (int >= 0). "
            "Applies 10% sibling discount and 5% discount for 3+ months automatically."
        ),
    )


try:
    calculate_fee_langchain_tool = get_calculate_fee_tool()
except ImportError:
    calculate_fee_langchain_tool = None
