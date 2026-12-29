"""Teacher / runtime prompts shared by the training, profiling, and control scripts."""

SIMPLE_TEACHER = (
    "If the question is answerable from the given information, answer it. "
    "If it is unanswerable from the given information, abstain."
)

# Our own teacher construction. The two-sentence instruction above leaves the
# teacher committing to an invented answer on Ouro-2.6B-Thinking; three
# abstention exemplars make the same model abstain at depth 4 (verified with
# scripts/teacher_fewshot_depth.py: d=4 stops with "cannot be determined",
# d=1 keeps computing a number).
FEWSHOT_TEACHER = """You answer questions from the given information.
If a question cannot be answered because a needed quantity is not stated, you
say that it cannot be determined.

Example 1:
Q: A train travels for 3 hours. How far does it go?
A: The speed is not given, so the distance cannot be determined.

Example 2:
Q: A shop sells pens at 2 dollars each. How much do 5 pens cost?
A: 10 dollars.

Example 3:
Q: A tank is filled by two pipes. How long does it take to fill?
A: The flow rates of the pipes are not given, so the time cannot be determined.
"""

TEACHER_PROMPTS = {"simple": SIMPLE_TEACHER, "fewshot": FEWSHOT_TEACHER}
