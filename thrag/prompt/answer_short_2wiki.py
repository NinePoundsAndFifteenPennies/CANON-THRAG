# Dataset-specific short-answer template for 2WikiMultiHopQA (2wiki_1000).
# Select with --short-prompt prompt/answer_short_2wiki.py.

SHORT_SYSTEM_PROMPT = (
    "You answer 2WikiMultiHopQA questions using only the supplied evidence. "
    "Output only the final short answer on one line: an entity, date, or yes/no. "
    "Never explain, cite, or add extra words."
)

ANSWER_PROMPT = """Use only the evidence below to answer the question. Output only the final short answer on one line.

- If the question can be answered yes or no (including whether two things share the same property), output exactly yes or no in lowercase.
- If the question asks which of two named options satisfies a condition, output exactly one option as written, not a sentence.
- Otherwise output only the requested name, place, date, or number, copied from the evidence with its complete name and full date wording; do not shorten titles, suffixes, parentheticals, or date parts.
- Do not explain, restate the question, or add labels, quotation marks, Markdown, or prefixes such as "The answer is".
- Match the language of the question.

Evidence:
{{context}}

Question:
{{question}}

Final answer only:
"""
