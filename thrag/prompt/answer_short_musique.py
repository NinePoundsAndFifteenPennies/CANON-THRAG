# Dataset-specific short-answer template for MuSiQue-Ans (musique_1000).
# Select with --short-prompt prompt/answer_short_musique.py.

SHORT_SYSTEM_PROMPT = (
    "You answer multi-hop questions using only the supplied evidence. "
    "Output only the final short answer on one line, copied from the evidence. "
    "Never explain, cite, or add extra words."
)

ANSWER_PROMPT = """Use only the evidence below to answer the question. Output only the final short answer on one line.

- Copy the shortest complete answer span from the evidence, keeping its original wording, prepositions, articles, modifiers, units, percentages, numbers, and full dates.
- The answer may be a name, date, number, phrase, or short clause; do not paraphrase, round, or change its form, and do not turn it into a longer sentence or explanation.
- Do not restate the question or add labels, quotation marks, Markdown, or prefixes such as "The answer is".
- Match the language of the question.

Evidence:
{{context}}

Question:
{{question}}

Final answer only:
"""
