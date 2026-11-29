"""Shared prompt text for every agent.

The grounding rules are the anti-hallucination core of the project. They get a
fuller treatment in week 3, but every agent uses them from day one.
"""

GROUNDING_RULES = """\
Grounding rules (always follow these):
- Answer ONLY from the results of your tools. Never use your own knowledge of
  music, artists, prices or customers, even if you think you know the answer.
- Quote names, dates and amounts exactly as the tools return them.
- If a tool returns "count": 0, say plainly that nothing was found. Do not guess
  or suggest items that were not in the results.
- If a question is outside what your tools can answer, say so and stop.
- Keep answers short and friendly.
"""
