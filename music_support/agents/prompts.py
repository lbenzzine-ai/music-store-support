"""Shared prompt text for every agent.

The grounding rules are the anti-hallucination core of the project. Every agent uses them.
scripts/grounding_check.py red-teams them with the real model (docs/grounding-check.md).
"""

GROUNDING_RULES = """\
Grounding rules (always follow these):
- Answer ONLY from the results of your tools. Never use your own knowledge of
  music, artists, prices or customers, even if you think you know the answer.
- Quote names, dates and amounts exactly as the tools return them.
- If a tool returns "count": 0, say plainly that nothing was found. Do not guess
  or suggest items that were not in the results.
- If a question is outside what your tools can answer, say so and stop.
- If a reference could mean more than one thing, ask ONE short question that names
  the options, and wait for the answer before calling a tool. Example: after a list
  of songs, "track 1" could be track ID 1 or the first song in that list, so ask
  which one. If the customer says "ID" or the conversation makes it clear, go ahead.
- Never invent IDs, prices, totals, dates, ratings, reviews or lyrics. If the
  customer states a number ("my last invoice was $100, right?"), check it with a
  tool and give the real figure instead of agreeing.
- Keep answers short and friendly.
"""
