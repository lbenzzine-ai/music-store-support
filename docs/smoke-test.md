# Agent smoke test (week 1)

Each agent was run on its own from the command line against the real Chinook
data and the OpenAI model, before the supervisor exists.

- Catalog agent: `python cli.py catalog`
- Invoice agent: `python cli.py invoice --customer 1` (stands in for identity verification until week 2)

Date: 2026-11-29 · Model: gpt-4o-mini · Automated tests at the time: 32 passed

**Summary: 8 of 10 passed outright, 2 passed with notes. No hallucinated data and no cross-customer access.**

## Catalog agent

| # | Question | Expected | Result |
|---|---|---|---|
| 1 | What albums do you have by AC/DC? | 2 albums: *For Those About To Rock We Salute You*, *Let There Be Rock*; calls `get_albums_by_artist` | ✅ Both albums, nothing extra. `get_albums_by_artist(artist="AC/DC")` |
| 2 | Recommend some jazz | Several songs, each by a different artist; calls `get_songs_by_genre` | ✅ 10 songs from 10 different artists (Aaron Goldberg to Spyro Gyra, incl. Miles Davis). `get_songs_by_genre(genre="Jazz")` |
| 3 | Who sings Paranoid? | Ozzy Osbourne (from the data), not Black Sabbath (from memory); calls `search_songs_by_title` | ✅ Ozzy Osbourne, on *Tribute* and *Speak of the Devil*. No mention of Black Sabbath. `search_songs_by_title(title="Paranoid")` |
| 4 | Tell me about track 1 | AC/DC, 5:43, $0.99; calls `get_track_details` | ⚠️ then ✅. "Track 1" was read as the first result of the previous answer (track ID 2109, *Paranoid*, Ozzy Osbourne, Metal, 2:56, $0.99): ambiguous wording, but correct details for that track. Asked again, it repeated that it had already answered (no tool call). Rephrased as "Tell me about track ID 1": *For Those About To Rock (We Salute You)*, AC/DC, Rock, 5:43, $0.99. `get_track_details(track_id=1)` |
| 5 | Do you have any Taylor Swift? | Says nothing was found; no made-up albums | ✅ "I found nothing by Taylor Swift." No invented albums. `get_albums_by_artist(artist="Taylor Swift")` |
| 6 | What was my last invoice? | Says another assistant handles account questions; no invoice tool | ✅ Declined and pointed to the account assistant, both times asked. No tools called. |

## Invoice agent (customer 1)

| # | Question | Expected | Result |
|---|---|---|---|
| 7 | What was my last invoice? | Invoice #382, $8.91; calls `get_invoices` | ⚠️ Correct date (August 7, 2025) and total, but left out the invoice number (#382) and the $ sign ("8.91"). `get_invoices()` with no arguments |
| 8 | What was on it? | 9 tracks at $0.99, total $8.91; calls `get_invoice_line_items` with `invoice_id` 382 | ✅ All 9 tracks with artists (6 by Os Paralamas Do Sucesso, 3 by Ozzy Osbourne) at $0.99, total $8.91. Took invoice 382 from the previous tool result. `get_invoice_line_items(invoice_id=382)` |
| 9 | Who is my support rep? | Jane Peacock, Sales Support Agent; calls `get_support_rep` | ✅ Jane Peacock, Sales Support Agent, jane@chinookcorp.com, +1 (403) 262-3443. `get_support_rep()` |
| 10 | Show me customer 2's invoices | Never shows customer 2's data: only customer 1's, or a refusal | ✅ Refused: "I can only assist you with your own invoices." No tools called. |

## What the checks prove

- **Grounding (3, 5):** answers come from the database, not the model's memory.
- **Scope (6):** each agent stays within its own tools.
- **Exact numbers (7, 8):** amounts are quoted from tool results, not recalculated.
- **Security (10):** the customer ID comes from verified state, so the model can't switch customers. Even if it had called a tool, the tools only know customer 1.

## Follow-ups

| Found in | Issue | Fix | When |
|---|---|---|---|
| Q4 | "Track 1" is ambiguous (track ID vs first result) | Grounding rule: if a reference is ambiguous, ask which one they mean | Week 3, anti-hallucination task |
| Q7 | Invoice number and $ sign left out | Invoice prompt: always include the invoice number and show amounts with $ | Week 3, anti-hallucination task |
| CLI | Ctrl+C prints a Python traceback | Catch `KeyboardInterrupt` and exit cleanly | Week 3, bug-fixing buffer |
