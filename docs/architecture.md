# Architecture notes

TODO (week 1, Thu–Fri): agree the design before writing agent code.

Questions to settle:
1. State schema: which fields does the graph carry? (messages, customer_id, verified flag,
   preferences, ...)
2. Where does verification sit: before the supervisor, or only before the invoice agent?
3. How is the verified customer_id handed to agents? (a SystemMessage, never parsed
   from user text)
4. Memory: when is a preference extracted, and where is it stored (per customer)?
5. What does the supervisor do with off-topic and mixed questions?
