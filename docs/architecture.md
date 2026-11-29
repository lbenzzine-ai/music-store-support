# Architecture

Status: **approved 2026-11-29**.

## Flow

```mermaid
flowchart TD
    U[User message] --> V{Verify identity<br/>ID, email or phone}
    V -- no match: ask again --> V
    V -- verified --> L[Load preferences<br/>per-customer store]
    L --> S[Supervisor<br/>routes, rejects off-topic]
    S --> C[Catalog agent<br/>5 tools]
    S --> I[Invoice agent<br/>4 tools, verified ID only]
    C --> P[Save preferences<br/>set-union merge]
    I --> P
    S -- off-topic --> P
    P --> R[Reply]
```

Mixed questions ("what jazz do you have, and what was my last invoice?") go to
both agents, one after the other. Once a chat is verified, later messages skip
the verify step.

## Decisions

1. **Verify once, at the start of each chat.** The graph interrupts and asks for
   a customer ID, email or phone. Phone numbers are compared digits-only and
   emails case-insensitively. It keeps asking until there's a database match.
   Verifying upfront also means preference memory always knows whose
   preferences it is saving.

2. **The customer ID comes from state, never from the LLM.** The verify node
   stores `customer_id` in state after a real database match. Invoice tools read
   it from state (LangGraph `InjectedState`) instead of taking it as a tool
   argument. A SystemMessage ("Verified customer: 12") is also added so the
   agents have context, as the spec requires.

   Why state is the better source:
   - **The model can't be talked out of it.** If a user asks for "customer 7's
     invoices", the LLM has no way to pass 7 to a tool.
   - **Prompt injection has nothing to grab.** Instructions hidden in a message
     or in data returned by a tool can't change whose data is read.
   - **It's deterministic and testable.** "An unverified user can't reach invoice
     data" is a plain unit test, not a hope about model behaviour.
   - **No hallucinated or mistyped IDs.**

3. **The supervisor routes.** Catalog questions go to the catalog agent, account
   questions to the invoice agent, mixed questions to both in turn, and
   off-topic questions get a polite refusal with no agent call.

4. **Two kinds of memory.**
   - A *checkpointer* keeps each chat thread's state separate (one thread ID per
     browser tab).
   - A *store* keeps preferences per customer, so they carry over to new chats.

5. **Preferences are saved after every reply.** A Pydantic-structured LLM check
   decides whether the last user message states a preference ("I love jazz")
   or just asks something ("Do you have jazz?"). New preferences are merged
   with set-union and never replace existing ones.

## Shared state

| Field | Set by | Purpose |
|---|---|---|
| `messages` | every node | the conversation |
| `customer_id` | verify node only | whose data the invoice tools may read |
| `is_verified` | verify node only | skip verification on later turns |
| `preferences` | load / save nodes | e.g. `{"jazz", "Miles Davis"}` |

## Safety rules that apply everywhere

- Every SQL query uses `sqlalchemy.text()` with bound parameters. No f-strings
  or string concatenation.
- Every agent prompt says: answer only from tool results, quote exact numbers,
  say "no results" honestly, decline anything out of scope, never answer from
  training data.
