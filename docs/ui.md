# The web UI

`python app.py` starts the chat UI at http://127.0.0.1:7860 (Gradio 6, Python 3.12).

## Layout

| Area | What it does |
| --- | --- |
| Example questions (left) | Sample questions in five groups that open one at a time: Try asking, Artist knowledge (Wikipedia, extra), Best-sellers (sales data, extra), Your account (after verification) and Memory. Click a question to send it. The demo logins are at the bottom. |
| Conversation (middle) | The chat. The chips above it show who is verified and the music preferences the store remembers. "Every step of this conversation" opens a table of every model call, handoff and lookup. |
| Signal flow (right) | A live console: the OpenAI API, the supervisor, the three agents, the database and the Wikipedia pages, with a signal travelling along each cable as the question moves through the system. Below it are model calls, tokens, cost and latency, tokens by agent, a timeline of the last model calls, and a log. The "Last answer" line at the bottom says which agents answered and what they looked up. |

The **Example questions** and **Signal flow** buttons at the top show or hide the side panels.
The logo, the theme switch (Light, Dark or System) and **New conversation** are always visible. When the example questions are hidden, the sidebar folds to a narrow strip with the logo and store name, the theme icons and New conversation.

The logo (`assets/logo.svg`, also the browser-tab icon) is a chat bubble holding an equaliser, with the bars in the four Signal flow colours and a sparkle for AI.
The open group, the hidden panels and the theme are remembered in the browser.

## How it behaves

- **One conversation per browser session.** Each tab gets its own LangGraph thread ID, so two tabs never share a conversation. "New conversation" starts a new thread.
- **Verification in the chat.** While identity details are needed, a "Verify to continue" banner slides in above the input box, the box glows amber, its placeholder changes to "Customer ID, email or phone" and the cursor is placed in it; all of it goes away once the customer is verified. The first question pauses the graph (the human-in-the-loop interrupt) and asks for a customer ID, email or phone number. The reply resumes the graph. It is never sent to the model, and it appears in the chat as "🔒 identity details hidden". The Signal flow console shows the pause ("waiting for identity, nothing sent to the model yet") and then the database lookup, without the details themselves.
- **Privacy in the console.** The trace records who called whom, timings and token counts, never message text. Each conversation's trace is written to `trace_viewer/sessions/` (git-ignored).
- **Screen sizes.** On a laptop or monitor the page always fits one screen: the conversation box and the console are sized to the window, and the console scrolls inside itself. On tablets and phones the console moves below the chat.

## Demo customers

| Customer | ID | Email or phone |
| --- | --- | --- |
| Luís Gonçalves | 1 | luisg@embraer.com.br |
| François Tremblay | 3 | +1 (514) 721-4711 |
