"""Gradio web UI for the music store assistant.

Run:  python app.py      then open http://127.0.0.1:7860

Three columns: a sidebar (new conversation, example questions, demo logins), the
conversation, and a dark "signal flow" console that animates every model call,
handoff and data lookup of this conversation. Each browser tab is its own
conversation. The conversation logic lives in music_support/chat_session.py;
this file is only the interface.
"""

import html
import os
from datetime import datetime
from pathlib import Path

import gradio as gr

from music_support.chat_session import HIDDEN_IDENTITY, TRACE_VIEWER_DIR, ChatSession, Turn
from music_support.config import require_api_key

# Sample questions for the sidebar, grouped by what they show off. The two extras
# (best-sellers and artist knowledge) carry the same colour as their part of the console.
EXAMPLE_GROUPS = [
    (
        "Try asking",
        "",
        "",
        [
            "What albums do you have by AC/DC?",
            "Which songs by Miles Davis do you have?",
            "Do you have the song Enter Sandman?",
            "Recommend some blues songs",
            "What was my last invoice?",
            "Recommend some jazz, and who is my support rep?",
        ],
    ),
    (
        "Artist knowledge",
        "Extra: answers from Wikipedia pages, with the source",
        "wiki",
        [
            "Where are Iron Maiden from?",
            "Who were the members of Led Zeppelin?",
            "What is Queen known for?",
            "Tell me about Miles Davis",
            "Tell me about Black Sabbath",
            "Who recorded the song Paranoid according to Wikipedia?",
            "Tell me about AC/DC, and which of their albums do you sell?",
            "Tell me about the band Arctic Monkeys",
        ],
    ),
    (
        "Best-sellers",
        "Extra: ranked from the store's real sales",
        "db",
        [
            "What's the most listened to album?",
            "What are the best-selling rock albums?",
            "What are the best-selling metal albums?",
            "Top 5 best-selling jazz albums",
        ],
    ),
    (
        "Your account",
        "Only after you're verified",
        "acct",
        [
            "Who is my support rep?",
            "How many invoices do I have?",
            "What tracks were on my last invoice?",
            "What's the most expensive track I've bought?",
        ],
    ),
    (
        "Memory",
        "Tell it your taste, then ask for picks",
        "mem",
        [
            "I love blues and Led Zeppelin",
            "I'm a big fan of heavy metal and Iron Maiden",
            "Recommend something",
            "What music do you know I like?",
        ],
    ),
]
EXAMPLES = [q for _, _, _, questions in EXAMPLE_GROUPS for q in questions]


INTRO = (
    "Hi, I'm the Chinook music store assistant. I can find albums and songs, tell you about "
    "artists, and look up your purchases. Ask anything to start; I'll confirm who you are first."
)

AGENT_NAMES = {
    "catalog_agent": "Catalog",
    "invoice_agent": "Invoice",
    "knowledge_agent": "Knowledge",
    "supervisor": "Supervisor",
}

# ---- look and feel --------------------------------------------------------------

THEME = gr.themes.Base(
    primary_hue="slate",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Instrument Sans"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_md,
).set(
    body_background_fill="#EEF1F5",
    body_text_color="#18212F",
    block_background_fill="#FFFFFF",
    block_border_color="#D9DFE7",
    block_border_width="1px",
    block_shadow="none",
    input_background_fill="#FFFFFF",
    input_border_color="#CBD3DE",
    input_border_color_focus="#18212F",
    button_primary_background_fill="#18212F",
    button_primary_background_fill_hover="#2A3A52",
    button_primary_text_color="#FFFFFF",
    button_secondary_background_fill="#FFFFFF",
    button_secondary_background_fill_hover="#F5F7FA",
    button_secondary_border_color="#D9DFE7",
    button_secondary_text_color="#18212F",
    # dark variants, used when the person picks Dark (or System on a dark-mode computer)
    body_background_fill_dark="#0E141D",
    body_text_color_dark="#E6EBF2",
    body_text_color_subdued_dark="#93A1B5",
    block_background_fill_dark="#151E2A",
    block_border_color_dark="#263446",
    input_background_fill_dark="#1A2432",
    input_border_color_dark="#2E3D52",
    input_border_color_focus_dark="#8FA3BF",
    button_primary_background_fill_dark="#E6EBF2",
    button_primary_background_fill_hover_dark="#C9D3E0",
    button_primary_text_color_dark="#0E141D",
    button_secondary_background_fill_dark="#1A2432",
    button_secondary_background_fill_hover_dark="#223043",
    button_secondary_border_color_dark="#2E3D52",
    button_secondary_text_color_dark="#E6EBF2",
)

CSS = """
.gradio-container { max-width: none !important; width: 100% !important; padding: 20px 28px !important; }
:root, body { --ink:#18212F; --muted:#5B6B82; --line:#D9DFE7; --card:#FFFFFF; --soft:#F2F5F9;
  --bubble:#F4F6F9; --bubble-edge:#E3E8EF; --code:#E3E8EF; --me:#18212F; --me-text:#FFFFFF; --link:#1F6FB2; --hole:#EEF1F5; }
body.dark { --ink:#E6EBF2; --muted:#93A1B5; --line:#263446; --card:#151E2A; --soft:#1A2432;
  --bubble:#1A2432; --bubble-edge:#263446; --code:#263446; --me:#E6EBF2; --me-text:#0E141D; --link:#7FB6E8; --hole:#0E141D; }

/* theme switch */
#theme-switch { display: flex; gap: 2px; padding: 3px; border: 1px solid var(--line); border-radius: 10px; background: var(--card); margin-bottom: 2px; }
#theme-switch button { flex: 1; display: inline-flex; align-items: center; justify-content: center; gap: 5px; border: 0; background: transparent;
  color: var(--muted); font: inherit; font-size: 12px; padding: 5px 4px; border-radius: 7px; cursor: pointer; }
#theme-switch button svg { width: 13px; height: 13px; }
#theme-switch button:hover { color: var(--ink); }
#theme-switch button[aria-pressed="true"] { background: var(--soft); color: var(--ink); font-weight: 600; box-shadow: inset 0 0 0 1px var(--line); }
#theme-switch button:focus-visible { outline: 2px solid var(--link); outline-offset: 1px; }
footer { display: none !important; }

/* sidebar */
#sidebar { gap: 6px !important; padding-top: 4px; }
#sidebar .html-container, #sidebar .prose { padding: 0 !important; }
#brand { display: flex; align-items: center; gap: 10px; margin: 2px 0 8px; }
#brand .logo { width: 38px; height: 38px; flex: none; }
#brand .logo svg { width: 100%; height: 100%; display: block; overflow: visible; }
#brand .logo .spark { stroke: var(--hole); }
#brand b { display: block; font-size: 15px; font-weight: 600; letter-spacing: -0.01em; }
#brand span { display: block; font-size: 12px; color: var(--muted); }
#brand b { color: var(--ink); }
#new-chat { justify-content: flex-start; font-weight: 600; font-size: 14px !important; }
.side-h { font: inherit; font-size: 12.5px; font-weight: 600; color: var(--ink); margin: 10px 0 0; display: flex; flex-wrap: wrap;
  align-items: center; gap: 0 7px; width: 100%; text-align: left; background: transparent; border: 0; border-radius: 7px;
  padding: 4px 4px; cursor: pointer; }
.side-h:hover { background: var(--soft); }
.side-h:focus-visible { outline: 2px solid var(--link); outline-offset: 1px; }
.side-h .chev { color: var(--muted); font-size: 15px; line-height: 1; display: inline-block; transition: transform .15s;
  transform: rotate(90deg); opacity: .55; }
.side-h:hover .chev { opacity: 1; }
.side-h[aria-expanded="false"] .chev { transform: rotate(0deg); opacity: 1; }
.side-h[aria-expanded="false"] .side-note { display: none; }
/* collapsed groups (doubled id outranks Gradio's prefixed button rules) */
body.collapse-g1 #sidebar#sidebar .grp-g1 { display: none !important; }
body.collapse-g2 #sidebar#sidebar .grp-g2 { display: none !important; }
body.collapse-g3 #sidebar#sidebar .grp-g3 { display: none !important; }
body.collapse-g4 #sidebar#sidebar .grp-g4 { display: none !important; }
body.collapse-g5 #sidebar#sidebar .grp-g5 { display: none !important; }
.side-h i { display: inline-block; width: 8px; height: 8px; border-radius: 50%; flex: none; background: #A7B2C2; }
.side-h.wiki i, .side-h.db i, .side-h.acct i, .side-h.mem i { display: inline-block; }
.side-h.wiki i { background: #7BBF6A; } .side-h.db i { background: #2BB3A3; }
.side-h.acct i { background: #F2A93B; } .side-h.mem i { background: #9B6BD3; }
.side-note { flex-basis: 100%; font-size: 11.5px; font-weight: 400; color: var(--muted); margin-top: 1px; }
button.prompt.wiki { border-left: 3px solid #7BBF6A !important; }
button.prompt.db { border-left: 3px solid #2BB3A3 !important; }
button.prompt.acct { border-left: 3px solid #F2A93B !important; }
button.prompt.mem { border-left: 3px solid #9B6BD3 !important; }
@media (min-width: 761px) {
  #sidebar { position: sticky; top: 12px; align-self: flex-start; max-height: calc(100vh - 84px);
    overflow-y: auto; scrollbar-width: thin; padding-right: 4px; }
}
button.prompt { justify-content: flex-start !important; text-align: left !important; white-space: normal !important;
  font-weight: 400 !important; line-height: 1.35 !important; padding: 6px 10px !important; border-radius: 9px !important; min-height: 0 !important; }
button.prompt:hover { border-top-color: var(--ink) !important; border-right-color: var(--ink) !important; border-bottom-color: var(--ink) !important; }
button.prompt:not(.wiki):not(.db):not(.acct):not(.mem):hover { border-left-color: var(--ink) !important; }
#logins { font-size: 12px; color: var(--muted); line-height: 1.55; border-top: 1px solid var(--line); padding-top: 10px; margin-top: 6px; }
#logins code { background: var(--code); border-radius: 4px; padding: 0 4px; color: var(--ink); font-size: 11.5px; }

/* conversation */
#status { margin-bottom: 0; }
.status { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; min-height: 30px; min-width: 0; }
.status .chip { flex: none; }
.chip { display: inline-flex; align-items: center; gap: 6px; font-size: 12.5px; padding: 4px 10px; border-radius: 999px;
  border: 1px solid var(--line); background: var(--card); color: var(--ink); }
.chip i { width: 7px; height: 7px; border-radius: 50%; background: #A7B2C2; display: inline-block; }
.chip.ok i { background: #2BB3A3; }
.chip.wait i { background: #F2A93B; }
.chip.taste { background: var(--soft); }
.status .hint { font-size: 12.5px; color: var(--muted); min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
#chat { border-radius: 14px !important; min-height: 420px; }

/* small screens: conversation first, examples after it */
@media (max-width: 760px) {
  .gradio-container { padding: 12px 10px !important; }
  #main { order: 1; }
  #topbar { flex-wrap: wrap !important; }
  #sidebar { order: 2; }
  #console-col { order: 3; }
  #chat { min-height: 380px; height: 62vh !important; }
}
#chat .message-buttons, #chat .top-panel { display: none !important; }
#chat .message.user { background: var(--me) !important; border-color: var(--me) !important; border-radius: 16px 16px 4px 16px !important; }
#chat .message.user, #chat .message.user * { color: var(--me-text) !important; }
#chat .message.bot { background: var(--bubble) !important; border: 1px solid var(--bubble-edge) !important; border-radius: 16px 16px 16px 4px !important; }
#chat .message { font-size: 15px !important; line-height: 1.55 !important; }
#chat .message.bot, #chat .message.bot * { color: var(--ink) !important; }
#chat .message.bot a { color: var(--link) !important; }
#chat .message.bot code { background: var(--code) !important; }
/* composer: one rounded box, with the send key inside it on the right */
#composer { padding: 0 !important; border: 0 !important; background: transparent !important; box-shadow: none !important; }
#composer label.container { display: block; margin: 0 !important; }
#composer .input-container { display: flex !important; align-items: flex-end !important; gap: 8px; margin: 0 !important;
  background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 7px 7px 7px 4px;
  transition: border-color .15s, box-shadow .15s; }
#composer .input-container:focus-within { border-color: var(--ink); box-shadow: 0 0 0 3px color-mix(in srgb, var(--ink) 12%, transparent); }
#composer textarea { flex: 1; min-width: 0; color: var(--ink) !important; background: transparent !important; border: 0 !important;
  box-shadow: none !important; outline: none !important; font-size: 15px !important; line-height: 1.5 !important;
  padding: 8px 10px !important; min-height: 40px !important; resize: none !important; }
#composer .submit-button { flex: none; width: 40px !important; min-width: 40px !important; height: 40px !important; margin: 0 !important;
  padding: 0 !important; display: inline-flex !important; align-items: center; justify-content: center; position: static !important;
  background: var(--me) !important; color: var(--me-text) !important; border: 0 !important; border-radius: 10px !important;
  font-size: 20px !important; line-height: 1 !important; font-weight: 600 !important; cursor: pointer; transition: transform .1s, opacity .15s; }
#composer .submit-button:hover { opacity: .88; }
#composer .submit-button:active { transform: scale(.94); }
#composer .submit-button:focus-visible { outline: 2px solid var(--link); outline-offset: 2px; }
#steps { border-radius: 12px !important; }

/* console column */
#console-col { background: #1E2A3A; border: 1px solid transparent; border-radius: 16px; padding: 0 0 12px !important; gap: 0 !important; overflow: hidden; }
#console-col > div { background: transparent !important; border: 0 !important; }
#console-frame iframe { display: block; width: 100%; height: 820px; border: 0; transition: height .2s; }
#turn { padding: 0 16px; }
.turn { color: #C9D3E0; font-size: 12.5px; border-top: 1px solid #33455C; padding-top: 10px; line-height: 1.6; }
.turn b { color: #E8EDF4; font-weight: 600; }
.turn code { background: #172231; color: #2BB3A3; border-radius: 4px; padding: 1px 5px; font-size: 11.5px; }
.turn .agent { color: #F2A93B; }
body.dark #console-col { border-color: #2E3D52; }
/* Side-by-side layout: the console box is exactly one screen tall. The console scrolls inside it,
   and the "Last answer" summary stays pinned at the bottom. */
@media (min-width: 1100px) {
  /* top lines up with the conversation box, bottom with the bottom of the chat column (see the script in HEAD) */
  #console-col { position: sticky; top: 20px; align-self: flex-start; margin-top: var(--chat-offset, 0px) !important;
    height: calc(100vh - 76px - var(--chat-offset, 0px)); max-height: none;
    overflow: hidden !important; display: flex !important; flex-direction: column; }
  #console-frame { flex: 1 1 auto; min-height: 0; }
  #console-frame > div, #console-frame .html-container, #console-frame .prose { height: 100% !important; }
  #console-frame iframe { height: 100% !important; }
  #turn { flex: none; }
}
/* panel toggles: hide the examples sidebar or the console; the chat takes the space */
#topbar { gap: 6px 10px !important; align-items: center !important; flex-direction: row !important; flex-wrap: wrap !important; }
/* the chips take the line; when they need the room, the panel buttons move to their own line on the right */
#topbar > #status { flex: 1 1 340px !important; min-width: 0 !important; }
#topbar#topbar > div { padding: 0 !important; margin: 0 !important; min-height: 0 !important; }
#topbar .html-container, #topbar .prose { padding: 0 !important; margin: 0 !important; }
#topbar#topbar > #toggles-wrap { margin-left: auto !important; }
#topbar > #toggles-wrap { flex: none !important; min-width: 0 !important; width: auto !important; margin-left: auto !important; }
/* the chat column is exactly one screen tall; the conversation box takes whatever height is left */
@media (min-width: 761px) {
  #main { height: calc(100vh - 76px); display: flex !important; flex-direction: column; flex-wrap: nowrap !important; }
  #main > * { flex: none; }
  #main > #chat#chat { flex: 1 1 0 !important; height: auto !important; min-height: 260px !important; }
}
#panel-toggles { display: flex; gap: 6px; }
#panel-toggles button { display: inline-flex; align-items: center; gap: 6px; font: inherit; font-size: 12.5px; cursor: pointer;
  padding: 5px 10px; border-radius: 999px; border: 1px solid var(--line); background: var(--card); color: var(--muted); white-space: nowrap; }
#panel-toggles button svg { width: 14px; height: 14px; }
#panel-toggles button[aria-pressed="true"] { color: var(--ink); background: var(--soft); }
#panel-toggles button:hover { border-color: var(--ink); color: var(--ink); }
#panel-toggles button:focus-visible { outline: 2px solid var(--link); outline-offset: 1px; }
/* doubled ids outrank the copies of these rules that Gradio prefixes with its own classes */
body.hide-console #console-col#console-col { display: none !important; }
/* "Example questions" off: the questions and demo logins go; the logo, theme switch and New conversation stay */
body.hide-side #sidebar#sidebar .side-group, body.hide-side #sidebar#sidebar .side-logins,
body.hide-side #sidebar#sidebar button.prompt { display: none !important; }
/* on laptops and monitors (body.wide, set by the script in HEAD) the sidebar folds to a narrow strip:
   logo and store name, the theme icons in a row, and New conversation */
body.wide.hide-side #sidebar#sidebar { flex: 0 0 196px !important; min-width: 196px !important; width: 196px !important; }
body.wide.hide-side #theme-switch .lbl { display: none; }
/* verification prompt: banner above the input box, amber glow on the box */
#verify-banner { display: none !important; }
#verify-banner, #verify-banner .html-container, #verify-banner .prose { padding: 0 !important; margin: 0 !important; background: transparent !important; border: 0 !important; }
#composer label, #composer .container, #composer > div, #composer .wrap { background: transparent !important; box-shadow: none !important; }
.form:has(> #composer) { background: transparent !important; border: 0 !important; box-shadow: none !important; overflow: visible !important; }
body.awaiting-id #verify-banner#verify-banner { display: block !important; }
.verify-banner { display: flex; align-items: center; gap: 10px; padding: 10px 14px; border-radius: 12px; font-size: 13.5px;
  line-height: 1.45; color: var(--ink); background: color-mix(in srgb, #F2A93B 16%, var(--card));
  border: 1px solid color-mix(in srgb, #F2A93B 70%, transparent); animation: verify-in .35s cubic-bezier(.2,.8,.2,1) both; }
.verify-banner b { font-weight: 650; }
.verify-banner .lock { display: inline-grid; place-items: center; width: 30px; height: 30px; flex: none; border-radius: 50%;
  background: color-mix(in srgb, #F2A93B 30%, var(--card)); animation: verify-ring 1.6s ease-out .35s 3; }
body.awaiting-id #composer .input-container { border-color: #F2A93B !important; animation: verify-glow 1.6s ease-out .35s 3;
  box-shadow: 0 0 0 3px color-mix(in srgb, #F2A93B 22%, transparent); }
@keyframes verify-in { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
@keyframes verify-ring { 0% { box-shadow: 0 0 0 0 color-mix(in srgb, #F2A93B 55%, transparent); }
  100% { box-shadow: 0 0 0 12px transparent; } }
@keyframes verify-glow { 0% { box-shadow: 0 0 0 0 color-mix(in srgb, #F2A93B 50%, transparent); }
  100% { box-shadow: 0 0 0 10px transparent; } }
@media (prefers-reduced-motion: reduce) {
  .verify-banner, .verify-banner .lock, body.awaiting-id #composer .input-container { animation: none !important; }
}
body.dark #brand .logo .bubble { stroke: #3A4B62; stroke-width: 1; }


"""

# The console reports its height (see trace_viewer/index.html) so its frame always fits.
HEAD = """
<script>
// Theme switch: Light, Dark or System (follows the computer). The choice is remembered in this browser.
(function () {
  const KEY = 'chinook-theme';
  const media = window.matchMedia('(prefers-color-scheme: dark)');
  const read = () => { try { return localStorage.getItem(KEY) || 'system'; } catch (e) { return 'system'; } };
  const save = (v) => { try { localStorage.setItem(KEY, v); } catch (e) {} };
  const isDark = () => { const c = read(); return c === 'dark' || (c === 'system' && media.matches); };
  function apply() {
    const dark = isDark();
    if (document.body && document.body.classList.contains('dark') !== dark) document.body.classList.toggle('dark', dark);
    document.documentElement.style.colorScheme = dark ? 'dark' : 'light';
    applyPanels();
    applyGroups();
    alignConsole();
    const wide = window.innerWidth >= 761;
    if (document.body.classList.contains('wide') !== wide) document.body.classList.toggle('wide', wide);
    // Waiting for identity details? Show the banner, change the placeholder, put the cursor in the box.
    const waiting = !!document.querySelector('#status .chip.wait');
    if (document.body.classList.contains('awaiting-id') !== waiting) {
      document.body.classList.toggle('awaiting-id', waiting);
      const input = document.querySelector('#composer textarea');
      if (input) {
        if (!input.dataset.placeholder) input.dataset.placeholder = input.placeholder;
        input.placeholder = waiting ? 'Customer ID, email or phone' : input.dataset.placeholder;
        if (waiting) setTimeout(() => input.focus(), 50);
      }
    }
    const newChat = document.querySelector('#new-chat');
    if (newChat && !newChat.title) { newChat.title = 'New conversation'; newChat.setAttribute('aria-label', 'New conversation'); }
    document.querySelectorAll('#composer .submit-button:not([aria-label])').forEach((b) => {
      b.setAttribute('aria-label', 'Send'); b.title = 'Send (Enter). Shift+Enter for a new line';
    });
    document.querySelectorAll('#theme-switch [data-theme]').forEach((b) =>
      b.setAttribute('aria-pressed', String(b.dataset.theme === read())));
  }
  // Panel toggles (examples sidebar, signal flow console), remembered like the theme.
  const PKEY = 'chinook-hidden-panels';
  const hidden = () => { try { return JSON.parse(localStorage.getItem(PKEY) || '[]'); } catch (e) { return []; } };
  function applyPanels() {
    const h = hidden();
    if (!document.body) return;
    for (const name of ['side', 'console']) {
      const off = h.includes(name);
      if (document.body.classList.contains('hide-' + name) !== off) document.body.classList.toggle('hide-' + name, off);
      document.querySelectorAll(`#panel-toggles [data-panel="${name}"]`).forEach((b) => {
        if (b.getAttribute('aria-pressed') !== String(!off)) b.setAttribute('aria-pressed', String(!off));
      });
    }
  }
  // Line the console up with the conversation box: measure how far the box sits below the top of
  // the chat column (the chips row above it can be one or two lines) and hand that to the CSS.
  let watchingChat = false;
  function alignConsole() {
    const main = document.querySelector('#main'), chat = document.querySelector('#chat');
    if (!main || !chat) return;
    const offset = Math.max(0, Math.round(chat.getBoundingClientRect().top - main.getBoundingClientRect().top));
    const value = offset + 'px';
    if (document.body.style.getPropertyValue('--chat-offset') !== value) document.body.style.setProperty('--chat-offset', value);
    if (!watchingChat) {
      watchingChat = true;
      const topbar = document.querySelector('#topbar');
      if (topbar) new ResizeObserver(alignConsole).observe(topbar);
      window.addEventListener('resize', alignConsole);
    }
  }
  // Example groups in the sidebar work like an accordion: at most one is open at a time.
  // The open group is remembered; "Try asking" (g1) is open the first time.
  const GKEY = 'chinook-open-group';
  const openGroup = () => { try { const v = localStorage.getItem(GKEY); return v === null ? 'g1' : v; } catch (e) { return 'g1'; } };
  function applyGroups() {
    if (!document.body) return;
    const open = openGroup();
    document.querySelectorAll('#sidebar [data-group]').forEach((h) => {
      const g = h.dataset.group, closed = g !== open;
      if (document.body.classList.contains('collapse-' + g) !== closed) document.body.classList.toggle('collapse-' + g, closed);
      if (h.getAttribute('aria-expanded') !== String(!closed)) h.setAttribute('aria-expanded', String(!closed));
    });
  }
  document.addEventListener('click', (event) => {
    const head = event.target.closest('#sidebar [data-group]');
    if (!head) return;
    const g = head.dataset.group;
    try { localStorage.setItem(GKEY, openGroup() === g ? '' : g); } catch (e) {}
    applyGroups();
  });
  document.addEventListener('click', (event) => {
    const button = event.target.closest('#panel-toggles [data-panel]');
    if (!button) return;
    const name = button.dataset.panel, h = hidden();
    const next = h.includes(name) ? h.filter((x) => x !== name) : h.concat(name);
    try { localStorage.setItem(PKEY, JSON.stringify(next)); } catch (e) {}
    applyPanels();
  });
  document.addEventListener('click', (event) => {
    const button = event.target.closest('#theme-switch [data-theme]');
    if (!button) return;
    save(button.dataset.theme); apply();
  });
  media.addEventListener('change', apply);
  window.addEventListener('resize', apply);
  // Gradio sets its own theme class while it starts up; keep ours in place.
  const start = () => {
    apply();
    new MutationObserver(apply).observe(document.body, { attributes: true, attributeFilter: ['class'], childList: true, subtree: true });
  };
  if (document.body) start(); else document.addEventListener('DOMContentLoaded', start);
})();
window.addEventListener('message', (event) => {
  if (!event.data || event.data.type !== 'console-height') return;
  document.querySelectorAll('#console-frame iframe').forEach((frame) => {
    if (frame.contentWindow === event.source) frame.style.height = Math.ceil(event.data.height) + 'px';
  });
});
</script>
"""

THEME_SWITCH = (
    '<div id="theme-switch" role="group" aria-label="Theme">'
    '<button type="button" data-theme="light" aria-pressed="false" title="Light theme">'
    '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="8" cy="8" r="3"/>'
    '<path d="M8 1v2M8 13v2M1 8h2M13 8h2M3 3l1.4 1.4M11.6 11.6 13 13M3 13l1.4-1.4M11.6 4.4 13 3"/></svg><span class="lbl">Light</span></button>'
    '<button type="button" data-theme="dark" aria-pressed="false" title="Dark theme">'
    '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M13.5 9.5A5.5 5.5 0 0 1 6.5 2.5a5.5 5.5 0 1 0 7 7z"/></svg><span class="lbl">Dark</span></button>'
    '<button type="button" data-theme="system" aria-pressed="false" title="Follow your computer\'s setting">'
    '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="1.5" y="2.5" width="13" height="9" rx="1.5"/>'
    '<path d="M5.5 14h5M8 11.5V14"/></svg><span class="lbl">System</span></button>'
    "</div>"
)


# The logo: a chat bubble (the assistant) holding an equaliser (the music) in the four
# Signal flow colours, with a sparkle for AI. Also the browser-tab icon.
LOGO_PATH = Path(__file__).parent / "assets" / "logo.svg"
LOGO_SVG = LOGO_PATH.read_text(encoding="utf-8")

# Shown above the input box while the app waits for identity details (the script in HEAD
# switches it on when the status line says so).
VERIFY_BANNER = (
    '<div class="verify-banner" role="status" aria-live="polite">'
    '<span class="lock" aria-hidden="true">🔒</span>'
    "<span><b>Verify to continue.</b> Enter your customer ID, email or phone number below. "
    "It's checked against the store's records and never sent to the AI model.</span></div>"
)

PANEL_TOGGLES = (
    '<div id="panel-toggles" role="group" aria-label="Panels">'
    '<button type="button" data-panel="side" aria-pressed="true" title="Show or hide the example questions">'
    '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="1.5" y="2.5" width="13" height="11" rx="2"/>'
    '<path d="M6 2.5v11"/></svg>Example questions</button>'
    '<button type="button" data-panel="console" aria-pressed="true" title="Show or hide the signal flow console">'
    '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><rect x="1.5" y="2.5" width="13" height="11" rx="2"/>'
    '<path d="M10 2.5v11"/></svg>Signal flow</button>'
    "</div>"
)

# ---- rendering ------------------------------------------------------------------


def status_html(session: ChatSession) -> str:
    """Chips above the chat: who is verified and what the store remembers about them."""
    if session.verified_name:
        who = f'<span class="chip ok"><i></i>Verified as {html.escape(session.verified_name)}</span>'
    elif session.awaiting_verification:
        who = '<span class="chip wait"><i></i>Waiting for your customer ID, email or phone</span>'
    else:
        who = '<span class="chip"><i></i>Not verified yet</span>'
    if session.preferences:
        taste = "".join(f'<span class="chip taste">♪ {html.escape(p)}</span>' for p in session.preferences)
    elif session.verified_name:
        taste = '<span class="hint">No saved music preferences yet. Tell me what you like.</span>'
    else:
        taste = ""
    return f'<div class="status">{who}{taste}</div>'


def turn_html(turn: Turn | None) -> str:
    """A one-glance summary of how the last answer was produced."""
    if not turn:
        return '<div class="turn">Each answer is summarised here: which agents worked on it, what they looked up and what it cost.</div>'
    if turn.awaiting_verification and not turn.agents:
        return (
            '<div class="turn">Waiting for identity details. Nothing is sent to the model until you are verified.</div>'
        )
    agents = (
        ", ".join(f'<span class="agent">{AGENT_NAMES.get(a, a)}</span>' for a in turn.agents) or "the supervisor alone"
    )
    tools = " ".join(f"<code>{html.escape(t.split('(')[0])}</code>" for t in turn.tools) or "no lookups"
    remembered = (
        f"<br>Remembered: <b>{html.escape(', '.join(turn.new_preferences))}</b>" if turn.new_preferences else ""
    )
    return f'<div class="turn">Last answer: {agents} using {tools}<br>{html.escape(turn.summary)}{remembered}</div>'


def viewer_html(session: ChatSession) -> str:
    """The signal-flow console for this conversation's own trace file."""
    index = (TRACE_VIEWER_DIR / "index.html").resolve()
    trace = session.trace_path.resolve()
    return (
        f'<iframe src="/gradio_api/file={index}?embed=1&trace=/gradio_api/file={trace}" '
        'title="Signal flow of this conversation"></iframe>'
    )


VERIFY_STEPS = {
    "waiting": "paused for identity details; nothing sent to the model",
    "checking": "looking the customer up in the database; details not sent to the model",
    "retry": "customer not found; asking again",
}


def events_table(events: list[dict]) -> list[list[str]]:
    """Every tracker event of this conversation as rows: time, step, who, detail."""
    rows = []
    for e in events:
        when = datetime.fromtimestamp(e["ts"]).strftime("%H:%M:%S")
        kind = e["event"]
        who = AGENT_NAMES.get(e.get("agent", ""), e.get("agent", ""))
        if kind == "request":
            rows.append([when, "Asks model", who, f"{e['model']}, {e['messages']} messages"])
        elif kind == "response":
            calls = e.get("tool_calls", [])
            handoffs = [
                AGENT_NAMES.get(c.replace("transfer_back_to_", "").replace("transfer_to_", ""), c)
                for c in calls
                if c.startswith("transfer_")
            ]
            tools = [c for c in calls if not c.startswith("transfer_")]
            decision = (
                ("hands off to " + ", ".join(handoffs))
                if handoffs
                else ("wants " + ", ".join(tools))
                if tools
                else "answers"
            )
            rows.append(
                [
                    when,
                    "Model replies",
                    who,
                    f"{decision}; {e.get('tokens_in', 0)} in, {e.get('tokens_out', 0)} out; {e.get('latency_ms', 0)} ms",
                ]
            )
        elif kind == "handoff":
            rows.append(
                [when, "Handoff", AGENT_NAMES.get(e["from"], e["from"]), f"to {AGENT_NAMES.get(e['to'], e['to'])}"]
            )
        elif kind == "tool_start":
            rows.append([when, "Lookup", who, f"{e['tool']} {e.get('args', '')}"])
        elif kind == "tool_end":
            rows.append([when, "Result", who, f"{e['tool']}: {e.get('rows', 'done')}; {e.get('latency_ms', 0)} ms"])
        elif kind == "verify":
            detail = VERIFY_STEPS.get(e.get("status", ""), e.get("status", ""))
            rows.append([when, "Verification", "", detail])
    return rows


# ---- event handlers -------------------------------------------------------------


def make_handlers(graph):
    def new_session() -> ChatSession:
        return ChatSession(graph)

    def respond(message: str, history: list, session: ChatSession | None):
        """Returns: textbox, chat, session, status, turn summary, step table."""
        session = session or new_session()
        message = (message or "").strip()
        if not message:
            return (
                "",
                history,
                session,
                status_html(session),
                turn_html(None),
                events_table(list(session.tracker.events)),
            )
        shown = HIDDEN_IDENTITY if session.awaiting_verification else message
        try:
            turn = session.send(message)
            reply = turn.reply
        except Exception as error:  # keep the interface alive and say what to do
            turn = None
            reply = f"That didn't work ({type(error).__name__}). Send your message again, or start a new conversation."
        history = history + [{"role": "user", "content": shown}, {"role": "assistant", "content": reply}]
        return "", history, session, status_html(session), turn_html(turn), events_table(list(session.tracker.events))

    def reset():
        """Returns: chat, session, status, turn summary, step table, console."""
        session = new_session()
        return (
            [{"role": "assistant", "content": INTRO}],
            session,
            status_html(session),
            turn_html(None),
            [],
            viewer_html(session),
        )

    return new_session, respond, reset


def build_ui(graph) -> gr.Blocks:
    new_session, respond, reset = make_handlers(graph)
    with gr.Blocks(title="Chinook music store assistant", fill_height=True, fill_width=True) as demo:
        session = gr.State(None)
        with gr.Row(equal_height=False, elem_id="shell"):
            with gr.Column(scale=0, min_width=250, elem_id="sidebar"):
                gr.HTML(
                    f'<div id="brand"><div class="logo">{LOGO_SVG}</div><div><b>Chinook Music</b>'
                    "<span>AI store assistant</span></div></div>"
                )
                gr.HTML(THEME_SWITCH)
                new = gr.Button("＋  New conversation", elem_id="new-chat", variant="secondary")
                prompts = []
                for number, (title, note, tone, questions) in enumerate(EXAMPLE_GROUPS, start=1):
                    group = f"g{number}"
                    note_html = f'<span class="side-note">{note}</span>' if note else ""
                    gr.HTML(
                        elem_classes="side-group",
                        value=f'<button type="button" class="side-h {tone}" data-group="{group}" aria-expanded="true">'
                        f'<i></i><span class="side-title">{title}</span><span class="chev" aria-hidden="true">›</span>'
                        f"{note_html}</button>",
                    )
                    prompts += [
                        gr.Button(
                            q,
                            elem_classes=["prompt", tone, f"grp-{group}"] if tone else ["prompt", f"grp-{group}"],
                            size="sm",
                            variant="secondary",
                        )
                        for q in questions
                    ]
                gr.HTML(
                    elem_classes="side-logins",
                    value='<div id="logins">Demo customers<br>'
                    "Luís: <code>1</code> or <code>luisg@embraer.com.br</code><br>"
                    "François: <code>3</code> or <code>+1 (514) 721-4711</code></div>",
                )
            with gr.Column(scale=5, min_width=420, elem_id="main"):
                with gr.Row(elem_id="topbar", equal_height=True):
                    status = gr.HTML(elem_id="status")
                    gr.HTML(PANEL_TOGGLES, elem_id="toggles-wrap")
                chat = gr.Chatbot(
                    value=[{"role": "assistant", "content": INTRO}],
                    height="calc(100vh - 315px)",
                    show_label=False,
                    elem_id="chat",
                    placeholder="Ask about music, artists or your purchases.",
                    buttons=[],
                )
                gr.HTML(VERIFY_BANNER, elem_id="verify-banner")
                box = gr.Textbox(
                    placeholder="Ask about music, artists or your purchases…",
                    show_label=False,
                    submit_btn="↵",
                    lines=1,
                    max_lines=4,
                    autofocus=True,
                    elem_id="composer",
                )
                with gr.Accordion("Every step of this conversation", open=False, elem_id="steps"):
                    events = gr.Dataframe(
                        headers=["Time", "Step", "Who", "Detail"],
                        value=[],
                        wrap=True,
                        max_height=320,
                        column_widths=["11%", "14%", "15%", "60%"],
                        show_label=False,
                    )
            with gr.Column(scale=4, min_width=430, elem_id="console-col"):
                viewer = gr.HTML(elem_id="console-frame")
                turn = gr.HTML(elem_id="turn")

        outputs = [box, chat, session, status, turn, events]
        box.submit(respond, [box, chat, session], outputs)
        for button, question in zip(prompts, EXAMPLES, strict=True):
            button.click(lambda h, s, q=question: respond(q, h, s), [chat, session], outputs)
        reset_outputs = [chat, session, status, turn, events, viewer]
        new.click(reset, None, reset_outputs)
        demo.load(reset, None, reset_outputs)
    return demo


def main() -> None:
    require_api_key()
    from music_support.graph import build_graph

    # 127.0.0.1 keeps the app on this computer; the Docker image sets GRADIO_SERVER_NAME=0.0.0.0
    # so the port can be published from the container.
    host = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    build_ui(build_graph()).launch(
        server_name=host,
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        theme=THEME,
        css=CSS,
        head=HEAD,
        inbrowser=host == "127.0.0.1",
        allowed_paths=[str(TRACE_VIEWER_DIR)],  # lets the page load the console and this chat's trace
        favicon_path=str(LOGO_PATH),
    )


if __name__ == "__main__":
    main()
