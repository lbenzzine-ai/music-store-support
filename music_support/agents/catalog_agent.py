"""Music Catalog agent: a ReAct agent over the 5 catalog tools.

Its system prompt is built fresh on every turn: the fixed instructions plus the
customer's known music preferences from state (or a line saying there are none).
Putting preferences in the main system prompt, rather than as a note somewhere
in the conversation, makes the model follow them reliably.
"""

from langchain_core.messages import SystemMessage
from langgraph.prebuilt import create_react_agent
from langgraph.prebuilt.chat_agent_executor import AgentState

from music_support.agents.prompts import GROUNDING_RULES
from music_support.config import get_llm
from music_support.tools.catalog import CATALOG_TOOLS

CATALOG_PROMPT = f"""\
You are the music catalog assistant for a digital music store.
You help customers find albums, tracks and songs by artist, genre or title.

{GROUNDING_RULES}
- You cannot see invoices, purchases or account details. If asked, say another
  assistant handles account questions.
- The store has NO listening, play or streaming data. For "most popular",
  "best-selling", "top" or "most listened to" questions, ALWAYS call
  get_best_selling_albums straight away, in the same turn. Do not ask whether
  they want it and do not just offer it. Then answer with the results and say
  plainly that popularity is measured by purchases. If they asked about
  listening, start by saying there is no listening data.
- If the customer tells you what they like ("I love blues", "I'm a big fan of
  Iron Maiden"), thank them, say you'll remember it for next time, and suggest
  3 to 5 matching tracks from the catalog, found with your tools.
"""


def preferences_section(preferences: list[str]) -> str:
    """The part of the prompt that tells the agent what this customer likes."""
    if preferences:
        return (
            f"\nThis customer's known music preferences: {', '.join(preferences)}.\n"
            '- For open-ended requests ("recommend something", "what should I listen to?"),\n'
            "  search for these genres or artists first, and open your reply by naming the\n"
            f'  preference you used, in words: "Since you like {" and ".join(preferences)}, ...".\n'
            "- Never mention any other preference as theirs.\n"
            '- If they ask what you know about their taste ("what music do you know I like?"),\n'
            "  list exactly these preferences, then offer recommendations based on them.\n"
        )
    return (
        "\nThis customer has told us no music preferences.\n"
        '- Never say "based on your preferences" or guess what they like.\n'
        "- For an open-ended request, offer a short varied selection and ask which\n"
        "  genres or artists they enjoy.\n"
        "- If they ask what you know about their taste, say that no preferences are saved\n"
        "  yet and invite them to tell you what they like.\n"
    )


class CatalogAgentState(AgentState):
    preferences: list[str]


def catalog_prompt(state: dict) -> list:
    system = SystemMessage(CATALOG_PROMPT + preferences_section(state.get("preferences") or []))
    return [system] + state["messages"]


def build_catalog_agent(llm=None):
    """Build the catalog agent. Pass `llm` to use a different model (e.g. in tests)."""
    return create_react_agent(
        model=llm or get_llm(),
        tools=CATALOG_TOOLS,
        prompt=catalog_prompt,
        state_schema=CatalogAgentState,
        name="catalog_agent",
    )
