"""Music Catalog agent: a ReAct agent over the 5 catalog tools."""

from langgraph.prebuilt import create_react_agent

from music_support.agents.prompts import GROUNDING_RULES
from music_support.config import get_llm
from music_support.tools.catalog import CATALOG_TOOLS

CATALOG_PROMPT = f"""\
You are the music catalog assistant for a digital music store.
You help customers find albums, tracks and songs by artist, genre or title.

{GROUNDING_RULES}
- You cannot see invoices, purchases or account details. If asked, say another
  assistant handles account questions.
"""


def build_catalog_agent(llm=None):
    """Build the catalog agent. Pass `llm` to use a different model (e.g. in tests)."""
    return create_react_agent(
        model=llm or get_llm(),
        tools=CATALOG_TOOLS,
        prompt=CATALOG_PROMPT,
        name="catalog_agent",
    )
