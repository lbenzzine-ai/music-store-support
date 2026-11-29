"""Invoice tools (4).

TODO (week 1, Sun): implement each as a LangChain @tool using parameterized SQL.

customer_id is NOT a tool argument. Each tool reads it from graph state with
LangGraph's InjectedState, so the LLM can never choose, change or invent whose
invoices are read. See the docstring in music_support/state.py for why.

1. get_invoices_by_customer()          -- newest first
2. get_purchased_tracks_by_price()     -- highest price first
3. get_support_rep()
4. get_invoice_line_items(invoice_id)  -- invoice must belong to the verified customer
"""

INVOICE_TOOLS: list = []  # filled in once the tools exist
