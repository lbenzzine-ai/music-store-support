"""Invoice tools (4).

TODO (week 1, Sun): implement each as a LangChain @tool using parameterized SQL.
customer_id always comes from verified state, never from the user's message.

1. get_invoices_by_customer(customer_id)          -- newest first
2. get_purchased_tracks_by_price(customer_id)     -- highest price first
3. get_support_rep(customer_id)
4. get_invoice_line_items(customer_id, invoice_id)
"""

INVOICE_TOOLS: list = []  # filled in once the tools exist
