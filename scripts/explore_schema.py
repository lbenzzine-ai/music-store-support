"""Schema tour: five queries that follow the table links the 9 tools will use.

Run:  python scripts/explore_schema.py
Each query uses run_query() with :parameters, exactly as the real tools will.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from music_support.db import run_query  # noqa: E402


def show(title: str, sql: str, params: dict) -> None:
    print(f"\n=== {title} ===")
    for row in run_query(sql, params):
        print("  ", row)


# 1. Catalog: Artist -> Album  (tool: get_albums_by_artist)
show(
    "1. Albums by AC/DC  (Artist -> Album)",
    """
    SELECT al.Title
    FROM Album al
    JOIN Artist ar ON ar.ArtistId = al.ArtistId
    WHERE ar.Name = :artist
    """,
    {"artist": "AC/DC"},
)

# 2. Catalog: Genre -> Track -> Album -> Artist  (tool: get_songs_by_genre)
show(
    "2. Five jazz tracks with their artist  (Genre -> Track -> Album -> Artist)",
    """
    SELECT t.Name AS Track, ar.Name AS Artist
    FROM Track t
    JOIN Genre g   ON g.GenreId   = t.GenreId
    JOIN Album al  ON al.AlbumId  = t.AlbumId
    JOIN Artist ar ON ar.ArtistId = al.ArtistId
    WHERE g.Name = :genre
    LIMIT 5
    """,
    {"genre": "Jazz"},
)

# 3. Account: Customer -> Invoice  (tool: get_invoices_by_customer)
show(
    "3. Customer 1's three latest invoices  (Customer -> Invoice)",
    """
    SELECT InvoiceId, InvoiceDate, Total
    FROM Invoice
    WHERE CustomerId = :customer_id
    ORDER BY InvoiceDate DESC
    LIMIT 3
    """,
    {"customer_id": 1},
)

# 4. Account: Invoice -> InvoiceLine -> Track  (tool: get_invoice_line_items)
show(
    "4. What was on invoice 382  (Invoice -> InvoiceLine -> Track)",
    """
    SELECT t.Name AS Track, il.UnitPrice, il.Quantity
    FROM InvoiceLine il
    JOIN Track t ON t.TrackId = il.TrackId
    WHERE il.InvoiceId = :invoice_id
    """,
    {"invoice_id": 382},
)

# 5. Account: Customer -> Employee  (tool: get_support_rep)
show(
    "5. Customer 1's support rep  (Customer.SupportRepId -> Employee)",
    """
    SELECT e.FirstName, e.LastName, e.Title, e.Email
    FROM Customer c
    JOIN Employee e ON e.EmployeeId = c.SupportRepId
    WHERE c.CustomerId = :customer_id
    """,
    {"customer_id": 1},
)

# Bonus: what identity verification will look up
show(
    "Bonus. Customer 1's verification details",
    "SELECT CustomerId, FirstName, LastName, Email, Phone FROM Customer WHERE CustomerId = :id",
    {"id": 1},
)
