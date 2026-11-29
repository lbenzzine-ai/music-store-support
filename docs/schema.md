# Database schema (Chinook)

The bot reads from the Chinook sample database: a fictional digital music store.
It is loaded read-only into in-memory SQLite by `music_support/db.py`.
Run `python scripts/explore_schema.py` to see the joins below on real data.

## Tables the bot uses

```mermaid
erDiagram
  ARTIST ||--o{ ALBUM : "recorded"
  ALBUM ||--o{ TRACK : "contains"
  GENRE ||--o{ TRACK : "classifies"
  CUSTOMER ||--o{ INVOICE : "pays"
  INVOICE ||--o{ INVOICELINE : "lists"
  TRACK ||--o{ INVOICELINE : "sold as"
  EMPLOYEE ||--o{ CUSTOMER : "supports"
  ARTIST {
    int ArtistId PK
    string Name
  }
  ALBUM {
    int AlbumId PK
    string Title
    int ArtistId FK
  }
  TRACK {
    int TrackId PK
    string Name
    int AlbumId FK
    int GenreId FK
    string Composer
    int Milliseconds
    decimal UnitPrice
  }
  GENRE {
    int GenreId PK
    string Name
  }
  CUSTOMER {
    int CustomerId PK
    string FirstName
    string LastName
    string Email
    string Phone
    int SupportRepId FK
  }
  INVOICE {
    int InvoiceId PK
    int CustomerId FK
    datetime InvoiceDate
    decimal Total
  }
  INVOICELINE {
    int InvoiceLineId PK
    int InvoiceId FK
    int TrackId FK
    decimal UnitPrice
    int Quantity
  }
  EMPLOYEE {
    int EmployeeId PK
    string FirstName
    string LastName
    string Title
    string Email
  }
```

- **Catalog side:** Artist → Album → Track ← Genre. A track has no artist column; its artist is found through its album.
- **Account side:** Customer → Invoice → InvoiceLine. `Customer.SupportRepId` points to `Employee`.
- **Track joins the two sides:** an invoice line points to the track that was bought.
- **Not used:** `MediaType`, `Playlist`, `PlaylistTrack`.

## Row counts

| Table | Rows |
|---|---|
| Artist | 275 |
| Album | 347 |
| Track | 3,503 |
| Genre | 25 |
| Customer | 59 |
| Invoice | 412 |
| InvoiceLine | 2,240 |
| Employee | 8 |

## Which tool uses which join

| Tool | Join path | Filter |
|---|---|---|
| `get_albums_by_artist` | Artist → Album | artist name (contains) |
| `get_tracks_by_artist` | Artist → Album → Track | artist name (contains) |
| `get_songs_by_genre` | Genre → Track → Album → Artist | genre name, one song per artist |
| `search_songs_by_title` | Track → Album → Artist | track name (contains) |
| `get_track_details` | Track → Album → Artist, Genre | TrackId |
| `get_invoices` | Invoice | verified CustomerId |
| `get_purchased_tracks_by_price` | Invoice → InvoiceLine → Track → Album → Artist | verified CustomerId |
| `get_support_rep` | Customer → Employee | verified CustomerId |
| `get_invoice_line_items` | Invoice → InvoiceLine → Track → Album → Artist | InvoiceId **and** verified CustomerId |

Identity verification looks up `Customer` by `CustomerId`, `Email` (case-insensitive) or `Phone` (digits only).

## Facts worth knowing (and testing)

- AC/DC has exactly **2 albums**.
- *Paranoid* is listed under **Ozzy Osbourne**, not Black Sabbath. The bot must report the data, not common knowledge.
- A plain genre search returns many tracks by one artist (Jazz → all Antônio Carlos Jobim), which is why `get_songs_by_genre` keeps one song per artist.
- Customer 1 (Luís Gonçalves) has 7 invoices. The latest is **#382, $8.91**: 9 tracks × $0.99. Support rep: **Jane Peacock**.
- Phone numbers are stored in mixed formats (e.g. `+55 (12) 3923-5555`), so they are compared digits-only.
- Invoice 1 belongs to customer 2, which is useful for testing that one customer can't read another's invoice.
