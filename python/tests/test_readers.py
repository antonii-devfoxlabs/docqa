from docqa.ingest import Metadata, Passage
from docqa.readers import READERS, allowed_numbers

PUBLIC = Metadata("Returns policy", "2026-12-01", "", "public")
STAFF = Metadata("Staff handbook", "2026-11-03", "", "staff")
PASSAGES = [
    Passage("returns-policy.md", "Unused items", "60 days.", PUBLIC),
    Passage("staff-handbook.md", "Holidays", "25 days.", STAFF),
    Passage("shipping.html", "Delivery times", "Two days.", PUBLIC),
]


def test_a_customer_may_read_the_public_passages_only() -> None:
    assert allowed_numbers(PASSAGES, READERS["customer"]) == {1, 3}


def test_staff_may_read_every_passage() -> None:
    assert allowed_numbers(PASSAGES, READERS["staff"]) == {1, 2, 3}


def test_sources_narrow_what_a_reader_may_read() -> None:
    sources = ["staff-handbook.md", "shipping.html"]
    assert allowed_numbers(PASSAGES, READERS["customer"], sources) == {3}
    assert allowed_numbers(PASSAGES, READERS["staff"], sources) == {2, 3}
