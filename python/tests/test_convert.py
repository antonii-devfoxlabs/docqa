from pathlib import Path

from docqa.convert import html_to_markdown
from docqa.ingest import Metadata, split_passages

META = Metadata("A page", "", "", "public")

DOCUMENTS = Path(__file__).parents[2] / "documents"
SAMPLES = Path(__file__).parents[2] / "samples"


def test_headings_become_markdown_headings() -> None:
    html = "<h1>Gift cards</h1><h2>Lost codes</h2><h3>By post</h3>"
    assert html_to_markdown(html) == (
        "# Gift cards\n\n## Lost codes\n\n### By post\n"
    )


def test_every_heading_level_is_marked() -> None:
    html = "<h4>Four</h4><h5>Five</h5><h6>Six</h6>"
    assert html_to_markdown(html) == (
        "#### Four\n\n##### Five\n\n###### Six\n"
    )


def test_a_paragraph_becomes_one_line_with_spaces_squeezed() -> None:
    html = "<p>Three years\n      from the   day it was bought.</p>"
    assert html_to_markdown(html) == (
        "Three years from the day it was bought.\n"
    )


def test_list_items_stay_together() -> None:
    html = "<ul><li>Mugs</li><li>Teapots</li></ul><p>After.</p>"
    assert html_to_markdown(html) == "- Mugs\n- Teapots\n\nAfter.\n"


def test_each_table_row_is_one_line() -> None:
    html = (
        "<table><tr><th>Item</th><th>Days</th></tr>"
        "<tr><td>Unused item</td><td>60</td></tr></table>"
    )
    assert html_to_markdown(html) == (
        "| Item | Days |\n| Unused item | 60 |\n"
    )


def test_the_head_code_menus_and_footer_are_left_out() -> None:
    html = (
        "<html><head><title>Help</title><style>p { color: red; }</style>"
        "</head><body><header><nav><a href='/'>Shop</a></nav></header>"
        "<script>track();</script><main><p>Content.</p></main>"
        "<footer><p>Porto</p></footer></body></html>"
    )
    assert html_to_markdown(html) == "Content.\n"


def test_entities_become_their_characters() -> None:
    html = "<p>Mugs &amp; teapots cost 12&nbsp;euros.</p>"
    assert html_to_markdown(html) == "Mugs & teapots cost 12 euros.\n"


def test_the_shipping_page_keeps_its_headings() -> None:
    page = (DOCUMENTS / "shipping.html").read_text(encoding="utf-8")
    passages = split_passages("shipping.html", html_to_markdown(page), META)
    assert [passage.heading for passage in passages] == [
        "Shipping and delivery",
        "Where the shop delivers",
        "Delivery times",
        "Delivery charges",
        "Customs",
        "Tracking an order",
        "Packing",
        "Delivery to a pickup point",
        "When nobody is at home",
        "Delivering to another address",
        "Gift wrapping",
        "Large orders",
        "Delays at busy times",
    ]


def test_the_shipping_page_keeps_its_text() -> None:
    page = (DOCUMENTS / "shipping.html").read_text(encoding="utf-8")
    passages = split_passages("shipping.html", html_to_markdown(page), META)
    assert passages[3].text == (
        "Delivery costs 4.90 euros in Portugal and 8.90 euros everywhere"
        " else. Orders over 60 euros are delivered free in the European"
        " Union. Orders to the United Kingdom, Norway and Switzerland"
        " always pay 8.90 euros."
    )


def test_a_pictures_alt_text_is_kept() -> None:
    page = '<p>Pack it well.</p><img src="box.png" alt="A mug in its box">'
    assert html_to_markdown(page) == (
        "Pack it well.\n\n[Picture: A mug in its box]\n"
    )


def test_a_picture_with_empty_or_no_alt_text_is_left_out() -> None:
    page = (
        '<h2><img src="icon.svg" alt=""> Questions</h2>'
        '<p><img src="dots.png">Write to us.</p>'
    )
    assert html_to_markdown(page) == "## Questions\n\nWrite to us.\n"


def test_a_picture_in_a_menu_is_left_out() -> None:
    page = '<nav><img src="logo.png" alt="The shop"></nav><p>Hello.</p>'
    assert html_to_markdown(page) == "Hello.\n"


def test_only_main_is_kept_when_the_page_has_one() -> None:
    page = (
        "<body><div class='banner'>We use cookies. <button>OK</button>"
        "</div><main><h1>Help</h1><p>Content.</p></main>"
        "<p>Seen on every page.</p></body>"
    )
    assert html_to_markdown(page) == "# Help\n\nContent.\n"


def test_a_page_without_main_is_read_whole() -> None:
    page = "<div>We use cookies.</div><h1>Help</h1><p>Content.</p>"
    assert html_to_markdown(page) == (
        "We use cookies.\n\n# Help\n\nContent.\n"
    )


def test_a_header_inside_main_is_kept() -> None:
    page = (
        "<header><nav>Shop</nav></header><main><article><header>"
        "<h1>Returns policy</h1></header><p>60 days.</p></article></main>"
        "<footer><p>Porto</p></footer>"
    )
    assert html_to_markdown(page) == "# Returns policy\n\n60 days.\n"


def test_the_policy_page_loses_its_banner_and_keeps_its_title() -> None:
    page = (SAMPLES / "returns-policy.html").read_text(encoding="utf-8")
    text = html_to_markdown(page)
    assert "cookies" not in text
    assert text.startswith("# Returns policy\n")
