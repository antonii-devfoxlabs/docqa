from html.parser import HTMLParser

# Parts of a page that are never its content: the head, code and menus.
SKIP = {"head", "script", "style", "nav"}

# The header and footer the site repeats on every page. Inside <main> a
# header or footer belongs to the content, such as an article's title.
FRAME = {"header", "footer"}

# What each block starts with in Markdown.
BLOCKS = {
    "h1": "# ",
    "h2": "## ",
    "h3": "### ",
    "h4": "#### ",
    "h5": "##### ",
    "h6": "###### ",
    "p": "",
    "li": "- ",
    "tr": "| ",
}


class MarkdownWriter(HTMLParser):
    """Collects a page's text as Markdown blocks, one block per element."""

    def __init__(self, only_main: bool) -> None:
        super().__init__()
        self.blocks: list[str] = []
        self.prefix = ""
        self.text = ""
        self.only_main = only_main
        self.found_main = False
        # How many skipped elements we are inside. With only_main, all
        # that is outside <main> counts as one.
        self.skipping = 1 if only_main else 0

    def skips(self, tag: str) -> bool:
        """True for an element whose text is not the page's content."""
        return tag in SKIP or (tag in FRAME and not self.only_main)

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        if tag == "main" and self.only_main:
            self.found_main = True
            self.skipping -= 1
        elif self.skips(tag):
            self.skipping += 1
        elif tag in BLOCKS:
            self.end_block()
            self.prefix = BLOCKS[tag]
        elif tag == "img" and not self.skipping:
            # alt is the picture's words, written by the page's author.
            # alt="" marks a picture that only decorates: nothing to keep.
            alt = dict(attrs).get("alt") or ""
            if alt.strip():
                self.text += f" [Picture: {alt}] "

    def handle_endtag(self, tag: str) -> None:
        if tag == "main" and self.only_main:
            self.skipping += 1
        elif self.skips(tag):
            self.skipping -= 1
        elif tag in ("td", "th"):
            self.text += " | "
        elif tag in BLOCKS:
            self.end_block()

    def handle_data(self, data: str) -> None:
        if not self.skipping:
            self.text += data

    def end_block(self) -> None:
        """Write the text collected so far as one block, spaces squeezed."""
        text = " ".join(self.text.split())
        if text:
            line = self.prefix + text
            last = self.blocks[-1] if self.blocks else ""
            if self.prefix in ("- ", "| ") and last.startswith(self.prefix):
                self.blocks[-1] = last + "\n" + line  # keep a list together
            else:
                self.blocks.append(line)
        self.prefix = ""
        self.text = ""


def write(html: str, only_main: bool) -> MarkdownWriter:
    """Run the writer over the whole page."""
    writer = MarkdownWriter(only_main)
    writer.feed(html)
    writer.close()
    writer.end_block()
    return writer


def html_to_markdown(html: str) -> str:
    """A web page's content as Markdown: headings, paragraphs, lists, rows."""
    writer = write(html, only_main=True)
    if not writer.found_main:
        # The page does not mark its content: read it all, as before.
        writer = write(html, only_main=False)
    return "\n\n".join(writer.blocks) + "\n"


class FieldReader(HTMLParser):
    """Collects a page's <meta> fields: each name and its content."""

    def __init__(self) -> None:
        super().__init__()
        self.fields: dict[str, str] = {}

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        if tag != "meta":
            return
        found = dict(attrs)
        # Most fields use name=; Open Graph fields use property=.
        name = found.get("name") or found.get("property")
        content = found.get("content")
        if name and content:
            self.fields[name] = content


def html_fields(html: str) -> dict[str, str]:
    """A web page's <meta> fields, such as author."""
    reader = FieldReader()
    reader.feed(html)
    reader.close()
    return reader.fields
