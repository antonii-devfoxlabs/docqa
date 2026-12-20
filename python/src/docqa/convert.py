from html.parser import HTMLParser

# Parts of a page that are not its content: the head, code, and the
# navigation and footer the site repeats on every page.
SKIP = {"head", "script", "style", "nav", "header", "footer"}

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

    def __init__(self) -> None:
        super().__init__()
        self.blocks: list[str] = []
        self.prefix = ""
        self.text = ""
        self.skipping = 0  # how many SKIP elements we are inside

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        if tag in SKIP:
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
        if tag in SKIP:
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


def html_to_markdown(html: str) -> str:
    """A web page's content as Markdown: headings, paragraphs, lists, rows."""
    writer = MarkdownWriter()
    writer.feed(html)
    writer.close()
    writer.end_block()
    return "\n\n".join(writer.blocks) + "\n"
