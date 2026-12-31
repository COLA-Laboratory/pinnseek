"""MkDocs hook: adds ?v=<hash of the content> to the links to this site's own styles and scripts, so that a browser
never combines a new page with an old copy from its cache."""
import hashlib
import re
from functools import lru_cache
from pathlib import Path

CONTENT = Path(__file__).parent / "content"
LINK = re.compile(r'((?:href|src)=")([^":?#]*?)(assets/(?:css|js|home)/[\w./-]+\.(?:css|js))(")')


@lru_cache(maxsize=None)
def version(path, mtime):
    return hashlib.sha256((CONTENT / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:8]


def add_versions(html):
    def link(m):
        return "%s%s%s?v=%s%s" % (m[1], m[2], m[3], version(m[3], (CONTENT / m[3]).stat().st_mtime_ns), m[4])
    return LINK.sub(link, html)


def on_post_page(output, page, config):
    return add_versions(output)


def on_post_template(output_content, template_name, config):
    return add_versions(output_content) if template_name.endswith(".html") else output_content
