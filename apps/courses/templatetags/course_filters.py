
import html
import re
from uuid import uuid4

import bleach
import markdown

from django import template
from django.utils.safestring import mark_safe


register = template.Library()


@register.filter
def markdown_render(value):
    formulas = {}

    def protect_formula(match):
        placeholder = f"MATHPLACEHOLDER{uuid4().hex}END"
        formulas[placeholder] = match.group(0)
        return placeholder

    protected_text = re.sub(
        r"\$\$[\s\S]+?\$\$|\$(?:\\.|[^$\n\\])+\$",
        protect_formula,
        value or "",
    )

    rendered_html = markdown.markdown(
        protected_text,
        extensions=[
            "extra",
            "sane_lists",
        ],
    )

    allowed_tags = set(bleach.sanitizer.ALLOWED_TAGS) | {
        "p", "h1", "h2", "h3", "h4", "h5", "h6",
        "pre", "code", "br", "hr", "img",
        "table", "thead", "tbody", "tr", "th", "td",
        "div", "span", "sup", "sub",
    }

    allowed_attributes = {
        "a": ["href", "title"],
        "img": ["src", "alt", "title"],
        "code": ["class"],
    }

    clean_html = bleach.clean(
        rendered_html,
        tags=allowed_tags,
        attributes=allowed_attributes,
        protocols=["http", "https"],
        strip=True,
    )

    for placeholder, formula in formulas.items():
        clean_html = clean_html.replace(
            placeholder,
            html.escape(formula),
        )

    return mark_safe(clean_html)
