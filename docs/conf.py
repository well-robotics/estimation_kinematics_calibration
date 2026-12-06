# Sphinx configuration for legged_estimation documentation.
# Mirrors the mjlab documentation stack (sphinx-book-theme + Indigo/Teal PyData palette + MyST Markdown).

from __future__ import annotations

from pathlib import Path

import sphinx_book_theme

project = "legged_estimation"
copyright = "2026, Denglin Cheng and Contributors"
author = "Denglin Cheng"
release = "2.0.0"

extensions = [
    "myst_parser",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "sphinx.ext.extlinks",
    "sphinxcontrib.bibtex",
    "sphinx_copybutton",
    "sphinx_design",
]

# MyST Markdown configuration: supports $...$, $$...$$, amsmath environments, and ::: fenced directives.
myst_enable_extensions = [
    "amsmath",
    "attrs_block",
    "attrs_inline",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "html_admonition",
    "substitution",
]
myst_heading_anchors = 3
myst_dmath_allow_labels = True
myst_dmath_allow_space = True
myst_dmath_allow_digits = True

source_suffix = {
    ".md": "markdown",
    ".rst": "restructuredtext",
}

master_doc = "index"

mathjax_path = "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"
mathjax3_config = {
    "tex": {
        "inlineMath": [["\\(", "\\)"]],
        "displayMath": [["\\[", "\\]"]],
        "processEscapes": True,
    },
}

bibtex_bibfiles = ["source/_static/refs.bib"]
bibtex_default_style = "unsrt"

extlinks = {
    "issue": ("https://github.com/denglinc/legged_estimation/issues/%s", "#%s"),
    "repo": ("https://github.com/denglinc/legged_estimation/blob/main/%s", "%s"),
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
}

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "README.md",
]

suppress_warnings = [
    "myst.header",
]

language = "en"

# Theme configuration (matching mjlab's sphinx-book-theme setup)
html_title = "legged_estimation Documentation"
html_baseurl = "https://denglinc.github.io/legged_estimation/"
html_theme_path = [sphinx_book_theme.get_html_theme_path()]
html_theme = "sphinx_book_theme"
html_show_copyright = True
html_show_sphinx = False
html_last_updated_fmt = ""

html_static_path = ["source/_static"]
html_css_files = ["css/custom.css"]

html_theme_options = {
    "path_to_docs": "docs/",
    "collapse_navigation": True,
    "repository_url": "https://github.com/denglinc/legged_estimation",
    "repository_branch": "main",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_edit_page_button": True,
    "show_toc_level": 2,
    "use_sidenotes": True,
    "logo": {
        "text": "legged_estimation",
    },
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/denglinc/legged_estimation",
            "icon": "fa-brands fa-github",
            "type": "fontawesome",
        },
        {
            "name": "ICRA 2026 Paper (arXiv)",
            "url": "https://arxiv.org/abs/2510.11539",
            "icon": "fa-solid fa-file-lines",
            "type": "fontawesome",
        },
        {
            "name": "v1.0-paper Archive",
            "url": "https://github.com/denglinc/legged_estimation/tree/v1.0-paper",
            "icon": "fa-solid fa-code-branch",
            "type": "fontawesome",
        },
    ],
    "icon_links_label": "Quick Links",
}

html_sidebars = {
    "**": [
        "navbar-logo.html",
        "icon-links.html",
        "search-field.html",
        "sbt-sidebar-nav.html",
    ]
}

# Copybutton settings: strip shell prompts when copying bash snippets.
copybutton_prompt_text = r"\$ |>>> |\.\.\. "
copybutton_prompt_is_regexp = True

# Legacy flat URLs -> new Sphinx paths so external bookmarks and paper links never 404.
LEGACY_REDIRECTS = {
    "contact_aided_ekf.html": "source/ekf/index.html",
    "contact_aided_mhe.html": "source/mhe/index.html",
    "contact.html": "source/foundations/contact_gmo.html",
    "solvers.html": "source/mhe/solvers.html",
    "calibration.html": "source/calibration/index.html",
    "results_b1.html": "source/results/b1.html",
    "results_g1.html": "source/results/g1.html",
    "results_calibration.html": "source/results/calibration.html",
}


def _write_legacy_redirects(app, exception) -> None:
    """Write lightweight HTML meta-refresh redirects for pre-Sphinx flat URLs."""
    if exception is not None or app.builder.format != "html":
        return
    outdir = Path(app.outdir)
    for old_name, target in LEGACY_REDIRECTS.items():
        html = (
            "<!DOCTYPE html>\n"
            '<html lang="en">\n'
            "<head>\n"
            '  <meta charset="utf-8">\n'
            f'  <meta http-equiv="refresh" content="0; url={target}">\n'
            f'  <link rel="canonical" href="{target}">\n'
            f"  <title>Redirecting to {target}</title>\n"
            "</head>\n"
            "<body>\n"
            f'  <p>This page has moved to <a href="{target}">{target}</a>.</p>\n'
            "</body>\n"
            "</html>\n"
        )
        (outdir / old_name).write_text(html, encoding="utf-8")


def setup(app) -> None:
    app.connect("build-finished", _write_legacy_redirects)
