"""Writes SVT dashboards as files that a static host can serve.

`svt.Dashboard` needs a running Dash server, which GitHub Pages does not offer.
The panels and SVT's script that keeps them at the same time work in the browser
alone, so here the same page is written as plain HTML.
"""

import html
import mimetypes
import os
import shutil
from pathlib import Path

import plotly.io
from dash import dcc
from dash.development.base_component import Component
from markdown_it import MarkdownIt
from plotly.offline import get_plotlyjs

_VOID_TAGS = {"img", "br", "hr"}
_ATTRIBUTES = {"className": "class"}

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="{shared}/dashboard.css">
<link rel="stylesheet" href="{shared}/site.css">
<script src="{shared}/plotly.min.js"></script>
<script src="{shared}/dashboard.js"></script>
</head>
<body>
<nav><a href="{home}">All simulations</a></nav>
{body}
</body>
</html>
"""


def write_shared_files(dashboard, directory):
    """Write the styles and scripts that all exported dashboards use."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source = Path(dashboard.app.config.assets_folder)
    for name in ("dashboard.css", "dashboard.js"):
        shutil.copyfile(source / name, directory / name)
    (directory / "plotly.min.js").write_text(get_plotlyjs(), encoding="utf-8")


def _style(style):
    def name(key):
        if key.startswith("--"):
            return key
        return "".join(f"-{c.lower()}" if c.isupper() else c for c in key)

    def value(key, item):
        is_length = isinstance(item, (int, float)) and not key.startswith("--")
        return f"{item}px" if is_length else item

    return "; ".join(f"{name(key)}: {value(key, item)}" for key, item in style.items())


class _Writer:
    """Turns Dash components into HTML, and saves the files they refer to."""

    def __init__(self, dashboard, files_directory):
        self._client = dashboard.app.server.test_client()
        self._files_directory = files_directory
        self._n_files = 0
        self._n_graphs = 0

    def write(self, node):
        if node is None:
            return ""
        if isinstance(node, (str, int, float)):
            return html.escape(str(node))
        if isinstance(node, (list, tuple)):
            return "\n".join(self.write(item) for item in node)
        if isinstance(node, dcc.Graph):
            return self._graph(node)
        if isinstance(node, dcc.Markdown):
            return MarkdownIt().render(node.children)
        if isinstance(node, Component) and node._namespace == "dash_html_components":
            return self._element(node)
        raise TypeError(
            f"{type(node).__name__} needs a Dash server, so it cannot be exported"
        )

    def _element(self, node):
        tag = node._type.lower()
        properties = node.to_plotly_json()["props"]
        children = properties.pop("children", None)
        attributes = []
        for name, value in properties.items():
            if name == "style":
                value = _style(value)
                if not value:
                    continue
            elif name == "src":
                value = self._save_file(value)
            attributes.append(
                f' {_ATTRIBUTES.get(name, name)}="{html.escape(str(value))}"'
            )
        opening = f"<{tag}{''.join(attributes)}>"
        return (
            opening if tag in _VOID_TAGS else f"{opening}{self.write(children)}</{tag}>"
        )

    def _save_file(self, address):
        response = self._client.get(address)
        if response.status_code != 200:
            raise ValueError(f"The dashboard has no file at {address}")
        self._files_directory.mkdir(exist_ok=True)
        extension = mimetypes.guess_extension(response.mimetype)
        path = self._files_directory / f"{self._n_files}{extension}"
        self._n_files += 1
        path.write_bytes(response.data)
        return f"{self._files_directory.name}/{path.name}"

    def _graph(self, node):
        identifier = f"plot-{self._n_graphs}"
        self._n_graphs += 1
        # "<" would let text such as "</script>" end the element
        figure = plotly.io.to_json(node.figure, validate=False).replace("<", "\\u003c")
        return (
            f'<div id="{identifier}" style="height: 100%"></div>\n'
            f"<script>{{ const figure = {figure};\n"
            f'Plotly.newPlot("{identifier}", figure.data, figure.layout, '
            "{responsive: true, displaylogo: false}); }</script>"
        )


def export_dashboard(dashboard, path, shared_directory, home):
    """Write a dashboard as a page that needs no server.

    Scenes and images go to a folder next to the page, named after it.
    Text can use Markdown, but not LaTeX. Dash callbacks and components that need
    them cannot be exported.

    Parameters
    ----------
    dashboard : svt.Dashboard
    path : str or Path
        The .html file to write.
    shared_directory : str or Path
        Folder written by `write_shared_files`.
    home : str or Path
        The page that lists all simulations.
    """
    path = Path(path)
    files_directory = path.with_name(f"{path.stem}_files")
    if files_directory.exists():
        shutil.rmtree(files_directory)

    def relative(target):
        return Path(os.path.relpath(target, path.parent)).as_posix()

    body = _Writer(dashboard, files_directory).write(dashboard.app.layout())
    page = _PAGE.format(
        title=html.escape(dashboard.title),
        shared=relative(shared_directory),
        home=relative(home),
        body=body,
    )
    path.write_text(page, encoding="utf-8")
