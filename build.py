"""Builds the website: a page for each simulation, and the index of all pages.

uv run python build.py                           # build everything
uv run python build.py snake/sand_and_gravel     # build one page
uv run python build.py --serve self-contact/knot  # try one as a live SVT dashboard
"""

import argparse
import html
import importlib
from pathlib import Path

from interactive.export import export_dashboard, write_shared_files

ROOT = Path(__file__).parent
SHARED = ROOT / "assets" / "dashboard"

# The sections of the index. Each entry is a file in `simulations`, without .py,
# with a function `build` that returns an `svt.Dashboard`.
SECTIONS = {
    "Coiled Muscles": [
        "antagonistic-muscles/antagonistic_arm",
    ],
    "Snake Learning": [
        "snake/homogeneous",
        "snake/courts",
        "snake/asphalt",
        "snake/sand_and_gravel",
    ],
    "Slithering Snakes": ["snake/continuum_and_muscular"],
    "Self-Contact": ["self-contact/knot", "self-contact/solenoid_and_plectoneme"],
}
SIMULATIONS = [name for names in SECTIONS.values() for name in names]

INDEX = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PyElastica-Interactive</title>
<link rel="stylesheet" href="assets/index.css">
</head>
<body>
<h1>Interactive Simulation Index Page</h1>
{sections}
</body>
</html>
"""


def build_dashboard(name):
    module = importlib.import_module("simulations." + name.replace("/", "."))
    return module.build()


def page_title(name):
    """Title of a page that was built before."""
    page = (ROOT / "simulations" / f"{name}.html").read_text(encoding="utf-8")
    return page.split("<title>", 1)[1].split("</title>", 1)[0]  # already escaped


def write_index():
    sections = []
    for section, names in SECTIONS.items():
        links = "\n".join(
            f'<a href="simulations/{name}.html">{page_title(name)}</a>'
            for name in names
        )
        sections.append(
            f"<h2>{html.escape(section)}</h2>\n<hr>\n<div>\n{links}\n</div>"
        )
    page = INDEX.format(sections="\n".join(sections))
    (ROOT / "index.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Build the website.")
    parser.add_argument("names", nargs="*", metavar="name", help="default: all")
    parser.add_argument("--serve", action="store_true", help="run one with Dash")
    arguments = parser.parse_args()
    unknown = set(arguments.names) - set(SIMULATIONS)
    if unknown:
        parser.error(
            f"unknown simulation {', '.join(sorted(unknown))}. "
            f"Choose from {', '.join(SIMULATIONS)}"
        )
    if arguments.serve:
        if len(arguments.names) != 1:
            parser.error("--serve needs the name of one simulation")
        build_dashboard(arguments.names[0]).run()
        return

    for name in arguments.names or SIMULATIONS:
        dashboard = build_dashboard(name)
        write_shared_files(dashboard, SHARED)
        path = ROOT / "simulations" / f"{name}.html"
        export_dashboard(dashboard, path, SHARED, home=ROOT / "index.html")
        print(f"Built {path.relative_to(ROOT)}")
    write_index()


if __name__ == "__main__":
    main()
