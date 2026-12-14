#!/usr/bin/python3

"""
Generate SVG statistics images from GitHub data.

Settings are read from command-line arguments, falling back to environment
variables (which is how the GitHub Actions workflow configures the script):

    ACCESS_TOKEN (required)   GitHub personal access token
    GITHUB_ACTOR              GitHub username; defaults to the token's owner
    EXCLUDED / EXCLUDE_REPOS  comma-separated repositories or glob patterns
    EXCLUDED_LANGS / EXCLUDE_LANGS
                              comma-separated languages to ignore
    EXCLUDE_FORKED_REPOS      if set, ignore repositories the user does not own
    DISABLE_ANIMATIONS        if set, render the images without animations
"""

import argparse
import asyncio
import html
import json
import os
import sys
from typing import Dict, List

import aiohttp

from github_stats import Stats, sanitize

DEFAULT_OUTPUT_DIR = "generated"
HEATMAP_WEEKS = 26

# GitHub's contribution-graph colors, for the light and the dark theme
HEATMAP_LIGHT = ["#ebedf0", "#9be9a8", "#40c463", "#30a14e", "#216e39"]
HEATMAP_DARK = ["#161b22", "#0e4429", "#006d32", "#26a641", "#39d353"]


################################################################################
# Helper Functions
################################################################################

def parse_args(argv: List[str] = None) -> argparse.Namespace:
    """
    Parse command-line arguments, with environment variable fallbacks
    :param argv: arguments to parse (defaults to sys.argv)
    :return: parsed arguments
    """
    def env(*names: str) -> str:
        for name in names:
            if os.getenv(name):
                return os.getenv(name)
        return None

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--user", default=env("GITHUB_ACTOR"),
        help="GitHub username (default: GITHUB_ACTOR, or the token's owner)")
    parser.add_argument(
        "--access-token", default=env("ACCESS_TOKEN"),
        help="GitHub personal access token (default: ACCESS_TOKEN)")
    parser.add_argument(
        "--exclude-repos", default=env("EXCLUDED", "EXCLUDE_REPOS"),
        help="comma-separated repository names or glob patterns to ignore")
    parser.add_argument(
        "--exclude-langs", default=env("EXCLUDED_LANGS", "EXCLUDE_LANGS"),
        help="comma-separated language names to ignore")
    parser.add_argument(
        "--exclude-forked-repos", action="store_true",
        default=bool(env("EXCLUDE_FORKED_REPOS")),
        help="ignore repositories the user does not own")
    parser.add_argument(
        "--disable-animations", action="store_true",
        default=bool(env("DISABLE_ANIMATIONS")),
        help="render the images without animations")
    parser.add_argument(
        "--output-dir", default=DEFAULT_OUTPUT_DIR,
        help=f"directory for generated files (default: {DEFAULT_OUTPUT_DIR})")
    return parser.parse_args(argv)


def split_list(value: str) -> set:
    """
    :param value: comma-separated list, or None
    :return: set of non-empty, stripped items
    """
    return {x.strip() for x in value.split(",") if x.strip()} if value else set()


def escape(value) -> str:
    """
    :param value: text to include in an SVG
    :return: text with XML special characters escaped
    """
    return html.escape(str(value), quote=True)


def render(template: str, values: Dict[str, str], disable_animations: bool) -> str:
    """
    Fill in an SVG template. Unlike a regex substitution, this leaves the
    values untouched, so user names and language names with special characters
    are rendered verbatim (after XML escaping).
    :param template: file name in the templates directory
    :param values: mapping of template placeholders to values
    :param disable_animations: whether to neutralize CSS animations
    :return: rendered SVG document
    """
    with open(os.path.join("templates", template), encoding="utf-8") as f:
        output = f.read()
    for key, value in values.items():
        output = output.replace("{{ " + key + " }}", value)
    if disable_animations:
        # Elements that animate into place start out transformed or invisible,
        # so disabling the animations also has to reveal them.
        output = output.replace(
            "</style>",
            "* { animation: none !important; }\n"
            "tr, li, .value, .cell { transform: none !important; "
            "opacity: 1 !important; }</style>", 1)
    return output


def write_image(output_dir: str, name: str, content: str) -> None:
    """
    Write a generated image to the output directory
    :param output_dir: directory to write to (created if needed)
    :param name: file name
    :param content: SVG document
    """
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, name), "w", encoding="utf-8") as f:
        f.write(content)


def heatmap_cells(grid: List[List[int]]) -> str:
    """
    Render a contribution heatmap as a group of SVG rectangles, colored with
    GitHub's five contribution levels (via the CSS classes l0 through l4).
    :param grid: rows indexed by weekday (Sunday first), columns oldest first
    :return: SVG markup for the heatmap cells
    """
    maximum = max((count for week in grid for count in week), default=0)
    cells = []
    for row, week in enumerate(grid):
        for col, count in enumerate(week):
            level = 0
            if count > 0 and maximum > 0:
                level = 1 + (3 * count) // maximum
            cells.append(f'<rect class="cell l{level}" '
                         f'x="{col * 11}" y="{row * 11}" '
                         f'width="8" height="8" rx="2"/>')
    return "\n".join(cells)


async def resolve_user(args: argparse.Namespace,
                       session: aiohttp.ClientSession) -> str:
    """
    Determine the GitHub user to generate statistics for
    :param args: parsed command-line arguments
    :param session: aiohttp session for querying the API
    :return: GitHub username
    """
    if args.user:
        return args.user
    async with session.get("https://api.github.com/user",
                           headers={"Authorization":
                                    f"Bearer {args.access_token}"}) as r:
        r.raise_for_status()
        return (await r.json())["login"]


################################################################################
# Individual Image Generation Functions
################################################################################

async def generate_overview(s: Stats, args: argparse.Namespace) -> None:
    """
    Generate an SVG badge with summary statistics
    :param s: Represents user's GitHub statistics
    :param args: parsed command-line arguments
    """
    lines_changed = await s.lines_changed
    output = render("overview.svg", {
        "name": escape(await s.name),
        "stars": f"{await s.stargazers:,}",
        "forks": f"{await s.forks:,}",
        "contributions": f"{await s.total_contributions:,}",
        "lines_changed": f"{lines_changed[0] + lines_changed[1]:,}",
        "views": f"{await s.views:,}",
        "repos": f"{len(await s.repos):,}",
    }, args.disable_animations)
    write_image(args.output_dir, "overview.svg", output)


async def generate_languages(s: Stats, args: argparse.Namespace) -> None:
    """
    Generate an SVG badge with summary languages used
    :param s: Represents user's GitHub statistics
    :param args: parsed command-line arguments
    """
    progress = ""
    lang_list = ""
    sorted_languages = sorted((await s.languages).items(), reverse=True,
                              key=lambda t: t[1].get("size"))
    delay_between = 150
    for i, (lang, data) in enumerate(sorted_languages):
        color = data.get("color")
        color = color if color is not None else "#000000"
        progress += (f'<span style="background-color: {color};'
                     f'width: {data.get("prop", 0):0.3f}%;" '
                     f'class="progress-item"></span>')
        lang_list += f"""
    <li style="animation-delay: {i * delay_between}ms;">
<svg xmlns="http://www.w3.org/2000/svg" class="octicon" style="fill:{color};"
viewBox="0 0 16 16" version="1.1" width="16" height="16"><path
fill-rule="evenodd" d="M8 4a4 4 0 100 8 4 4 0 000-8z"></path></svg>
<span class="lang">{escape(lang)}</span>
<span class="percent">{data.get("prop", 0):0.2f}%</span>
</li>

"""

    output = render("languages.svg", {
        "progress": progress,
        "lang_list": lang_list,
    }, args.disable_animations)
    write_image(args.output_dir, "languages.svg", output)


async def generate_activity(s: Stats, args: argparse.Namespace) -> None:
    """
    Generate an SVG badge with contribution totals, streaks, and a heatmap of
    recent activity, inspired by GitHub's own contribution graph
    :param s: Represents user's GitHub statistics
    :param args: parsed command-line arguments
    """
    current_streak, longest_streak = await s.streaks
    output = render("activity.svg", {
        "total_contributions": f"{await s.total_contributions:,}",
        "current_streak": f"{current_streak:,} day"
                          f"{'' if current_streak == 1 else 's'}",
        "longest_streak": f"{longest_streak:,} day"
                          f"{'' if longest_streak == 1 else 's'}",
        "this_year": f"{await s.contributions_this_year:,}",
        "heatmap_cells": heatmap_cells(await s.heatmap(HEATMAP_WEEKS)),
        "weeks": str(HEATMAP_WEEKS),
    }, args.disable_animations)
    write_image(args.output_dir, "activity.svg", output)


async def generate_json(s: Stats, args: argparse.Namespace) -> None:
    """
    Dump all statistics to a JSON file for further analysis
    :param s: Represents user's GitHub statistics
    :param args: parsed command-line arguments
    """
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "stats.json"), "w",
              encoding="utf-8") as f:
        json.dump(await s.to_dict(), f, indent=2, ensure_ascii=False,
                  sort_keys=True)
        f.write("\n")


################################################################################
# Main Function
################################################################################

async def main(argv: List[str] = None) -> None:
    """
    Generate all badges
    """
    args = parse_args(argv)
    if not args.access_token:
        raise SystemExit("A personal access token is required to proceed! "
                         "Set ACCESS_TOKEN or pass --access-token.")

    async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=120)) as session:
        user = await resolve_user(args, session)
        s = Stats(user, args.access_token, session,
                  exclude_repos=split_list(args.exclude_repos),
                  exclude_langs=split_list(args.exclude_langs),
                  ignore_forked_repos=args.exclude_forked_repos)

        generators = {
            "overview.svg": generate_overview(s, args),
            "languages.svg": generate_languages(s, args),
            "activity.svg": generate_activity(s, args),
        }
        results = await asyncio.gather(*generators.values(),
                                       return_exceptions=True)
        failures = 0
        for (name, _), result in zip(generators.items(), results):
            if isinstance(result, BaseException):
                failures += 1
                print(f"Warning: could not generate {name}: "
                      f"{sanitize(result)}", file=sys.stderr)

        # The JSON dump is a bonus; do not fail the run if it cannot be written
        try:
            await generate_json(s, args)
        except Exception as e:
            print(f"Warning: could not write stats.json: {sanitize(e)}",
                  file=sys.stderr)

        if failures == len(generators):
            raise SystemExit("All image generation failed; "
                             "see the warnings above.")

    print(f"Generated {len(generators) - failures}/{len(generators)} images "
          f"in {args.output_dir}/ for {user}.")
    print(await s.to_str())


if __name__ == "__main__":
    asyncio.run(main())
