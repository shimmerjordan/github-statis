"""
Offline tests for the image generators and the calendar math. Nothing here
contacts the GitHub API, so the suite is safe to run anywhere:

    python -m unittest discover -s tests -v
"""

import argparse
import asyncio
import os
import re
import tempfile
import unittest
import xml.etree.ElementTree as ET
from datetime import date, timedelta

import generate_images
from github_stats import build_heatmap, compute_streaks, matches_any, sanitize

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TODAY = date(2026, 12, 16)  # a Wednesday


def calendar_with(offsets, today=TODAY):
    """Build per-day counts from a mapping of day offsets (0 = today)"""
    return {(today - timedelta(days=offset)).isoformat(): count
            for offset, count in offsets.items()}


class FakeStats:
    """
    Stand-in for github_stats.Stats with fixed data. Attributes that are async
    properties on Stats are async properties here as well.
    """

    def __init__(self, days=None):
        self._days = days or {}

    @staticmethod
    def _value(v):
        async def coroutine():
            return v
        return coroutine()

    @property
    def name(self):
        return self._value("Test <User> & Co")

    @property
    def stargazers(self):
        return self._value(1234)

    @property
    def forks(self):
        return self._value(56)

    @property
    def total_contributions(self):
        return self._value(sum(self._days.values()))

    @property
    def contributions_this_year(self):
        return self._value(sum(self._days.values()))

    @property
    def streaks(self):
        return self._value(compute_streaks(self._days, TODAY))

    @property
    def lines_changed(self):
        return self._value((1000, 250))

    @property
    def views(self):
        return self._value(42)

    @property
    def repos(self):
        return self._value({"a/b", "c/d"})

    @property
    def languages(self):
        return self._value({
            "Python": {"size": 900, "occurrences": 3, "color": "#3572A5",
                       "prop": 90.0},
            "C++": {"size": 100, "occurrences": 1, "color": None, "prop": 10.0},
        })

    @property
    def languages_proportional(self):
        return self._value({"Python": 90.0, "C++": 10.0})

    async def heatmap(self, weeks=26):
        return build_heatmap(self._days, weeks, TODAY)

    async def to_dict(self):
        return {"total_contributions": sum(self._days.values())}

    async def to_str(self):
        return "Test <User> & Co"


class CalendarTests(unittest.TestCase):

    def test_streaks(self):
        # Contributions on the last 4 days, then a day off, then 3 days, and
        # an isolated contribution earlier. The calendar includes days with no
        # contributions, just like GitHub's contribution calendar does.
        days = calendar_with({0: 1, 1: 2, 2: 1, 3: 5, 4: 0, 5: 1, 6: 1, 7: 1, 8: 0, 20: 9})
        self.assertEqual(compute_streaks(days, TODAY), (4, 4))

    def test_current_streak_survives_start_of_day(self):
        # Nothing yet today, but yesterday and before: streak still running
        days = calendar_with({0: 0, 1: 1, 2: 1})
        self.assertEqual(compute_streaks(days, TODAY)[0], 2)

    def test_future_days_are_ignored(self):
        days = calendar_with({0: 1, 1: 1, -1: 0, -2: 0})  # -1 is tomorrow
        self.assertEqual(compute_streaks(days, TODAY), (2, 2))

    def test_empty_calendar(self):
        self.assertEqual(compute_streaks({}, TODAY), (0, 0))

    def test_heatmap_shape_and_alignment(self):
        days = calendar_with({0: 7, 1: 3})
        grid = build_heatmap(days, 26, TODAY)
        self.assertEqual(len(grid), 7)
        self.assertTrue(all(len(week) == 26 for week in grid))
        # TODAY is a Wednesday (weekday 3); it must be in the last column
        self.assertEqual(grid[3][-1], 7)
        self.assertEqual(grid[2][-1], 3)  # Tuesday
        self.assertEqual(grid[4][-1], 0)  # Thursday is in the future


class HelperTests(unittest.TestCase):

    def test_matches_any(self):
        patterns = {"user/*", "Exact/Name"}
        self.assertTrue(matches_any("User/Repo", patterns))
        self.assertTrue(matches_any("exact/name", patterns))
        self.assertFalse(matches_any("other/Repo", patterns))
        self.assertFalse(matches_any("anything", set()))
        self.assertFalse(matches_any("anything", None))

    def test_sanitize(self):
        text = ("aiohttp error for https://api.github.com/repos/secret/repo/"
                "stats/contributors token abc123")
        cleaned = sanitize(text)
        self.assertNotIn("secret/repo", cleaned)
        self.assertNotIn("abc123", cleaned)
        self.assertIn("repos/[redacted]", cleaned)


class LazyLoadTests(unittest.TestCase):
    """
    The generators read the shared Stats object concurrently. A property that
    is first awaited while another load is in flight must wait for complete
    data instead of returning the half-initialized placeholders.
    """

    def test_concurrent_properties_see_complete_data(self):
        from github_stats import Stats

        async def fake_query(query):
            await asyncio.sleep(0.01)  # let the other coroutines interleave
            if "contributionYears" in query:
                return {"data": {"viewer": {"contributionsCollection": {
                    "contributionYears": [2026]}}}}
            if "repositories(" in query:
                return {"data": {"viewer": {
                    "name": "Test User",
                    "repositories": {"pageInfo": {"hasNextPage": False},
                                     "nodes": [{
                        "nameWithOwner": "a/b",
                        "stargazers": {"totalCount": 3},
                        "forkCount": 1,
                        "languages": {"edges": [{
                            "size": 100,
                            "node": {"name": "Python", "color": None}}]},
                     }]},
                    "repositoriesContributedTo": {
                        "pageInfo": {"hasNextPage": False}, "nodes": []},
                }}}
            return {"data": {"viewer": {"year2026": {
                "contributionCalendar": {"weeks": []}}}}}

        async def run():
            s = Stats("test", "token", session=None)
            s.queries.query = fake_query
            return await asyncio.gather(s.languages, s.stargazers, s.repos,
                                        s.streaks, s.heatmap())

        langs, stars, repos, streaks, grid = asyncio.run(run())
        self.assertEqual(list(langs), ["Python"])
        self.assertEqual(langs["Python"]["prop"], 100.0)
        self.assertEqual(stars, 3)
        self.assertEqual(repos, {"a/b"})
        self.assertEqual(streaks, (0, 0))
        self.assertEqual(len(grid), 7)


class GeneratorTests(unittest.TestCase):

    def setUp(self):
        self._cwd = os.getcwd()
        os.chdir(REPO_ROOT)  # templates are loaded relative to the repo root
        self.args = argparse.Namespace(output_dir=tempfile.mkdtemp(),
                                       disable_animations=False)
        self.days = calendar_with({i: (i % 5) for i in range(0, 60)})

    def tearDown(self):
        os.chdir(self._cwd)

    def _generate_all(self, stats):
        asyncio.run(generate_images.generate_overview(stats, self.args))
        asyncio.run(generate_images.generate_languages(stats, self.args))
        asyncio.run(generate_images.generate_activity(stats, self.args))

    def test_all_images_render_as_xml(self):
        self._generate_all(FakeStats(self.days))
        for name in ("overview.svg", "languages.svg", "activity.svg"):
            with open(os.path.join(self.args.output_dir, name),
                      encoding="utf-8") as f:
                content = f.read()
            self.assertNotIn("{{ ", content, f"{name} has unfilled placeholders")
            ET.fromstring(content.encode("utf-8"))  # must be well-formed XML

    def test_values_are_xml_escaped(self):
        self._generate_all(FakeStats(self.days))
        with open(os.path.join(self.args.output_dir, "overview.svg"),
                  encoding="utf-8") as f:
            content = f.read()
        self.assertIn("Test &lt;User&gt; &amp; Co", content)
        self.assertNotIn("<User>", content)

    def test_activity_heatmap_levels(self):
        self._generate_all(FakeStats(self.days))
        with open(os.path.join(self.args.output_dir, "activity.svg"),
                  encoding="utf-8") as f:
            content = f.read()
        self.assertEqual(content.count('<rect class="cell l'), 7 * 26 + 5)  # + legend
        self.assertIn('class="cell l4"', content)  # the busiest day is level 4
        # Weeks run left to right and weekdays top to bottom
        xs = [int(x) for x in re.findall(r'class="cell l\d" x="(\d+)"', content)]
        ys = [int(y) for y in re.findall(r'class="cell l\d" x="\d+" y="(\d+)"', content)]
        self.assertEqual(max(xs), 25 * 11)
        self.assertEqual(max(ys), 6 * 11)
        self.assertIn("Past 26 weeks", content)

    def test_disabled_animations(self):
        self.args.disable_animations = True
        asyncio.run(generate_images.generate_overview(FakeStats(), self.args))
        with open(os.path.join(self.args.output_dir, "overview.svg"),
                  encoding="utf-8") as f:
            self.assertIn("animation: none !important", f.read())

    def test_singular_streak_wording(self):
        asyncio.run(generate_images.generate_activity(
            FakeStats(calendar_with({0: 1})), self.args))
        with open(os.path.join(self.args.output_dir, "activity.svg"),
                  encoding="utf-8") as f:
            content = f.read()
        self.assertIn("1 day<", content)


if __name__ == "__main__":
    unittest.main()
