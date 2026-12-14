#!/usr/bin/python3

import asyncio
import json
import os
import re
import time
from datetime import date, timedelta
from fnmatch import fnmatchcase
from typing import Any, Dict, List, Optional, Set, Tuple

import aiohttp


###############################################################################
# Helper Functions
###############################################################################

def sanitize(message: Any) -> str:
    """
    Scrub repository names and credentials from an error message before it is
    printed, so that private repositories are not leaked in public logs.
    :param message: error or message to scrub
    :return: message with sensitive details replaced
    """
    message = str(message)
    message = re.sub(r"repos/[^/\s\"']+/(?:[^/\s\"'?]+)",
                     "repos/[redacted]", message)
    message = re.sub(r"(token|bearer)\s+\S+", r"\1 [redacted]", message,
                     flags=re.IGNORECASE)
    return message


def matches_any(name: str, patterns: Optional[Set[str]]) -> bool:
    """
    Check if a name matches any of the given glob patterns. Matching is
    case-insensitive, so a bare name matches only itself and a pattern such as
    "user/*" matches every repository of that user.
    :param name: repository or language name to test
    :param patterns: glob patterns to test against
    :return: whether the name matches any pattern
    """
    if not patterns:
        return False
    return any(fnmatchcase(name.lower(), p.lower()) for p in patterns)


def compute_streaks(days: Dict[str, int], today: date) -> Tuple[int, int]:
    """
    Compute the current and longest contribution streaks from per-day counts
    :param days: mapping of ISO date strings to contribution counts
    :param today: date treated as "today" for the current streak
    :return: (current streak, longest streak) in days
    """
    longest = run = 0
    for day in sorted(days):
        if days[day] > 0:
            run += 1
            longest = max(longest, run)
        else:
            run = 0

    # The current streak counts consecutive days ending today or yesterday, so
    # it does not reset at the start of each day. Future days in the calendar
    # (the rest of the current week) are ignored.
    run = 0
    today_str = today.isoformat()
    for day in sorted(days, reverse=True):
        if day > today_str:
            continue
        elif days[day] > 0:
            run += 1
        elif day == today_str:
            continue
        else:
            break
    return run, longest


def build_heatmap(days: Dict[str, int], weeks: int, today: date) -> List[List[int]]:
    """
    Build a contribution heatmap grid shaped like GitHub's contribution graph
    :param days: mapping of ISO date strings to contribution counts
    :param weeks: number of weeks (columns) to include, ending with this week
    :param today: date treated as "today"
    :return: rows indexed by weekday (Sunday first), oldest week in column zero
    """
    this_sunday = today - timedelta(days=(today.weekday() + 1) % 7)
    start = this_sunday - timedelta(weeks=weeks - 1)
    return [[days.get((start + timedelta(weeks=col, days=row)).isoformat(), 0)
             for col in range(weeks)]
            for row in range(7)]


###############################################################################
# Main Classes
###############################################################################

class Queries(object):
    """
    Class with functions to query the GitHub GraphQL (v4) API and the REST (v3)
    API. Also includes functions to dynamically generate GraphQL queries.
    """

    def __init__(self, username: str, access_token: str,
                 session: aiohttp.ClientSession, max_connections: int = 10):
        self.username = username
        self.access_token = access_token
        self.session = session
        self.semaphore = asyncio.Semaphore(max_connections)

    # Transient failures (network errors, rate limits, server errors) are
    # retried with exponential backoff. A 202 means GitHub is still computing
    # statistics, which is polled for longer.
    MAX_TRANSIENT_ATTEMPTS = 6
    MAX_POLLS = 40

    async def _request(self, method: str, url: str, headers: Dict[str, str],
                       params: Optional[Dict[str, str]] = None,
                       json_body: Optional[Dict] = None) -> Tuple[int, Any]:
        """
        Make a request to the GitHub API, retrying transient failures with
        exponential backoff. Responses caused by credentials or permissions
        are returned to the caller unchanged.
        :param method: HTTP method
        :param url: full URL to request
        :param headers: request headers, including authentication
        :param params: query parameters
        :param json_body: JSON body for POST requests
        :return: (HTTP status, decoded JSON body, or an empty dict)
        """
        transient_left = self.MAX_TRANSIENT_ATTEMPTS
        polls_left = self.MAX_POLLS
        delay = 2
        status, body = 0, ""
        while True:
            try:
                async with self.semaphore:
                    async with self.session.request(method, url,
                                                    headers=headers,
                                                    params=params,
                                                    json=json_body) as r:
                        status = r.status
                        body = await r.text()
                        rate_limited = (r.status == 429 or (
                            r.status == 403 and
                            r.headers.get("X-RateLimit-Remaining") == "0"))
                        reset = r.headers.get("X-RateLimit-Reset")
                        retry_after = r.headers.get("Retry-After")
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                if transient_left == 1:
                    raise RuntimeError("Network error while calling the "
                                       f"GitHub API: {sanitize(e)}") from None
                transient_left -= 1
                wait = delay
                delay = min(delay * 2, 60)
            else:
                if status == 202:
                    if polls_left == 0:
                        print("Warning: GitHub did not finish computing "
                              "statistics in time; some data may be missing.")
                        break
                    polls_left -= 1
                    wait = 3
                elif rate_limited or status >= 500:
                    if transient_left == 1:
                        print(f"Warning: giving up on a GitHub API request "
                              f"after {self.MAX_TRANSIENT_ATTEMPTS} attempts "
                              f"(HTTP {status}).")
                        break
                    transient_left -= 1
                    # Wait until the rate limit resets, but never longer than
                    # ten minutes so the job cannot hang indefinitely.
                    wait = min(max(1.0, float(reset) - time.time() + 1)
                               if reset else float(retry_after)
                               if retry_after else delay, 600)
                    delay = min(delay * 2, 60)
                else:
                    break
            await asyncio.sleep(wait)

        try:
            data = json.loads(body) if body else {}
        except ValueError:
            data = {}
        return status, data

    async def query(self, generated_query: str) -> Dict:
        """
        Make a request to the GraphQL API using the authentication token from
        the environment. Fails loudly on API errors (e.g., an invalid token),
        so that problems are visible in the workflow logs instead of silently
        producing empty statistics.
        :param generated_query: string query to be sent to the API
        :return: decoded GraphQL JSON output
        """
        headers = {
            "Authorization": f"Bearer {self.access_token}",
        }
        status, data = await self._request("POST",
                                           "https://api.github.com/graphql",
                                           headers,
                                           json_body={"query": generated_query})
        if status != 200 or not isinstance(data, dict):
            raise RuntimeError(f"GitHub GraphQL API returned HTTP {status}")
        errors = data.get("errors")
        if errors:
            messages = "; ".join(str(e.get("message", "")) for e in errors
                               if isinstance(e, dict))
            raise RuntimeError(
                f"GitHub GraphQL query failed: {sanitize(messages)}")
        return data

    async def query_rest(self, path: str,
                         params: Optional[Dict] = None) -> Any:
        """
        Make a request to the REST API. Responses other than 200 (e.g., no
        permission to read traffic data for a repository) yield an empty
        result rather than an error, so a single inaccessible repository does
        not prevent the remaining statistics from being generated.
        :param path: API path to query
        :param params: Query parameters to be passed to the API
        :return: deserialized REST JSON output, or an empty dict
        """
        headers = {
            "Authorization": f"Bearer {self.access_token}",
        }
        status, data = await self._request(
            "GET", f"https://api.github.com/{path.lstrip('/')}",
            headers, params=params)
        return data if status == 200 else {}

    @staticmethod
    def repos_overview(contrib_cursor: Optional[str] = None,
                       owned_cursor: Optional[str] = None) -> str:
        """
        :return: GraphQL query with overview of user repositories
        """
        return f"""{{
  viewer {{
    login,
    name,
    repositories(
        first: 100,
        orderBy: {{
            field: UPDATED_AT,
            direction: DESC
        }},
        isFork: false,
        after: {"null" if owned_cursor is None else '"'+ owned_cursor +'"'}
    ) {{
      pageInfo {{
        hasNextPage
        endCursor
      }}
      nodes {{
        nameWithOwner
        stargazers {{
          totalCount
        }}
        forkCount
        languages(first: 10, orderBy: {{field: SIZE, direction: DESC}}) {{
          edges {{
            size
            node {{
              name
              color
            }}
          }}
        }}
      }}
    }}
    repositoriesContributedTo(
        first: 100,
        includeUserRepositories: false,
        orderBy: {{
            field: UPDATED_AT,
            direction: DESC
        }},
        contributionTypes: [
            COMMIT,
            PULL_REQUEST,
            REPOSITORY,
            PULL_REQUEST_REVIEW
        ]
        after: {"null" if contrib_cursor is None else '"'+ contrib_cursor +'"'}
    ) {{
      pageInfo {{
        hasNextPage
        endCursor
      }}
      nodes {{
        nameWithOwner
        stargazers {{
          totalCount
        }}
        forkCount
        languages(first: 10, orderBy: {{field: SIZE, direction: DESC}}) {{
          edges {{
            size
            node {{
              name
              color
            }}
          }}
        }}
      }}
    }}
  }}
}}
"""

    @staticmethod
    def contrib_years() -> str:
        """
        :return: GraphQL query to get all years the user has been a contributor
        """
        return """
query {
  viewer {
    contributionsCollection {
      contributionYears
    }
  }
}
"""

    @staticmethod
    def contribs_by_year(year: str) -> str:
        """
        :param year: year to query for
        :return: portion of a GraphQL query with desired info for a given year
        """
        return f"""
    year{year}: contributionsCollection(
        from: "{year}-01-01T00:00:00Z",
        to: "{int(year) + 1}-01-01T00:00:00Z"
    ) {{
      contributionCalendar {{
        totalContributions
        weeks {{
          contributionDays {{
            date
            contributionCount
          }}
        }}
      }}
    }}
"""

    @classmethod
    def all_contribs(cls, years: List[str]) -> str:
        """
        :param years: list of years to get contributions for
        :return: query to retrieve contribution information for all user years
        """
        by_years = "\n".join(map(cls.contribs_by_year, years))
        return f"""
query {{
  viewer {{
    {by_years}
  }}
}}
"""


class Stats(object):
    """
    Retrieve and store statistics about GitHub usage.
    """
    def __init__(self, username: str, access_token: str,
                 session: aiohttp.ClientSession,
                 exclude_repos: Optional[Set] = None,
                 exclude_langs: Optional[Set] = None,
                 ignore_forked_repos: bool = False):
        self.username = username
        self._ignore_forked_repos = ignore_forked_repos
        self._exclude_repos = set() if exclude_repos is None else exclude_repos
        self._exclude_langs = set() if exclude_langs is None else exclude_langs
        self.queries = Queries(username, access_token, session)

        self._name = None
        self._stargazers = None
        self._forks = None
        self._total_contributions = None
        self._languages = None
        self._repos = None
        self._lines_changed = None
        self._views = None
        self._days = None
        self._streaks = None
        # The generators run concurrently and share this object, so each lazy
        # load must happen exactly once; the locks make late callers wait for
        # the in-flight load instead of reading half-initialized attributes.
        self._stats_loaded = False
        self._stats_lock = asyncio.Lock()
        self._calendar_loaded = False
        self._calendar_lock = asyncio.Lock()

    async def to_str(self) -> str:
        """
        :return: summary of all available statistics
        """
        languages = await self.languages_proportional
        formatted_languages = "\n  - ".join(
            [f"{k}: {v:0.4f}%" for k, v in languages.items()]
        )
        lines_changed = await self.lines_changed
        current_streak, longest_streak = await self.streaks
        return f"""Name: {await self.name}
Stargazers: {await self.stargazers:,}
Forks: {await self.forks:,}
All-time contributions: {await self.total_contributions:,}
Contributions this year: {await self.contributions_this_year:,}
Current streak: {current_streak:,} days
Longest streak: {longest_streak:,} days
Repositories with contributions: {len(await self.repos)}
Lines of code added: {lines_changed[0]:,}
Lines of code deleted: {lines_changed[1]:,}
Lines of code changed: {lines_changed[0] + lines_changed[1]:,}
Project page views: {await self.views:,}
Languages:
  - {formatted_languages}"""

    async def to_dict(self) -> Dict:
        """
        :return: all statistics as a JSON-serializable dictionary, suitable for
                 further analysis with tools such as jq
        """
        lines_changed = await self.lines_changed
        current_streak, longest_streak = await self.streaks
        return {
            "username": self.username,
            "name": await self.name,
            "stargazers": await self.stargazers,
            "forks": await self.forks,
            "repositories": sorted(await self.repos),
            "total_contributions": await self.total_contributions,
            "contributions_this_year": await self.contributions_this_year,
            "current_streak": current_streak,
            "longest_streak": longest_streak,
            "lines_added": lines_changed[0],
            "lines_deleted": lines_changed[1],
            "views_last_two_weeks": await self.views,
            "languages": {
                k: {"percentage": round(v.get("prop", 0), 4),
                    "bytes": v.get("size", 0),
                    "color": v.get("color")}
                for (k, v) in sorted((await self.languages).items(),
                                     key=lambda t: t[1].get("size", 0),
                                     reverse=True)
            },
        }

    async def get_stats(self) -> None:
        """
        Get lots of summary statistics using one big query. Sets many attributes
        """
        async with self._stats_lock:
            if self._stats_loaded:
                return
            await self._load_stats()
            self._stats_loaded = True

    async def _load_stats(self) -> None:
        self._stargazers = 0
        self._forks = 0
        self._languages = dict()
        self._repos = set()

        next_owned = None
        next_contrib = None
        while True:
            raw_results = await self.queries.query(
                Queries.repos_overview(owned_cursor=next_owned,
                                       contrib_cursor=next_contrib)
            )
            raw_results = raw_results if raw_results is not None else {}

            self._name = (raw_results
                          .get("data", {})
                          .get("viewer", {})
                          .get("name", None))
            if self._name is None:
                self._name = (raw_results
                              .get("data", {})
                              .get("viewer", {})
                              .get("login", "No Name"))

            contrib_repos = (raw_results
                             .get("data", {})
                             .get("viewer", {})
                             .get("repositoriesContributedTo", {}))
            owned_repos = (raw_results
                           .get("data", {})
                           .get("viewer", {})
                           .get("repositories", {}))

            repos = owned_repos.get("nodes", [])
            if not self._ignore_forked_repos:
                repos += contrib_repos.get("nodes", [])

            for repo in repos:
                name = repo.get("nameWithOwner")
                if name in self._repos or matches_any(name, self._exclude_repos):
                    continue
                self._repos.add(name)
                self._stargazers += repo.get("stargazers").get("totalCount", 0)
                self._forks += repo.get("forkCount", 0)

                for lang in repo.get("languages", {}).get("edges", []):
                    name = lang.get("node", {}).get("name", "Other")
                    # Use the attribute directly: the property would try to
                    # re-enter the lock held by get_stats().
                    languages = self._languages
                    if matches_any(name, self._exclude_langs):
                        continue
                    if name in languages:
                        languages[name]["size"] += lang.get("size", 0)
                        languages[name]["occurrences"] += 1
                    else:
                        languages[name] = {
                            "size": lang.get("size", 0),
                            "occurrences": 1,
                            "color": lang.get("node", {}).get("color")
                        }

            if owned_repos.get("pageInfo", {}).get("hasNextPage", False) or \
                    contrib_repos.get("pageInfo", {}).get("hasNextPage", False):
                next_owned = (owned_repos
                              .get("pageInfo", {})
                              .get("endCursor", next_owned))
                next_contrib = (contrib_repos
                                .get("pageInfo", {})
                                .get("endCursor", next_contrib))
            else:
                break

        # TODO: Improve languages to scale by number of contributions to
        #       specific filetypes
        langs_total = sum([v.get("size", 0) for v in self._languages.values()])
        for k, v in self._languages.items():
            v["prop"] = 100 * (v.get("size", 0) / langs_total) if langs_total else 0

    @property
    async def name(self) -> str:
        """
        :return: GitHub user's name (e.g., Jacob Strieb)
        """
        if not self._stats_loaded:
            await self.get_stats()
        return self._name if self._name else self.username

    @property
    async def stargazers(self) -> int:
        """
        :return: total number of stargazers on user's repos
        """
        if not self._stats_loaded:
            await self.get_stats()
        return self._stargazers

    @property
    async def forks(self) -> int:
        """
        :return: total number of forks on user's repos
        """
        if not self._stats_loaded:
            await self.get_stats()
        return self._forks

    @property
    async def languages(self) -> Dict:
        """
        :return: summary of languages used by the user
        """
        if not self._stats_loaded:
            await self.get_stats()
        return self._languages

    @property
    async def languages_proportional(self) -> Dict:
        """
        :return: summary of languages used by the user, with proportional usage
        """
        if not self._stats_loaded:
            await self.get_stats()

        return {k: v.get("prop", 0) for (k, v) in self._languages.items()}

    @property
    async def repos(self) -> List[str]:
        """
        :return: list of names of user's repos
        """
        if not self._stats_loaded:
            await self.get_stats()
        return self._repos

    async def _load_calendar(self) -> None:
        """
        Fetch the contribution calendar for every year in which the user has
        contributed, and cache the per-day contribution counts. The calendar is
        shared by the total contribution count, the streaks, and the heatmap.
        """
        async with self._calendar_lock:
            if self._calendar_loaded:
                return
            days = dict()
            years = (await self.queries.query(Queries.contrib_years())) \
                .get("data", {}) \
                .get("viewer", {}) \
                .get("contributionsCollection", {}) \
                .get("contributionYears", [])
            if years:
                by_year = (await self.queries.query(Queries.all_contribs(years))) \
                    .get("data", {}) \
                    .get("viewer", {})
                for year in by_year.values():
                    for week in year \
                            .get("contributionCalendar", {}) \
                            .get("weeks", []):
                        for day in week.get("contributionDays", []):
                            days[day.get("date")] = \
                                day.get("contributionCount", 0)
            # Publish only a complete calendar, so concurrent readers never see
            # a partially filled one.
            self._days = days
            self._calendar_loaded = True

    @property
    async def total_contributions(self) -> int:
        """
        :return: count of user's total contributions as defined by GitHub
        """
        if self._total_contributions is None:
            await self._load_calendar()
            self._total_contributions = sum(self._days.values())
        return self._total_contributions

    @property
    async def contributions_this_year(self) -> int:
        """
        :return: count of user's contributions in the current calendar year
        """
        await self._load_calendar()
        year = str(date.today().year)
        return sum(count for day, count in self._days.items()
                   if day.startswith(year))

    @property
    async def streaks(self) -> Tuple[int, int]:
        """
        :return: (current streak, longest streak) in days
        """
        if self._streaks is None:
            await self._load_calendar()
            self._streaks = compute_streaks(self._days, date.today())
        return self._streaks

    async def heatmap(self, weeks: int = 26) -> List[List[int]]:
        """
        :param weeks: number of weeks (columns) to include, ending with this week
        :return: contribution counts shaped like GitHub's contribution graph,
                 with one row per weekday (Sunday first) and one column per week
        """
        await self._load_calendar()
        return build_heatmap(self._days, weeks, date.today())

    @property
    async def lines_changed(self) -> Tuple[int, int]:
        """
        :return: count of total lines added, removed, or modified by the user
        """
        if self._lines_changed is not None:
            return self._lines_changed
        additions = 0
        deletions = 0
        for repo in await self.repos:
            r = await self.queries.query_rest(f"/repos/{repo}/stats/contributors")
            for author_obj in r:
                # Handle malformed response from the API by skipping this repo
                if (not isinstance(author_obj, dict)
                        or not isinstance(author_obj.get("author", {}), dict)):
                    continue
                author = author_obj.get("author", {}).get("login", "")
                if author != self.username:
                    continue

                for week in author_obj.get("weeks", []):
                    additions += week.get("a", 0)
                    deletions += week.get("d", 0)

        self._lines_changed = (additions, deletions)
        return self._lines_changed

    @property
    async def views(self) -> int:
        """
        Note: only returns views for the last 14 days (as-per GitHub API)
        :return: total number of page views the user's projects have received
        """
        if self._views is not None:
            return self._views

        total = 0
        for repo in await self.repos:
            r = await self.queries.query_rest(f"/repos/{repo}/traffic/views")
            for view in r.get("views", []):
                total += view.get("count", 0)

        self._views = total
        return total


###############################################################################
# Main Function
###############################################################################

async def main() -> None:
    """
    Used mostly for testing; this module is not usually run standalone
    """
    access_token = os.getenv("ACCESS_TOKEN")
    user = os.getenv("GITHUB_ACTOR")
    timeout = aiohttp.ClientTimeout(total=120)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        s = Stats(user, access_token, session)
        print(await s.to_str())


if __name__ == "__main__":
    asyncio.run(main())
