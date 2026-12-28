#!/usr/bin/env python3
"""Generate SQL queries for the table in a CSV file, each with questions in plain English.

    python3 generate.py                  # trades.csv, settings in config.json
    python3 generate.py sales.csv        # any other table, settings in sales_config.json
    python3 generate.py --config-only    # only write the settings, to edit them first
    python3 generate.py --translate my_queries.sql     # word existing queries instead

It writes three files; another table's files start with its name (sales_queries.sql):
    queries.sql             one query per line
    natural_languages.csv   each query with one text per style
    entites.txt             where the values are in each text, for BIO tagging. One line per query, with
                            one list per text: [start, end, handle, column, value] for every value:
                            [[10, 14, "ticker_1", "ticker", "AAPL"], [21, 24, "number_1", "price", "100"]]
    masked.csv              the same questions with handles instead of values, one text per row:
                            trades in ${ticker_1} above ${number_1}
                            SELECT * FROM trades WHERE ticker = '${ticker_1}' AND price > ${number_1}

Handles are numbered in the order of the text, as that is all a tagger can know. Their
type is what can be seen from the words alone: a column for names, else number, day
(5 March 2024), period (March 2024; it has .start, .end and .next, the day after it),
hour or text (a part of a name). unmask() puts the values back. Texts that are the same
once masked are written once.

No language model is involved. Queries come from templates, filled with values from
real rows. Each query is then parsed again and worded by rules, so a text always
states the whole query. The SQL works in SQLite (3.25+), or in PostgreSQL and DuckDB if
the setting "dialect" says so (only quarters and weekdays differ).

Dates relative to today are written as placeholders, which fill_dates() turns into real
dates just before the query is run:
    ${datenow()}  ${datenow() - 7 days}  ${datenow() + 3 months}
    ${weekstart()} ${monthstart()} ${quarterstart()} ${yearstart()}   the first day of this week
                                 (Monday), month, quarter or year; also with - and +
    ${timenow() - 24 hours}      for columns with a time of day, which must look like
                                 2024-03-05 14:30:00
    '${thisyear()}-03-05'        "5 March", when no year is mentioned; also ${lastyear()}

Load codes with leading zeros (such as 0700) as text, and missing cells as NULL: empty ones,
and in columns of numbers or dates also NA, N/A and the like.

THE SETTINGS are created on the first run from what the CSV looks like, and are yours
to edit from then on. Names are written in the singular; give ["person", "people"]
if the plural is irregular. The first name of a list is the main one.

    dialect           "sqlite", or "postgres" for PostgreSQL and DuckDB
    table             table name in the SQL
    table_aliases     what the table is called in texts: "trade log"
    rows              what one row is called: "trade", "transaction"
    day_first         how dates in numbers are read: true if 5/3/2024 means 5 March, false if it
                      means May 3; "March 5, 2024" is clear and used either way
    row_name          the column that names a row, such as the title of a movie, or null;
                      allows "What is the budget of Avatar?"
    actions           what "we" do with a row: [["make", "made"]] allows "how many trades did we make?"
    columns
      kind            date, timestamp, id, number, category or text
      aliases         names of the column
      adjective       true if values can stand before the row: "buy trades"
      phrases         other ways to say it, with {value}: "in {value}"
      verbs           for a date: "executed" gives "trades executed on ..."
      value_aliases   other names of values: {"United States": ["United States", "US"]}
      value_phrases   whole phrases for a value: {"buy": ["we bought"]} gives "trades we bought"
      comparatives    for a number, highest to lowest and above to below:
                      ["most expensive", "cheapest", "more expensive than", "cheaper than"]
      person          true if it names people: "who has the most trades?"
      filter_weight   how often to filter on it (0 = never)
    product           quantity and price columns that can be multiplied, or null
    metric_aliases    extra names for calculations: {"total_quantity": ["volume"]}
    generation
      count, seed     how many queries; the same seed gives the same output
      simple_share    share of short, simple queries (0 to 1)
      round_numbers   share of number limits that are round (0 to 1)
      calendar_dates  share of date filters on a whole month, quarter or year (0 to 1)
      relative_dates  share of date filters such as "last month", "today", "past 30 days" (0 to 1)
      number_styles   share of numbers written as 10,000, 10k or "five" (0 to 1)
      typing_noise    share of casual texts typed carelessly: lower case, typos, "avg" (0 to 1)
      value_typos     share of those in which a name is misspelled as well (0 to 1)
      openers         how direct questions start: "Give me"
      templates       how often each kind of query occurs (0 = never)
      limits          row limits to choose from
      styles          text styles to write, one CSV column each
"""
import argparse
import csv
import json
import math
import os
import random
import re
from calendar import monthrange
from collections import defaultdict
from datetime import date, datetime, timedelta
from itertools import islice
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN_TABLE = HERE / "trades.csv"  # its files get plain names

STYLES = {
    "instruction": "For each country, show the average price of ...",
    "question": "What is the average price for each country ...?",
    "conversational": "Can you show me the average price ...?",
    "report": "Average price by country. Scope: ...",
    "explanation": "I'm trying to understand how the average price varies ...",
    "steps": "Start with ... Group them by country ...",
    "direct": "Give me the average price by country",
    "short": "avg price by country",
}
TEMPLATES = {"detail": 24, "totals": 14, "grouped": 25, "buy_sell_split": 8, "top_n_per_group": 9, "running_total": 7,
             "above_average": 7, "share_of_total": 6, "compare_periods": 6, "compared_rows": 8, "selected_groups": 4,
             "above_average_groups": 5, "top_rows": 8, "lookup": 6, "by_period": 12, "percentage": 8, "count_groups": 5, "groups_without": 5,
             "groups_with_both": 4, "first_last": 5, "nth_group": 5, "nth_row": 4, "exists": 7, "ratio": 4, "average_per": 7,
             "period_change": 6, "random_rows": 2, "median": 5, "median_groups": 3, "rows_per_group": 8, "value_ranges": 5,
             "running_groups": 4, "two_periods": 6}
OPENERS = ["Give me", "Show me", "Get me", "I want", "I need", "I want to see", "I'd like to see", "Let me see", "Pull up", "Find me",
           "Please show me", "Can I see", "Can you give me", "Could you show me", "Can we get", "Let's see", "Bring up", "Looking for",
           "I'm looking for", "Can you pull", "Could I get", "Send me", "We need"]
SHARES = {"simple_share": 0.35, "round_numbers": 0.5, "calendar_dates": 0.35, "relative_dates": 0.2, "number_styles": 0.2, "typing_noise": 0.15,
          "value_typos": 0.15}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]

# ---- names ----

KINDS = ("date", "timestamp", "id", "number", "category", "text")
NUMBER = re.compile(r"-?(?:(?:0|[1-9]\d*)(?:\.(\d+))?|\.(\d+)|[1-9](?:\.\d+)?[eE][+-]?\d+)")  # a leading zero means it is a code
TIMESTAMP = re.compile(r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d.*")
ID_WORDS = {"id", "key", "no", "code", "zip", "zipcode", "postcode", "phone", "cik", "isbn", "ean", "upc", "imei", "fips", "ssn"}
CODE_WORDS = {"year", "month", "quarter", "week", "weekday", "day", "hour", "class", "pclass", "group", "cluster"}  # numbers used as categories
QUANTITY_WORDS = {"quantity", "qty", "units", "shares"}
# adding these up makes no sense, only averages and extremes do
NOT_ADDITIVE = {"price", "rate", "ratio", "percent", "percentage", "pct", "score", "rating", "age", "avg",
                "average", "mean", "temperature", "temp", "lat", "latitude", "lon", "lng", "longitude",
                "rank", "median", "percentile", "index", "bmi", "depth", "height", "width", "length", "thickness", "pressure",
                "speed", "mag", "magnitude", "gap", "rms", "error", "displacement", "horsepower", "hp", "mpg", "acceleration",
                "expectancy", "exp", "percap", "capita", "glucose", "insulin", "share", "wind", "humidity", "x", "y", "z", "year",
                "period", "std", "stdev", "variance", "min", "max", "minimum", "maximum", "density", "duration", "ph"}
NOT_ADDITIVE -= {"duration"}
BUYS, SELLS = ("buy", "buy_to_cover"), ("sell", "short_sell")
MAX_DISTINCT = 100000  # stop collecting a column's values beyond this
MAX_CATEGORIES = 1000
RESERVED = set("""add all alter analyse analyze and any array as asc between both by case cast check collate column
    commit constraint create cross current_date current_time current_timestamp current_user default deferrable delete
    desc describe distinct do drop else end escape except exists false fetch for foreign from full glob grant group
    having if in index initially inner insert intersect into is isnull join lateral leading left like limit localtime
    natural not notnull null offset on only or order outer overlaps pivot placing primary qualify references returning
    right select session_user set show similar some summarize symmetric table then to trailing transaction true union
    unique unpivot update user using values variadic verbose when where window with""".split())
ACRONYMS = {w.lower(): w for w in """ID URL SKU VAT GDP IP BMI GICS CIK IATA ICAO TV USD EUR GBP GPS IMDB IQ ISO ISBN GPA HR UK US EU
    MPG CO2 PM10 UV DNA CPU GPU RAM""".split()}
ABBREVIATIONS = {"qty": "quantity", "pct": "percentage", "amt": "amount", "avg": "average", "desc": "description",
                 "pop": "population", "mag": "magnitude", "lat": "latitude", "lon": "longitude", "lng": "longitude", "long": "longitude",
                 "temp": "temperature", "percap": "per capita", "dob": "date of birth", "num": "number of", "dept": "department",
                 "cnt": "count", "yr": "year", "acct": "account", "cust": "customer", "prod": "product", "emp": "employee",
                 "mgr": "manager", "txn": "transaction", "addr": "address", "hp": "horsepower", "exp": "expectancy", "std": "standard deviation",
                 "mfr": "manufacturer", "loc": "location", "cat": "category", "govt": "government", "intl": "international"}
UNITS = {"mm": "mm", "cm": "cm", "km": "km", "kg": "kg", "g": "grams", "lb": "pounds", "lbs": "pounds", "ms": "milliseconds",
         "sec": "seconds", "secs": "seconds", "mins": "minutes", "hrs": "hours", "usd": "USD", "eur": "EUR", "gbp": "GBP", "kwh": "kWh"}
# the last word of a column name tells how its values are used: "in France", "by Rowling", "female penguins"
PLACE_WORDS = {"country", "region", "city", "state", "continent", "subcountry", "county", "province", "town", "borough", "zone",
               "district", "island", "neighborhood", "neighbourhood", "location"}
MAKER_WORDS = {"author", "director", "artist", "broker", "publisher", "composer", "photographer", "salesperson", "seller", "agent"}
SOURCE_WORDS = {"origin", "source", "supplier", "vendor"}
ADJECTIVE_WORDS = {"type", "status", "activity", "side", "kind", "class", "species", "sex", "gender", "color", "colour", "breed",
                   "brand", "make", "manufacturer", "category", "genre", "tier", "cut", "nationality"}
PERSON_WORDS = MAKER_WORDS | {"employee", "customer", "player", "driver", "manager", "owner", "user", "student", "teacher", "doctor"}
COMPARATIVES = {
    ("price", "cost", "fare", "fee"): ["most expensive", "cheapest", "more expensive than", "cheaper than"],
    ("age",): ["oldest", "youngest", "older than", "younger than"],
    ("height",): ["tallest", "shortest", "taller than", "shorter than"],
    ("weight", "mass"): ["heaviest", "lightest", "heavier than", "lighter than"],
    ("length", "duration", "runtime", "distance"): ["longest", "shortest", "longer than", "shorter than"],
    ("depth",): ["deepest", "shallowest", "deeper than", "shallower than"],
    ("speed",): ["fastest", "slowest", "faster than", "slower than"],
    ("temperature", "temp"): ["warmest", "coldest", "warmer than", "colder than"],
    ("magnitude", "mag"): ["strongest", "weakest", "stronger than", "weaker than"],
    ("population", "pop"): ["most populous", "least populous", "more populous than", "less populous than"]}
# what people leave out of a name: "Apple" for "Apple Inc."
NAME_ENDINGS = re.compile(r"(?:,? (?:&|and) Co\.?|,? (?:Inc|Corp|Corporation|Company|Co|Ltd|Limited|PLC|plc|p\.l\.c|AG|SE|SA|S\.A|NV|N\.V|LLC|LP|GmbH"
                          r"|Group|Holdings?|Securities|Capital Markets|Global Markets)\.?)$")
# yes/no columns: what can follow "that" for yes and for no; the others become "marked as ..."
FLAG_VERBS = {"survived": ("survived", "did not survive"), "churn": ("churned", "did not churn"), "churned": ("churned", "did not churn"),
              "failed": ("failed", "did not fail"), "passed": ("passed", "did not pass"), "expired": ("expired", "did not expire"),
              "died": ("died", "did not die"), "converted": ("converted", "did not convert"), "won": ("won", "did not win"),
              "responded": ("responded", "did not respond"), "subscribed": ("subscribed", "did not subscribe"),
              "default": ("defaulted", "did not default"), "defaulted": ("defaulted", "did not default")}
FLAG_ADJECTIVES = {"alone", "alive", "active", "male", "female", "vegan", "vegetarian", "remote", "married", "single", "urgent", "public",
                   "private", "valid", "available", "free", "new", "open", "closed", "online", "domestic", "foreign", "internal", "external",
                   "enabled", "disabled", "deleted", "verified", "fruity", "hard", "organic", "sold", "paid", "late", "overdue", "recurring"}
FLAG_THINGS = {"service", "security", "backup", "protection", "support", "billing", "insurance", "discount", "warranty", "parking", "pool",
               "garden", "balcony", "kitchen", "wifi", "coupon", "promotion", "loan", "mortgage", "housing", "phone", "internet", "contract",
               "subscription", "tv", "movies", "partner", "dependents", "children", "chocolate", "caramel", "nougat", "ac", "elevator",
               "diabetes", "hypertension", "email", "website", "delivery", "disability"}
NOT_FLAGS = {"outcome", "target", "label", "result", "class", "group", "type", "code", "level", "sex", "gender", "side", "status", "count",
             "number", "binary", "value", "size", "answer", "response", "y"}
IRREGULAR = {"person": "people", "child": "children", "man": "men", "woman": "women", "mouse": "mice", "foot": "feet", "tooth": "teeth",
             "analysis": "analyses", "taxi": "taxis", "crisis": "crises", "shelf": "shelves", "leaf": "leaves", "wife": "wives"}
UNCHANGED = {"species", "series", "news", "sheep", "aircraft", "data", "fish", "information", "equipment", "diabetes", "weather", "sales data"}
# cells that mean "no value": always, and only among numbers or dates ("NA" can also be a country)
ALWAYS_MISSING = {"#N/A", "#n/a", "NaN", "nan", "NULL", "null", "<NA>"}  # but Nan is a city and Null a surname
MAYBE_MISSING = {"nan", "null", "na", "n/a", "none", "-", "--", "?", ".", "unknown", "missing"}


def words(name):
    """'unitPrice', 'unit_price' and 'Unit Price' all give ['unit', 'price']."""
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name)
    return [w for w in re.split(r"[\W_]+", name.lower()) if w] or ["column"]


def slug(name):
    return "_".join(words(name))


def plural(noun):
    head, _, last = noun.rpartition(" ")
    if last in UNCHANGED or last in IRREGULAR.values() or len(last) > 4 and singular(last):  # "passengers"
        return noun
    if last in IRREGULAR:
        return f"{head} {IRREGULAR[last]}".strip()
    if re.search(r"[^aeiou]y$", noun):
        return noun[:-1] + "ies"
    return noun + ("es" if re.search(r"(s|x|z|ch|sh)$", noun) else "s")


def singular(noun):
    """Singular of a plural noun, or None if it does not look plural."""
    head, _, last = noun.rpartition(" ")
    for one, many in IRREGULAR.items():
        if last == many:
            return f"{head} {one}".strip()
    if last in UNCHANGED or not noun.endswith("s") or noun.endswith(("ss", "us", "is")):
        return None
    if noun.endswith(("movies", "cookies")):
        return noun[:-1]
    if noun.endswith("ies"):
        return noun[:-3] + "y"
    return noun[:-2] if re.search(r"(ss|x|ch|sh)es$", noun) else noun[:-1]


def identifier(name):
    """The name as written in SQL, quoted only when necessary."""
    if re.fullmatch(r"[a-z_][a-z0-9_]*", name) and name not in RESERVED:
        return name
    return '"' + name.replace('"', '""') + '"'


def spoken(name):
    """'unit_price' -> 'unit price', 'customerId' -> 'customer ID', 'is_new' -> 'new flag', 'temp_max' -> 'max temperature'."""
    parts = words(name)
    if len(parts) > 1 and parts[-1] in UNITS and parts[-1] not in ("usd", "eur", "gbp"):  # bill_length_mm
        parts = parts[:-1]
    if len(parts) > 1 and parts[-1] in ("max", "min", "avg"):
        parts = parts[-1:] + parts[:-1]
    if parts[-1] == "exp" and parts[0] != "life":
        parts = [p if p != "exp" else "exp." for p in parts]
    parts = [ACRONYMS.get(w) or ABBREVIATIONS.get(w, w) for w in parts]
    if len(parts) > 1 and parts[0] in ("is", "has"):
        parts = parts[1:] + ["flag"]
    if len(parts) > 1 and parts[-1] == "at":  # created_at
        parts[-1] = "time"
    return " ".join(parts)


def pair(name):
    """'trade' -> ('trade', 'trades'); a given (singular, plural) stays."""
    return (name, plural(name)) if isinstance(name, str) else tuple(name)


def companion(path, name):
    """Where the file `name` that belongs to `path` lives.

    queries.sql -> config.json, sales_queries.sql -> sales_config.json, x.sql -> x_config.json
    """
    for base in ("queries.sql", "natural_languages.csv", "masked.csv"):
        if path.name.endswith(base):
            return path.with_name(path.name[:-len(base)] + name)
    return path.with_name(f"{path.stem}_{name}")


# ---- dates relative to today ----

class Moment(str):
    """A placeholder for a day, such as ${datenow() - 7 days}; fill_dates() puts the date in."""


DIALECTS = ("sqlite", "postgres")
STARTS = {"day": "datenow", "time": "timenow", "week": "weekstart", "month": "monthstart", "quarter": "quarterstart", "year": "yearstart"}
MOMENT = rf"\$\{{(?:{'|'.join(STARTS.values())})\(\)(?: [-+] \d+ (?:minutes|hours|days|months|years))?\}}"
YEARS = {"${thisyear()}": 0, "${lastyear()}": 1}  # '${thisyear()}-03-05' for "5 March"
SOME_YEAR = "2024"  # stands in for them; a leap year, as "February" then ends on the 29th
LATEST = r"\(SELECT MAX\((?:\w+|\"[^\"]+\")\) FROM (?:\w+|\"[^\"]+\")\)"


def moment(start="day", back=0, unit="day"):
    """Today, this moment or the first day of this week, month, quarter or year; some units earlier (or later, if negative)."""
    return Moment(f"${{{STARTS[start]}()" + (f" {'-' if back > 0 else '+'} {abs(back)} {unit}s" if back else "") + "}")


def read_moment(text):
    """(start, how far back, unit) of a placeholder, or None if the text is something else."""
    if not re.fullmatch(MOMENT, text):
        return None
    name, sign, number, unit = re.fullmatch(r"\$\{(\w+)\(\)(?: ([-+]) (\d+) (\w+)s)?\}", text).groups()
    return next(k for k, v in STARTS.items() if v == name), int(number or 0) * (-1 if sign == "+" else 1), unit


def fill_dates(sql, now=None):
    """Replace every placeholder by its date or time: ${datenow() - 1 days} -> '2024-03-04'."""
    now = now or datetime.now()

    def fill(match):
        start, back, unit = read_moment(match[0])
        first = {"week": now - timedelta(days=now.weekday()), "month": now.replace(day=1), "year": now.replace(month=1, day=1),
                 "quarter": now.replace(month=(now.month - 1) // 3 * 3 + 1, day=1)}.get(start, now)
        if unit in ("month", "year"):
            months = first.year * 12 + first.month - 1 - back * (12 if unit == "year" else 1)
            year, month = months // 12, months % 12 + 1
            first = first.replace(year=year, month=month, day=min(first.day, monthrange(year, month)[1]))
        elif unit:
            first -= timedelta(**{unit + "s": back})
        return f"'{first:%Y-%m-%d %H:%M:%S}'" if start == "time" else f"'{first:%Y-%m-%d}'"

    def fill_year(match):
        year, month = now.year - YEARS[match[1]], int(match[2])
        return f"{year}-{match[2]}-{min(int(match[3]), monthrange(year, month)[1]):02d}"

    sql = re.sub(r"(\$\{(?:this|last)year\(\)\})-(\d\d)-(\d\d)", fill_year, sql)
    return re.sub(MOMENT, fill, sql)


def plain_day(text):
    """(day, None) for '2024-03-05'; for '${thisyear()}-03-05' a day in some year, and which year is meant."""
    for name, back in YEARS.items():
        if text.startswith(name):
            return date.fromisoformat(SOME_YEAR + text[len(name):][:6]), back
    return date.fromisoformat(text[:10]), None


def shift_day(text, days):
    """The day so many days later, with the same kind of year; None if that leaves the year."""
    day, back = plain_day(text)
    other = day + timedelta(days=days)
    if back is None:
        return str(other)
    return text[:-6] + str(other)[4:] if other.year == day.year else None


def period_sql(day, unit, dialect):
    """The month, quarter, year, weekday or hour of a date column."""
    if unit == "hour":
        return f"SUBSTR(CAST({day} AS VARCHAR), 12, 2)"
    if unit in ("month", "year"):
        return f"SUBSTR(CAST({day} AS VARCHAR), 1, {7 if unit == 'month' else 4})"
    if dialect == "sqlite":
        return f"STRFTIME('%w', {day})" if unit == "weekday" else f"STRFTIME('%Y', {day}) || '-Q' || ((STRFTIME('%m', {day}) + 2) / 3)"
    return f"EXTRACT(DOW FROM {day})" if unit == "weekday" else f"EXTRACT(YEAR FROM {day}) || '-Q' || EXTRACT(QUARTER FROM {day})"


def hour_name(column):
    """The same for its hour."""
    return column + "\thour"


def weekday_name(column):
    """The name under which the weekday of a date column can be filtered."""
    return column + "\tweekday"


# ---- settings ----

def column_aliases(names):
    """column -> names derived from the header; no name is shared by two columns."""
    full = {}
    for name in names:
        text = spoken(name)
        full[name] = name if text in full.values() else text
    result, used = {}, set(full.values())
    for name, text in full.items():
        result[name] = [text]
        parts = words(name)
        raw = " ".join(ACRONYMS.get(w, w) for w in parts)  # people also type the header itself
        unit = f"{text} in {UNITS[parts[-1]]}" if len(parts) > 1 and parts[-1] in UNITS and len(parts[-1]) > 1 else text
        for extra in (re.sub(r" name$", "", text), re.sub(r" ID$", " number", text), unit, raw if parts[0] not in ("is", "has") and parts[-1] != "at" else text):
            if extra.lower() not in {u.lower() for u in used}:
                used.add(extra)
                result[name].append(extra)
    return result


def row_name(noun, columns):
    """The column that names a row, such as the title of a movie; None if there is none."""
    own = set(words(noun or "x")) | {"name", "title", "full"}
    for c in columns:
        parts = words(c["name"])
        named = set(parts) <= own or len(parts) == 1 and parts[0].endswith("name") and parts[0] not in ("filename", "username", "surname")
        named = named or parts[-1] in ("security", "company", "movie", "film", "song", "album", "book", "player", "team", "product", "hotel",
                                       "restaurant", "university", "school") and c.get("share", 1) > 0.95
        if c["kind"] == "text" and not c["numeric"] and named and c.get("share", 1) > 0.6:
            return c["name"]
    return None


def default_config(table, columns):
    """Settings for a table, guessed from its name and columns."""
    noun = singular(" ".join(words(table)))
    aliases = column_aliases([c["name"] for c in columns])
    config = {"dialect": "sqlite", "day_first": True, "table": table, "table_aliases": [f"{' '.join(words(table))} table"],
              "rows": [noun, f"{noun} record"] if noun else [f"{' '.join(words(table))} record"],
              "row_name": row_name(noun, columns), "actions": [], "columns": {}}
    compared = set()
    # "in Boston" is only clear if one column holds such places
    last_words = [words(c["name"])[-1] for c in columns if c["kind"] == "category"]
    places = sum(w in PLACE_WORDS for w in last_words)
    for c in columns:
        entry = config["columns"][c["name"]] = {"kind": c["kind"], "aliases": aliases[c["name"]]}
        if c["kind"] == "category" and not c["numeric"]:
            last = words(c["name"])[-1]
            alone = last_words.count(last) == 1
            entry["adjective"] = last in ADJECTIVE_WORDS and alone and not c.get("codes", False)
            entry["phrases"] = [] if not alone else ["in {value}", "from {value}"] if last in PLACE_WORDS and places == len(
                {w for w in last_words if w in PLACE_WORDS}) else ["by {value}"] if last in MAKER_WORDS else \
                ["from {value}"] if last in SOURCE_WORDS else ["on {value}"] if last in ("day", "weekday") else []
            entry["value_aliases"] = {}
            if alone and last in PERSON_WORDS or alone and last == "name" and words(c["name"])[0] in PERSON_WORDS:
                entry["person"] = True
        if c["kind"] in ("date", "timestamp"):
            entry["verbs"] = ["recorded"]
        if c["kind"] == "number":  # "longest penguins" is no good for a bill length
            own = [w for w in words(c["name"]) if w not in UNITS and w not in words(noun or "x")]
            pick = next((g for g in COMPARATIVES if len(own) == 1 and own[0] in g and g not in compared), None)
            if pick:
                compared.add(pick)
                entry["comparatives"] = list(COMPARATIVES[pick])
        entry["filter_weight"] = {"date": 4, "timestamp": 4, "id": 0.7, "text": 0.5}.get(c["kind"], 2)
    numbers = [c["name"] for c in columns if c["kind"] == "number"]
    quantity = next((n for n in numbers if QUANTITY_WORDS & set(words(n))), None)
    price = next((n for n in numbers if "price" in words(n)), None)
    config["product"] = {"quantity": quantity, "price": price, "sql_name": "value", "aliases": [
        f"value ({aliases[quantity][0]} times {aliases[price][0]})"]} if quantity and price else None
    config["metric_aliases"] = {}
    config["generation"] = {"count": 100000, "seed": 42, **SHARES, "openers": list(OPENERS),
                            "templates": dict(TEMPLATES), "limits": [1, 3, 5, 10, 15, 20, 25, 50, 100, 250, 500],
                            "styles": list(STYLES)}
    return config


def generation_settings(config):
    """The generation settings, with defaults for those left out."""
    given = config["generation"]
    settings = {**default_config("x", [])["generation"], **given}
    settings["templates"] = {**TEMPLATES, **given.get("templates", {})}
    return settings


YES_NO = (("0", "1"), ("false", "true"), ("no", "yes"), ("n", "y"), ("f", "t"))


def is_flag(values):
    return len(values) == 2 and tuple(sorted(v.lower() for v in values)) in YES_NO


def flag_phrases(name, values):
    """Phrases for a yes/no column: "that are active", "with discount", "that survived", "marked as adult"."""
    first, *rest = words(name)
    if not is_flag(values):
        return {}
    if rest and first in ("is", "was", "has"):
        last, thing = rest[-1], " ".join(ACRONYMS.get(w, w) for w in rest)
    else:
        first, last, thing = None, ([first] + rest)[-1], spoken(name)
        if last in NOT_FLAGS:
            return {}
    if first == "has" or first is None and last in FLAG_THINGS:
        yes, no = [f"with {thing}"], [f"without {thing}"]
    elif last in FLAG_VERBS and thing == last:
        yes, no = ([f"that {text}"] for text in FLAG_VERBS[last])
    elif first == "was" or last in FLAG_ADJECTIVES and thing == last:
        verb = "were" if first == "was" else "are"
        yes, no = [f"that {verb} {thing}"], [f"that {verb} not {thing}"]
    else:
        yes, no = [f"marked as {thing}", f"flagged as {thing}"], [f"not marked as {thing}", f"not flagged as {thing}"]
    return {v: yes if v.lower() in {y for _, y in YES_NO} else no for v in values}


def write_json(value, indent=0):
    """JSON with short lists and objects kept on one line."""
    flat = json.dumps(value, ensure_ascii=False)
    if not isinstance(value, dict) or indent and len(flat) + indent < 100 or not value:
        return flat
    space = " " * (indent + 2)
    items = [f"{space}{json.dumps(k, ensure_ascii=False)}: {write_json(v, indent + 2)}" for k, v in value.items()]
    return "{\n" + ",\n".join(items) + "\n" + " " * indent + "}"


def load_config(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as error:
        raise SystemExit(f"{path} is not valid JSON: {error}")


def check_config(config, header, path):
    """Stop with a list of everything that is wrong in the settings."""
    problems = []

    def names(value, where, needed=True):
        good = isinstance(value, list) and all(
            isinstance(n, str) and n.strip() or isinstance(n, list) and len(n) == 2 and all(isinstance(x, str) and x for x in n)
            for n in value)
        if not good or needed and not value:
            problems.append(f'{where} must be a list of names, each "name" or ["singular", "plural"]')
            return []
        return [pair(n) for n in value]

    def unknown(entry, allowed, where):
        for key in set(entry) - set(allowed):
            problems.append(f"{where}: unknown setting {key}")

    unknown(config, ("dialect", "day_first", "table", "table_aliases", "rows", "row_name", "actions", "columns", "product", "metric_aliases", "generation"), "settings")
    if config.get("dialect", "sqlite") not in DIALECTS:
        problems.append(f"dialect must be one of {', '.join(DIALECTS)}")
    if not isinstance(config.get("day_first", True), bool):
        problems.append("day_first must be true or false")
    actions = config.get("actions", [])
    if not isinstance(actions, list) or not all(isinstance(a, list) and len(a) == 2 and all(isinstance(x, str) and x for x in a) for a in actions):
        problems.append('actions must be a list of pairs such as ["make", "made"]')
    missing = [key for key in ("table", "table_aliases", "rows", "columns", "generation") if key not in config]
    if missing:
        problems.append(f"missing: {', '.join(missing)}")
        raise SystemExit(f"{path}:\n  " + "\n  ".join(problems))
    names(config["table_aliases"], "table_aliases")
    names(config["rows"], "rows")
    columns = config["columns"]
    if list(columns) != header:
        extra, missing = set(columns) - set(header), set(header) - set(columns)
        problems.append("columns do not match the CSV" + (f"; not in the CSV: {', '.join(sorted(extra))}" if extra else "")
                        + (f"; missing: {', '.join(sorted(missing))}" if missing else "")
                        + ("; keep them in the order of the CSV" if not extra and not missing else ""))
    if config.get("row_name") is not None and config["row_name"] not in columns:
        problems.append(f"row_name: there is no column {config['row_name']}")
    owner, phrase_owner, compared = {}, {}, {}
    for name, entry in columns.items():
        where = f"column {name}"
        unknown(entry, ("kind", "aliases", "adjective", "phrases", "verbs", "value_aliases", "value_phrases", "comparatives", "person", "filter_weight"), where)
        words_for = entry.get("comparatives", [])
        if not isinstance(words_for, list) or len(words_for) not in (0, 4) or not all(isinstance(w, str) and w.strip() for w in words_for):
            problems.append(f'{where}: comparatives must be four texts: ["oldest", "youngest", "older than", "younger than"]')
        else:
            for text in words_for:
                if compared.setdefault(text.lower(), name) != name:
                    problems.append(f'"{text}" is a comparative of both {compared[text.lower()]} and {name}')
        if entry.get("kind") not in KINDS:
            problems.append(f"{where}: kind must be one of {', '.join(KINDS)}")
        for alias, _ in names(entry.get("aliases"), f"{where}: aliases"):
            if owner.setdefault(alias.lower(), name) != name:
                problems.append(f'"{alias}" is an alias of both {owner[alias.lower()]} and {name}')
        for phrase in entry.get("phrases", []):
            if phrase.count("{value}") != 1:
                problems.append(f'{where}: the phrase "{phrase}" must contain {{value}} once')
        if not isinstance(entry.get("filter_weight", 1), (int, float)) or entry.get("filter_weight", 1) < 0:
            problems.append(f"{where}: filter_weight must be 0 or more")
        meaning = {}
        for value, others in entry.get("value_aliases", {}).items():
            if not isinstance(others, list) or not others:
                problems.append(f"{where}: value_aliases of {value} must be a list")
                continue
            for other in others:
                if meaning.setdefault(other.lower(), value) != value:
                    problems.append(f'{where}: "{other}" means both {meaning[other.lower()]} and {value}')
        for value, phrases in entry.get("value_phrases", {}).items():
            if not isinstance(phrases, list) or not all(isinstance(p, str) and p.strip() for p in phrases):
                problems.append(f"{where}: value_phrases of {value} must be a list of texts")
                continue
            for phrase in phrases:
                if phrase_owner.setdefault(phrase.lower(), (name, value)) != (name, value):
                    problems.append(f'"{phrase}" is a phrase for two different values')
    product = config.get("product")
    if product:
        unknown(product, ("quantity", "price", "sql_name", "aliases"), "product")
        for part in ("quantity", "price"):
            if columns.get(product.get(part), {}).get("kind") != "number":
                problems.append(f"product: {part} must be a column of kind number")
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", product.get("sql_name", "")):
            problems.append("product: sql_name must be a plain lowercase SQL name")
        for alias, _ in names(product.get("aliases"), "product: aliases"):
            if alias.lower() in owner:
                problems.append(f'"{alias}" is an alias of both the product and {owner[alias.lower()]}')
    generation = config["generation"]
    unknown(generation, ("count", "seed", *SHARES, "openers", "templates", "limits", "styles"), "generation")
    openers = generation.get("openers", OPENERS)
    if not isinstance(openers, list) or not openers or not all(isinstance(o, str) and o.strip() for o in openers):
        problems.append('generation: openers must be a list of texts such as "Give me"')
    for key in SHARES:
        if not isinstance(generation.get(key, 0), (int, float)) or not 0 <= generation.get(key, 0) <= 1:
            problems.append(f"generation: {key} must be between 0 and 1")
    unknown(generation.get("templates", {}), TEMPLATES, "templates")
    unknown(generation.get("styles", []), STYLES, "styles")
    if not generation.get("styles", STYLES) or not generation.get("limits", [1]):
        problems.append("generation: styles and limits cannot be empty")
    if not all(isinstance(n, int) and n > 0 for n in generation.get("limits", [])):
        problems.append("generation: limits must be whole numbers above 0")
    if problems:
        raise SystemExit(f"{path}:\n  " + "\n  ".join(problems))


# ---- the table ----

class Schema:
    """What the columns are and what can be calculated: the settings combined with facts from the CSV."""

    def __init__(self, config, columns, values):
        self.config, self.columns = config, columns
        self.table = config["table"]
        self.dialect = config.get("dialect", "sqlite")
        self.info = {c["name"]: c for c in columns}
        self.names = [c["name"] for c in columns]
        self.categories = self.of_kind("category")
        self.dates = self.of_kind("date")
        self.times = self.dates + self.of_kind("timestamp")
        self.ids = self.of_kind("id")
        self.numbers = self.of_kind("number")
        self.additive = [n for n in self.numbers if not NOT_ADDITIVE & set(words(n)) and not self.info[n].get("fraction")]
        # numbers that are years: "after 1990"; "in 1990" is only clear if nothing else is a date
        self.years = [n for n in self.categories + self.numbers if self.info[n].get("years")]
        self.plain_year = self.years[0] if len(self.years) == 1 and slug(self.years[0]) == "year" and not self.times else None
        self.row_name = config.get("row_name")
        self.known_values = {v.lower() for c in self.categories for v in values[c]}
        # the column telling buys from sells, in a table of trades
        self.side = next((c["name"] for c in columns if c.get("side")), None)
        product = config.get("product")
        self.quantity_price = (product["quantity"], product["price"]) if product else None
        self.product = product_sql(config)
        # what quantity * price is called when selected; "*" stands for it as a column name
        self.product_alias = self.free(product["sql_name"]) if product else None
        self.measures = [identifier(n) for n in self.numbers] + ([self.product] if product else [])
        self.group_id = next((n for n in self.ids if self.info[n]["repeated"]), None)
        self.group_keys = self.categories + self.dates[:1] + ([self.group_id] if self.group_id else [])
        self.noun = singular(" ".join(words(self.table)))
        self.metrics = self._metrics()  # (expression, alias, function, column or None, additive)
        self.short_names = self._short_names(values)
        self.shared_values = self._shared_values(values)
        # columns where a value typed in lower case could no longer be recognised
        self.case_matters = {c for c in self.names if c not in self.categories
                             or len({v.lower() for v in values[c]}) < len(values[c])}

    def of_kind(self, kind):
        return [c["name"] for c in self.columns if c["kind"] == kind]

    def setting(self, column, key, default=None):
        return self.config["columns"].get(column, {}).get(key, default)

    def spellings(self, column, value):
        """The ways a value may be written in a text."""
        return self.setting(column, "value_aliases", {}).get(value) or [value.replace("_", " ")] + self.short_names.get((column, value), [])

    def _short_names(self, values):
        """(column, "Apple Inc.") -> ["Apple"], where that cannot be taken for another value."""
        result, taken = {}, defaultdict(set)
        for column in self.categories:
            for value in values[column]:
                taken[value.lower()].add((column, value))
        for column in self.categories:
            for value in values[column]:
                short = re.sub(r"^The (?=\w+ )", "", value)
                while NAME_ENDINGS.search(short):
                    short = NAME_ENDINGS.sub("", short)
                if short != value and re.search(r"\w\w", short):
                    result[column, value] = short
        for (column, value), short in result.items():
            taken[short.lower()].add((column, value))
        unclear = {short for (column, value), short in result.items() if any(short.lower() == v.lower() for c in self.categories for v in values[c])
                   or sum(c == column for c, _ in taken[short.lower()]) > 1}
        return {key: [short] for key, short in result.items() if short not in unclear}

    def _shared_values(self, values):
        """Spellings that occur in several columns, so that "in X" alone would be unclear."""
        owners = defaultdict(set)
        for column in self.categories:
            for value in values[column]:
                for text in self.spellings(column, value) + [value]:
                    owners[text.lower()].add(column)
        return {text for text, columns in owners.items() if len(columns) > 1}

    def is_quoted(self, column):
        """Whether values of the column are written as SQL strings."""
        return column != "*" and not self.info[column]["numeric"]

    def free(self, name):
        """`name`, changed if a column or the table already uses it."""
        taken = {n.lower() for n in self.names} | {self.table.lower()}
        while name in taken:
            name += "_"
        return name

    def _metrics(self):
        found = [("COUNT(*)", f"{slug(self.noun or self.table)}_count", "count", None, True)]

        def add(functions, expression, label, column, additive=False):
            for function, prefix in functions:
                found.append((f"{function.upper()}({expression})", f"{prefix}_{label}", function, column,
                              additive and function == "sum"))

        totals = [("sum", "total"), ("avg", "avg"), ("max", "max"), ("min", "min")]
        for n in self.additive:
            add(totals, identifier(n), slug(n), n, True)
        if self.product:
            add(totals, self.product, self.config["product"]["sql_name"], "*", True)
        for n in self.numbers:
            if n not in self.additive:
                add([("min", "min"), ("max", "max"), ("avg", "avg")], identifier(n), slug(n), n)
        if self.product:
            quantity, price = self.quantity_price
            whole = self.info[price]["decimals"] == 0 and self.info[quantity]["decimals"] == 0
            found.append((f"{'1.0 * ' if whole else ''}SUM({self.product}) / SUM({identifier(quantity)})",
                          "vwap" if self.side else f"weighted_avg_{slug(price)}", "ratio", "*", False))
        for n in self.numbers:
            name = identifier(n)
            found.append((f"MAX({name}) - MIN({name})", f"{slug(n)}_range", "range", n, False))
        for n in [n for n in self.ids if self.info[n]["repeated"]] + [
                n for n in self.categories if self.info[n]["distinct"] > 2]:
            base = [w for w in words(n) if w not in ("id", "name")] or words(n)
            found.append((f"COUNT(DISTINCT {identifier(n)})", f"distinct_{plural('_'.join(base))}", "distinct", n, False))
        unique, seen = [], set()
        for expression, alias, *rest in found:
            alias = self.free(alias)
            while alias in seen:
                alias += "_2"
            seen.add(alias)
            unique.append((expression, alias, *rest))
        return unique


def product_sql(config):
    product = config.get("product")
    return f"{identifier(product['quantity'])} * {identifier(product['price'])}" if product else None


# ---- reading the CSV ----

def _is_date(value):
    try:
        return len(value) == 10 and bool(date.fromisoformat(value))
    except ValueError:
        return False


def _is_timestamp(value):
    return bool(TIMESTAMP.fullmatch(value)) and _is_date(value[:10])


class _Column:
    """Collects what is needed to classify one column. Empty cells are ignored."""

    def __init__(self, name):
        self.name = name
        self.values, self.full, self.missing = set(), False, False
        self.number = self.date = self.timestamp = True
        self.decimals, self.low, self.high = 0, None, None
        self.markers, self.maybe = set(), set()  # cells that mean "missing", and those that might

    def update(self, cells):
        new = set(cells) - self.values - self.markers - self.maybe
        self.markers |= {v for v in new if not v.strip() or v.strip() in ALWAYS_MISSING}
        self.maybe |= {v for v in new if v.strip().lower() in MAYBE_MISSING}
        new -= self.markers | self.maybe
        if not new:
            return
        if self.number:
            matches = [NUMBER.fullmatch(v) for v in new]
            self.number = all(matches)
            if self.number:
                self.decimals = max(self.decimals, max(6 if "e" in m[0].lower() else len(m[1] or m[2] or "") for m in matches))
        self.date = self.date and all(map(_is_date, new))
        self.timestamp = self.timestamp and all(map(_is_timestamp, new))
        key = float if self.number else str
        low, high = min(new, key=key), max(new, key=key)
        if self.low is None:
            self.low, self.high = low, high
        else:
            self.low, self.high = min(self.low, low, key=key), max(self.high, high, key=key)
        if not self.full:
            self.values |= new
            self.full = len(self.values) > MAX_DISTINCT

    def settle(self):
        """Decide what "NA" and the like mean, once all rows have been seen."""
        if self.values and (self.number or self.date or self.timestamp):
            self.markers |= self.maybe
        elif self.maybe:
            self.values |= self.maybe
            self.number = self.date = self.timestamp = False
            self.low, self.high = min(self.values), max(self.values)
        self.missing = bool(self.markers)

    def describe(self, rows, kind=None):
        distinct = len(self.values)
        repeated = not self.full and distinct <= rows / 2
        name = words(self.name)
        number = self.number and distinct > 0
        whole = number and self.decimals == 0
        if kind is None:
            if distinct and self.date:
                kind = "date"
            elif distinct and self.timestamp:
                kind = "timestamp"
            elif whole and (name[-1] in ID_WORDS or name == ["number"] and distinct > 20 or distinct > 20 and len(name[-1]) > 4
                            and name[-1].endswith("id") and name[-1] not in ("valid", "period", "covid", "rapid", "solid", "fluid", "humid")):
                kind = "id"
            elif whole and repeated and distinct <= MAX_CATEGORIES and (
                    distinct <= 2 or name[-1] in CODE_WORDS or name[0] in ("is", "has")):
                kind = "category"
            elif number:
                kind = "number"
            else:
                kind = "category" if repeated and 0 < distinct <= MAX_CATEGORIES else "text"
        elif (kind == "number" and not number or kind == "id" and not whole
              or kind == "date" and not (distinct and self.date)
              or kind == "timestamp" and not (distinct and self.timestamp)
              or kind == "category" and (self.full or not distinct)):
            raise SystemExit(f"column {self.name} cannot be of kind {kind}, its values do not fit")
        result = {"name": self.name, "kind": kind, "numeric": number, "decimals": self.decimals if number else 0,
                  "distinct": distinct, "repeated": repeated, "missing": self.missing}
        result["markers"] = sorted(self.markers - {""})
        result["share"] = distinct / rows
        result["codes"] = bool(self.values) and max(map(len, self.values)) <= 2
        if number:
            low, high = float(self.low), float(self.high)
            result["fraction"] = self.decimals > 0 and low >= 0 and high <= 1
            result["years"] = whole and "year" in name and 1000 <= low and high < 3000
        if kind == "category" and self.values == set(BUYS + SELLS):
            result["side"] = True
        return result


def read_table(path, rng, sample_size=20000):
    """Return (header, columns, random sample of rows, number of rows)."""
    sample, rows = [], 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            raise SystemExit(f"{path} is empty")
        if not all(h.strip() for h in header) or len({h.lower() for h in header}) < len(header):
            raise SystemExit(f"{path} needs a header line with a different name for every column")
        columns = [_Column(h) for h in header]
        while True:
            block = [row for row in islice(reader, 50000)]
            if not block:
                break
            block = [row for row in block if row]  # blank lines
            for row in block:
                if len(row) != len(header):
                    raise SystemExit(f"{path}: data row {rows + 1} has {len(row)} cells instead of {len(header)}")
                if rows < sample_size:  # reservoir sampling
                    sample.append(row)
                else:
                    j = rng.randint(0, rows)
                    if j < sample_size:
                        sample[j] = row
                rows += 1
            if block:
                for column, cells in zip(columns, zip(*block)):
                    column.update(cells)
    if not rows:
        raise SystemExit(f"{path} has no rows")
    for column in columns:
        column.settle()
    # from here on, "" stands for every kind of missing value
    clean = [["" if v in c.markers else v for c, v in zip(columns, row)] for row in sample]
    return header, columns, [dict(zip(header, row)) for row in clean], rows


def advice(column, kind):
    """A hint if a column holds numbers or dates that SQL would not recognise."""
    some = list(islice(column.values, 200))
    if kind not in ("text", "category") or not some or column.number:
        return None
    if sum(bool(re.fullmatch(r"[-(]?[$€£]? ?\d{1,3}(,\d{3})*(\.\d+)?\)?[%€£$]?", v)) for v in some) > 0.95 * len(some) \
            and any(re.search(r"[$€£%,]", v) for v in some):
        return f"{column.name} looks like numbers ({some[0]}); remove $ , % to use it as such"
    month = "|".join(m[:3] for m in MONTHS)
    if sum(bool(re.match(rf"\d{{1,2}}[/.-]\d{{1,2}}[/.-]\d{{2,4}}\b|(\d{{1,2}}[ -])?({month})[a-z]*[ -]\d", v)) for v in some) > 0.95 * len(some):
        return f"{column.name} looks like dates ({some[0]}); write them as 2024-03-05 to use them as such"
    return None


def prepare(path, config_path, table, rng):
    """Read the CSV and its settings, creating the settings if there are none: (schema, data for the generator)."""
    header, columns, sample, rows = read_table(path, rng)
    if config_path.exists():
        config = load_config(config_path)
        check_config(config, header, config_path)
    else:
        config = default_config(table or slug(path.stem), [c.describe(rows) for c in columns])
        newest = max((c.high[:10] for c in columns if config["columns"][c.name]["kind"] in ("date", "timestamp")), default="")
        if newest < str(date.today() - timedelta(days=400)):  # "last month" is of no use for old data
            config["generation"]["relative_dates"] = 0
        for c in columns:
            if config["columns"][c.name]["kind"] == "category":
                phrases = flag_phrases(c.name, sorted(c.values))
                if phrases:
                    config["columns"][c.name]["value_phrases"] = phrases
        with open(config_path, "w", encoding="utf-8") as f:
            f.write(write_json(config) + "\n")
        print(f"Created {config_path}; edit it to change names and settings")
        check_config(config, header, config_path)
    if table:
        config["table"] = table
    described = [c.describe(rows, config["columns"][c.name]["kind"]) for c in columns]
    for c in columns:
        hint = advice(c, config["columns"][c.name]["kind"])
        if hint:
            print(f"Hint: {hint}")
        if config["columns"][c.name]["kind"] == "timestamp" and c.low[10] == "T":
            print(f"Load {c.name} with a space between date and time: {c.low[:19].replace('T', ' ')}")
        if c.markers - {""}:
            print(f"Load as NULL in {c.name}: {', '.join(map(repr, sorted(c.markers - {''})))}")
    values = {c.name: sorted(c.values) for c in columns if config["columns"][c.name]["kind"] == "category"}
    return Schema(config, described, values), (sample, values, {c.name: (c.low, c.high) for c in columns})


# ---- generating SQL ----

def quote(value):
    return "'" + value.replace("'", "''") + "'"


def usable(value):
    """Whether a cell can be a filter value in a one-line query."""
    return value != "" and len(value) <= 80 and value.isprintable()


def threshold_step(values):
    """A round number about a tenth of the size of the average value."""
    mean = abs(sum(values) / len(values)) if values else 0
    return 10.0 ** (math.floor(math.log10(mean)) - 1) if mean else 1.0


def rounded(value, direction, decimals):
    """The value rounded down or up (math.floor or math.ceil) to one or two digits, as text."""
    if value <= 0:
        return f"{value:.{decimals}f}"
    step = 10.0 ** max(-decimals, math.floor(math.log10(value)) - (1 if value > 20 else 0))
    text = f"{direction(round(value / step, 6)) * step:.{decimals}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def calendar_period(day, months):
    """First and last day of the month, quarter or year (1, 3 or 12 months) around a day."""
    first = (day.month - 1) // months * months + 1
    last = first + months - 1
    return date(day.year, first, 1), date(day.year, last, monthrange(day.year, last)[1])


class QueryGenerator:
    def __init__(self, schema, sample, distinct, ranges, rng):
        self.schema, self.sample, self.rng = schema, sample, rng
        self.settings = generation_settings(schema.config)
        self.distinct = {c: [v for v in values if usable(v)] for c, values in distinct.items()}
        self.ranges = ranges
        self.days = {c: tuple(date.fromisoformat(v[:10]) for v in ranges[c]) for c in schema.times}
        self.metric_pairs = [m[:2] for m in schema.metrics]
        self.additive_metrics = [m[:2] for m in schema.metrics if m[4]]
        self.thresholds = self.having_thresholds()

        s = schema
        # numbers without missing values, as those would count as the lowest
        self.complete = [c for c in s.numbers if c not in s.years and all(row[c] not in (None, '') for row in sample)]
        long_enough = [c for c in s.times if (self.days[c][1] - self.days[c][0]).days >= 2]
        self.period_columns = long_enough[:1]
        possible = {
            "detail": True, "totals": True, "grouped": s.group_keys, "share_of_total": s.group_keys,
            "selected_groups": s.group_keys, "above_average_groups": s.group_keys, "compared_rows": s.measures,
            "buy_sell_split": s.side and s.additive and len(s.group_keys) > 1, "top_n_per_group": len(s.categories) > 1,
            "running_total": s.dates, "above_average": s.categories and s.additive,
            "compare_periods": s.categories and self.period_columns,
            "by_period": s.times, "percentage": s.categories, "count_groups": s.group_keys, "nth_group": s.group_keys,
            "groups_without": s.group_keys and s.categories and len(set(s.categories + s.dates + s.numbers)) > 1,
            "groups_with_both": any(len(self.distinct[c]) > 1 and set(s.group_keys) - {c} for c in s.categories),
            "top_rows": s.row_name and s.numbers, "lookup": s.row_name and len(s.names) > 1, "first_last": s.times, "nth_row": s.numbers and len(s.names) > 1,
            "exists": True, "random_rows": True, "ratio": any(len(self.distinct[c]) > 1 for c in s.categories),
            "average_per": s.group_keys or s.times, "period_change": s.times and self.months(s.times[0]) >= 3,
            "median": self.complete, "median_groups": self.complete and s.group_keys, "rows_per_group": self.complete and s.group_keys,
            "value_ranges": self.complete and any(self.cuts(c) for c in self.complete), "running_groups": s.group_keys and s.times and self.additive_metrics,
            "two_periods": s.dates and self.months(s.dates[0]) >= 2,
        }
        self.templates = [(getattr(self, name), weight) for name, weight in self.settings["templates"].items()
                          if weight > 0 and possible[name]]
        if not self.templates:
            raise SystemExit("none of the templates with a weight above 0 fits this table")
        self.simple = False  # whether the query being built should be short

    def months(self, column):
        first, last = self.days[column]
        return (last.year - first.year) * 12 + last.month - first.month

    def having_thresholds(self):
        """[(expression, step, largest multiple)] for conditions on sums and averages."""
        s, result = self.schema, []
        for expression, _, function, column, _ in s.metrics:
            if function not in ("sum", "avg"):
                continue
            if column == "*":
                quantity, price = s.quantity_price
                values = [float(r[quantity]) * float(r[price]) for r in self.sample if r[quantity] and r[price]]
            else:
                values = [float(r[column]) for r in self.sample if r[column] != ""]
            step = 1000.0 if s.side and column == "*" and function == "sum" else threshold_step(values)
            result.append((expression, step, (500 if column == "*" else 200) if function == "sum" else 30))
        return result

    # ---- building blocks ----

    def compare(self, column, operator, *values):
        name = self.schema.product if column == "*" else identifier(column)
        values = [v if isinstance(v, Moment) else quote(str(v)) if self.schema.is_quoted(column) else re.sub(r"^(-?)\.", r"\g<1>0.", str(v)) for v in values]
        if operator.endswith("BETWEEN"):
            return f"{name} {operator} {values[0]} AND {values[1]}"
        if operator.endswith("IN"):
            return f"{name} {operator} ({', '.join(values)})"
        return f"{name} {operator} {values[0]}"

    def pattern(self, column, value):
        """A LIKE condition on part of `value`, or None if it has no suitable part."""
        rng, parts = self.rng, re.findall(r"[A-Za-z0-9]{3,}", value)
        if column == self.schema.side or not parts:
            return None
        negated = "NOT " if rng.random() < 0.15 else ""
        start, end = re.match(r"[A-Za-z0-9]{3,}", value), re.search(r"[A-Za-z0-9]{3,}$", value)
        options = [(part, f"%{part}%") for part in parts]
        if start:
            part = start[0][:rng.randint(3, len(start[0]))]
            options.append((part, part + "%"))
        if end:
            options.append((end[0], "%" + end[0]))
        options = [o for o in options if o[0] != value]  # "starts with swaps" for "swaps"
        if not options:
            return None
        pattern = rng.choice(options)[1]
        return f"{identifier(column)} {negated}LIKE '{pattern}'"

    def predicate(self, column, row):
        """A condition on `column`, usually one that is true for `row`."""
        rng = self.rng
        if column == "*":
            quantity, price = self.schema.quantity_price
            decimals = min(2, self.schema.info[quantity]["decimals"] + self.schema.info[price]["decimals"])
            return self.number_predicate(column, float(row[quantity]) * float(row[price]), decimals)
        value, info = row[column], self.schema.info[column]
        kind = info["kind"]
        if value == "":
            return f"{identifier(column)} IS NULL"
        if info["missing"] and rng.random() < 0.15:
            return f"{identifier(column)} IS NOT NULL"
        if kind in ("text", "category") and self.schema.is_quoted(column) and rng.random() < (0.5 if kind == "text" else 0.1):
            condition = self.pattern(column, value)
            if condition:
                return condition
        if kind == "text":
            return self.compare(column, "=", value)
        if kind == "category":
            others = [v for v in self.distinct[column] if v != value]
            roll = rng.random()
            if roll < 0.55 or not others:
                return self.compare(column, "=", value)
            if len(others) == 1:
                return self.compare(column, "=", value)
            key = str if self.schema.is_quoted(column) else float
            if info["numeric"] and len(others) > 4 and rng.random() < 0.6:  # years, months, hours
                other = rng.choice(others)
                low, high = sorted((value, other), key=float)
                if value == low:
                    return self.compare(column, *rng.choice([(">=", low), ("<", high), ("BETWEEN", low, high), ("BETWEEN", low, high)]))
                return self.compare(column, *rng.choice([("<=", high), (">", low), ("BETWEEN", low, high), ("BETWEEN", low, high)]))
            if roll < 0.82:
                values = rng.sample(others, min(len(others) - 1, rng.randint(1, 4))) + [value]
                return self.compare(column, "IN", *sorted(values, key=key))
            if roll < 0.91 and len(others) > 2:
                values = rng.sample(others, rng.randint(2, min(4, len(others) - 1)))
                return self.compare(column, "NOT IN", *sorted(values, key=key))
            return self.compare(column, "<>", rng.choice(others))
        if kind in ("date", "timestamp"):
            return self.day_predicate(column, date.fromisoformat(value[:10]), kind == "timestamp")
        if kind == "id":
            v, roll = int(value), rng.random()
            if roll < 0.3:
                return self.compare(column, "=", v)
            if roll < 0.4:
                picked = {v} | {int(r[column]) for r in rng.sample(self.sample, min(3, len(self.sample))) if r[column]}
                if len(picked) > 1:
                    return self.compare(column, "IN", *sorted(picked))
            smallest, largest = (int(x) for x in self.ranges[column])
            spread = max(1, round(0.15 * (largest - smallest)))
            return self.compare(column, "BETWEEN", max(smallest, v - rng.randint(0, spread)), v + rng.randint(1, spread))
        return self.number_predicate(column, float(value), info["decimals"])

    def number_predicate(self, column, v, decimals):
        rng = self.rng
        if abs(v) >= 0.1:  # nobody asks for "above 31.95376472"
            decimals = min(decimals, 0 if abs(v) >= 1000 else 2 if abs(v) >= 1 else 3)
        if column in self.schema.years:
            year = int(v)
            return self.compare(column, *rng.choice([("=", year), (">=", year - rng.randint(0, 5)), ("<=", year + rng.randint(0, 5)),
                                                     ("BETWEEN", year - rng.randint(0, 5), year + rng.randint(1, 5))]))
        low, high = v * rng.uniform(0.2, 0.95), v * rng.uniform(1.05, 4)
        if v < 0:
            low, high = high, low
        if decimals == 0:
            low, high = math.floor(low), int(high) + 1
        else:
            low, high = f"{low:.{decimals}f}", f"{high + 10 ** -decimals:.{decimals}f}"
        if v > 0 and (v >= 1000000 and self.settings["round_numbers"] or rng.random() < self.settings["round_numbers"]):
            low, high = rounded(float(low), math.floor, decimals), rounded(float(high), math.ceil, decimals)
        options = [(">=", low), ("<=", high), ("BETWEEN", low, high)]
        if float(low) < v < float(high):
            options += [(">", low), ("<", high)]
            if v > 0 and rng.random() < 0.3:  # a range the row lies outside of
                further = float(high) * rng.uniform(1.5, 4)
                options.append(("NOT BETWEEN", high, rounded(further + 1, math.ceil, decimals)))
        return self.compare(column, *rng.choice(options))

    def day_predicate(self, column, day, has_time):
        rng, (first_day, last_day) = self.rng, self.days[column]
        if rng.random() < self.settings["relative_dates"]:
            return self.relative_predicate(column, has_time)
        roll = rng.random()
        if roll < 0.04:
            return self.weekday_predicate(column, day)
        if has_time and roll < 0.16:
            return self.hour_predicate(column, day)
        roll = rng.random()
        if roll < self.settings["calendar_dates"]:
            start, end = self.calendar_range(day)
            year = str(day.year)
            if start.year == end.year and rng.random() < self.settings["relative_dates"]:  # "in March", of this year or the last
                year = Moment(rng.choice(["${thisyear()}", "${thisyear()}", "${lastyear()}"]))
            edge = rng.random() < 0.35
            if edge:  # since March 2024, before 2023
                start, end = calendar_period(day, 12 if rng.random() < 0.5 and not isinstance(year, Moment) else 1)
            return self.between_days(column, start, end, has_time, year, rng.choice(["from", "from", "before", "after", "until"]) if edge else None)
        start, end = max(first_day, day - timedelta(days=rng.randint(0, 270))), min(last_day, day + timedelta(days=rng.randint(1, 270)))
        if rng.random() < 0.3:  # days close together
            start, end = day - timedelta(days=rng.randint(0, 9)), day + timedelta(days=rng.randint(1, 9))
        kind = rng.choices([None, "on", "from", "before", "after", "until"], [45, 20, 13, 6, 6, 8])[0]
        year = str(day.year)
        if start.year == end.year == day.year and rng.random() < self.settings["relative_dates"] / 2:
            year = Moment("${thisyear()}")
        return self.between_days(column, *((day, day) if kind == "on" else (start, end)), has_time, year, kind if kind != "on" else None)

    def calendar_range(self, day):
        """A week, or some whole months or years, around a day."""
        rng, roll = self.rng, self.rng.random()
        if roll < 0.12:
            monday = day - timedelta(days=day.weekday())
            return monday, monday + timedelta(days=6)
        if roll < 0.24:  # January to April 2024
            other = rng.choice([m for m in range(1, 13) if m != day.month])
            return date(day.year, min(day.month, other), 1), calendar_period(date(day.year, max(day.month, other), 1), 1)[1]
        if roll < 0.3:  # 2022 to 2024
            return date(day.year - rng.randint(0, 1), 1, 1), date(day.year + rng.randint(1, 2), 12, 31)
        return calendar_period(day, rng.choice([1, 1, 1, 3, 6, 12, 12]))

    def between_days(self, column, start, end, has_time, year, kind=None):
        """The condition for a range of days, or for one side of it. A time is compared with the start of the next day."""
        def literal(day):
            text = str(day)
            return year + text[4:] if isinstance(year, Moment) else text
        following = end + timedelta(days=1)
        if isinstance(year, Moment) and following.year != end.year:  # no next year in the placeholders
            kind = "from" if has_time else kind
        if kind == "before":
            return self.compare(column, "<", literal(start))
        if kind == "from" or kind == "after" and has_time:
            return self.compare(column, ">=", literal(start))
        if kind == "after":
            return self.compare(column, ">", literal(end))
        if kind == "until":
            return self.compare(column, "<", literal(following)) if has_time else self.compare(column, "<=", literal(end))
        if has_time:
            return f"{self.compare(column, '>=', literal(start))} AND {self.compare(column, '<', literal(following))}"
        return self.compare(column, "=", literal(start)) if start == end else self.compare(column, "BETWEEN", literal(start), literal(end))

    def hour_predicate(self, column, day):
        """A condition on the time of day, on every day or on one."""
        rng = self.rng
        first, last = rng.choice([(9, 17), (8, 18), (6, 12), (12, 18), (18, 24), (0, 6), tuple(sorted(rng.sample(range(24), 2)))])
        name = period_sql(identifier(column), "hour", self.schema.dialect)
        roll = rng.random()
        if roll < 0.3:
            edge = rng.randint(1, 23)
            return self.compare(column, ">=", f"{day} {edge:02d}:00:00") + (
                f" AND {self.compare(column, '<', f'{day} {rng.randint(edge + 1, 23):02d}:00:00')}" if edge < 23 and rng.random() < 0.6 else "")
        if roll < 0.75:
            return f"{name} BETWEEN '{first:02d}' AND '{last - 1:02d}'" if last - first > 1 else f"{name} = '{first:02d}'"
        return f"{name} {rng.choice(['>=', '<'])} '{rng.randint(1, 23):02d}'"

    def relative_predicate(self, column, has_time):
        """A condition relative to today."""
        rng = self.rng

        def between(start, end, following):
            """From a day up to and including another; a time is compared with the day following it."""
            if has_time:
                return f"{self.compare(column, '>=', start)} AND {self.compare(column, '<', following)}"
            return self.compare(column, "=", start) if start == end else self.compare(column, "BETWEEN", start, end)

        number, unit = rng.choice([(7, "day"), (7, "day"), (30, "day"), (30, "day"), (90, "day"), (60, "day"), (14, "day"), (10, "day"), (21, "day"),
                                   (28, "day"), (rng.randint(2, 10), "day"), (rng.randint(2, 365), "day"), (1, "month"), (3, "month"), (6, "month"),
                                   (12, "month"), (2, "month"), (1, "year"), (2, "year"), (3, "year"), (5, "year")])
        start = rng.choice(["week", "week", "month", "month", "month", "quarter", "year", "year"])
        size, step = {"week": (7, "day"), "month": (1, "month"), "quarter": (3, "month"), "year": (1, "year")}[start]
        ways = {"last": 26, "this": 16, "previous": 16, "day": 16, "ago": 6, "before": 2, "next": 3, "since": 6, "until": 2, "window": 4,
                "latest": 0 if has_time else 3, "hours": 25 if has_time else 0}
        way = rng.choices(list(ways), ways.values())[0]
        if way == "last":
            return self.compare(column, ">=", moment("day", number, unit))
        if way == "this":
            return self.compare(column, ">=", moment(start))
        if way == "previous":
            return between(moment(start, size, step), moment(start, 1), moment(start))
        if way == "day":
            back = rng.choice([0, 0, 0, 1, 1, 1, 1, 2, 7, rng.randint(2, 14), -1])
            if has_time and back == 0:
                return self.compare(column, ">=", moment())
            return between(moment("day", back), moment("day", back), moment("day", back - 1))
        if way == "ago":
            return self.compare(column, "<", moment("day", number, unit))
        if way == "before":
            return self.compare(column, "<", moment(rng.choice([start, "day"])))
        if way == "next":
            if start == "week" and rng.random() < 0.5:
                return between(moment("week", -7), moment("week", -13), moment("week", -14))
            number = number if unit == "day" and number > 1 else 7
            return between(moment(), moment("day", -number), moment("day", -number - 1))
        if way == "since":
            return self.compare(column, ">=", rng.choice([moment(start, size, step), moment(start, size, step), moment("day", 1)]))
        if way == "until":
            return self.compare(column, "<", moment()) if has_time else self.compare(column, "<=", moment("day", rng.choice([0, 1])))
        if way == "window":  # between 7 and 30 days ago
            near, far = sorted(rng.sample([2, 3, 5, 7, 10, 14, 30, 60, 90, 180], 2))
            return between(moment("day", far), moment("day", near), moment("day", near - 1))
        if way == "hours":
            number, unit = rng.choice([(24, "hour"), (24, "hour"), (48, "hour"), (12, "hour"), (1, "hour"), (rng.randint(2, 72), "hour"), (30, "minute"), (15, "minute")])
            return self.compare(column, ">=" if rng.random() < 0.85 else "<", moment("time", number, unit))
        return self.compare(column, "=", Moment(f"(SELECT MAX({identifier(column)}) FROM {self.table})"))

    def weekday_predicate(self, column, day):
        """A condition on the day of the week."""
        def literal(number):
            return f"'{number}'" if self.schema.dialect == "sqlite" else str(number)
        own, name = day.isoweekday() % 7, period_sql(identifier(column), "weekday", self.schema.dialect)
        if self.rng.random() < 0.7:
            return f"{name} = {literal(own)}"
        days = [0, 6] if own in (0, 6) else [1, 2, 3, 4, 5]
        if self.rng.random() < 0.4:
            days = sorted({own, self.rng.randint(1, 5)} | {1 + own % 5})
        return f"{name} IN ({', '.join(map(literal, days))})"

    def weight(self, column):
        """How readily a column is picked for a filter."""
        return 0.7 if column == "*" else self.schema.setting(column, "filter_weight", 1)

    def where(self, minimum=0, maximum=3, exclude=(), extra=None):
        """A WHERE clause (with leading space), or '' when no filter is drawn. extra: (column, a condition to include)"""
        if self.simple:
            minimum, maximum = 0, 1 if self.rng.random() < 0.6 else 2
        count = self.rng.randint(minimum, maximum)
        columns = [c for c in self.schema.names + (["*"] if self.schema.product else []) if c not in exclude and self.weight(c) > 0]
        # weighted sample without replacement
        columns.sort(key=lambda c: self.rng.random() ** (1 / self.weight(c)), reverse=True)
        row = self.rng.choice(self.sample)
        columns = [c for c in columns if self.can_filter(c, row)]
        either = [c for c in columns[:count] if c == "*" or self.schema.info[c]["kind"] != "timestamp"][:2]
        parts = []
        if len(either) == 2 and self.rng.random() < 0.15:
            either.sort(key=self.position)
            parts.append(self.either(either, row))
            columns = [c for c in columns if c not in either]
            count -= 2
        parts = [(self.position(either[0]), p) for p in parts] + ([(self.position(extra[0]), extra[1])] if extra else [])
        # always in table column order: the texts shuffle the conditions, so no other order could be learned
        parts = [p for _, p in sorted(parts + [(self.position(c), self.predicate(c, row)) for c in columns[:count]])]
        return " WHERE " + " AND ".join(parts) if parts else ""

    def position(self, column):
        return len(self.schema.names) if column == "*" else self.schema.names.index(column)

    def can_filter(self, column, row):
        if column == "*":
            return all(row[c] != "" for c in self.schema.quantity_price)
        return row[column] == "" or usable(row[column])

    def either(self, columns, row):
        """(a OR b). Lists are avoided: "A, B or C or ..." is unclear in English."""
        parts = []
        for column in columns:
            condition = self.predicate(column, row)
            while " IN (" in condition:
                condition = self.predicate(column, row)
            parts.append(condition)
        return f"({' OR '.join(parts)})"

    def having(self, key=None, wanted=None):
        """A condition on a group, such as SUM(quantity) > 500; about the calculation `wanted` if possible."""
        rng = self.rng
        # half of the limits fit the size of the groups; the others suit filtered rows
        size = 1 / self.schema.info[key]["share"] if key and rng.random() < 0.5 else 1
        possible = [t for t in self.thresholds if t[0] == wanted]
        if wanted == "COUNT(*)" or not possible and (not self.thresholds or rng.random() < 0.4):
            if size > 60:
                step = threshold_step([size])
                threshold = str(max(1, int(rng.randint(2, 15) * step)))
            else:
                threshold = str(rng.choice([1, 1, 2, 3, 5, 10, 20, 50, rng.randint(2, 50)]))
            operator = rng.choice([">", ">", ">=", "<"])
            if threshold == "1":
                operator = ">"
            expression = "COUNT(*)"
        else:
            expression, step, most = rng.choice(possible or self.thresholds)
            if size > 60 and expression.startswith("SUM"):
                step = max(1, threshold_step([step * 10 * size]))
                most = 20
            threshold = f"{rng.randint(1, most) * step:.{max(0, -math.floor(math.log10(step)))}f}"
            operator = rng.choice([">", ">", ">=", "<"])
        return f"{expression} {operator} {threshold}"

    def selection(self):
        """Pick what to select from single rows: (column names, SQL)."""
        rng, names = self.rng, self.schema.names
        if rng.random() < (0.6 if self.simple else 0.25):
            return names, "*"
        chosen = rng.sample(names, min(len(names), rng.choice([1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8])))
        columns, sql = list(chosen), [identifier(c) for c in chosen]  # any order; the texts name them in the same one
        if self.schema.product and rng.random() < 0.15:
            columns.append("*")
            sql.append(f"{self.schema.product} AS {self.schema.product_alias}")
        return columns, ", ".join(sql)

    def ordering(self, columns):
        """Optional ORDER BY and LIMIT for single rows."""
        rng, order = self.rng, ""
        roll = rng.random()
        if roll < 0.7 and not (self.simple and rng.random() < 0.6):
            first = rng.choice(columns)
            # with every column in the order, LIMIT gives the same rows every time
            rest = [c for c in columns if c != first] if roll < 0.4 else []
            names = [self.schema.product_alias if c == "*" else identifier(c) for c in [first] + rest]
            order = f" ORDER BY {names[0]} {self.direction()}" + "".join(f", {n}" for n in names[1:])
        return order + (f" LIMIT {self.limit()}" if rng.random() < (0.3 if self.simple else 0.65) else "")

    def metrics(self, low, high, keys=()):
        """Some calculations, as (expression, alias)."""
        possible = self.metrics_for(keys)
        if low == 1 and self.rng.random() < 0.2:  # counting is what people ask for most
            return possible[:1]
        return self.rng.sample(possible, min(len(possible), self.rng.randint(low, high)))

    def metrics_for(self, keys):
        """All calculations but the number of countries per country, which is always 1."""
        pointless = {f"COUNT(DISTINCT {key})" for key in keys}
        return [m for m in self.metric_pairs if m[0] not in pointless]

    def where_grouped(self, keys, maximum, exclude=()):
        """Filters for a grouped query; grouping by country is pointless for one country."""
        keys = list(keys)
        for _ in range(10):
            where = self.where(0, maximum, exclude)
            if not any(f" {key} = " in where for key in keys):
                return where
        return ""

    def direction(self):
        return self.rng.choice(["ASC", "DESC", "DESC"])

    def limit(self):
        return self.rng.choice(self.settings["limits"])

    # ---- query templates ----

    @property
    def table(self):
        return identifier(self.schema.table)

    def detail(self):
        columns, selected = self.selection()
        distinct = "DISTINCT " if selected != "*" and self.rng.random() < (0.5 if len(columns) < 3 else 0.15) else ""
        return f"SELECT {distinct}{selected} FROM {self.table}{self.where(0, 4)}{self.ordering(columns)}"

    def totals(self):
        selected = ", ".join(f"{e} AS {a}" for e, a in self.metrics(1, 1 if self.simple else self.rng.choice([1, 2, 4])))
        return f"SELECT {selected} FROM {self.table}{self.where(0, 4)}"

    def grouped(self):
        rng, possible = self.rng, self.schema.group_keys
        keys = rng.sample(possible, min(len(possible), 1 if self.simple else rng.choice([1, 1, 1, 2, 2, 3])))
        metrics = self.metrics(1, 1 if self.simple else rng.choice([1, 2, 3]), map(identifier, keys))
        group = ", ".join(map(identifier, keys))
        selected = ", ".join(f"{e} AS {a}" for e, a in metrics)
        having = ""
        if rng.random() < (0.15 if self.simple else 0.3):
            having = f" HAVING {self.having(keys[0] if len(keys) == 1 else None, metrics[0][0] if self.simple or rng.random() < 0.5 else None)}"
        if len(keys) == 1 and keys[0] in self.schema.categories and len(self.distinct[keys[0]]) > 2 and rng.random() < 0.08:  # A or B?
            pair_of = sorted(rng.sample(self.distinct[keys[0]], 2), key=str if self.schema.is_quoted(keys[0]) else float)
            where = self.where(0, 1, (keys[0],), (keys[0], self.compare(keys[0], "IN", *pair_of)))
            return f"SELECT {group}, {metrics[0][0]} AS {metrics[0][1]} FROM {self.table}{where} GROUP BY {group}"
        sql = f"SELECT {group}, {selected} FROM {self.table}{self.where_grouped(map(identifier, keys), 3)} GROUP BY {group}{having}"
        roll = rng.random()
        if roll < 0.2:
            return sql
        if roll < 0.35:
            sql += f" ORDER BY {group}"
        else:
            sql += f" ORDER BY {rng.choice(metrics)[1]} {self.direction()}, {group}"
        if len(keys) == len(metrics) == 1 and roll >= 0.35 and rng.random() < 0.3:  # which one is the best?
            return sql + f" LIMIT {rng.choice([1, 1, 1, 3, 5])}"
        return sql + (f" LIMIT {self.limit()}" if rng.random() < 0.6 else "")

    def compared_rows(self):
        """Rows compared with the average, or equal to the extreme, of all rows or of the filtered ones."""
        rng = self.rng
        measure = rng.choice(self.schema.measures)
        columns, selected = self.selection()
        comparison = rng.choice(["= (SELECT MAX", "= (SELECT MIN", "> (SELECT AVG", "> (SELECT AVG", "< (SELECT AVG"])
        where = self.where(0, 3)
        inner = where if rng.random() < 0.6 else ""
        return (f"SELECT {selected} FROM {self.table}{where + ' AND' if where else ' WHERE'} "
                f"{measure} {comparison}({measure}) FROM {self.table}{inner}){self.ordering(columns)}")

    def selected_groups(self):
        """Totals over the rows of those groups that meet a condition."""
        name = self.rng.choice(self.schema.group_keys)
        key = identifier(name)
        selected = ", ".join(f"{e} AS {a}" for e, a in self.metrics(1, 3))
        return (f"SELECT {selected} FROM {self.table} WHERE {key} IN "
                f"(SELECT {key} FROM {self.table} GROUP BY {key} HAVING {self.having(name)})")

    def above_average_groups(self):
        """Groups whose value is above or below the average group."""
        rng, grouped = self.rng, self.schema.free("grouped")
        key = identifier(rng.choice(self.schema.group_keys))
        expression, alias = rng.choice(self.metrics_for([key]))
        limit = f" LIMIT {self.limit()}" if rng.random() < 0.4 else ""
        return (f"WITH {grouped} AS (SELECT {key}, {expression} AS {alias} FROM {self.table}{self.where_grouped([key], 3)} "
                f"GROUP BY {key}) SELECT {key}, {alias} FROM {grouped} "
                f"WHERE {alias} {rng.choice('>><')} (SELECT AVG({alias}) FROM {grouped}) "
                f"ORDER BY {alias} {self.direction()}, {key}{limit}")

    def buy_sell_split(self):
        s = self.schema
        side, free = identifier(s.side), s.free
        key = identifier(self.rng.choice([k for k in s.group_keys if k != s.side]))
        value = self.rng.choice([identifier(s.additive[0])] + ([s.product] if s.product else []))
        buys, sells = (f"{side} IN ({', '.join(map(quote, v))})" for v in (BUYS, SELLS))
        return (f"SELECT {key}, SUM(CASE WHEN {buys} THEN {value} ELSE 0 END) AS {free('bought')}, "
                f"SUM(CASE WHEN {sells} THEN {value} ELSE 0 END) AS {free('sold')}, "
                f"SUM(CASE WHEN {buys} THEN {value} ELSE -({value}) END) AS {free('net')} "
                f"FROM {self.table}{self.where_grouped([key], 3, (s.side,))} GROUP BY {key} "
                f"ORDER BY {free(self.rng.choice(['bought', 'sold', 'net']))} {self.direction()}, {key} "
                f"LIMIT {self.limit()}")

    def top_n_per_group(self):
        rng, free = self.rng, self.schema.free
        partition, item = map(identifier, rng.sample(self.schema.categories, 2))
        expression, alias = rng.choice(self.metrics_for([partition, item]))
        grouped, ranked, rn = free("grouped"), free("ranked"), free("rn")

        return (f"WITH {grouped} AS (SELECT {partition}, {item}, {expression} AS {alias} "
                f"FROM {self.table}{self.where_grouped([partition, item], 3)} GROUP BY {partition}, {item}), "
                f"{ranked} AS (SELECT {partition}, {item}, {alias}, ROW_NUMBER() OVER "
                f"(PARTITION BY {partition} ORDER BY {alias} {self.direction()}, {item}) AS {rn} FROM {grouped}) "
                f"SELECT {partition}, {item}, {alias}, {rn} FROM {ranked} "
                f"WHERE {rn} <= {rng.randint(1, 10)} ORDER BY {partition}, {rn}")

    def running_total(self):
        day, daily = identifier(self.schema.dates[0]), self.schema.free("daily")
        roll = self.rng.random()
        expression, alias = self.rng.choice(self.additive_metrics if roll < 0.35 else self.metric_pairs)
        if roll < 0.35:
            extra, name = f"SUM({alias}) OVER (ORDER BY {day})", f"running_{alias}"
        elif roll < 0.7:
            days = self.rng.choice([5, 10, 20, 50])
            extra = f"AVG({alias}) OVER (ORDER BY {day} ROWS BETWEEN {days - 1} PRECEDING AND CURRENT ROW)"
            name = f"moving_avg_{days}"
        else:
            extra, name = f"{alias} - LAG({alias}) OVER (ORDER BY {day})", "change"
        return (f"WITH {daily} AS (SELECT {day}, {expression} AS {alias} FROM {self.table}{self.where(1, 3)} "
                f"GROUP BY {day}) SELECT {day}, {alias}, {extra} AS {self.schema.free(name)} "
                f"FROM {daily} ORDER BY {day}")

    def above_average(self):
        rng, s, free = self.rng, self.schema, self.schema.free
        key = identifier(rng.choice(s.categories))
        measure = rng.choice(s.measures)
        filtered, averages, average = free("filtered"), free("averages"), free("avg_value")
        count, unit = free(f"{slug(s.table)}_above_avg"), s.additive[0]

        # The same filter applies to the rows and to the average they are compared with.
        return (f"WITH {filtered} AS (SELECT * FROM {self.table}{self.where(1, 3)}), "
                f"{averages} AS (SELECT {key}, AVG({measure}) AS {average} FROM {filtered} GROUP BY {key}) "
                f"SELECT f.{key}, COUNT(*) AS {count}, SUM(f.{identifier(unit)}) AS {free('total_' + slug(unit))} "
                f"FROM {filtered} f JOIN {averages} a ON f.{key} = a.{key} "
                f"WHERE {measure} > {rng.choice(['1.5', '2', '3', '5', '1'])} * a.{average} "
                f"GROUP BY f.{key} ORDER BY {count} {self.direction()}, f.{key} "
                f"LIMIT {self.limit()}")

    def share_of_total(self):
        key = identifier(self.rng.choice(self.schema.group_keys))
        expression, alias = self.rng.choice(self.additive_metrics)
        grouped, share = self.schema.free("grouped"), self.schema.free("pct_of_total")
        return (f"WITH {grouped} AS (SELECT {key}, {expression} AS {alias} FROM {self.table}{self.where_grouped([key], 3)} "
                f"GROUP BY {key}) SELECT {key}, {alias}, 100.0 * {alias} / SUM({alias}) OVER () AS {share} "
                f"FROM {grouped} ORDER BY {share} {self.direction()}, {key} LIMIT {self.limit()}")

    def compare_periods(self):
        rng, free = self.rng, self.schema.free
        key = identifier(rng.choice(self.schema.categories))
        expression, alias = rng.choice(self.metrics_for([key]))
        column = self.period_columns[0]
        first_day, last_day = self.days[column]
        length = rng.choice([30, 60, 90, 180, 365])
        span = (last_day - first_day).days
        length = min(length, max(1, span // 2))
        start = first_day + timedelta(days=rng.randint(0, max(0, span - 2 * length)))
        middle, end = start + timedelta(days=length), start + timedelta(days=2 * length)
        extra = self.where_grouped([key], 2, (column,)).replace(" WHERE ", " AND ", 1)
        before, after, change, day = free("before"), free("after"), free("change"), identifier(column)

        def period(low, high):
            return (f"(SELECT {key}, {expression} AS {alias} FROM {self.table} "
                    f"WHERE {day} >= '{low}' AND {day} < '{high}'{extra} GROUP BY {key})")

        return (f"WITH {before} AS {period(start, middle)}, {after} AS {period(middle, end)} "
                f"SELECT b.{key}, b.{alias} AS {free('before_value')}, a.{alias} AS {free('after_value')}, "
                f"a.{alias} - b.{alias} AS {change} FROM {before} b JOIN {after} a ON b.{key} = a.{key} "
                f"ORDER BY {change} {self.direction()}, b.{key}")

    # ---- questions people often ask ----

    def by_period(self):
        """Totals per month or year, possibly split by a category."""
        rng, day = self.rng, identifier(self.rng.choice(self.schema.times))
        unit = rng.choice(["month", "month", "month", "year", "year", "quarter", "weekday"] + (["hour"] * 2 if identifier(self.schema.dates[0] if self.schema.dates else "") != day
                                                                                            and day not in map(identifier, self.schema.dates) else []))
        unit, period = self.schema.free(unit), period_sql(day, unit, self.schema.dialect)
        keys = []
        if self.schema.categories and not self.simple and rng.random() < 0.3:
            keys = [identifier(rng.choice(self.schema.categories))]
        metrics = self.metrics(1, 1 if self.simple else 2, keys)
        order = ", ".join([unit] + keys)
        if not keys and rng.random() < 0.35:
            order = f"{rng.choice(metrics)[1]} {self.direction()}, {order}"
        few = [1, 1, 3, 5, 10] if unit.startswith(("month", "quarter")) else [1, 1, 2, 3]  # there are only 7 weekdays
        limit = f" LIMIT {rng.choice(few)}" if " " in order and not keys and rng.random() < 0.7 else ""
        selected = ", ".join([f"{period} AS {unit}"] + keys + [f"{e} AS {a}" for e, a in metrics])
        return (f"SELECT {selected} FROM {self.table}{self.where_grouped(keys, 3)} "
                f"GROUP BY {', '.join([period] + keys)} ORDER BY {order}{limit}")

    def part(self, columns):
        """(column, a condition on one of the columns, for a real row)"""
        while True:
            row, column = self.rng.choice(self.sample), self.rng.choices(columns, [self.weight(c) or 0.01 for c in columns])[0]
            if self.can_filter(column, row):
                return column, self.predicate(column, row)

    def percentage(self):
        """Which part of the rows, or of a total, meets a condition."""
        s = self.schema
        column, condition = self.part(s.categories * 3 + s.numbers + s.dates)
        what, total = "1", "COUNT(*)"
        if s.additive and self.rng.random() < 0.35:
            what = self.rng.choice([identifier(s.additive[0])] + ([s.product] if s.product else []))
            total = f"SUM({what})"
        return (f"SELECT 100.0 * SUM(CASE WHEN {condition} THEN {what} ELSE 0 END) / {total} AS {s.free('percentage')} "
                f"FROM {self.table}{self.where(0, 2, exclude=(column,))}")

    def count_groups(self):
        """How many groups meet a condition."""
        name, free = self.rng.choice(self.schema.group_keys), self.schema.free
        key = identifier(name)
        return (f"SELECT COUNT(*) AS {free('group_count')} FROM (SELECT {key} FROM {self.table}{self.where_grouped([key], 2)} "
                f"GROUP BY {key} HAVING {self.having(name)}) {free('grouped')}")

    def groups_without(self):
        """Groups that have no row of some kind."""
        rng, s = self.rng, self.schema
        key = rng.choice([k for k in s.group_keys if set(s.categories + s.dates + s.numbers) - {k}])
        several = [c for c in s.categories if c != key and len(self.distinct[c]) > 1]
        if several and rng.random() < 0.35:  # groups that only have rows of one kind
            column = rng.choice(several)
            condition = self.compare(column, "<>", rng.choice(self.distinct[column]))
        else:
            column, condition = self.part([c for c in s.categories * 2 + s.dates + s.numbers if c != key])
        where = self.where(0, 1, exclude=(key, column)) if rng.random() < 0.3 else ""
        return (f"SELECT {identifier(key)} FROM {self.table}{where} GROUP BY {identifier(key)} "
                f"HAVING SUM(CASE WHEN {condition} THEN 1 ELSE 0 END) = 0 ORDER BY {identifier(key)}")

    def groups_with_both(self):
        """Groups with rows for each of two values."""
        rng, s = self.rng, self.schema
        column = rng.choice([c for c in s.categories if len(self.distinct[c]) > 1 and set(s.group_keys) - {c}])
        key = rng.choice([k for k in s.group_keys if k != column])
        values = sorted(rng.sample(self.distinct[column], 2))
        tests = " AND ".join(f"SUM(CASE WHEN {self.compare(column, '=', v)} THEN 1 ELSE 0 END) > 0" for v in values)
        where = self.where(0, 1, exclude=(key, column)) if rng.random() < 0.3 else ""
        return (f"SELECT {identifier(key)} FROM {self.table}{where} GROUP BY {identifier(key)} "
                f"HAVING {tests} ORDER BY {identifier(key)}")

    def first_last(self):
        """When the first or last row was."""
        day, free = identifier(self.rng.choice(self.schema.times)), self.schema.free
        first, last = f"MIN({day}) AS {free('first_date')}", f"MAX({day}) AS {free('last_date')}"
        return (f"SELECT {self.rng.choice([first, last, last, f'{first}, {last}'])} "
                f"FROM {self.table}{self.where(0, 3)}")

    def top_rows(self):
        """The rows with the highest or lowest value, by name."""
        name, value = identifier(self.schema.row_name), identifier(self.rng.choice(self.schema.numbers))
        return (f"SELECT {name}, {value} FROM {self.table}{self.where(0, 2, exclude=(self.schema.row_name,))} ORDER BY {value} "
                f"{self.rng.choice(['DESC', 'DESC', 'ASC'])}, {name} LIMIT {self.rng.choice([1, 1, self.limit()])}")

    def lookup(self):
        """Something about one named row."""
        name = self.schema.row_name
        value = ""
        while not usable(value):
            value = self.rng.choice(self.sample)[name]
        others = [c for c in self.schema.names if c != name]
        chosen = self.rng.sample(others, min(len(others), self.rng.choice([1, 1, 1, 2, 3])))
        columns = ", ".join(identifier(c) for c in others if c in chosen) if self.rng.random() < 0.85 else "*"
        return f"SELECT {columns} FROM {self.table} WHERE {self.compare(name, '=', value)}"

    def nth_group(self):
        """The group with the second highest total, and so on."""
        key = identifier(self.rng.choice(self.schema.group_keys))
        expression, alias = self.rng.choice(self.metrics_for([key]))
        return (f"SELECT {key}, {expression} AS {alias} FROM {self.table}{self.where_grouped([key], 2)} GROUP BY {key} "
                f"ORDER BY {alias} {self.direction()}, {key} LIMIT 1 OFFSET {self.rng.choice([1, 1, 1, 2, 2, 3, 4, 9])}")

    def nth_row(self):
        """The row with the second highest value, and so on."""
        name = self.rng.choice(self.schema.numbers)
        others = ", ".join(identifier(n) for n in self.schema.names if n != name)
        return (f"SELECT * FROM {self.table}{self.where(0, 2)} ORDER BY {identifier(name)} {self.direction()}, {others} "
                f"LIMIT 1 OFFSET {self.rng.choice([1, 1, 1, 2, 2, 3, 4, 9])}")

    def exists(self):
        """Whether there are rows of some kind."""
        where = self.where(1, 3) or self.where(1, 1)
        return f"SELECT CASE WHEN COUNT(*) > 0 THEN 'yes' ELSE 'no' END AS {self.schema.free('answer')} FROM {self.table}{where}"

    def ratio(self):
        """Rows of one kind against rows of another."""
        rng, s = self.rng, self.schema
        column = rng.choice([c for c in s.categories if len(self.distinct[c]) > 1])
        what = "1"
        if s.additive and rng.random() < 0.3:
            what = rng.choice([identifier(s.additive[0])] + ([s.product] if s.product else []))
        first, second = (f"SUM(CASE WHEN {self.compare(column, '=', v)} THEN {what} ELSE 0 END)" for v in rng.sample(self.distinct[column], 2))
        return f"SELECT 1.0 * {first} / NULLIF({second}, 0) AS {s.free('ratio')} FROM {self.table}{self.where(0, 2, (column,))}"

    def average_per(self):
        """The average total per day, month, country and so on."""
        rng, s = self.rng, self.schema
        expression, alias = ("COUNT(*)", s.metrics[0][1]) if rng.random() < 0.5 else rng.choice(self.additive_metrics)
        if s.times and (not s.group_keys or rng.random() < 0.4):
            unit = rng.choice(["month", "month", "year", "quarter"])
            key = period_sql(identifier(rng.choice(s.times)), unit, s.dialect)
            selected, where = f"{key} AS {s.free(unit)}", self.where(0, 2)
        else:
            key = selected = identifier(rng.choice(s.dates[:1] * 3 + s.group_keys))
            where = self.where_grouped([key], 2)
        return (f"SELECT AVG({alias}) AS {s.free('avg_per_group')} FROM (SELECT {selected}, {expression} AS {alias} "
                f"FROM {self.table}{where} GROUP BY {key}) {s.free('grouped')}")

    def period_change(self):
        """Month over month change, in the unit itself or in percent."""
        rng, s = self.rng, self.schema
        unit = rng.choice(["month", "month", "quarter", "year"])
        period, name, grouped = period_sql(identifier(rng.choice(s.times)), unit, s.dialect), s.free(unit), s.free("grouped")
        expression, alias = rng.choice(self.metric_pairs)
        previous = f"LAG({alias}) OVER (ORDER BY {name})"
        change = f"{alias} - {previous} AS {s.free('change')}"
        if rng.random() < 0.5:
            change = f"100.0 * ({alias} - {previous}) / NULLIF({previous}, 0) AS {s.free('pct_change')}"
        return (f"WITH {grouped} AS (SELECT {period} AS {name}, {expression} AS {alias} FROM {self.table}{self.where(0, 2)} "
                f"GROUP BY {period}) SELECT {name}, {alias}, {change} FROM {grouped} ORDER BY {name}")

    def amount(self):
        """(column or product, name) to calculate with, which is never missing."""
        s = self.schema
        name = self.rng.choice(self.complete + (["*"] if s.product and all(c in self.complete for c in s.quantity_price) else []))
        return (s.product, s.product_alias) if name == "*" else (identifier(name), slug(name))

    def median(self):
        (x, name), free = self.amount(), self.schema.free
        return (f"SELECT AVG({name}) AS median_{name} FROM (SELECT {x if x == name else x + ' AS ' + name}, ROW_NUMBER() OVER (ORDER BY {x}) AS {free('rn')}, "
                f"COUNT(*) OVER () AS {free('total')} FROM {self.table}{self.where(0, 2)}) {free('ranked')} "
                f"WHERE 2 * {free('rn')} BETWEEN {free('total')} AND {free('total')} + 2")

    def median_groups(self):
        """The median of every group."""
        (x, name), free, key = self.amount(), self.schema.free, identifier(self.rng.choice(self.schema.group_keys))
        return (f"SELECT {key}, AVG({name}) AS median_{name} FROM (SELECT {key}, {x if x == name else x + ' AS ' + name}, "
                f"ROW_NUMBER() OVER (PARTITION BY {key} ORDER BY {x}) AS {free('rn')}, COUNT(*) OVER (PARTITION BY {key}) AS {free('total')} "
                f"FROM {self.table}{self.where_grouped([key], 2)}) {free('ranked')} WHERE 2 * {free('rn')} BETWEEN {free('total')} AND {free('total')} + 2 "
                f"GROUP BY {key} ORDER BY median_{name} {self.direction()}, {key}{self.maybe_limit()}")

    def maybe_limit(self):
        return f" LIMIT {self.limit()}" if self.rng.random() < 0.3 else ""

    def rows_per_group(self):
        """The latest or largest rows of every group."""
        rng, s, free = self.rng, self.schema, self.schema.free
        key = identifier(rng.choice(s.group_keys))
        by = identifier(rng.choice(self.complete + [t for t in s.times if all(row[t] not in (None, '') for row in self.sample)] * 2))
        n = rng.choice([1, 1, 1, 1, 2, 3, 3, 5, 5, 10])
        return (f"WITH {free('ranked')} AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY {key} ORDER BY {by} {rng.choice(['DESC', 'DESC', 'ASC'])}) AS {free('rn')} "
                f"FROM {self.table}{self.where_grouped([key, by], 2)}) SELECT * FROM {free('ranked')} WHERE {free('rn')} <= {n} ORDER BY {key}, {free('rn')}")

    def cuts(self, column):
        """Round numbers that split the values of a column in parts, all above 0."""
        values = sorted(float(row[column]) for row in self.sample)
        found = {rounded(values[int(len(values) * part)], math.floor, 0) for part in (0.15, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9)}
        return sorted((v for v in found if float(v) > max(values[0], 0) and float(v) >= 1), key=float)

    def value_ranges(self):
        """How the rows are spread over ranges of a number."""
        rng, s = self.rng, self.schema
        column = rng.choice([c for c in self.complete if self.cuts(c)])
        cuts, x = self.cuts(column), identifier(column)
        cuts = sorted(rng.sample(cuts, min(len(cuts), rng.choice([1, 2, 2, 2, 3]))), key=float)
        whens = f"WHEN {x} < {cuts[0]} THEN 'under {cuts[0]}'" + "".join(f" WHEN {x} < {b} THEN '{a} to {b}'" for a, b in zip(cuts, cuts[1:]))
        expression, alias = self.metric_pairs[0] if rng.random() < 0.7 else rng.choice(self.additive_metrics)
        return (f"SELECT CASE {whens} ELSE '{cuts[-1]} or more' END AS {s.free(slug(column) + '_range')}, {expression} AS {alias} "
                f"FROM {self.table}{self.where(0, 2, (column,))} GROUP BY 1 ORDER BY MIN({x})")

    def running_groups(self):
        """A running total by period for every group."""
        rng, s, free = self.rng, self.schema, self.schema.free
        unit, key = rng.choice(["month", "month", "quarter", "year"]), identifier(rng.choice(s.group_keys))
        period, (expression, alias) = period_sql(identifier(rng.choice(s.times)), unit, s.dialect), rng.choice(self.additive_metrics + self.metric_pairs[:1])
        return (f"WITH {free('grouped')} AS (SELECT {key}, {period} AS {free(unit)}, {expression} AS {alias} FROM {self.table}{self.where_grouped([key], 2)} "
                f"GROUP BY {key}, {period}) SELECT {key}, {free(unit)}, {alias}, SUM({alias}) OVER (PARTITION BY {key} ORDER BY {free(unit)}) "
                f"AS {free('running_total')} FROM {free('grouped')} ORDER BY {key}, {free(unit)}")

    def two_periods(self):
        """One figure for two periods next to each other: this month against last month, 2023 against 2024."""
        rng, s = self.rng, self.schema
        column = rng.choice(s.dates)
        day = identifier(column)
        if rng.random() < max(0.4 * bool(self.settings["relative_dates"]), self.settings["relative_dates"]):
            unit = rng.choice(["week", "month", "month", "quarter", "year"])
            back = {"week": (7, "day"), "quarter": (3, "month")}.get(unit, (1, unit))
            parts = [f"{day} >= {moment(unit)}", f"{day} BETWEEN {moment(unit, *back)} AND {moment(unit, 1, 'day')}"]
        else:
            first, last = self.days[column]
            months = rng.choice([m for m in (1, 1, 1, 3, 12, 12) if m == 1 or self.months(column) > 2 * m])
            start, end = calendar_period(first + timedelta(days=rng.randint(0, (last - first).days)), months)
            before = calendar_period(start - timedelta(days=1), months) if months > 1 or rng.random() < 0.7 else \
                calendar_period(date(start.year - 1, start.month, 1), 1)  # or the same month of the year before
            if before[1] < first:
                before = start, end
                start, end = calendar_period(end + timedelta(days=1), months)
            parts = [f"{day} BETWEEN '{a}' AND '{b}'" for a, b in (before, (start, end))]
            if rng.random() < 0.4:
                parts.reverse()
        x = "1" if rng.random() < 0.5 or not s.additive else rng.choice([identifier(c) for c in s.additive[:2]] + ([s.product] * 2 if s.product else []))
        first, second = (f"SUM(CASE WHEN {part} THEN {x} ELSE 0 END) AS {s.free(name)}" for part, name in zip(parts, ("first_period", "second_period")))
        return f"SELECT {first}, {second} FROM {self.table}{self.where(0, 2, (column,))}"

    def random_rows(self):
        return f"SELECT * FROM {self.table}{self.where(0, 2)} ORDER BY RANDOM() LIMIT {self.limit()}"

    # ---- driver ----

    def generate(self, count):
        """Yield up to `count` different queries; fewer if the table is too small."""
        methods, weights = zip(*self.templates)
        short = [(m, w) for m, w in ((self.detail, 10), (self.totals, 6), (self.grouped, 5), (self.by_period, 2),
                                      (self.percentage, 2), (self.first_last, 1), (self.nth_group, 1),
                                      (self.top_rows, 3), (self.lookup, 3),
                                      (self.exists, 2), (self.average_per, 1)) if m in methods]
        seen, repeats = set(), 0
        while len(seen) < count and repeats < 5000:
            self.simple = bool(short) and self.rng.random() < self.settings["simple_share"]
            sql = self.rng.choices(*(zip(*short) if self.simple else (methods, weights)))[0]()
            if sql in seen:
                repeats += 1
                continue
            repeats = 0
            seen.add(sql)
            yield sql


# ---- names of calculations ----

def metric_wordings(schema, columns, rows):
    """metric alias -> names, built from the names of its column, plus those in the settings."""
    result, used = {}, set()
    extra = {alias: list(names) for alias, names in schema.config.get("metric_aliases", {}).items()}
    for names in extra.values():
        used.update(names)
    for _, alias, function, column, _ in schema.metrics:
        things = columns.get(column, [])
        one = [s for s, _ in things]
        if function == "count":
            options = [text for s, p in rows for text in (f"number of {p}", f"{s} count", f"count of {p}")]
        elif function == "distinct":
            options = [f"{how} {p}" for _, p in things for how in ("number of distinct", "count of unique", "number of different")]
        elif function == "range":
            options = [f"{x} range (maximum minus minimum)" for x in one] + [f"difference between the maximum and minimum {x}" for x in one]
        elif function == "ratio":
            quantity, price = (columns[c][0][0] for c in schema.quantity_price)
            options = [f"{quantity}-weighted average {price}", f"average {price} weighted by {quantity}"]
        else:
            how = {"sum": ("total", "combined", "summed"), "avg": ("average", "mean"),
                   "max": ("maximum", "highest", "largest"), "min": ("minimum", "lowest", "smallest")}[function]
            options = [f"{h} {x}" for h in how for x in one]
        # a name that could mean two things is left out
        options = [o for o in dict.fromkeys(options) if o not in used] or [spoken(alias)]
        used.update(options)
        result[alias] = options + extra.pop(alias, [])
    if extra:
        raise SystemExit(f"metric_aliases: unknown calculation {', '.join(extra)}; known are {', '.join(result)}")
    every = [name for names in result.values() for name in names]
    double = {name for name in every if every.count(name) > 1}
    if double:
        raise SystemExit(f"metric_aliases: used for two calculations: {', '.join(sorted(double))}")
    return result


# ---- grammar ----

LITERAL = r"(?:'(?:[^']|'')*'|-?\d+(?:\.\d+)?)"
LIMIT = r" LIMIT (?P<limit>\d+)"
DIR = r"(?P<dir>ASC|DESC)"
DAY = r"\d{4}-\d\d-\d\d"


class UnsupportedQuery(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise UnsupportedQuery(message)


def unquote(literal):
    return literal[1:-1].replace("''", "'") if literal.startswith("'") else literal


def one_of(options):
    """A pattern matching any of the strings, longest first."""
    return "(?:" + "|".join(re.escape(o) for o in sorted(options, key=len, reverse=True)) + ")"


class Conditions:
    """Reads WHERE conditions; needs only the settings, not the CSV."""

    def __init__(self, config):
        names = list(config["columns"])
        self.by_identifier = {identifier(n): n for n in names}
        self.by_target = dict(self.by_identifier)  # what can be filtered; "*" stands for quantity * price
        if config.get("product"):
            self.by_target[product_sql(config)] = "*"
        self.order = {n: i for i, n in enumerate(names + ["*"])}
        times = [n for n in names if config["columns"][n].get("kind") in ("date", "timestamp")]
        self.weekdays = {weekday_name(n): n for n in times}
        for name, n in self.weekdays.items():
            self.by_target[period_sql(identifier(n), "weekday", config.get("dialect", "sqlite"))] = name
            self.order[name] = self.order[n]
        self.hours = {hour_name(n): n for n in times if config["columns"][n]["kind"] == "timestamp"}
        for name, n in self.hours.items():
            self.by_target[period_sql(identifier(n), "hour", None)] = name
            self.order[name] = self.order[n]
        target = one_of(self.by_target)
        value = rf"(?:{MOMENT}|{LITERAL})"
        self.literal_re = re.compile(rf"{LATEST}|{value}")
        self.predicate = (
            rf"(?:{target} (?:(?:=|<>|>=|<=|<|>|(?:NOT )?LIKE) {value}|(?:NOT )?BETWEEN {value} AND {value}"
            rf"|(?:NOT )?IN \({LITERAL}(?:, {LITERAL})*\)|IS (?:NOT )?NULL)"
            + (rf"|{one_of(map(identifier, times))} = {LATEST})" if times else ")"))
        condition = rf"(?:{self.predicate}|\({self.predicate} OR {self.predicate}\))"
        self.conjunction = rf"{condition}(?: AND {condition})*"
        self.predicate_re, self.condition_re = re.compile(self.predicate), re.compile(condition)
        self.parts_re = re.compile(rf"({target}) (IS (?:NOT )?NULL|NOT \w+|\S+)(?: (.*))?")
        self.filters_re = re.compile(rf"( WHERE )({self.conjunction})")

    def split_filter(self, text):
        """'price >= 5' -> ('price', '>=', ['5'])"""
        name, op, values = self.parts_re.fullmatch(text).groups()
        return self.by_target[name], op, [unquote(v) for v in self.literal_re.findall(values or "")]

    def split_conditions(self, text):
        """[(column, operator, values)], with ("OR", first, second) for alternatives."""
        result = []
        for condition in self.condition_re.findall(text or ""):
            filters = [self.split_filter(p) for p in self.predicate_re.findall(condition)]
            result.append(filters[0] if len(filters) == 1 else ("OR", *filters))
        return result

    def canonical(self, sql):
        """Put the conditions of each WHERE clause in table column order; the meaning stays the same."""
        def reorder(match):
            conditions = self.condition_re.findall(match[2])
            return match[1] + " AND ".join(sorted(conditions, key=lambda c: self.order[
                self.split_filter(self.predicate_re.search(c)[0])[0]]))
        return self.filters_re.sub(reorder, sql)


class Grammar(Conditions):
    """Everything needed to read and word the queries of one table."""

    def __init__(self, schema):
        super().__init__(schema.config)
        self.schema = schema
        self.settings = generation_settings(schema.config)
        self.names = schema.names
        self.by_selected = dict(self.by_identifier)
        if schema.product:
            self.by_selected.update({f"{schema.product} AS {schema.product_alias}": "*", schema.product_alias: "*"})
        self.aliases = {m[0]: m[1] for m in schema.metrics}
        kinds = {"date": "date", "timestamp": "date", "text": "text"}
        self.sort_kind = {c["name"]: kinds.get(c["kind"], "number" if c["numeric"] else "text") for c in schema.columns}
        self.sort_kind["*"] = "number"
        self.sort_kind.update({name: "date" for name in [*self.weekdays, *self.hours]})

        # names from the settings, as (singular, plural)
        config = schema.config
        self.rows = [pair(r) for r in config["rows"]]
        self.noun, self.nouns = self.rows[0]
        self.table_names = config["table_aliases"]
        self.columns = {n: [pair(x) for x in config["columns"][n]["aliases"]] for n in schema.names}
        if schema.product:
            self.columns["*"] = [pair(x) for x in config["product"]["aliases"]]
        self.metric_words = metric_wordings(schema, self.columns, self.rows)
        self.columns.update({name: self.columns[n] for name, n in [*self.weekdays.items(), *self.hours.items()]})
        self.functions = {m[1]: (m[2], m[3]) for m in schema.metrics}
        self.measures = {identifier(n): n for n in schema.numbers}
        if schema.product:
            self.measures[schema.product] = "*"
        # "orders on 2024-01-02" is only clear when there is one date and it is simply called date
        self.plain_date = schema.times[0] if len(schema.times) == 1 and slug(schema.times[0]) == "date" else None
        self.plain_dates = {self.plain_date, weekday_name(self.plain_date), hour_name(self.plain_date)} if self.plain_date else set()
        self.plain_year = schema.plain_year
        self.date_prefixes = ["", ""] + [v + " " for v in schema.setting(self.plain_date, "verbs", [])]
        self._compile()

    def _compile(self):
        s, free = self.schema, self.schema.free
        table, column = re.escape(identifier(s.table)), one_of(self.by_identifier)
        selected, conjunction = one_of(self.by_selected), self.conjunction
        self.column_re, self.selected_re = re.compile(column), re.compile(selected)
        metric = one_of(self.aliases)
        self.metric_as_re = re.compile(rf"({metric}) AS (\w+)")

        ordering = rf"(?: ORDER BY (?P<first>{selected}) {DIR}(?P<rest>(?:, {selected})*))?(?:{LIMIT})?"
        select_list = rf"(?P<cols>\*|{selected}(?:, {selected})*)"
        having = rf"HAVING (?P<having>{metric}) (?P<having_op>>=|>|<) (?P<having_n>\d+(?:\.\d+)?)"
        source = rf"FROM {table}(?: WHERE (?P<where>{conjunction}))?"
        metrics = rf"(?P<metrics>{metric} AS \w+(?:, {metric} AS \w+)*)"
        one_metric = rf"(?P<metric>{metric}) AS (?P<alias>\w+)"
        key = rf"(?P<key>{column})"
        patterns = {}
        if s.row_name:  # before detail, which could read these as well
            name = re.escape(identifier(s.row_name))
            patterns["top_rows"] = (rf"SELECT {name}, (?P<value>{one_of(map(identifier, s.numbers or ['x']))}) {source} "
                                    rf"ORDER BY (?P=value) {DIR}, {name}{LIMIT}")
            patterns["lookup"] = rf"SELECT {select_list} FROM {table} WHERE {name} = (?P<name>{LITERAL})"
        patterns = {
            **patterns,
            "detail": rf"SELECT (?P<distinct>DISTINCT )?{select_list} {source}{ordering}",
            "compared_rows":
                rf"SELECT {select_list} FROM {table} WHERE (?:(?P<where>{conjunction}) AND )?"
                rf"(?P<value>{one_of(self.measures)}) (?P<compared>= \(SELECT MAX|= \(SELECT MIN|[<>] \(SELECT AVG)"
                rf"\((?P=value)\) FROM {table}(?: WHERE (?P<where2>{conjunction}))?\){ordering}",
            "selected_groups": rf"SELECT {metrics} FROM {table} WHERE {key} IN \(SELECT (?P=key) FROM {table} "
                               rf"GROUP BY (?P=key) {having}\)",
            "above_average_groups":
                rf"WITH {free('grouped')} AS \(SELECT {key}, {one_metric} {source} GROUP BY (?P=key)\) "
                rf"SELECT (?P=key), (?P=alias) FROM {free('grouped')} WHERE (?P=alias) (?P<compared>[<>]) "
                rf"\(SELECT AVG\((?P=alias)\) FROM {free('grouped')}\) ORDER BY (?P=alias) {DIR}, (?P=key)(?:{LIMIT})?",
            "totals": rf"SELECT {metrics} {source}",
            "grouped": rf"SELECT (?P<keys>{column}(?:, {column})*), {metrics} {source} GROUP BY (?P=keys)"
                       rf"(?: {having})?(?: ORDER BY (?:(?P<sort>\w+) {DIR}, )?(?P<sort_keys>(?P=keys)))?(?:{LIMIT})?",
            "top_n_per_group":
                rf"WITH {free('grouped')} AS \(SELECT {key}, (?P<item>{column}), {one_metric} {source} "
                rf"GROUP BY (?P=key), (?P=item)\), {free('ranked')} AS \(SELECT (?P=key), (?P=item), (?P=alias), "
                rf"ROW_NUMBER\(\) OVER \(PARTITION BY (?P=key) ORDER BY (?P=alias) {DIR}, (?P=item)\) AS {free('rn')} "
                rf"FROM {free('grouped')}\) SELECT (?P=key), (?P=item), (?P=alias), {free('rn')} FROM {free('ranked')} "
                rf"WHERE {free('rn')} <= (?P<n>\d+) ORDER BY (?P=key), {free('rn')}",
            "share_of_total":
                rf"WITH {free('grouped')} AS \(SELECT {key}, {one_metric} {source} GROUP BY (?P=key)\) "
                rf"SELECT (?P=key), (?P=alias), 100\.0 \* (?P=alias) / SUM\((?P=alias)\) OVER \(\) "
                rf"AS {free('pct_of_total')} FROM {free('grouped')} "
                rf"ORDER BY {free('pct_of_total')} {DIR}, (?P=key){LIMIT}",
        }
        self.periods = {period_sql(identifier(t), u, s.dialect): (t, u) for t in s.times for u in ("month", "quarter", "year", "weekday", "hour")
                        if u != "hour" or t not in s.dates}
        period = one_of(self.periods or ["?"])
        unit = one_of(map(free, ("month", "quarter", "year", "weekday", "hour")))
        patterns["by_period"] = (
            rf"SELECT (?P<period>{period}) AS (?P<unit>{unit}), (?:(?P<key>{column}), )?{metrics} {source} "
            rf"GROUP BY (?P=period)(?:, (?P<key2>{column}))? ORDER BY (?:(?P<sort>(?!(?P=unit)\b)\w+) {DIR}, )?(?P=unit)(?:, (?P<key3>{column}))?(?:{LIMIT})?")
        patterns["exists"] = rf"SELECT CASE WHEN COUNT\(\*\) > 0 THEN 'yes' ELSE 'no' END AS {free('answer')} {source}"
        patterns["random_rows"] = rf"SELECT \* {source} ORDER BY RANDOM\(\){LIMIT}"
        patterns["ratio"] = (
            rf"SELECT 1\.0 \* SUM\(CASE WHEN (?P<part>{self.predicate}) THEN (?P<unit>1|{one_of([*self.measures, '1'])}) ELSE 0 END\) / "
            rf"NULLIF\(SUM\(CASE WHEN (?P<part2>{self.predicate}) THEN (?P=unit) ELSE 0 END\), 0\) AS {free('ratio')} {source}")
        patterns["average_per"] = (
            rf"SELECT AVG\((?P<average>\w+)\) AS {free('avg_per_group')} FROM \(SELECT (?:(?P<period>{period}) AS (?P<unit>{unit})|{key}), "
            rf"(?P<metric>{metric}) AS (?P<alias>(?P=average)) {source} GROUP BY (?P<by>{period}|{column})\) {free('grouped')}")
        previous = r"LAG\((?P=alias)\) OVER \(ORDER BY (?P=unit)\)"
        patterns["period_change"] = (
            rf"WITH {free('grouped')} AS \(SELECT (?P<period>{period}) AS (?P<unit>{unit}), {one_metric} {source} GROUP BY (?P=period)\) "
            rf"SELECT (?P=unit), (?P=alias), (?:(?P<plain>(?P=alias) - {previous} AS {free('change')})"
            rf"|100\.0 \* \((?P=alias) - {previous}\) / NULLIF\({previous}, 0\) AS {free('pct_change')}) FROM {free('grouped')} ORDER BY (?P=unit)")
        patterns["percentage"] = (
            rf"SELECT 100\.0 \* SUM\(CASE WHEN (?P<part>{self.predicate}) THEN (?:1 ELSE 0 END\) / COUNT\(\*\)"
            rf"|(?P<unit>{one_of(self.measures) if self.measures else '(?!)'}) ELSE 0 END\) / SUM\((?P=unit)\)) AS {free('percentage')} {source}")
        patterns["count_groups"] = (rf"SELECT COUNT\(\*\) AS {free('group_count')} FROM \(SELECT {key} {source} "
                                    rf"GROUP BY (?P=key) {having}\) {free('grouped')}")
        some = rf"SUM\(CASE WHEN (?P<PART>{self.predicate}) THEN 1 ELSE 0 END\)"
        patterns["groups_without"] = rf"SELECT {key} {source} GROUP BY (?P=key) HAVING {some.replace('PART', 'part')} = 0 ORDER BY (?P=key)"
        patterns["groups_with_both"] = (rf"SELECT {key} {source} GROUP BY (?P=key) HAVING {some.replace('PART', 'part')} > 0 "
                                        rf"AND {some.replace('PART', 'part2')} > 0 ORDER BY (?P=key)")
        amounts = {identifier(n) if identifier(n) == slug(n) else f"{identifier(n)} AS {slug(n)}": n for n in s.numbers}
        self.amounts = {slug(n): n for n in s.numbers}
        if s.product:
            amounts[f"{s.product} AS {s.product_alias}"] = self.amounts[s.product_alias] = "*"
        amount = rf"AVG\((?P<value>{one_of(self.amounts or ['?'])})\) AS median_(?P=value)"
        middle = rf"2 \* {free('rn')} BETWEEN {free('total')} AND {free('total')} \+ 2"
        patterns["median"] = (
            rf"SELECT {amount} FROM \(SELECT (?P<selected>{one_of(amounts or ['?'])}), ROW_NUMBER\(\) OVER \(ORDER BY (?P<by>{one_of(self.measures or ['?'])})\) AS {free('rn')}, "
            rf"COUNT\(\*\) OVER \(\) AS {free('total')} {source}\) {free('ranked')} WHERE {middle}")
        patterns["median_groups"] = (
            rf"SELECT {key}, {amount} FROM \(SELECT (?P=key), (?P<selected>{one_of(amounts or ['?'])}), "
            rf"ROW_NUMBER\(\) OVER \(PARTITION BY (?P=key) ORDER BY (?P<by>{one_of(self.measures or ['?'])})\) AS {free('rn')}, "
            rf"COUNT\(\*\) OVER \(PARTITION BY (?P=key)\) AS {free('total')} {source}\) {free('ranked')} WHERE {middle} "
            rf"GROUP BY (?P=key) ORDER BY median_(?P=value) {DIR}, (?P=key)(?:{LIMIT})?")
        patterns["rows_per_group"] = (
            rf"WITH {free('ranked')} AS \(SELECT \*, ROW_NUMBER\(\) OVER \(PARTITION BY {key} ORDER BY (?P<value>{column}) {DIR}\) AS {free('rn')} {source}\) "
            rf"SELECT \* FROM {free('ranked')} WHERE {free('rn')} <= (?P<n>\d+) ORDER BY (?P=key), {free('rn')}")
        number = r"\d+(?:\.\d+)?"
        patterns["value_ranges"] = (
            rf"SELECT CASE WHEN (?P<value>{one_of(map(identifier, s.numbers or ['?']))}) < (?P<cut>{number}) THEN 'under (?P=cut)'"
            rf"(?P<cuts>(?: WHEN (?P=value) < {number} THEN '{number} to {number}')*) ELSE '(?P<last>{number}) or more' END AS (?P<name>\w+), "
            rf"{one_metric} {source} GROUP BY 1 ORDER BY MIN\((?P=value)\)")
        patterns["running_groups"] = (
            rf"WITH {free('grouped')} AS \(SELECT {key}, (?P<period>{period}) AS (?P<unit>{unit}), {one_metric} {source} GROUP BY (?P=key), (?P=period)\) "
            rf"SELECT (?P=key), (?P=unit), (?P=alias), SUM\((?P=alias)\) OVER \(PARTITION BY (?P=key) ORDER BY (?P=unit)\) AS {free('running_total')} "
            rf"FROM {free('grouped')} ORDER BY (?P=key), (?P=unit)")
        patterns["two_periods"] = (
            rf"SELECT SUM\(CASE WHEN (?P<part>{self.predicate}) THEN (?P<value>{one_of([*self.measures, '1'])}) ELSE 0 END\) AS {free('first_period')}, "
            rf"SUM\(CASE WHEN (?P<part2>{self.predicate}) THEN (?P=value) ELSE 0 END\) AS {free('second_period')} {source}")
        times = one_of(map(identifier, s.times or ["date"]))
        patterns["first_last"] = (
            rf"SELECT (?:MIN\((?P<first_day>{times})\) AS {free('first_date')}(?:, )?)?"
            rf"(?:MAX\((?P<last_day>{times})\) AS {free('last_date')})? {source}")
        patterns["nth_group"] = (rf"SELECT {key}, {one_metric} {source} GROUP BY (?P=key) ORDER BY (?P=alias) {DIR}, "
                                 rf"(?P=key) LIMIT 1 OFFSET (?P<offset>\d+)")
        patterns["nth_row"] = (rf"SELECT \* {source} ORDER BY (?P<value>{column}) {DIR}(?P<rest>(?:, {column})+) "
                               rf"LIMIT 1 OFFSET (?P<offset>\d+)")
        if s.side:
            side = re.escape(identifier(s.side))
            buys, sells = rf"{side} IN \('buy', 'buy_to_cover'\)", rf"{side} IN \('sell', 'short_sell'\)"
            bought, sold, net = map(free, ("bought", "sold", "net"))
            patterns["buy_sell_split"] = (
                rf"SELECT {key}, SUM\(CASE WHEN {buys} THEN (?P<value>{one_of(self.measures)}) ELSE 0 END\) AS {bought}, "
                rf"SUM\(CASE WHEN {sells} THEN (?P=value) ELSE 0 END\) AS {sold}, "
                rf"SUM\(CASE WHEN {buys} THEN (?P=value) ELSE -\((?P=value)\) END\) AS {net} {source} GROUP BY (?P=key) "
                rf"ORDER BY (?P<sort>{bought}|{sold}|{net}) {DIR}, (?P=key){LIMIT}")
        if s.dates:
            day, daily = rf"(?P<day>{one_of(map(identifier, s.dates))})", free("daily")
            patterns["running_total"] = (
                rf"WITH {daily} AS \(SELECT {day}, {one_metric} {source} GROUP BY (?P=day)\) "
                rf"SELECT (?P=day), (?P=alias), (?:SUM\((?P=alias)\) OVER \(ORDER BY (?P=day)\) AS running_\w+"
                rf"|AVG\((?P=alias)\) OVER \(ORDER BY (?P=day) ROWS BETWEEN (?P<preceding>\d+) PRECEDING "
                rf"AND CURRENT ROW\) AS moving_avg_\w+"
                rf"|(?P<lag>(?P=alias) - LAG)\((?P=alias)\) OVER \(ORDER BY (?P=day)\) AS {free('change')}) FROM {daily} ORDER BY (?P=day)")
        if s.additive:
            filtered, averages, average = map(free, ("filtered", "averages", "avg_value"))
            patterns["above_average"] = (
                rf"WITH {filtered} AS \(SELECT \* {source}\), {averages} AS \(SELECT {key}, "
                rf"AVG\((?P<value>{one_of(self.measures)})\) AS {average} FROM {filtered} GROUP BY (?P=key)\) "
                rf"SELECT f\.(?P=key), COUNT\(\*\) AS (?P<count>\w+), SUM\(f\.(?P<unit>{column})\) AS \w+ "
                rf"FROM {filtered} f JOIN {averages} a ON f\.(?P=key) = a\.(?P=key) "
                rf"WHERE (?P=value) > (?P<factor>\d+(?:\.\d+)?) \* a\.{average} GROUP BY f\.(?P=key) "
                rf"ORDER BY (?P=count) {DIR}, f\.(?P=key){LIMIT}")
        if s.times:
            day = rf"(?P<day>{one_of(map(identifier, s.times))})"
            before, after, change = map(free, ("before", "after", "change"))
            patterns["compare_periods"] = (
                rf"WITH {before} AS \(SELECT {key}, {one_metric} FROM {table} WHERE {day} >= '(?P<start>{DAY})' "
                rf"AND (?P=day) < '(?P<middle>{DAY})'(?: AND (?P<where>{conjunction}))? GROUP BY (?P=key)\), "
                rf"{after} AS \(SELECT (?P=key), (?P=metric) AS (?P=alias) FROM {table} WHERE (?P=day) >= '(?P=middle)' "
                rf"AND (?P=day) < '(?P<end>{DAY})'(?: AND (?P<where2>{conjunction}))? GROUP BY (?P=key)\) "
                rf"SELECT b\.(?P=key), b\.(?P=alias) AS {free('before_value')}, a\.(?P=alias) AS {free('after_value')}, "
                rf"a\.(?P=alias) - b\.(?P=alias) AS {change} FROM {before} b JOIN {after} a "
                rf"ON b\.(?P=key) = a\.(?P=key) ORDER BY {change} {DIR}, b\.(?P=key)")
        self.templates = {name: re.compile(pattern) for name, pattern in patterns.items()}

    def parse(self, sql):
        """Return (template name, dict of its parts)."""
        for name, pattern in self.templates.items():
            match = pattern.fullmatch(sql)
            if match:
                break
        else:
            raise UnsupportedQuery("does not match any known template")
        q = match.groupdict()
        q["filters"] = self.whole_days(self.split_conditions(q.get("where")))
        if q.get("first"):
            q["first"] = self.by_selected[q["first"]]
        for part in ("key", "item", "day"):
            if q.get(part):
                q[part] = self.by_identifier[q[part]]
        if q.get("metrics"):
            pairs = self.metric_as_re.findall(q["metrics"])
            for expression, alias in pairs:
                require(self.aliases[expression] == alias, f"unexpected alias {alias}")
            q["metrics"] = [alias for _, alias in pairs]
        if q.get("alias"):
            require(self.aliases[q["metric"]] == q["alias"], f"unexpected alias {q['alias']}")
        if name == "top_rows":
            q["value"] = self.by_identifier[q["value"]]
        if name == "lookup":
            q["name"] = unquote(q["name"])
        if name in ("detail", "compared_rows", "lookup"):
            q["columns"] = self.names if q["cols"] == "*" else self.split_columns(q["cols"], selected=True)
            if q.get("first"):
                rest = self.split_columns(q["rest"], selected=True)
                require(q["first"] in q["columns"] and rest in ([], [c for c in q["columns"] if c != q["first"]]),
                        "unexpected ORDER BY columns")
                q["rest"] = rest
        if name == "compared_rows":
            require(q["where2"] in (None, q["where"]), "compares with differently filtered rows")
        for part in ("part", "part2"):
            if q.get(part):
                q[part] = self.split_filter(q[part])
        if q.get("period"):
            q["day"], q["period_unit"] = self.periods[q["period"]]
            require(q["unit"] == self.schema.free(q["period_unit"]), "period and name differ")
        if name == "ratio":
            require(q["part"][1] == q["part2"][1] == "=", "compares something else than two values")
        if name in ("median", "median_groups"):
            require(self.measures[q["by"]] == self.amounts[q["value"]] and q["selected"] == (q["by"] if q["by"] == q["value"] else f"{q['by']} AS {q['value']}"),
                    "ranks by another number")
            q["value"] = self.amounts[q["value"]]
        if name == "rows_per_group":
            q["value"] = self.by_identifier[q["value"]]
            require(self.sort_kind[q["value"]] in ("number", "date"), "ranks by a text")
        if name == "value_ranges":
            q["value"] = self.by_identifier[q["value"]]
            steps = re.findall(r"< (\S+) THEN '(\S+) to (\S+)'", q["cuts"])
            cuts = [q["cut"]] + [upper for upper, _, _ in steps]
            require(all(upper == b and a == before for (upper, a, b), before in zip(steps, cuts)) and q["last"] == cuts[-1]
                    and cuts == sorted(set(cuts), key=float), "ranges that do not fit together")
            q["cuts"] = cuts
        if name == "two_periods":
            require(q["part"][0] == q["part2"][0] and q["part"][0] in self.schema.times, "compares something else than two periods")
        if name == "average_per":
            require(q["by"] == q["period"] or self.by_identifier.get(q["by"]) == q["key"], "selected and grouped columns differ")
        if name == "by_period":
            keys = {self.by_identifier.get(q[k]) for k in ("key2", "key3")}
            require(keys == {q["key"]}, "groups and order differ")
            require(q["sort"] is None or q["sort"] in q["metrics"], "sorts by a column that is not selected")
        if name == "first_last":
            days = {q["first_day"], q["last_day"]} - {None}
            require(len(days) == 1, "needs one date column")
            q["day"] = self.by_identifier[days.pop()]
            q["which"] = "both" if q["first_day"] and q["last_day"] else "MIN" if q["first_day"] else "MAX"
        if name == "nth_row":
            q["value"] = self.by_identifier[q["value"]]
            require(self.split_columns(q["rest"]) == [n for n in self.names if n != q["value"]], "unexpected ORDER BY columns")
            require(q["value"] in self.schema.numbers, "ranks by something that is no number")
        if name == "grouped":
            require(q["sort"] is None or q["sort"] in q["metrics"], "sorts by a column that is not selected")
            q["keys"] = self.split_columns(q["keys"])
        if name == "compare_periods":
            require(q["where"] == q["where2"], "periods are not comparable")
        return name, q

    def mask(self, sql, found, handles):
        """The query with handles in place of the values that its text mentions."""
        free, s = self.schema.free, self.schema
        if not hasattr(self, "values_re"):
            measures = one_of(self.measures) if self.measures else "(?!)"
            self.values_re = re.compile(
                rf"(?P<before>(?:{measures}) > )(?P<factor>\d+(?:\.\d+)?)(?= \* a\.)|(?P<predicate>{self.predicate})"
                rf"|(?P<having>HAVING (?:{one_of(self.aliases)}) (?:>=|>|<) )(?P<n>\d+(?:\.\d+)?)|(?P<limit>LIMIT )(?P<l>\d+)|(?P<offset>OFFSET )(?P<o>\d+)"
                rf"|(?P<top>{free('rn')} <= )(?P<t>\d+)|(?P<window>ROWS BETWEEN )(?P<w>\d+)")

        def handle(role, value):
            for (_, _, kind, r, v), name in zip(found, handles):
                if r == role and kind not in ("day", "period", "hour", "span") and v == value:
                    return "${" + name + "}"
            return None

        def day(column, text):
            """A date in the SQL, as the day or as one end of the period that the text gives."""
            own = [(kind, v, name) for (_, _, kind, r, v), name in zip(found, handles) if r == column and kind in ("day", "period")]
            for kind, v, name in own:
                if kind == "day" and v == text:
                    return "${" + name + "}"
            for part in ("start", "end", "next"):
                for kind, v, name in own:
                    if kind == "period" and (v[0] if part == "start" else v[1] if part == "end" else shift_day(v[1], 1)) == text:
                        return f"${{{name}.{part}}}"
            for kind, v, name in own:
                if kind == "day" and shift_day(v, 1) == text:
                    return f"${{{name}.next}}"
            return text

        def hour(number):
            return next((name for (_, _, kind, _, v), name in zip(found, handles) if kind == "hour" and v == number), None)

        def literal(column, text):
            value = unquote(text)
            relative = read_moment(value)
            if relative:
                start, back, unit = relative
                for (_, _, kind, r, v), name in zip(found, handles):
                    if kind == "span" and r == column and v[0] * (7 if v[1] == "week" else 1) == abs(back) and unit == ("day" if v[1] == "week" else v[1]) \
                            and start in ("day", "time"):
                        return f"${{{STARTS[start]}() {'-' if back > 0 else '+'} ${{{name}}} {v[1]}s}}"
                # 14 days back, compared with the day after: "between 2 and 30 days ago" ends before 1 day ago
                for (_, _, kind, r, v), name in zip(found, handles):
                    if kind == "span" and r == column and v[1] in ("day", "week") and start == "day" and unit in (None, "day"):
                        size = v[0] * (7 if v[1] == "week" else 1)
                        if size - 1 == back or size + 1 == -back:
                            return f"${{{STARTS[start]}() {'-' if size - 1 == back else '+'} ${{{name}}} {v[1]}s + 1 days}}"
                return text
            if text.startswith("(") or not text.startswith("'"):
                return handle(column, value) or text
            if column in s.times:
                clock = re.fullmatch(r"(.{10}) (\d\d):00:00", value)
                if clock:
                    h = hour(int(clock[2]))
                    return f"'{day(column, clock[1])} {'${' + h + '}' if h else clock[2]}:00:00'"
                return f"'{day(column, value)}'"
            found_handle = handle(column, value)
            return f"'{found_handle or value.replace(chr(39), chr(39) * 2)}'"

        def predicate(text):
            name, op, rest = self.parts_re.fullmatch(text).groups()
            column, literals = self.by_target[name], self.literal_re.findall(rest or "")
            if not literals:
                return text
            if op.endswith("LIKE"):
                pattern = unquote(literals[0])
                part = next((h for (_, _, kind, r, v), h in zip(found, handles) if kind == "text" and r == column and v == pattern.strip("%")), None)
                return f"{name} {op} '{pattern.replace(pattern.strip('%'), '${' + part + '}')}'" if part else text
            if column in self.hours:
                first, last = int(unquote(literals[0])), int(unquote(literals[-1]))
                a, b = hour(first), hour(last + 1)
                if op in ("=", "BETWEEN"):
                    return f"{name} BETWEEN '${{{a}}}' AND '${{{b}.before}}'" if a and b else text
                return f"{name} {op} '${{{a}}}'" if a else text
            new = [literal(column, x) for x in literals]
            if op.endswith("BETWEEN"):
                return f"{name} {op} {new[0]} AND {new[1]}"
            if op.endswith("IN"):  # in the order of the text, as nothing else is known about them
                new.sort(key=lambda x: int(re.search(r"_(\d+)\}", x)[1]) if re.search(r"_\d+\}", x) else 0)
                return f"{name} {op} ({', '.join(new)})"
            return f"{name} {op} {new[0]}"

        def replace(match):
            if match["predicate"]:
                return predicate(match["predicate"])
            if match["factor"]:
                return match["before"] + (handle("factor", match["factor"]) or match["factor"])
            if match["n"]:
                return match["having"] + (handle("having", match["n"]) or match["n"])
            if match["l"]:
                return match["limit"] + (handle("limit", match["l"]) or match["l"])
            if match["t"]:
                return match["top"] + (handle("top_n", match["t"]) or match["t"])
            number, role, before = (match["o"], "rank", match["offset"]) if match["o"] else (match["w"], "window", match["window"])
            name = handle(role, str(int(number) + 1))
            return before + (f"{name} - 1" if name else number)

        sql = self.values_re.sub(replace, sql)
        if " THEN 'under " in sql:
            column = self.by_identifier[re.search(r"SELECT CASE WHEN (.+?) < ", sql)[1]]
            number = lambda m: handle(column, m[0]) or m[0]
            sql = re.sub(r"'(?:under [\d.]+|[\d.]+ to [\d.]+|[\d.]+ or more)'", lambda m: re.sub(r"\d+(?:\.\d+)?", number, m[0]), sql)
        window = re.search(r"AS moving_avg_(\d+)", sql)
        if window and handle("window", window[1]):  # the column is named after the number of days
            sql = sql[:window.start(1)] + handle("window", window[1]) + sql[window.end(1):]
        both = re.search(r"HAVING (SUM\(CASE WHEN .+? END\) > 0) AND (SUM\(CASE WHEN .+? END\) > 0) ORDER", sql)
        if both:  # groups with both kinds: again in the order of the text
            parts = sorted(both.groups(), key=lambda x: int((re.search(r"_(\d+)\}", x) or [0, 0])[1]))
            sql = sql[:both.start()] + f"HAVING {' AND '.join(parts)} ORDER" + sql[both.end():]
        return sql

    def whole_days(self, filters):
        """Read "time >= '2024-03-01' AND time < '2024-04-01'" as the days from 1 to 31 March, and the like."""
        result = []
        for f in filters:
            last = result[-1] if result else None
            if last and f[0] == last[0] and f[0] in self.schema.times and (last[1], f[1]) == (">=", "<"):
                first, following = last[2][0], f[2][0]
                end = None
                if re.match(r"\d{4}-\d\d-\d\d \d\d:", first) and re.match(r"\d{4}-\d\d-\d\d \d\d:", following) and first[:10] == following[:10]:
                    result[-1] = (f[0], "HOURS", [first, following])
                    continue
                if read_moment(first) and read_moment(following):
                    start, back, unit = read_moment(following)
                    end = moment(start, back + 1) if unit in (None, "day") else None
                elif first[:-6] == following[:-6] or re.fullmatch(DAY, first) and re.fullmatch(DAY, following):
                    end = shift_day(following, -1)
                if end:
                    result[-1] = (f[0], "=" if end == first else "BETWEEN", [first] if end == first else [first, end])
                    continue
            result.append(f)
        return result

    def split_columns(self, text, selected=False):
        pattern, names = (self.selected_re, self.by_selected) if selected else (self.column_re, self.by_identifier)
        return [names[c] for c in pattern.findall(text)]


# ---- values within a text ----

# While a text is being built, each value stands between two invisible characters, with a third one telling which it is
OPEN, CLOSE, FIRST_MARK = "\ue000", "\ue001", 0xE100
MARKED = re.compile("[\ue000-\uf8ff]")
MENTION = re.compile(f"{OPEN}(.)([^{OPEN}{CLOSE}]*){CLOSE}", re.S)
HANDLE = re.compile(r"\$\{([a-z_][a-z0-9_]*_\d+)(?:\.(start|end|next|before))?\}( - 1\b)?")
OWN_TYPES = {"number", "day", "period", "hour", "text"}


def clean(text):
    return MARKED.sub("", text)


def mentions(text, marks):
    """[(start, end, kind, role, value)] with the positions in the clean text."""
    result = []
    for match in MENTION.finditer(text):
        kind, role, value = marks[ord(match[1]) - FIRST_MARK]
        start, surface = len(clean(text[:match.start()])), match[2]
        if kind == "span":  # of "30 days" only the number is a value
            surface = surface.split()[0].split("-")[0]
        result.append((start, start + len(surface), kind, role, value))
    return result


def name_handles(found):
    """The handle of each mention: ticker_1, number_1, number_2 ... in the order of the text."""
    counts, result = defaultdict(int), []
    for _, _, kind, role, _ in found:
        kind = "number" if kind == "span" else kind if kind in OWN_TYPES else slug(role) + ("_name" if slug(role) in OWN_TYPES else "")
        counts[kind] += 1
        result.append(f"{kind}_{counts[kind]}")
    return result


def shown_value(kind, value):
    return "/".join(value) if kind == "period" else str(value[0]) if kind == "span" else f"{value:02d}" if kind == "hour" else value


def unmask(sql, values):
    """Put values back into masked SQL; values: {"ticker_1": "AAPL", "period_1": "2024-03-01/2024-03-31"}"""
    def fill(match):
        name, part, less = match.groups()
        value = values[name]
        if part in ("start", "end") or part == "next":
            value = value.split("/")[0 if part == "start" else -1]
            value = shift_day(value, 1) if part == "next" else value
        elif part == "before":
            value = f"{int(value) - 1:02d}"
        return str(int(value) - 1) if less else value.replace("'", "''") + (match[3] or "")
    def one_step(match):
        """- 2 weeks + 1 days -> - 13 days"""
        days = int(match[3]) * (7 if match[4] == "week" else 1) * (-1 if match[2] == "-" else 1) + (1 if match[5] else 0)
        return f"${{{match[1]}() {'-' if days < 0 else '+'} {abs(days)} days}}" if days else f"${{{match[1]}()}}"

    sql = HANDLE.sub(fill, sql)
    return re.sub(r"\$\{(\w+)\(\) ([-+]) (\d+) (week|day)s( \+ 1 days)?\}", one_step, sql)


# ---- wording ----

def join(items, word="and"):
    items = list(items)
    if len(items) < 2:
        return "".join(items)
    return f"{', '.join(items[:-1])} {word} {items[-1]}"


def a(noun):
    return ("an " if noun[0].lower() in "aeio" else "a ") + noun


def sentence(text):
    """Capitalise, and avoid a doubled full stop after names like 'N.V.'."""
    text = re.sub(rf"\.({CLOSE}?)\.(?=\s|$)", r".\1", text)
    return change_first(text, str.upper)


def change_first(text, change):
    """Change the first letter that can be seen."""
    i = 2 if text.startswith(OPEN) else 0
    return text[:i] + change(text[i]) + text[i + 1:]


STYLES_IN_ORDER = list(STYLES)
ASKING = ("What", "Can", "Could", "Would", "Will", "Do ", "Is ", "Are ", "May")
SUPERLATIVES = {"highest", "lowest", "largest", "biggest", "smallest", "maximum", "minimum", "peak", "difference"}


class Writer:
    """Words one parsed query in one of the styles; self.style is the position in STYLES.

    Every option passed to pick() must carry the same information: the text has
    to stay a complete description of the query whichever option is drawn.
    """

    def __init__(self, style, rng, grammar, used=None, marks=None):
        self.style, self.rng, self.grammar = style, rng, grammar
        self.used = defaultdict(set) if used is None else used  # label -> values as spelled in the texts
        self.marks = marks  # [(kind, role in the query, value in the SQL)], or None to leave them out
        self.words = {}  # keep one wording per metric and column within a text
        self.noun = self.pick(grammar.nouns, *(p for _, p in grammar.rows))

    def pick(self, *options):
        return self.rng.choice(options)

    def mark(self, text, kind, role, value):
        """Remember that this piece of the text is a value of the query."""
        if self.marks is None:
            return text
        mark = (kind, role, value)
        if mark not in self.marks:
            self.marks.append(mark)
        return f"{OPEN}{chr(FIRST_MARK + self.marks.index(mark))}{clean(text)}{CLOSE}"

    def number(self, label, text, role=None):
        """A number, sometimes as 10,000 or 10k; remembered as an entity."""
        value = text
        options = long_number(text) if label not in self.grammar.schema.years else []
        if options and self.rng.random() < self.grammar.settings["number_styles"]:
            text = self.pick(*options)
        self.used[label].add(text)
        return self.mark(text, "number", role or label, value)

    def metric(self, alias):
        if alias not in self.words:
            self.words[alias] = self.rng.choice(self.grammar.metric_words[alias])
        return self.words[alias]

    def metrics(self, q):
        return join(self.metric(m) for m in q["metrics"])

    def names(self, column):
        """(singular, plural) wording of a column."""
        if ("column", column) not in self.words:
            self.words["column", column] = self.rng.choice(self.grammar.columns[column])
        return self.words["column", column]

    def col(self, column):
        return self.names(column)[0]

    def cols(self, columns):
        return join(self.col(c) for c in columns)

    def measure(self, sql):
        """Name of a column or of the product that is added up or compared."""
        return self.col(self.grammar.measures[sql])

    def value(self, column, value):
        if column == "*":
            return self.number(self.grammar.schema.product_alias, value, "*")
        if column in self.grammar.schema.numbers and column not in self.grammar.schema.years:
            return self.number(column, value)
        own = value
        value = self.pick(*self.grammar.schema.spellings(column, value)) if column in self.grammar.schema.categories else value
        self.used[column].add(value)
        kind = "value" if self.grammar.schema.is_quoted(column) or not re.match(r"-?[\d.]", value) else "number"
        return self.mark(f'"{value}"' if re.search(r",| and | or |^\s|\s$", value) else value, kind, column, own)

    def years(self, column, op, values):
        """'after 1990', for a table where only one column tells the time; None if it cannot be put that way."""
        if column != self.grammar.plain_year or op not in ("=", "IN", ">", "<", ">=", "<=", "BETWEEN"):
            return None
        v = [self.value(column, x) for x in values]
        return self.pick(*{
            "=": lambda: (f"in {v[0]}",), "IN": lambda: (f"in {join(v, 'or')}",),
            ">": lambda: (f"after {v[0]}",), "<": lambda: (f"before {v[0]}",),
            ">=": lambda: (f"since {v[0]} (inclusive)", f"from {v[0]} onwards", f"in {v[0]} or later"),
            "<=": lambda: (f"up to and including {v[0]}", f"in {v[0]} or earlier", f"until the end of {v[0]}"),
            "BETWEEN": lambda: (f"from {v[0]} to {v[1]} inclusive", f"from {v[0]} through {v[1]}", f"between {v[0]} and {v[1]} inclusive"),
        }[op]())

    def when(self, column, text, kind=None, value=None):
        """Remember how a date was written, and which value it stands for."""
        text = clean(text)
        self.used[column].add(re.sub(r"^the ", "", text))
        if not kind:
            return text
        start = len(text) - len(re.sub(r"^the ", "", text))
        return text[:start] + self.mark(text[start:], kind, column, value)

    def year_of(self, d, back):
        """' 2024'; or nothing or ' this year' for a date of which only the day and month are given."""
        return f" {d.year}" if back is None else self.pick("", "", " this year") if back == 0 else self.pick(" last year", " of last year")

    def day(self, column, iso):
        """A date in one of the ways people write it, a third of the time as in the database."""
        d, back = plain_day(iso)
        month, short, n, y = MONTHS[d.month - 1], MONTHS[d.month - 1][:3], d.day, self.year_of(d, back)
        nth = f"{n}{'th' if 10 < n < 14 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"
        options = [f"{n} {month}{y}", f"{month} {n}{y}", f"{short} {n}{y}", f"{n} {short}{y}", f"{month} {nth}{y}", f"{nth} {month}{y}", f"{nth} of {month}{y}",
                   f"the {nth} of {month}{y}"]
        if back is None:
            a, b = (n, d.month) if self.grammar.schema.config.get("day_first", True) else (d.month, n)
            options += [f"{month} {n}, {d.year}", f"{short} {n}, {d.year}", f"{month} {nth}, {d.year}", f"{n}-{short}-{d.year}", iso[:10].replace("-", "/"),
                        f"{WEEKDAYS[d.isoweekday() % 7]} {n} {month} {d.year}", f"{a:02d}/{b:02d}/{d.year}", f"{a}/{b}/{d.year}", f"{a:02d}-{b:02d}-{d.year}",
                        f"{a}.{b}.{d.year}", f"{a:02d}/{b:02d}/{d.year % 100:02d}"] + [iso[:10]] * 9
        return self.when(column, self.pick(*options), "day", re.sub(r" \d\d:\d\d:\d\d$", "", iso))  # the hour is a value of its own

    def period(self, column, first, last):
        """A name for the days from first to last ('March 2024', 'the week of 4 March 2024'), or None if there is none."""
        (start, back), (end, back2) = plain_day(first), plain_day(last)
        if back != back2:
            return None
        names, month, y = [], MONTHS[start.month - 1], self.year_of(start, back)
        half, quarter = 1 if start.month < 7 else 2, (start.month + 2) // 3
        which = ("first", "second", "third", "fourth")
        if calendar_period(start, 1) == (start, end):
            names = [f"{month}{y}"] * 4 + [f"{month[:3]}{y}"]
            if back is None:
                names += [f"the month of {month} {start.year}", f"{start.year}-{start.month:02d}", f"{start.month:02d}/{start.year}"]
        elif calendar_period(start, 3) == (start, end):
            of = f" of {start.year}" if back is None else y
            names = [f"Q{quarter}{y}"] * 2 + [f"the {which[quarter - 1]} quarter{of}", f"Q{quarter}{of}"]
        elif calendar_period(start, 6) == (start, end):
            of = f" of {start.year}" if back is None else y
            names = [f"H{half}{y}", f"the {which[half - 1]} half{of or ' of this year'}", f"the {which[half - 1]} half{of or ' of the year'}"]
        elif calendar_period(start, 12) == (start, end) and back is None:
            names = [str(start.year)] * 4 + [f"the year {start.year}"]
        elif start.weekday() == 0 and (end - start).days == 6 and back is None:
            return self.when(column, f"the week {self.pick('of', 'of', 'starting')} {self.day(column, first)}", "period", (first, last))
        return self.when(column, self.pick(*names), "period", (first, last)) if names else None

    # ---- filters ----

    def clause(self, column, op, values):
        """A condition as a clause: 'the price is at least 5'."""
        if column == "OR":
            return f"either {self.clause(*op)} or {self.clause(*values)}"
        the = "the " + self.col(column)
        if op == "IS NULL":
            return self.pick(f"{the} is missing", f"{the} is empty")
        if op == "IS NOT NULL":
            return self.pick(f"{the} is not missing", f"{the} is filled in")
        if self.grammar.sort_kind[column] == "date":
            return f"{the} {'falls' if read_moment(values[0]) or column in self.grammar.weekdays or column in self.grammar.hours else 'is'} {self.dates(column, op, values)}"
        if op.endswith("LIKE"):
            return f"{the} {self.like(column, op, values[0], 'does not')}"
        v = [self.value(column, x) for x in values]
        if op == ">":
            return self.pick(f"{the} is above {v[0]}", f"{the} is more than {v[0]}", f"{the} is greater than {v[0]}")
        if op == "<":
            return self.pick(f"{the} is below {v[0]}", f"{the} is less than {v[0]}", f"{the} is under {v[0]}")
        if op == "NOT IN":
            return self.pick(f"{the} is none of {join(v, 'or')}", f"{the} is not {join(v, 'or')}",
                             f"{the} is anything except {join(v, 'or')}")
        if op == "NOT BETWEEN":
            return self.pick(f"{the} is not between {v[0]} and {v[1]}", f"{the} is outside the range {v[0]} to {v[1]}")
        if op == "=":
            return self.pick(f"{the} is {v[0]}", f"{the} equals {v[0]}", f"{the} is exactly {v[0]}")
        if op == "<>":
            return self.pick(f"{the} is not {v[0]}", f"{the} is anything except {v[0]}",
                             f"{the} is anything other than {v[0]}", f"{the} does not equal {v[0]}")
        if op == "IN":
            options = join(v, "or")
            return self.pick(f"{the} is {options}", f"{the} is one of {options}", f"{the} is any of {options}")
        if op == "BETWEEN":
            return self.pick(f"{the} is between {v[0]} and {v[1]}", f"{the} is from {v[0]} to {v[1]}",
                             f"{the} is in the range {v[0]} to {v[1]}", f"{the} falls between {v[0]} and {v[1]}")
        if op == ">=":
            return self.pick(f"{the} is at least {v[0]}", f"{the} is {v[0]} or more",
                             f"{the} is no less than {v[0]}", f"{the} is greater than or equal to {v[0]}")
        return self.pick(f"{the} is at most {v[0]}", f"{the} is {v[0]} or less",
                         f"{the} is no more than {v[0]}", f"{the} is less than or equal to {v[0]}")

    def phrase(self, column, op, values):
        """A condition as a noun phrase that follows 'with': 'a price of at least 5'."""
        if column == "OR":
            return f"either {self.phrase(*op)} or {self.phrase(*values)}"
        name = self.col(column)
        if op == "IS NULL":
            return self.pick(f"no {name}", f"a missing {name}")
        if op == "IS NOT NULL":
            return self.pick(f"{a(name)} filled in", f"{a(name)} that is not missing")
        if self.grammar.sort_kind[column] == "date":
            return f"{a(name)} {self.dates(column, op, values)}"
        if op.endswith("LIKE"):
            return f"{a(name)} that {self.like(column, op, values[0], 'does not')}"
        v = [self.value(column, x) for x in values]
        if op == ">":
            return self.pick(f"{a(name)} above {v[0]}", f"{a(name)} of more than {v[0]}", f"{a(name)} over {v[0]}")
        if op == "<":
            return self.pick(f"{a(name)} below {v[0]}", f"{a(name)} of less than {v[0]}", f"{a(name)} under {v[0]}")
        if op == "NOT IN":
            return self.pick(f"{a(name)} other than {join(v, 'or')}", f"any {name} except {join(v, 'or')}")
        if op == "NOT BETWEEN":
            return self.pick(f"{a(name)} outside the range {v[0]} to {v[1]}", f"{a(name)} not between {v[0]} and {v[1]}")
        if op == "=":
            return self.pick(f"{v[0]} as the {name}", f"{a(name)} of {v[0]}")
        if op == "<>":
            return self.pick(f"{a(name)} other than {v[0]}", f"any {name} except {v[0]}")
        if op == "IN":
            return self.pick(f"{join(v, 'or')} as the {name}", f"{a(name)} of {join(v, 'or')}")
        if op == "BETWEEN":
            return self.pick(f"{a(name)} between {v[0]} and {v[1]}", f"{a(name)} from {v[0]} to {v[1]}")
        if op == ">=":
            return self.pick(f"{a(name)} of at least {v[0]}", f"{a(name)} of {v[0]} or more")
        return self.pick(f"{a(name)} of at most {v[0]}", f"{a(name)} of {v[0]} or less")

    def like(self, column, op, pattern, negation):
        """'starts with "Mor"' for LIKE 'Mor%'."""
        part = pattern.strip("%")
        self.used[f"{column}_pattern"].add(part)
        if pattern.startswith("%") and pattern.endswith("%"):
            verb = self.pick("contain", "include")
        elif pattern.endswith("%"):
            verb = self.pick("start with", "begin with")
        else:
            verb = "end with"
        if op == "LIKE":
            verb = re.sub(r"^\w+", lambda m: m[0] + "s", verb)
        else:
            verb = f"{negation} {verb}"
        return f"{verb} " + self.mark(f'"{part}"', "text", column, part)

    def weekday(self, op, values):
        """'on Mondays' for a condition on the day of the week."""
        negative, chosen = "not " if op in ("<>", "NOT IN") else "", list(map(int, values))
        if chosen == [1, 2, 3, 4, 5]:
            return f"{negative}on {self.when('weekday', self.pick('weekdays', 'working days'))}"
        if chosen == [0, 6]:
            return negative + self.pick("on ", "during ") + self.when("weekday", self.pick("weekends", "the weekend"))
        days = [WEEKDAYS[v] for v in chosen]
        if len(days) == 1 and self.pick(True, False, False):
            return f"{negative}on a {self.when('weekday', days[0])}"
        return f"{negative}on {join([self.when('weekday', d + 's') for d in days], 'or')}"

    def clock(self, hour):
        """An hour as 5pm, 5 PM or 17:00."""
        if hour % 24 in (0, 12) and self.pick(True, False):
            return self.when("time", "noon" if hour == 12 else "midnight", "hour", hour)
        half = "am" if hour % 24 < 12 else "pm"
        return self.when("time", self.pick(f"{(hour - 1) % 12 + 1}{half}", f"{(hour - 1) % 12 + 1}{half}", f"{(hour - 1) % 12 + 1} {half.upper()}", f"{hour % 24:02d}:00"), "hour", hour)

    def hours(self, op, values):
        """'between 9am and 5pm' for a condition on the hour."""
        first = int(values[0])
        if op == ">=":
            return self.pick(f"after {self.clock(first)}", f"from {self.clock(first)} onwards", f"at {self.clock(first)} or later")
        if op == "<":
            return f"before {self.clock(first)}"
        if op not in ("=", "BETWEEN"):
            raise UnsupportedQuery("a condition on the hour that has no wording")
        last = int(values[-1]) + 1
        name = {(6, 12): "in the morning", (12, 18): "in the afternoon", (18, 24): "in the evening", (0, 6): "during the night"}.get((first, last))
        if name and self.pick(True, False):
            return name
        return self.pick(f"between {self.clock(first)} and {self.clock(last)}", f"from {self.clock(first)} to {self.clock(last)}")

    def span(self, column, number, unit):
        """'30 days', '2 weeks' or 'seven days'."""
        ways = [(number, unit)] * 2 + ([(number // 7, "week")] if unit == "day" and number % 7 == 0 and 7 < number < 60 else [])
        number, unit = self.pick(*ways)
        text = SMALL_NUMBERS.get(str(number), str(number)) if self.pick(True, False, False, False) and number > 1 else str(number)
        return self.when(column, f"{text} {unit}{'' if number == 1 else 's'}", "span", (number, unit))

    def relative(self, column, op, values):
        """'in the last 30 days' for a condition relative to today."""
        start, back, unit = read_moment(values[0])
        own = {"week": (7, "day"), "month": (1, "month"), "quarter": (3, "month"), "year": (1, "year")}.get(start)

        def when(*options):
            return self.when(column, self.pick(*options))
        if op == "BETWEEN":
            other, back2, unit2 = read_moment(values[1])
            if own and (back, unit) == own and (other, back2, unit2) == (start, 1, "day"):
                return self.pick(when(f"last {start}"), when(f"last {start}"), f"in {when(f'the previous {start}')}", f"during {when(f'last {start}')}")
            if start == "week" and (back, back2) == (-7, -13):
                return when("next week")
            require(start == other == "day" and unit in (None, "day") and unit2 in (None, "day"), "a period that has no wording")
            if back == 0:
                return self.pick("in", "within", "over") + f" the next {self.span(column, -back2, 'day')}"
            require(back > back2 > 0, "a period that has no wording")
            near, far = self.when(column, str(back2), "span", (back2, "day")), self.when(column, f"{back} days", "span", (back, "day"))
            return self.pick(f"between {near} and {far} ago", f"from {far} ago to {near} days ago")
        if start == "time":
            require(back > 0 and op in (">=", "<"), "a time that has no wording")
            text = self.span(column, back, unit)
            if op == "<":
                return f"more than {text} ago"
            return self.pick("in", "in", "within", "over", "during") + " the " + self.pick("last", "past") + " " + \
                (unit if back == 1 else text)
        if own:
            if op == "<" and not back:
                return f"before {when(f'this {start}')}"
            require(op == ">=", "a period that has no wording")
            if (back, unit) == own:
                return self.pick(f"since {when(f'last {start}')}", f"since the start of {when(f'last {start}')}", f"from {when(f'last {start}')} onwards")
            require(not back, "a period that has no wording")
            return when(f"this {start}", f"this {start}", f"so far this {start}", f"since the start of the {start}", f"{start} to date",
                        *{"week": ["WTD"], "month": ["MTD"], "quarter": ["QTD"], "year": ["YTD"]}[start])
        if op == "=":
            named = {0: ("today",), 1: ("yesterday",), -1: ("tomorrow",), 2: ("the day before yesterday", "2 days ago"),
                     7: ("7 days ago", "a week ago", "one week ago")}.get(back) if unit in (None, "day") else None
            text = when(*(named or [f"{back} {unit}{'' if back == 1 else 's'} ago" if back > 0 else f"{-back} {unit}s from now"]))
            return self.when(column, text, "span", (abs(back), unit)) if text[0].isdigit() else text
        if unit in (None, "day") and back in (0, 1) and not (op == "<" and back):
            day = when(("today", "yesterday")[back])
            if back == 0 and op == ">=" and column not in self.grammar.schema.dates:
                return day  # a time is today from midnight on
            return self.pick(*{">=": (f"since {day}", f"from {day} onwards"), ">": (f"after {day}",), "<": (f"before {day}",),
                               "<=": (f"up to {day}", f"until {day}", f"up to and including {day}")}[op])
        require(back > 0 and op in (">=", "<"), "a date that has no wording")
        text = self.span(column, back, unit)
        if op == "<":
            return self.pick(f"more than {text} ago", f"over {text} ago", f"before {text} ago")
        if back == 1 or (back, unit) == (7, "day") and self.pick(True, False, False):  # "last month" is something else
            return self.pick("in", "over", "within", "during") + f" the past {'week' if back == 7 else unit}"
        return self.pick("in", "in", "over", "within", "during") + " the " + self.pick("last", "last", "past") + " " + text

    def edge(self, column, op, iso):
        """'since March 2024' or 'before 2023', for the first or last day of a month or year."""
        d, back = plain_day(iso)
        end = op in (">", "<=")
        if (d + timedelta(days=1) if end else d).day != 1:
            return None
        names = [f"{MONTHS[d.month - 1]}{self.year_of(d, back)}"] * 2 + ([str(d.year)] * 3 if d.month == (12 if end else 1) and back is None else [])
        if back is None:
            names.append(f"{MONTHS[d.month - 1][:3]} {d.year}")
        text = self.pick(*names)
        year_only = back is None and text == str(d.year)
        first, last = (d.replace(month=1, day=1), d.replace(month=12, day=31)) if year_only else calendar_period(d, 1)
        name = self.when(column, text, "period", (iso[:-6] + str(first)[4:], iso[:-6] + str(last)[4:]))
        return self.pick(*{">=": (f"since {name}", f"from {name} onwards", f"starting from {name}"), "<": (f"before {name}",), ">": (f"after {name}",),
                           "<=": (f"until the end of {name}", f"up to and including {name}", f"through {name}")}[op])

    def range_of_days(self, column, first, last):
        """'from 5 to 12 March 2024', 'between January and March 2024', 'from 2022 to 2024'."""
        (start, back), (end, back2) = plain_day(first), plain_day(last)
        if back == back2 and self.pick(True, True, False):
            y, parts = self.year_of(start, back), None
            if start.year == end.year and start.month == end.month:
                month = self.pick(MONTHS[start.month - 1], MONTHS[start.month - 1][:3])
                a, b = start.day, end.day
                comma = "," if back is None else ""
                lead, text = self.pick(("from", f"{a} to {b} {month}{y}"), ("between", f"{a} and {b} {month}{y}"), (self.pick("on", "from"), f"{a}-{b} {month}{y}"),
                                       ("from", f"{month} {a} to {b}{comma}{y}"), (self.pick("on", "from"), f"{month} {a}-{b}{comma}{y}"))
                return f"{lead} {self.when(column, text, 'period', (first, last))}"
            whole = start.day == 1 and (end + timedelta(days=1)).day == 1
            if whole:
                if start.year == end.year:
                    parts = f"{MONTHS[start.month - 1]}", f"{MONTHS[end.month - 1]}{y}"
                elif start.month == 1 and end.month == 12:
                    parts = str(start.year), str(end.year)
            elif start.year == end.year:  # from 5 March to 12 April 2024
                parts = self.pick((f"{start.day} {MONTHS[start.month - 1]}", f"{end.day} {MONTHS[end.month - 1]}{y}"),
                                  (f"{MONTHS[start.month - 1][:3]} {start.day}", f"{MONTHS[end.month - 1][:3]} {end.day}{y}"))
            if parts:
                a, b = parts
                lead, text = self.pick(("from", f"{a} to {b}"), ("between", f"{a} and {b}"), ("from", f"{a} through {b}"),
                                       ("from", f"{a} until the end of {b}" if whole else f"{a} up to and including {b}"))
                return f"{lead} {self.when(column, text, 'period', (first, last))}"
        a, b = self.day(column, first), self.day(column, last)
        return self.pick(f"between {a} and {b} inclusive", f"between {a} and {b}", f"from {a} through {b}", f"from {a} to {b}", f"from {a} to {b} inclusive",
                         f"from {a} until {b}", f"starting {a} and ending {b}")

    def dates(self, column, op, values):
        if column in self.grammar.weekdays:
            return self.weekday(op, values)
        if column in self.grammar.hours:
            return self.hours(op, values)
        if op == "HOURS":
            day, (first, last) = self.day(column, values[0]), (self.clock(int(v[11:13])) for v in values)
            return self.pick(f"on {day} between {first} and {last}", f"between {first} and {last} on {day}", f"on {day} from {first} to {last}")
        if values[0].startswith("("):
            return f"on the {self.when(column, self.pick('most recent day', 'latest date in the data', 'last day we have data for'))}"
        if read_moment(values[0]):
            return self.relative(column, op, values)
        if len(values[0]) == 19 and values[0][10] in " T":  # with a time of day
            require(op in (">=", "<") and values[0].endswith(":00:00"), "a time that has no wording")
            day, hour = self.day(column, values[0]), self.clock(int(values[0][11:13]))
            return self.pick(*((f"since {hour} on {day}", f"from {day} at {hour} onwards") if op == ">=" else (f"before {hour} on {day}", f"before {day} at {hour}")))
        if op in (">=", "<", ">", "<=") and self.pick(True, True, False):
            text = self.edge(column, op, values[0])
            if text:
                return text
        if op == "BETWEEN":
            name = self.period(column, *values) if self.pick(True, True, True, False) else None
            return self.pick(f"in {name}", f"during {name}") if name else self.range_of_days(column, *values)
        require(op in ("=", ">=", "<=", "<", ">"), "a condition on a date that has no wording")
        v = self.day(column, values[0])
        return self.pick(*{"=": (f"on {v}",), ">=": (f"on or after {v}", f"since {v}", f"from {v} onwards", f"starting {v}"), "<": (f"before {v}",), ">": (f"after {v}",),
                           "<=": (f"on or before {v}", f"up to and including {v}", f"no later than {v}", f"until {v}", f"up to {v}")}[op])

    def trades(self, q):
        """The noun phrase for the filtered rows, e.g. 'trades on 2024-01-02 where ...'."""
        if not q["filters"]:
            return self.pick(*[start + self.noun for start in ("all ", "all ", "all the ", "the full set of ", "all available ")],
                             f"all {self.noun} in the {self.pick(*self.grammar.table_names)}")
        if self.pick(True, False, False, False):
            return self.brief_rows(q)
        filters = list(q["filters"])
        self.rng.shuffle(filters)
        word, build = self.pick(("where", self.clause), ("where", self.clause), ("with", self.phrase),
                                ("for which", self.clause))
        when, where, own = "", [], []
        for column, op, values in filters:
            if column in self.grammar.plain_dates and "NULL" not in op:
                when += " " + self.pick(*self.grammar.date_prefixes) + self.dates(column, op, values)
            elif self.years(column, op, values) and self.pick(True, True, False):
                when += " " + self.years(column, op, values)
            elif column != "OR" and self.value_phrase(column, op, values) and self.pick(True, True, False):
                own.append(self.value_phrase(column, op, values))
            else:
                where.append(build(column, op, values))
        if len(where) > 2:
            conditions = f"{', '.join(where[:-1])}, and {where[-1]}"
        else:
            # a comma keeps the next condition apart from an "A, B or C" list
            conditions = (", and " if any(" or " in w for w in where) else " and ").join(where)
        own.sort(key=lambda text: text.startswith("that "))  # "trades with insurance that are active"
        phrases = f" {' and '.join(own)}" if own else ""
        return f"{self.noun}{when}{phrases}" + (f"{',' if own else ''} {word} {conditions}" if where else "")

    # ---- ORDER BY and LIMIT ----

    def direction(self, kind, direction):
        up = direction == "ASC"
        if kind == "date":
            return self.pick("(oldest first)", "from earliest to latest", "in chronological order", "with the earliest first") if up else \
                self.pick("(newest first)", "from latest to earliest", "in reverse chronological order", "with the most recent first")
        if kind == "text":
            return self.pick("in alphabetical order", "from A to Z", "alphabetically") if up else \
                self.pick("in reverse alphabetical order", "from Z to A", "in descending alphabetical order")
        if kind == "keys":
            return self.pick("in ascending order", "(ascending)")
        return self.pick("(lowest first)", "from lowest to highest", "in ascending order", "(smallest first)", "from low to high") if up else \
            self.pick("(highest first)", "from highest to lowest", "in descending order", "(largest first)", "from high to low")

    def tail(self, name, kind=None, direction=None, ties=None, limit=None):
        """Sentences for ORDER BY and LIMIT; name, ties and limit may each be missing."""
        n = "1 row" if limit == "1" else f"{limit} {self.pick('rows', 'rows', 'records', 'results')}"
        if name is None:
            return "" if not limit else self.pick(*[
                (f"Return at most {n}.", f"Keep only the first {n}.", f"Limit the output to {n}."),
                (f"Show only the first {n}.", f"The answer needs no more than {n}.", f"Stop at {n}."),
                (f"Just the first {n}, please.", f"I only want {n}.", f"Cut it off at {n}."),
                (f"Limit: {n}.", f"Max {n}.", f"First {n} only."),
                (f"I only need the first {n}.", f"There is no need for more than {n}.", f"It can stop after {n}."),
                (f"Finally, take the first {n}.", f"Then keep {n} at most.", f"Drop everything after the first {n}."),
            ][self.style])
        by = f"{name} {self.direction(kind, direction)}"
        with_ties, without, caps = [
            ((f"Sort by {by}, breaking ties by {ties}", f"Order by {by} and then by {ties}",
              f"Arrange the rows by {by}, using {ties} as the tiebreaker"),
             (f"Sort by {by}", f"Order by {by}", f"Arrange the rows by {by}"),
             (f", and return at most {n}", f", and keep only the first {n}", f", and limit the output to {n}")),
            ((f"Order the results by {by}, then by {ties}", f"The answer should be sorted by {by}, then {ties}",
              f"Rank the results by {by}, with {ties} deciding ties"),
             (f"Order the results by {by}", f"The answer should be sorted by {by}", f"List them by {by}"),
             (f", showing only the first {n}", f", limited to {n}", f", with no more than {n}")),
            ((f"I'd like it sorted by {by}, with ties settled by {ties}", f"Please sort it by {by}, then {ties}",
              f"It would help to have it ordered by {by}, then by {ties}"),
             (f"I'd like it sorted by {by}", f"Please sort it by {by}", f"It would help to have it ordered by {by}"),
             (f", and just the first {n}", f", and {n} is plenty", f", and cut it off at {n}")),
            ((f"Sort: {by}, then {ties}", f"Order: {by}; ties by {ties}", f"Sorted by {by}, then {ties}"),
             (f"Sort: {by}", f"Order: {by}", f"Sorted by {by}"),
             (f". Limit: {n}", f". Max {n}", f". First {n} only")),
            ((f"The list should run by {by}, then by {ties}", f"I want to read it by {by}, with ties ordered by {ties}",
              f"It needs to be ordered by {by} and, where that is equal, by {ties}"),
             (f"The list should run by {by}", f"I want to read it by {by}", f"It needs to be ordered by {by}"),
             (f", and I only need the first {n}", f", and stop after {n}", f", and I don't need more than {n}")),
            ((f"Finally, sort by {by}, then by {ties}", f"Then order the result by {by}, resolving ties by {ties}",
              f"Last, put the rows in order of {by}, then {ties}"),
             (f"Finally, sort by {by}", f"Then order the result by {by}", f"Last, put the rows in order of {by}"),
             (f", and take the first {n}", f", and keep {n} at most", f", and drop everything after the first {n}")),
        ][self.style]
        return self.pick(*(with_ties if ties else without)) + (self.pick(*caps) if limit else "") + "."

    def write(self, name, q):
        """The text for a query. Some templates have a second, more compact method to choose from."""
        for part, label in (("limit", "limit"), ("n", "top_n")):
            if q.get(part) in SMALL_NUMBERS and self.rng.random() < self.grammar.settings["number_styles"]:
                q = {**q, part: SMALL_NUMBERS[q[part]]}
                self.used[label].add(q[part])
        for part, role in (("limit", "limit"), ("n", "top_n"), ("factor", "factor")):  # "the first one" has no number
            if q.get(part) and q[part] != "1":
                numbers = {word: number for number, word in SMALL_NUMBERS.items()}
                q = {**q, part: self.mark(q[part], "number", role, numbers.get(q[part], q[part]))}
        if q.get("preceding"):
            days = str(int(q["preceding"]) + 1)
            q = {**q, "window": self.mark(days, "number", "window", days)}
        if STYLES_IN_ORDER[self.style] in ("direct", "short"):
            return self.everyday(name, q)
        compact = getattr(self, name + "_compact", None)
        method = compact if compact and self.pick(True, False, False) else getattr(self, name, None)
        if STYLES_IN_ORDER[self.style] != "steps" and self.rng.random() < (0.35 if self.style in (1, 2) else 0.2):
            method = None  # as in the styles direct and short, put in a sentence
        text = (method(q) if method else self.framed(name, q)).strip().replace("first 1 row", "first row")
        if self.style == 2:
            opener = self.pick("", "", "", "", "Hi, ", "Hey, ", "Quick one: ", "When you have a moment, ")
            if opener:
                text = opener + (text if re.match(r"I\b", text) else change_first(text, str.lower))
            text += self.pick("", "", "", "", "", " Thanks!", " Thank you.")
        return sentence(text)

    # ---- one method per template; each has separate sentence structures per style ----

    def ask(self):
        return self.pick("Can you", "Could you", "Would you", "Can you please", "Could you please")

    def start(self, trades):
        return self.pick(f"Start with {trades}.", f"First, take {trades}.", f"Begin by selecting {trades}.",
                         f"Step one: get {trades}.", f"Gather {trades}.", f"Narrow the data down to {trades}.")

    def need(self):
        return self.pick("I need", "I'm looking for", "I want to see", "I'm after", "I'd like to have", "I have to get")

    def shown(self, q):
        """The selected columns: ('the price and country', 'price and country')."""
        if q["cols"] == "*":
            what = self.pick("all columns", "all the fields", "the full details")
            return what, what
        bare = self.cols(q["columns"])
        return "the " + bare, bare

    def rows_tail(self, q):
        """ORDER BY and LIMIT of queries that return single rows."""
        if not q["first"]:
            return self.tail(None, limit=q["limit"])
        ties = None
        if q["rest"]:
            ties = "the remaining columns in table order" if q["cols"] == "*" else self.cols(q["rest"])
        return self.tail(self.col(q["first"]), self.grammar.sort_kind[q["first"]], q["dir"], ties, q["limit"])

    def bound(self, q):
        """The HAVING threshold: 'at least 5'."""
        n = self.number(self.grammar.aliases[q["having"]], q["having_n"], "having")
        return self.pick(*{">=": (f"at least {n}", f"{n} or more", f"no less than {n}"),
                           ">": (f"greater than {n}", f"above {n}", f"more than {n}"),
                           "<": (f"less than {n}", f"below {n}", f"under {n}")}[q["having_op"]])

    def detail(self, q):
        t, (what, bare), tail = self.trades(q), self.shown(q), " " + self.rows_tail(q)
        star, single = q["cols"] == "*", len(q["columns"]) == 1
        if q["distinct"]:
            kinds = f"values of {bare}" if single else f"combinations of {bare}"
            return self.pick(*[
                (f"List the distinct {kinds} in {t}.", f"Show the unique {kinds} found in {t}.",
                 f"Return {what} of {t}, without duplicate rows.", f"From {t}, get every different {kinds.replace('values', 'value', 1).replace('combinations', 'combination', 1)} once."),
                (f"What are the distinct {kinds} among {t}?", f"Which different {kinds} occur in {t}?",
                 f"What unique {kinds} do {t} have?"),
                (f"{self.ask()} tell me which different {kinds} appear in {t}?", f"{self.ask()} pull {what} for {t}, with duplicates removed?",
                 f"Mind listing the unique {kinds} for {t}?"),
                (f"Unique {kinds}, for {t}.", f"Distinct {kinds}. Scope: {t}.", f"{bare} without repeats, for {t}."),
                (f"I want to know which different {kinds} exist in {t}.", f"{self.need()} {what} for {t}, each {'value' if single else 'combination'} only once.",
                 f"I'm making a list of the unique {kinds} in {t}."),
                (f"{self.start(t)} Take {what} and remove duplicate rows.", f"{self.start(t)} Collect the unique {kinds}."),
            ][self.style]) + tail
        noun = self.grammar.noun
        if star and not q["filters"]:  # SELECT * FROM trades
            return self.pick(*[
                (f"Show {t}.", f"List {t}.", f"Get {t} with {what}."),
                (f"What {self.noun} are there?", f"Which {self.noun} do we have?", f"What does the {self.pick(*self.grammar.table_names)} contain?"),
                (f"{self.ask()} show me {t}?", f"{self.ask()} pull up {t}?", f"Let me see {t}."),
                (f"{t}.", f"{t}, {what}.", f"Full listing of {self.noun}."),
                (f"I want to look through {t}.", f"{self.need()} {t}.", f"I'd like to browse {t}."),
                (f"{self.start(t)} Show them as they are.", f"{self.start(t)} Display {what}."),
            ][self.style]) + tail
        return self.pick(*[
            tuple(f"{verb} {what} of {t}." for verb in ("List", "Show", "Return", "Get")) +
            (f"Display {what} for {t}.", f"From {t}, retrieve {what}.", f"For {t}, give {what}."),
            (f"What {'is' if single and not star else 'are'} {what} {'of' if single else 'for'} {t}?", f"Looking at {t}, what {'is' if single and not star else 'are'} {what}?",
             f"What do {t} look like? Include {what}.", f"For {t}, what {'is' if single and not star else 'are'} {what}?"),
            (f"{self.ask()} pull up {t}, giving {what}?", f"{self.ask()} get me {what} for {t}?", f"{self.ask()} show me {what} of {t}?",
             f"Mind showing me {t} with {what} included?", f"Let me see {what} for {t}."),
            (f"{noun} records showing {what}, for {t}.", f"{noun} listing. Columns: {bare}. Scope: {t}.", f"Row-level extract of {t}: {bare}.",
             f"{bare}, for {t}."),
            (f"I'm going through {t} and need to see {what}.", f"{self.need()} {what} for {t}.", f"I'm reviewing {t}, so give me {what}.",
             f"I want to look at {t}, specifically {what}."),
            (f"{self.start(t)} Keep {what}.", f"{self.start(t)} Pick out {what}.", f"{self.start(t)} From each one, show {what}."),
        ][self.style]) + tail

    def totals(self, q):
        t, m = self.trades(q), self.metrics(q)
        be = "is" if len(q["metrics"]) == 1 else "are"
        if q["metrics"] == [self.grammar.aliases["COUNT(*)"]] and self.pick(True, True, False):
            bare = t if q["filters"] else self.noun
            return self.pick(*[
                (f"Count {t}.", f"Give the number of {bare}.", f"Return how many {bare} there are."),
                (f"How many {bare} are there?", f"What is the number of {bare}?", f"How many {bare} do we have?"),
                (f"{self.ask()} count {t}?", f"{self.ask()} tell me how many {bare} there are?", f"Any idea how many {bare} there are?"),
                (f"Count of {bare}.", f"Number of {bare}.", f"{bare}: how many?"),
                (f"I need to know how many {bare} there are.", f"I want a count of {bare}.", f"I'm wondering how many {bare} we have."),
                (f"{self.start(t)} Then count them.", f"{self.start(t)} Return how many there are."),
            ][self.style])
        return self.pick(*[
            tuple(f"{verb} the {m} for {t}." for verb in ("Calculate", "Compute", "Find", "Determine")) +
            (f"Work out the {m} across {t}.", f"For {t}, give the {m}.", f"Return the {m} of {t}."),
            (f"What {be} the {m} across {t}?", f"What {be} the {m} for {t}?", f"For {t}, what {be} the {m}?", f"What {be} the overall {m} of {t}?"),
            (f"Looking only at {t}, can you tell me the {m}?", f"{self.ask()} give me the {m} for {t}?",
             f"Taking just {t}, could you work out the {m}?", f"What do you get for the {m} if you take {t}?"),
            (f"Overall summary of {t}: {m}.", f"{m}, for {t}.", f"Scope: {t}. Metrics: {m}.", f"{m} over {t}."),
            (f"{self.need()} the {m} for {t}.", f"I'm summarising {t} and need the {m}.",
             f"I'm trying to get a picture of {t}, specifically the {m}.", f"I want to know the {m} for {t}."),
            (f"{self.start(t)} Then calculate the {m} over all of them.", f"{self.start(t)} Across all of them together, compute the {m}.",
             f"{self.start(t)} Next, work out the {m} as a single summary row."),
        ][self.style])

    def grouped(self, q):
        t, m = self.trades(q), self.metrics(q)
        keys = self.cols(q["keys"])
        each = f"each {self.pick('combination of ', 'unique combination of ') if len(q['keys']) > 1 else ''}{keys}"
        one = len(q["metrics"]) == 1
        be = "is" if one else "are"
        having = ""
        if q["having"]:
            name, bound = self.metric(self.grammar.aliases[q["having"]]), self.bound(q)
            having = " " + self.pick(*[
                (f"Only include groups whose {name} is {bound}.", f"Keep only groups where the {name} is {bound}.", f"Exclude any group unless its {name} is {bound}."),
                (f"Consider only groups whose {name} is {bound}.", f"Only groups where the {name} is {bound} count."),
                (f"Leave out any group unless its {name} is {bound}.", f"I only care about groups where the {name} is {bound}."),
                (f"Groups kept: {name} {bound}.", f"Group filter: {name} {bound}."),
                (f"A group only matters if its {name} is {bound}.", f"Skip any group unless the {name} is {bound}."),
                (f"Keep the groups whose {name} is {bound}.", f"Discard every group unless its {name} is {bound}."),
            ][self.style])
        if q["sort"]:
            tail = self.tail(self.metric(q["sort"]), "number", q["dir"], keys, q["limit"])
        elif q["sort_keys"]:
            tail = self.tail(keys, "keys", limit=q["limit"])
        else:
            tail = self.tail(None, limit=q["limit"])
        return self.pick(*[
            tuple(f"For {each}, {verb} the {m} of {t}." for verb in ("calculate", "show", "compute")) +
            (f"Report the {m} for {each}, using {t}.", f"Group {t} by {keys} and calculate the {m}.", f"Show the {m} by {keys} for {t}.",
             f"Break {t} down by {keys}, giving the {m}."),
            (f"What {be} the {m} for {each}, based on {t}?", f"For {t}, what {be} the {m} per {keys}?",
             f"How do {t} break down by {keys} in terms of {m}?", f"What {be} the {m} by {keys} for {t}?",
             f"How {'does' if one else 'do'} the {m} differ by {keys} across {t}?"),
            (f"{self.ask()} take {t} and break down the {m} by {keys}?", f"{self.ask()} show me the {m} for {each}, looking at {t}?",
             f"{self.ask()} split {t} by {keys} and give me the {m}?", f"{self.ask()} get the {m} per {keys} for {t}?"),
            (f"{m} by {keys}, for {t}.", f"{m} per {keys}. Scope: {t}.", f"Breakdown by {keys}: {m}. Data: {t}.", f"{t}, grouped by {keys}: {m}."),
            (f"I'm trying to understand how the {m} {'varies' if one else 'vary'} by {keys} for {t}.", f"{self.need()} the {m} for {each}, covering {t}.",
             f"I'm comparing {t} by {keys} and need the {m} for each.", f"I want to see the {m} per {keys} for {t}."),
            (f"{self.start(t)} Group them by {keys}, and compute the {m} for each group.", f"{self.start(t)} For {each}, work out the {m}.",
             f"{self.start(t)} Next, split them by {keys} and calculate the {m}."),
        ][self.style]) + having + " " + tail

    def compared_rows(self, q):
        t, (what, _), tail = self.trades(q), self.shown(q), " " + self.rows_tail(q)
        x, nouns, noun = self.measure(q["value"]), self.grammar.nouns, self.grammar.noun
        if not q["filters"]:
            scope = self.pick(f"of all {nouns}", f"across all {nouns}")
        elif q["where2"]:
            scope = self.pick(f"among these same {nouns}", f"within this selection of {nouns}")
        else:
            scope = self.pick(f"of all {nouns} in the table, not just these", f"across the whole {self.pick(*self.grammar.table_names)}, not only this selection")
        level = {"= (SELECT MAX": self.pick("equal to the highest", "the same as the maximum"),
                 "= (SELECT MIN": self.pick("equal to the lowest", "the same as the minimum"),
                 "> (SELECT AVG": self.pick("above the average", "higher than the average"),
                 "< (SELECT AVG": self.pick("below the average", "lower than the average")}[q["compared"]]
        level = f"{level} {x} {scope}"
        return self.pick(*[
            (f"From {t}, keep those whose {x} is {level}, and list {what}.", f"Find {t}, but only the ones with {a(x)} {level}. Show {what}.",
             f"Return {what} of each {noun} whose {x} is {level}, using {t}."),
            (f"Considering {t}, which ones have {a(x)} {level}? Show {what}.", f"For {t}, what {'are' if len(q['columns']) > 1 else 'is'} {what} of those whose {x} is {level}?"),
            (f"{self.ask()} look through {t} and find the ones whose {x} is {level}? Give me {what}.",
             f"{self.ask()} get me {what} for {t}, limited to those with {a(x)} {level}?"),
            (f"{noun} records with {a(x)} {level}. Scope: {t}. Show {what}.", f"Scope: {t}. Condition: {x} {level}. Output: {what}."),
            (f"I'm going through {t} to find the ones whose {x} is {level}, and I need {what}.", f"{self.need()} {what} of every {noun} whose {x} is {level}, looking at {t}."),
            (f"{self.start(t)} Keep only the ones whose {x} is {level}. Show {what}.",
             f"{self.start(t)} Compare each one's {x} and hold on to it if it is {level}. Then list {what}."),
        ][self.style]) + tail

    def selected_groups(self, q):
        m, (key, keys), nouns = self.metrics(q), self.names(q["key"]), self.grammar.nouns
        test = f"{self.metric(self.grammar.aliases[q['having']])} is {self.bound(q)}"
        be = "is" if len(q["metrics"]) == 1 else "are"
        return self.pick(*[
            (f"Find the {keys} whose {test}, then calculate the {m} over all of their {nouns} together.",
             f"Calculate the overall {m}, using only {nouns} that belong to {keys} whose {test}."),
            (f"Taking all {nouns} of {keys} whose {test}, what {be} the overall {m}?",
             f"What {be} the combined result for {m} if only {keys} whose {test} are counted?"),
            (f"{self.ask()} pick out the {keys} whose {test} and tell me the {m} for all their {nouns} combined?",
             f"{self.ask()} give me one overall figure for {m}, counting only {keys} whose {test}?"),
            (f"Overall {m}. Scope: {nouns} of {keys} whose {test}.", f"{m} in total, only for {keys} whose {test}."),
            (f"I only care about {keys} whose {test}. For all their {nouns} taken together, I need the {m}.",
             f"I want the overall {m}, leaving out every {key} unless its {test}."),
            (f"Group all {nouns} by {key}. Keep the {keys} whose {test}. Take every one of their {nouns} and compute the {m} as one overall result.",
             f"First, find the {keys} whose {test}. Then collect their {nouns} and work out the {m} over all of them."),
        ][self.style])

    def above_average_groups(self, q):
        t, m, (key, keys) = self.trades(q), self.metric(q["alias"]), self.names(q["key"])
        side = self.pick("above", "higher than", "greater than") if q["compared"] == ">" else self.pick("below", "lower than", "less than")
        test = f"{side} the average over all {keys}"
        return self.pick(*[
            (f"Using {t}, work out the {m} per {key} and list the {keys} where it is {test}, with the value.",
             f"List each {key} whose {m} is {test}, along with that {m}, for {t}."),
            (f"For {t}, which {keys} have a value for {m} that is {test}? Include the {m}.",
             f"Which {keys} are {test} when it comes to {m}, considering {t}? Show the {m} too."),
            (f"{self.ask()} take {t}, compute the {m} per {key}, and show me only the {keys} that are {test}, with their {m}?",
             f"{self.ask()} tell me for which {keys} the {m} is {test}, and what it is, based on {t}?"),
            (f"{keys} with {m} {test}. Scope: {t}. Show: {key}, {m}.", f"{m} per {key}, only where {test}. Data: {t}."),
            (f"I'm trying to spot the {keys} whose {m} is {test}, going by {t}. Show the {m} as well.",
             f"{self.need()} the {keys} that are {test} in terms of {m} for {t}, together with the {m}."),
            (f"{self.start(t)} Compute the {m} for each {key}. Average those results over all {keys}, and keep the {keys} that are {side} that average, with their {m}.",
             f"{self.start(t)} Group them by {key} and work out the {m}. Drop every {key} unless it is {test}, and show the {m} of the rest."),
        ][self.style]) + " " + self.tail(m, "number", q["dir"], key, q["limit"])

    def buy_sell_split(self, q):
        t = self.trades(q)
        key, x = self.col(q["key"]), self.measure(q["value"])
        names = {"bought": f"{x} bought", "sold": f"{x} sold", "net": f"net {x}"}
        tail = " " + self.tail(names[q["sort"]], "number", q["dir"], key, q["limit"])
        if self.style == 0:
            return self.pick(f"For each {key}, show the total {x} bought (buy and buy to cover), the total {x} sold "
                             f"(sell and short sell), and the net {x} (bought minus sold) for {t}.",
                             f"Using {t}, compute per {key} the {x} bought, the {x} sold and the net of the two (bought minus sold). "
                             f"Treat buy to cover as buying and short sell as selling.") + tail
        if self.style == 1:
            return self.pick(f"How much {x} was bought, how much was sold, and what was the net {x} for each {key}, considering {t}? "
                             f"Count buy and buy to cover as bought, and sell and short sell as sold.",
                             f"For {t}, what are the total {x} bought, total {x} sold and net {x} (bought minus sold) per {key}? "
                             f"Buying includes buy to cover, and selling includes short sell.") + tail
        if self.style == 2:
            return self.pick(f"{self.ask()} compare buying and selling by {key} for {t}? Give me the total {x} bought (including buy to cover), "
                             f"the total {x} sold (including short sell), and the difference as the net.",
                             f"{self.ask()} take {t} and show me, per {key}, the {x} bought, the {x} sold and bought minus sold? "
                             f"Buy to cover goes with the buys and short sell with the sells.") + tail
        if self.style == 3:
            return self.pick(f"Bought, sold and net {x} by {key}, for {t}. Bought = buy + buy to cover; sold = sell + short sell; net = bought - sold.",
                             f"Buy/sell split of {x} per {key}. Scope: {t}. Show bought (buy, buy to cover), sold (sell, short sell), "
                             f"net (bought - sold).") + tail
        if self.style == 4:
            return self.pick(f"I'm trying to see whether each {key} was a net buyer or seller in {t}. Show me the total {x} bought "
                             f"(buy plus buy to cover), the total {x} sold (sell plus short sell), and the net, bought minus sold.",
                             f"{self.need()} buying versus selling per {key} for {t}: total {x} bought with buy to cover included, "
                             f"total {x} sold with short sell included, and bought minus sold as the net.") + tail
        return self.start(t) + self.pick(f" Label buy and buy to cover as bought, and sell and short sell as sold. For each {key}, add up the {x} "
                                         f"bought and the {x} sold, then subtract sold from bought to get the net.",
                                         f" Group them by {key}. In each group, total the {x} of buy and buy to cover as bought, total the {x} of sell "
                                         f"and short sell as sold, and compute the net as bought minus sold.") + tail

    def top_n_per_group(self, q):
        t = self.trades(q)
        (key, keys), (item, items), n = self.names(q["key"]), self.names(q["item"]), q["n"]
        m = self.metric(q["alias"])
        one = n == "1"
        some = item if one else f"{n} {items}"
        ranks = "rank 1" if one else f"ranks 1 to {n}"
        most = "highest" if q["dir"] == "DESC" else "lowest"
        # "the lowest maximum price" is clear; "the highest highest price" is not
        superlative = m.split()[0] in SUPERLATIVES - {"maximum", "minimum"}
        ranked = f"ranking {most} by {m}" if superlative else f"with the {most} {m}"
        which = f"ranked {most} by {m}" if superlative else f"the one{'' if one else 's'} with the {most} {m}"
        if self.style == 0:
            return self.pick(f"For each {key}, find the {some} {ranked} among {t}. Break ties by {item}, include the {m} and the rank, "
                             f"and sort by {key} and then rank.",
                             f"Using {t}, list the {some} {ranked} within each {key}, along with the {m} and rank. "
                             f"Resolve ties by {item}, and order by {key}, then rank.")
        if self.style == 1:
            return self.pick(f"Which {some} {'is' if one else 'are'} {which} within each {key}, considering {t}? Show the {m} and rank, "
                             f"settle ties by {item}, and order the results by {key} and rank.",
                             f"For {t}, what {'is' if one else 'are'} the {some} {ranked} in each {key}? Include the {m} and the rank, "
                             f"use {item} to break ties, and sort by {key}, then rank.")
        if self.style == 2:
            return self.pick(f"{self.ask()} take {t}, rank the {items} within each {key} by {m} ({most} first, ties by {item}), and give me only "
                             f"the top {n} per {key}? Include the {m} and rank, listed by {key} and then rank.",
                             f"{self.ask()} show me the {some} {ranked} for every {key}, based on {t}? I'd like the {m} and rank too, "
                             f"with ties going by {item} and everything sorted by {key}, then rank.")
        if self.style == 3:
            return self.pick(f"Top {n} {item if one else items} per {key} by {m} ({most} first), for {t}. Ties: {item}. "
                             f"Show: {key}, {item}, {m}, rank. Sort: {key}, then rank.",
                             f"Ranking of {items} within {key} by {m}, {most} first. Scope: {t}. Keep ranks up to {n}; ties by {item}. "
                             f"Output {key}, {item}, {m}, rank, in {key} and rank order.")
        if self.style == 4:
            return self.pick(f"I'm trying to identify the {some} {ranked} in each {key}, going by {t}. Show the {m} and rank next to each one, "
                             f"settle ties by {item}, and list everything by {key} and then rank.",
                             f"{self.need()} the {some} {ranked} per {key} for {t}. The {m} and rank should be included, ties should go by {item}, "
                             f"and the list should run by {key}, then rank.")
        return self.start(t) + self.pick(f" Compute the {m} for each pair of {key} and {item}. Within each {key}, rank the {items} by {m}, {most} first, "
                                         f"with ties decided by {item}. Keep ranks up to {n}, and show {key}, {item}, {m} and rank, sorted by {key} and rank.",
                                         f" Group them by {key} and {item} and work out the {m}. Number the {items} inside each {key} by {m}, starting with the {most}, "
                                         f"breaking ties by {item}. Return only {ranks} per {key} with the {m} and rank, ordered by {key}, then rank.")

    def running_total(self, q):
        t, m = self.trades(q), self.metric(q["alias"])
        day, days_word = ("date", "dates") if self.grammar.plain_date else self.names(q["day"])
        if q["lag"]:
            detail = ""
            extra = self.pick(f"change from the previous {day}", f"difference from the {day} before", f"increase or decrease since the previous {day}")
        elif q["preceding"]:
            days = q["window"]
            extra = self.pick(f"{days}-day moving average", f"{days}-day rolling average", f"moving average over {days} days")
            note = self.pick(f"the current and earlier {days_word} that have matching {self.noun}",
                             f"each {day} and the ones before it, counting only {days_word} with matching {self.noun}")
            detail = " " + [f"Average over {note}.", f"The average should cover {note}.", f"Please average over {note}.",
                            f"Window: {note}.", f"By that I mean averaging over {note}.", f"The window is {note}."][self.style]
        else:
            extra, detail = self.pick("running total", "cumulative total", "running sum"), ""
        if self.style == 0:
            return self.pick(f"For each {day}, show the {m} and its {extra}, using {t}.{detail} Sort by {day}.",
                             f"Calculate the daily {m} for {t}, together with its {extra}.{detail} Order by {day}.")
        if self.style == 1:
            return self.pick(f"What is the daily {m}, and its {extra} over time, for {t}?{detail} Order the results by {day}.",
                             f"For {t}, what are the {m} on each {day} and the corresponding {extra}?{detail} Sort the answer by {day}.")
        if self.style == 2:
            return self.pick(f"{self.ask()} take {t} and show me how the {m} changes day by day, along with its {extra}?{detail} List it in {day} order.",
                             f"{self.ask()} give me the {m} per day for {t}, with the {extra} next to it?{detail} Keep it in {day} order.")
        if self.style == 3:
            return self.pick(f"Daily {m} with {extra}, for {t}.{detail} Sort: {day}.", f"Time series by {day}: {m}, {extra}. Scope: {t}.{detail} Order: {day}.")
        if self.style == 4:
            return self.pick(f"I'm tracking the {m} per day for {t}, and I also need its {extra}.{detail} {sentence(days_word)} should run in order.",
                             f"I want to follow the trend in daily {m} for {t}, so include the {extra} as well.{detail} Put the {days_word} in order.")
        return self.start(t) + self.pick(f" Compute the {m} for each {day}. Then, going through the {days_word} in order, add its {extra}.{detail} Sort by {day}.",
                                         f" Group them by {day} and work out the {m}. Next to it, put the {extra} in {day} order.{detail} List the rows by {day}.")

    def above_average(self, q):
        t = self.trades(q)
        key, x, factor = self.col(q["key"]), self.measure(q["value"]), q["factor"]
        unit = self.measure(q["unit"])
        than = self.pick("greater than", "above") if factor == "1" else self.pick(f"more than {factor} times", f"over {factor} times")
        tail = " " + self.tail(f"{self.grammar.noun} count" if self.style == 3 else self.pick(f"the number of such {self.grammar.nouns}", "that count"),
                               "number", q["dir"], key, q["limit"])
        if self.style == 0:
            return self.pick(f"Among {t}, count for each {key} the ones whose {x} is {than} the average {x} for that {key}, and give their total {unit}.",
                             f"Using only {t}, find those with {a(x)} {than} the average {x} of their {key}, and report how many there are "
                             f"and their total {unit} per {key}.") + tail
        if self.style == 1:
            return self.pick(f"How many {self.noun} in each {key} have {a(x)} {than} that {key}'s average {x}, and what is their total {unit}? "
                             f"Use only {t}, both for the count and for the averages.",
                             f"Considering only {t}, how many per {key} have {a(x)} {than} the average {x} for the same {key}, "
                             f"and what total {unit} do they add up to?") + tail
        if self.style == 2:
            return self.pick(f"{self.ask()} take {t}, work out the average {x} per {key}, and tell me how many of them have {a(x)} {than} their {key}'s average, "
                             f"plus their total {unit}?",
                             f"{self.ask()} look at {t} and pick out the ones whose {x} is {than} the average {x} for their {key}? "
                             f"Give me the count and total {unit} of those per {key}.") + tail
        if self.style == 3:
            return self.pick(f"Count and total {unit} by {key} of {self.noun} whose {x} is {than} the {key} average. Scope, including for the averages: {t}.",
                             f"Above-average {self.noun} per {key}: count, total {unit}. Test: {x} {than} the {key}'s average {x}. "
                             f"Data for both sides: {t}.") + tail
        if self.style == 4:
            return self.pick(f"I'm looking for unusually large values of {x} in {t}. For each {key}, tell me how many have {a(x)} {than} "
                             f"the average {x} of that {key} within the same set, and their total {unit}.",
                             f"I want to know how often the {x} stands out within {t}. By that I mean {a(x)} {than} the average {x} "
                             f"for the same {key}. Show the count and total {unit} of those for each {key}.") + tail
        return self.start(t) + self.pick(f" Work out the average {x} for each {key}. Keep only the ones whose {x} is {than} the average for their {key}. "
                                         f"Count what is left per {key} and add up the {unit}.",
                                         f" From these, compute each {key}'s average {x}. Select those with {a(x)} {than} that average, "
                                         f"then give the count and total {unit} for each {key}.") + tail

    def share_of_total(self, q):
        t, m = self.trades(q), self.metric(q["alias"])
        key, keys = self.names(q["key"])
        tail = " " + self.tail(self.pick("percentage of the total", "that percentage"), "number", q["dir"], key, q["limit"])
        if self.style == 0:
            return self.pick(f"For each {key}, show the {m} and its percentage of the total across all {keys}, using {t}.",
                             f"Calculate the {m} per {key} for {t}, and express each as a percentage of the sum over all {keys}.") + tail
        if self.style == 1:
            return self.pick(f"What is the {m} for each {key}, and what percentage of the overall total does it represent, for {t}?",
                             f"For {t}, what percentage of the total {'' if m.startswith(('total', 'number')) else 'of the '}{m} comes from each {key}, "
                             f"and what is the {m} itself?" if not m.startswith("total") else
                             f"For {t}, what percentage of the {m} over all {keys} comes from each {key}, and what is the {m} of each?") + tail
        if self.style == 2:
            return self.pick(f"{self.ask()} take {t} and tell me the {m} per {key}, plus what share of the total each one makes up in percent?",
                             f"{self.ask()} show me how {t} split across {keys}, with the {m} and the percent of the total for each?") + tail
        if self.style == 3:
            return self.pick(f"{m} by {key} with percent of total, for {t}.", f"Share of total by {key}: {m}, percentage of all {keys} combined. Scope: {t}.") + tail
        if self.style == 4:
            return self.pick(f"I'm trying to see which {keys} account for most of the {m} in {t}. Show the {m} for each {key} and its percentage of the total.",
                             f"{self.need()} the {m} of each {key} for {t}, and how much of the total that is in percent.") + tail
        return self.start(t) + self.pick(f" Compute the {m} for each {key}. Divide each by the total over all {keys} to get a percentage.",
                                         f" Group them by {key} and work out the {m}. Next to it, show what percentage it is of all {keys} combined.") + tail

    def compare_periods(self, q):
        t, m = self.trades(q), self.metric(q["alias"])
        key, keys = self.names(q["key"])
        start, middle, end = (self.day(q["day"], q[part]) for part in ("start", "middle", "end"))
        until = self.pick("up to but not including", "until just before", "to (excluding)")
        by = "" if self.grammar.plain_date else f" by {self.col(q['day'])}"
        first, second = f"{start} {until} {middle}{by}", f"{middle} {until} {end}{by}"
        both = self.pick(f"{keys} present in both periods", f"{keys} that appear in both periods")
        tail = " " + self.tail("change" if self.style == 3 else self.pick("the change", "the difference"), "number", q["dir"], key, None)
        if self.style == 0:
            return self.pick(f"For each {key}, compare the {m} from {first} with the {m} from {second}, using {t}. "
                             f"Show both values and the change (later minus earlier), only for {both}.",
                             f"Using {t}, calculate the {m} per {key} for two periods: {first}, and {second}. Return the earlier value, "
                             f"the later value and the later minus the earlier, for {both} only.") + tail
        if self.style == 1:
            return self.pick(f"How did the {m} for each {key} change between the period from {first} and the period from {second}, considering {t}? "
                             f"Show the before value, after value and difference (after minus before) for {both}.",
                             f"For {t}, what was the {m} per {key} from {first}, what was it from {second}, and what is the second minus the first? "
                             f"Only {both} count.") + tail
        if self.style == 2:
            return self.pick(f"{self.ask()} take {t} and show me the {m} per {key} before and after {middle}? The before period is from {first}, "
                             f"and the after period is from {second}. Include the change (after minus before), and only {both}.",
                             f"{self.ask()} check how the {m} moved for each {key} in {t}? Compare {first} with {second}, give me both values "
                             f"and the later minus the earlier, and stick to {both}.") + tail
        if self.style == 3:
            return self.pick(f"Before/after comparison of {m} by {key}, for {t}. Before: {first}. After: {second}. "
                             f"Show: before, after, change (after minus before). Only {both}.",
                             f"{m} per {key}, period over period. Scope: {t}. Period 1: {first}. Period 2: {second}. "
                             f"Output both values and period 2 minus period 1, for {both} only.") + tail
        if self.style == 4:
            return self.pick(f"I'm trying to find out what changed around {middle} for {t}. For each {key}, give me the {m} from {first}, "
                             f"the {m} from {second}, and the second minus the first. I only want {both}.",
                             f"{self.need()} a comparison of the {m} per {key} for {t}, with {first} as the first period and {second} as the second. It should have the earlier value, "
                             f"the later value and the later minus the earlier, and only cover {both}.") + tail
        return self.start(t) + self.pick(f" Compute the {m} per {key} for the dates from {first}. Do the same for the dates from {second}. "
                                         f"Match up {both}, and subtract the earlier value from the later one to get the change, showing all three.",
                                         f" Split them into a before period, {first}, and an after period, {second}. Work out the {m} per {key} in each. "
                                         f"For {both}, show before, after, and after minus before.") + tail

    # ---- everyday wording: "give me buy trades in France" ----

    def everyday(self, name, q):
        """The styles direct ("Give me the average price by country") and short ("average price by country")."""
        text, kind = getattr(self, "core_" + name)(q)
        while kind == "indirect" and STYLES_IN_ORDER[self.style] == "short" and not text.startswith("how many"):
            text, kind = getattr(self, "core_" + name)(q)
        if STYLES_IN_ORDER[self.style] == "short":
            return text + ("?" if self.rng.random() < 0.08 and re.search(r"\w$", clean(text)) else "")
        own = self.grammar.settings["openers"]
        the = [f"{opener} the" for opener in own]
        openers = {
            "rows": (*own, "List"),
            "list": (*the, "What are the", "Tell me the"),
            "figure": (*the, "What is the", "What's the", "Tell me the", "What is the", "What was the", "Do you have the"),
            "question": ("", "", "", "Tell me"),
            "asked": ("",),
            "indirect": ("Tell me", "Can you tell me", "I want to know"),
        }
        openers["figures"] = openers["list"]
        opener = self.pick(*openers[kind])
        asks = opener.startswith(ASKING) if opener else not text.startswith("compare ")
        text, end = f"{opener} {text}".strip(), "?" if asks else self.pick("", ".")
        if self.rng.random() < 0.12 and not text.startswith("Please") and re.search(r"\w$", clean(text)):
            end = self.pick(" please", " please", " thanks", ", thanks", " asap", " for my report", " real quick") + end
        elif self.rng.random() < 0.1:
            text = self.pick("Hey, ", "Ok, ", "So, ", "Quick question: ", "One more: ", "Next: ", "For the meeting: ", "Urgent: ") + \
                (text if re.match(r"I\b", text) else change_first(text, str.lower))
        return sentence(text + end)

    def brief(self, column, op, values):
        """A condition as short as it gets: 'price above 100'."""
        if column == "OR":
            return f"either {self.brief(*op)} or {self.brief(*values)}"
        name = self.col(column)
        if op == "IS NULL":
            return f"no {name}"
        if op == "IS NOT NULL":
            return f"{name} filled in"
        if op.endswith("LIKE"):
            verb = self.like(column, "LIKE", values[0], "")
            verb = re.sub(r"^(\w+?)s? ", lambda m: {"include": "including ", "contain": "containing ", "begin": "beginning ",
                                                      "start": "starting ", "end": "ending "}[m[1]], verb)
            return f"{name} {'not ' if op.startswith('NOT') else ''}{verb}"
        if self.grammar.sort_kind[column] == "date":
            return f"{name} {self.dates(column, op, values)}"
        v = [self.value(column, x) for x in values]
        return self.pick(*{
            "=": lambda: (f"{name} {v[0]}", f"{name} = {v[0]}"),
            "<>": lambda: (f"{name} not {v[0]}", f"{name} other than {v[0]}"),
            "IN": lambda: (f"{name} {join(v, 'or')}",),
            "NOT IN": lambda: (f"{name} not {join(v, 'or')}", f"{name} other than {join(v, 'or')}"),
            ">": lambda: (f"{name} above {v[0]}", f"{name} over {v[0]}", f"{name} > {v[0]}"),
            "<": lambda: (f"{name} below {v[0]}", f"{name} under {v[0]}", f"{name} < {v[0]}"),
            ">=": lambda: (f"{name} at least {v[0]}", f"{name} {v[0]} or more", f"{name} >= {v[0]}"),
            "<=": lambda: (f"{name} at most {v[0]}", f"{name} up to {v[0]}", f"{name} <= {v[0]}"),
            "BETWEEN": lambda: (f"{name} between {v[0]} and {v[1]}", f"{name} from {v[0]} to {v[1]}"),
            "NOT BETWEEN": lambda: (f"{name} outside {v[0]} to {v[1]}", f"{name} not between {v[0]} and {v[1]}"),
        }[op]())

    def unclear(self, spelled):
        """Whether a value occurs in several columns: "in Apple" could be the company or the product."""
        return any(clean(s).strip('"').lower() in self.grammar.schema.shared_values for s in spelled)

    def value_phrase(self, column, op, values):
        """A phrase from the settings that stands for the whole condition ('we bought'), or None."""
        phrases = self.grammar.schema.setting(column, "value_phrases", {}).get(values[0]) if op == "=" else None
        if not phrases:
            return None
        phrase = self.pick(*phrases)
        self.used[column].add(re.sub(r"^(that (are |were |have )?|with |we )", "", phrase))
        return phrase

    def leading_rows(self, q):
        """The filtered rows, for places where "today's trades" fits as well."""
        dated = next((f for f in q["filters"] if f[0] == self.grammar.plain_date and f[1] in ("=", "BETWEEN", ">=")), None)
        if not dated or self.pick(True, False):
            return self.brief_rows(q)
        _, op, values = dated
        first = read_moment(values[0])
        if first:
            start, back, unit = first
            when = {("=", 0): "today's", ("=", 1): "yesterday's"}.get((op, back)) if start == "day" else \
                None if back < 0 or start == "time" else f"last {start}'s" if op == "BETWEEN" else f"this {start}'s" if not back else None
        else:
            when = self.period(self.grammar.plain_date, *values) if op == "BETWEEN" else None
            when = None if when and (when.startswith("the ") or "last year" in when or "this year" in when) else when
        if not when:
            return self.brief_rows(q)
        self.used[self.grammar.plain_date].add(clean(when))
        return f"{when} {self.brief_rows({**q, 'filters': [f for f in q['filters'] if f is not dated]})}"

    def brief_rows(self, q):
        """The filtered rows, briefly: 'buy trades in France since 2024-01-01 with price above 100'."""
        before, after, details, excluded = [], [], [], ""
        filters = list(q["filters"])
        self.rng.shuffle(filters)
        for column, op, values in filters:
            if column in self.grammar.plain_dates and "NULL" not in op:
                past = read_moment(values[0]) if op == "<" else None
                if past and past[0] in ("day", "time") and past[1] > 0 and self.pick(True, False):
                    after.append(f"older than {self.span(column, past[1], past[2])}")
                else:
                    after.append(self.dates(column, op, values))
                continue
            comparatives = self.grammar.schema.setting(column, "comparatives")
            if comparatives and op in "<>" and self.pick(True, True, False):
                after.append(f"{comparatives[2 if op == '>' else 3]} {self.value(column, values[0])}")
                continue
            if self.years(column, op, values) and self.pick(True, True, False):
                after.append(self.years(column, op, values))
                continue
            spelled = None
            if op in ("=", "<>", "IN", "NOT IN") and column in self.grammar.schema.categories:
                spelled = [self.value(column, v) for v in values]
                if self.unclear(spelled):
                    spelled = None
            ways, own = [], self.value_phrase(column, op, values)
            if own:
                ways += [("after", own)] * 3
            if spelled:
                either = join(spelled, "or" if op != "IN" else self.pick("or", "or", "and"))
                negative = op in ("<>", "NOT IN")
                if negative and not excluded and self.pick(True, False):
                    excluded = f"{self.pick('excluding', 'except', 'except for', 'other than', 'not counting')} {join(spelled, self.pick('and', 'or'))}"
                    continue
                if self.grammar.schema.setting(column, "adjective"):
                    ways.append(("after", f"that are {'not ' if negative else ''}{either.replace(' and ', ' or ')}"))
                    if not negative and not any(" or " in b for b in before):
                        ways += [("before", either)] * 2 if " and " not in either or not any(" and " in b for b in before) else []
                ways += [("after", ("not " if negative else "") + p.replace("{value}", either))
                         for p in self.grammar.schema.setting(column, "phrases", [])] * 2
            place, text = self.pick(*(ways or [("details", None)]))
            if place == "before":
                before.append(text)
            elif place == "after":
                after.append(text)
            else:
                details.append(self.brief(column, op, values))
        after.sort(key=lambda text: (not text.startswith("that are"), text.startswith("that ")))  # "trades that are buy in France"
        # at most one "that are": "trades that are buy and that are futures"
        for i in range(1, len(after)):
            if after[i].startswith("that are"):
                after[i] = "and " + after[i]
        text = " ".join(before + [self.noun] + after)
        if details:
            if len(details) > 2:
                text += f" with {', '.join(details[:-1])}, and {details[-1]}"
            else:
                text += " with " + (", and " if any(" or " in d for d in details) else " and ").join(details)
        return text + (f"{',' if after or details else ''} {excluded}" if excluded else "")

    def among(self, q, word="for"):
        """' for buy trades', or nothing when there are no filters."""
        if q["filters"]:
            return f" {word} {self.brief_rows(q)}"
        return self.pick("", f" {word} all {self.noun}")

    def brief_tail(self, name=None, kind="number", direction=None, others="", limit=None):
        """ORDER BY and LIMIT, briefly: ', highest price first, max 10'."""
        text = ""
        if name:
            up = direction != "DESC"
            words = {"date": ("oldest first", "newest first"), "text": ("A to Z", "Z to A"), "keys": ("ascending", "")}.get(
                kind, ("low to high", "high to low"))[0 if up else 1]
            options = [f", sorted by {name} {words}", f", ordered by {name}, {words}"]
            if kind == "number" and name.split()[0] not in SUPERLATIVES:
                options.append(f", {'lowest' if up else 'highest'} {name} first")
            text = self.pick(*options) + others
        if limit:
            text += self.pick(f", max {limit}", f", only the first {limit}", f", limit {limit}") if limit != "1" else \
                self.pick(", only the first one", ", just one row")
        return text

    def brief_rows_tail(self, q):
        if not q["first"]:
            return self.brief_tail(limit=q["limit"])
        others = self.pick(" and then the other columns", ", then by the rest") if q["rest"] else ""
        return self.brief_tail(self.col(q["first"]), self.grammar.sort_kind[q["first"]], q["dir"], others, q["limit"])

    def comparative(self, column, direction):
        """'most expensive' or 'cheapest', or None."""
        found = self.grammar.schema.setting(column, "comparatives")
        return found[0 if direction == "DESC" else 1] if found else None

    def group_name(self, column):
        """A column to group by; the date in "trades per day" is a day."""
        return self.pick("day", self.col(column)) if column == self.grammar.plain_date else self.col(column)

    def core_detail(self, q):
        t, tail = self.brief_rows(q), self.brief_rows_tail(q)
        star = q["cols"] == "*"
        if q["distinct"]:
            if len(q["columns"]) == 1:
                one, many = self.names(q["columns"][0])
                if not q["filters"] and self.pick(True, True, False):
                    return self.pick((f"which {many} are there{tail}", "question"), (f"list of all {many}{tail}", "figure"),
                                     (f"different {many} we have{tail}", "list"), (f"which {many} do we have{tail}", "question"),
                                     (f"unique {many}{tail}", "list"), (f"all the different {many}{tail}", "rows"))
                if q["filters"] and self.pick(True, False):
                    return self.pick((f"which {many} have {t}{tail}", "question"), (f"{many} that have {t}{tail}", "list"),
                                     (f"{many} with {t}{tail}", "list"))
                return self.pick((f"unique {many} in {t}{tail}", "list"), (f"different {many} for {t}{tail}", "list"),
                                 (f"which different {many} are there in {t}{tail}", "question"))
            what = self.cols(q["columns"])
            return self.pick((f"unique combinations of {what} in {t}{tail}", "list"), (f"different combinations of {what} for {t}{tail}", "list"))
        if star:
            # the full tie-break order is implied by "top"
            if q["first"] and q["rest"] and q["limit"] and q["limit"] != "1" and not self.grammar.schema.row_name \
                    and self.grammar.sort_kind[q["first"]] == "number" and self.pick(True, True, False):
                if self.comparative(q["first"], q["dir"]) and self.pick(True, True, False):
                    return f"{q['limit']} {self.comparative(q['first'], q['dir'])} {t}", "list"
                return f"{'top' if q['dir'] == 'DESC' else 'bottom'} {q['limit']} {t} by {self.col(q['first'])}", "list"
            if q["first"] and q["first"] == self.grammar.plain_date and not q["rest"] and q["limit"]:
                when = self.pick("latest", "most recent", "last", "newest") if q["dir"] == "DESC" else self.pick("earliest", "first", "oldest")
                if q["limit"] == "1" and self.pick(True, True, False):
                    return f"{when} {self.one_row(q['filters'])}", "figure"
                if q["limit"] != "1" and self.pick(True, True, False):
                    return self.pick(f"{when} {q['limit']} {t}", f"{q['limit']} {when} {t}"), "list"
            if not q["first"] and q["limit"] and q["limit"] != "1" and self.pick(True, False):
                return f"any {q['limit']} {t}", "rows"
            if q["filters"]:
                return self.leading_rows(q) + tail, "rows"
            return self.pick(t, f"all {t}") + tail, "rows"
        what = self.cols(q["columns"])
        kind = "figure" if len(q["columns"]) == 1 else "figures"
        return self.pick((f"{what} of {t}{tail}", kind), (f"{what} for {t}{tail}", kind),
                         (f"{t}, just the {what}{tail}", "rows"), (f"{t} with only the {what} shown{tail}", "rows"))

    def core_totals(self, q):
        t, m = self.brief_rows(q), self.metrics(q)
        if q["metrics"] == [self.grammar.aliases["COUNT(*)"]]:
            return self.pick((f"how many {t}", "question"), (f"how many {t} are there", "question"), (f"number of {t}", "figure"),
                             (f"count of {t}", "figure"), (f"how many {t} do we have", "question"),
                             *[(f"how many {t} did we {do}", "question") for do, _ in self.grammar.schema.config.get("actions", [])])
        function, column = self.grammar.functions[q["metrics"][0]]
        if len(q["metrics"]) == 1 and function == "distinct" and self.pick(True, True, False):
            many = self.pick("", "different ") + self.names(column)[1]
            if not q["filters"]:
                return self.pick((f"how many {many} are there", "question"), (f"how many {many} do we have", "question"), (f"number of {many}", "figure"))
            return self.pick((f"how many {many} have {t}", "question"), (f"number of {many} with {t}", "figure"), (f"how many {many} are there in {t}", "question"))
        kind = "figure" if len(q["metrics"]) == 1 else "figures"
        if not q["filters"]:
            if len(q["metrics"]) == 1 and function in ("max", "min") and self.pick(True, False):
                return self.pick(f"{m} ever", f"all-time {m}"), kind
            return self.pick(f"overall {m}", f"{m} of all {t}", f"{m} for all {t}"), kind
        t = self.leading_rows(q)
        return self.pick(f"{m} of {t}", f"{m} for {t}", f"{m} across {t}"), kind

    def plain_grouped(self, q):
        """How people put the simplest groupings: 'which broker has the most trades', 'trades per country'."""
        (column,), (alias,) = q["keys"], q["metrics"]
        (one, many), m, top = self.names(column), self.metric(alias), q["sort"] and q["limit"]
        counting, most = alias == self.grammar.aliases["COUNT(*)"], q["dir"] == "DESC"
        ways, tail = [], ""
        if q["sort"]:
            tail = self.brief_tail(m, "number", q["dir"], limit=q["limit"])
        elif q["sort_keys"]:
            tail = self.brief_tail(one, "keys", limit=q["limit"])
        elif q["limit"]:
            tail = self.brief_tail(limit=q["limit"])
        if q["having"]:
            if self.grammar.aliases[q["having"]] != alias:
                return None
            if counting:
                rows = self.brief_rows(q)
                if (q["having_op"], q["having_n"]) == (">", "1") and not q["filters"]:
                    ways = [(f"which {many} appear more than once{tail}", "question"), (f"{many} that occur more than once{tail}", "list")]
                return self.pick(*ways, (f"which {many} have {self.bound(q)} {rows}{tail}", "question"), (f"{many} with {self.bound(q)} {rows}{tail}", "list"),
                                 (f"{many} that have {self.bound(q)} {rows}{tail}", "list"))
            among = self.among(q)
            return self.pick((f"{many} with {a(m)} {self.bound(q)}{among}{tail}", "list"), (f"which {many} have {a(m)} {self.bound(q)}{among}{tail}", "question"))
        values = next((f for f in q["filters"] if f[0] == column), None)
        if values and values[1] == "IN" and len(values[2]) == 2 and not tail:
            others = {**q, "filters": [f for f in q["filters"] if f[0] != column]}
            first, second = self.rng.sample([self.value(column, v) for v in values[2]], 2)
            if self.unclear([first, second]):
                first = f"{one} {first}"
            among = self.among(others) if others["filters"] else ""
            return self.pick((f"compare {first} and {second} by {m}{among}", "asked"), (f"{m} of {first} vs {second}{among}", "figure"),
                             (f"{first} vs {second} by {m}{among}", "figure"), (f"compare the {m} of {first} and {second}{among}", "asked"))
        if counting and top:
            rows, person = self.brief_rows(q), self.grammar.schema.setting(column, "person")
            many_or_few = self.pick("most", "highest number of") if most else self.pick("fewest", "lowest number of")
            common = self.pick("most common", "most frequent", "most popular") if most else self.pick("least common", "least frequent", "least popular")
            among = self.among(q, "among") if q["filters"] else ""
            if q["limit"] == "1":
                ways = [(f"which {one} has the {many_or_few} {rows}", "question"), (f"{one} with the {many_or_few} {rows}", "figure"), (f"{common} {one}{among}", "figure"),
                        *[(f"which {one} {did} the {many_or_few} {rows}", "question") for _, did in self.grammar.schema.config.get("actions", []) if person],
                        *([(f"who has the {many_or_few} {rows}", "question")] if person else [])]
            else:
                ways = [(f"{q['limit']} {many} with the {many_or_few} {rows}", "list"), (f"{q['limit']} {common} {many}{among}", "list"),
                        (f"which {q['limit']} {many} have the {many_or_few} {rows}", "question")]
            return self.pick(*ways)
        if q["limit"] == "1" and top and self.grammar.schema.setting(column, "person") and m.split()[0] not in SUPERLATIVES:
            return f"who has the {'highest' if most else 'lowest'} {m}{self.among(q)}", "question"
        if counting:
            rows, key = self.brief_rows(q), self.group_name(column)
            return self.pick((f"how many {rows} per {key}{tail}", "question"), (f"how many {rows} are there for each {key}{tail}", "question"),
                             (f"how many {rows} does each {one} have{tail}", "question"),
                             *([(f"{rows} per {key}, just the count{tail}", "list"), (f"{rows} per {key}{tail}", "list")] if not q["filters"] else []))
        if column == self.grammar.plain_date and q["sort_keys"] and not q["sort"] and not q["limit"]:
            return self.pick(f"daily {m}{self.among(q)}", f"{m} day by day{self.among(q)}"), "figure"
        return None

    def core_grouped(self, q):
        if len(q["keys"]) == len(q["metrics"]) == 1 and self.pick(True, True, False):
            plain = self.plain_grouped(q)
            if plain:
                return plain
        m, keys = self.metrics(q), self.cols(q["keys"]) if len(q["keys"]) > 1 else self.group_name(q["keys"][0])
        having = ""
        if q["having"]:
            having = f", only where {self.metric(self.grammar.aliases[q['having']])} is {self.bound(q)}"
        if q["sort"] and q["limit"] and len(q["keys"]) == 1 and len(q["metrics"]) == 1:
            one, many = self.names(q["keys"][0])
            most = "highest" if q["dir"] == "DESC" else "lowest"
            clear = m.split()[0] not in SUPERLATIVES
            if q["limit"] == "1":
                if clear:
                    return self.pick((f"which {one} has the {most} {m}{self.among(q)}{having}", "question"),
                                     (f"{one} with the {most} {m}{self.among(q)}{having}", "figure"))
            else:
                side = "top" if q["dir"] == "DESC" else "bottom"
                return self.pick(*[(f"{side} {q['limit']} {many} by {m}{self.among(q)}{having}", "list")] * 2 + (
                    [(f"{q['limit']} {many} with the {most} {m}{self.among(q)}{having}", "list"),
                     (f"which {q['limit']} {many} have the {most} {m}{self.among(q)}{having}", "question")] if clear else []))
        if q["sort"]:
            tail = self.brief_tail(self.metric(q["sort"]), "number", q["dir"], limit=q["limit"])
        elif q["sort_keys"]:
            tail = self.brief_tail(keys, "keys", limit=q["limit"])
        else:
            tail = self.brief_tail(limit=q["limit"])
        kind = "figure" if len(q["metrics"]) == 1 else "figures"
        return self.pick(f"{m} by {keys}{self.among(q)}", f"{m} per {keys}{self.among(q)}",
                         f"{m} for each {keys}{self.among(q, 'in')}") + having + tail, kind

    def core_compared_rows(self, q):
        t, x = self.brief_rows(q), self.measure(q["value"])
        scope = "compared to the whole table" if q["filters"] and not q["where2"] else "among them" if q["filters"] else "overall"
        level = {"= (SELECT MAX": "highest", "= (SELECT MIN": "lowest", "> (SELECT AVG": "above average", "< (SELECT AVG": "below average"}[q["compared"]]
        test = f"{x} is {level}" if "AVG" in q["compared"] else f"{x} is the {level}"
        columns = "" if q["cols"] == "*" else f", just the {self.cols(q['columns'])}"
        own = self.comparative(q["value"], "DESC" if "MAX" in q["compared"] else "ASC") if "AVG" not in q["compared"] else None
        if own and (q["where2"] or not q["filters"]) and self.pick(True, True, False):
            return self.pick((f"{own} {self.one_row(q['filters'])}{columns}{self.brief_rows_tail(q)}", "figure"), (f"{own} {t}{columns}{self.brief_rows_tail(q)}", "list"))
        return self.pick(f"{t} where the {test} {scope}", f"{t}, only the ones whose {test} {scope}") + columns + self.brief_rows_tail(q), "rows"

    def core_selected_groups(self, q):
        m, (key, keys) = self.metrics(q), self.names(q["key"])
        test = f"{self.metric(self.grammar.aliases[q['having']])} is {self.bound(q)}"
        return self.pick(f"overall {m} of all {self.noun} from {keys} whose {test}", f"overall {m}, counting only {keys} whose {test}"), \
            "figure" if len(q["metrics"]) == 1 else "figures"

    def core_above_average_groups(self, q):
        m, (key, keys) = self.metric(q["alias"]), self.names(q["key"])
        side = "above" if q["compared"] == ">" else "below"
        tail = self.brief_tail(m, "number", q["dir"], limit=q["limit"])
        return self.pick((f"{keys} whose {m} is {side} the average {key}{self.among(q)}{tail}", "list"),
                         (f"which {keys} have {side}-average {m}{self.among(q)}{tail}", "question"))

    def core_buy_sell_split(self, q):
        key, x = self.col(q["key"]), self.measure(q["value"])
        sort = {"bought": f"{x} bought", "sold": f"{x} sold", "net": f"net {x}"}[q["sort"]]
        return self.pick(f"{x} bought, sold and net by {key}{self.among(q)}", f"buys vs sells in {x} per {key} with the net{self.among(q)}") + \
            self.brief_tail(sort, "number", q["dir"], limit=q["limit"]), "figures"

    def core_top_n_per_group(self, q):
        m, n = self.metric(q["alias"]), q["n"]
        (key, _), (item, items) = self.names(q["key"]), self.names(q["item"])
        side, most = ("top", "highest") if q["dir"] == "DESC" else ("bottom", "lowest")
        if n == "1":
            if m.split()[0] in SUPERLATIVES:
                return f"{side} {item} by {m} in each {key}{self.among(q)}", "figure"
            return self.pick((f"{item} with the {most} {m} in each {key}{self.among(q)}", "figure"),
                             (f"which {item} has the {most} {m} in each {key}{self.among(q)}", "question"))
        return self.pick(f"{side} {n} {items} by {m} in each {key}{self.among(q)}", f"{side} {n} {items} per {key} by {m}{self.among(q)}"), "list"

    def core_running_total(self, q):
        m, day = self.metric(q["alias"]), "date" if self.grammar.plain_date else self.col(q["day"])
        if q["lag"]:
            extra = self.pick(f"change from the previous {day}", f"difference with the {day} before")
        elif q["preceding"]:
            extra = f"{q['window']}-day moving average"
        else:
            extra = self.pick("running total", "cumulative total")
        return self.pick(f"{m} per {day} with the {extra}{self.among(q)}", f"{m} by {day} and its {extra}{self.among(q)}"), "figure"

    def core_above_average(self, q):
        key, x, unit = self.col(q["key"]), self.measure(q["value"]), self.measure(q["unit"])
        than = "above" if q["factor"] == "1" else f"over {q['factor']} times"
        rows = self.brief_rows(q)
        return self.pick(f"count and total {unit} per {key} of {rows}, only those whose {x} is {than} the {key} average",
                         f"number and total {unit} by {key} of {rows}, if their {x} is {than} their {key}'s average") + \
            self.brief_tail("count", "number", q["dir"], limit=q["limit"]), "figures"

    def core_share_of_total(self, q):
        m, (key, keys) = self.metric(q["alias"]), self.names(q["key"])
        return self.pick(f"{m} by {key} with percent of total{self.among(q)}", f"{m} and share in percent of each {key}{self.among(q)}") + \
            self.brief_tail("percentage", "number", q["dir"], limit=q["limit"]), "figure"

    def core_compare_periods(self, q):
        m, (key, keys) = self.metric(q["alias"]), self.names(q["key"])
        by = "" if self.grammar.plain_date else f" by {self.col(q['day'])}"
        start, middle, end = (self.day(q["day"], q[part]) for part in ("start", "middle", "end"))
        return self.pick(f"change in {m} per {key} between {start} to {middle} and {middle} to {end}{by}{self.among(q)}",
                         f"{m} by {key}, {start} to {middle} vs {middle} to {end}{by}{self.among(q)}") + \
            self.brief_tail("change", "number", q["dir"]), "figure"


    # ---- questions people often ask; worded from one core, in every style ----

    def framed(self, name, q):
        """A core text put in the sentences of the longer styles."""
        style = STYLES_IN_ORDER[self.style]
        if style == "steps":
            return getattr(self, "steps_" + name)(q)
        for _ in range(20):  # a report has no questions; "when was ...?" only works as a direct question
            text, kind = getattr(self, "core_" + name)(q)
            if name == "exists" and style == "report":
                return self.pick(f"Check: any {self.brief_rows(q)}, yes or no.", f"Needed: whether there are any {self.brief_rows(q)}, yes or no.")
            if kind not in {"question": ("indirect",), "report": ("question", "asked", "indirect")}.get(style, ("asked",)):
                break
        if kind in ("question", "asked", "indirect"):
            return {"instruction": self.pick("Find out", "Determine", "Work out", "Check") + f" {text}.",
                    "question": f"{text}{'.' if text.startswith('compare ') else '?'}",
                    "conversational": self.pick(f"{self.ask()} tell me {text}?", f"{self.ask()} check {text}?",
                                                f"I'd like to know {text}.", f"Do you know {text}?"),
                    "report": f"Needed: {text}.",
                    "explanation": self.pick("I'm trying to find out", "For a review, I need to know", "I've been asked", "I'm curious")
                                   + f" {text}."}[style]
        be = "is" if kind == "figure" else "are"
        the = text if re.match(r"(all|any|a|an|\w+ random(ly)?) ", text) else f"the {text}"
        if kind in ("rows", "list"):  # these are looked at, not worked out
            return {"instruction": self.pick("Find", "Return", "List", "Report", "Show") + f" {the}.",
                    "question": self.pick(f"What are {the}?", f"Can you find {the}?", f"Can I see {the}?") if kind == "list" else
                                self.pick(f"Can you find {the}?", f"Can I see {the}?", f"Could I see {the}?"),
                    "conversational": self.pick(f"{self.ask()} show me {the}?", f"{self.ask()} pull up {the}?", f"{self.need()} {the}."),
                    "report": self.pick(f"{text}.", f"Needed: {text}.", f"Overview: {text}."),
                    "explanation": self.pick("I'm going through the data and need", "For a review, I need", "I'm preparing a report and want to see") + f" {the}."}[style]
        return {"instruction": self.pick("Find", "Return", "Work out", "Determine", "Report", "Show") + f" the {text}.",
                "question": self.pick(f"What {be} the {text}?", f"What {be} the {text}?", f"Can you find the {text}?"),
                "conversational": self.pick(f"{self.ask()} tell me the {text}?", f"{self.ask()} look up the {text}?",
                                            f"I'd like to know the {text}.", f"{self.need()} the {text}."),
                "report": self.pick(f"{text}.", f"Needed: {text}.", f"Overview: {text}."),
                "explanation": self.pick("I'm trying to find out", "For a review, I need to know", "I'm putting together some figures and need",
                                         "To answer a question, I have to know") + f" the {text}."}[style]

    def one_row(self, filters):
        """The filtered rows in the singular: 'buy trade in France that is ...'."""
        many = self.noun
        self.noun = next(one for one, others in self.grammar.rows if others == many)
        text = self.brief_rows({"filters": filters})
        self.noun = many
        for plural_form, form in (("are", "is"), ("were", "was"), ("have", "has")):
            text = re.sub(rf"\bthat {plural_form}\b", f"that {form}", text)
        return text

    def kind_of_rows(self, condition):
        return self.brief_rows({"filters": [condition]})

    def being(self, condition):
        """A condition as a verb phrase: 'are buy', 'have a price above 5'."""
        column, op, values = condition
        own = self.value_phrase(column, op, values)
        if own:
            for start, verb in (("that ", ""), ("with ", "have "), ("without ", "have no "), ("marked", "are marked"), ("flagged", "are flagged"),
                                ("not marked", "are not marked"), ("not flagged", "are not flagged")):
                if own.startswith(start) and self.pick(True, True, False):
                    if start == "without ":
                        self.used[column].add("no " + own[len(start):])
                    return verb + own[len(start):]
        if self.grammar.sort_kind[column] == "date" and "NULL" not in op:
            if column in self.grammar.plain_dates:
                return f"are {self.dates(column, op, values)}"
        elif op in ("=", "<>", "IN") and self.grammar.schema.setting(column, "adjective"):
            spelled = [self.value(column, v) for v in values]
            if not self.unclear(spelled):
                return f"are {'not ' if op == '<>' else ''}{join(spelled, 'or')}"
        return f"have {self.phrase(column, op, values)}"

    def ordinal(self, q):
        position = int(q["offset"]) + 1
        digits = f"{position}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(position, 'th')}"
        text = self.pick(digits, ORDINALS[position]) if position in ORDINALS else digits
        self.used["rank"].add(text)
        return self.mark(text, "number", "rank", str(position))

    def unit(self, q):
        """('month', ' of ship date') for totals by period; the date is only named if it could be another."""
        day = "" if self.grammar.plain_date else f" of {self.col(q['day'])}"
        if q["period_unit"] == "weekday":
            if "weekday" not in self.words:
                self.words["weekday"] = self.pick("weekday", "day of the week")
            return self.words["weekday"], day
        if q["period_unit"] == "hour":
            return "hour of the day", day
        return q["period_unit"], day

    @staticmethod
    def units(unit):
        return re.sub(r"^\w+", lambda m: m[0] + "s", unit)

    def core_by_period(self, q):
        m, (unit, of) = self.metrics(q), self.unit(q)
        kind = "figure" if len(q["metrics"]) == 1 else "figures"
        by = f" and {self.col(q['key'])}" if q["key"] else ""
        if not q["sort"]:
            weekday = q["period_unit"] in ("weekday", "hour")
            tail = "" if weekday else self.pick("", "", ", oldest first", ", in order of time")
            options = [f"{m} by {unit}{of}{by}", f"{m} per {unit}{of}{by}", f"{m} for each {unit}{of}{by}"]
            if q["metrics"] == [self.grammar.aliases["COUNT(*)"]]:
                rows = self.brief_rows(q)
                if self.pick(True, False):
                    return self.pick(f"how many {rows} per {unit}{of}{by}{tail}", f"how many {rows} are there for each {unit}{of}{by}{tail}"), "question"
            if len(q["metrics"]) == 1 and not of and not by and not weekday:
                options += [f"{unit}ly {m}", f"{m} {unit} by {unit}"]
            return self.pick(*options) + self.among(q) + tail, kind
        most = "highest" if q["dir"] == "DESC" else "lowest"
        if len(q["metrics"]) == 1 and q["limit"] and m.split()[0] not in SUPERLATIVES:
            if q["limit"] == "1":
                return self.pick((f"which {unit}{of} had the {most} {m}{self.among(q)}", "question"),
                                 (f"{unit}{of} with the {most} {m}{self.among(q)}", "figure"))
            return self.pick((f"{q['limit']} {self.units(unit)}{of} with the {most} {m}{self.among(q)}", "list"),
                             (f"{'top' if q['dir'] == 'DESC' else 'bottom'} {q['limit']} {self.units(unit)}{of} by {m}{self.among(q)}", "list"))
        return self.pick(f"{m} by {unit}{of}", f"{m} per {unit}{of}") + self.among(q) + \
            self.brief_tail(self.metric(q["sort"]), "number", q["dir"], limit=q["limit"]), kind

    def steps_by_period(self, q):
        m, (unit, of) = self.metrics(q), self.unit(q)
        by = f" and {self.col(q['key'])}" if q["key"] else ""
        text = f"{self.start(self.trades(q))} " + self.pick(f"Group them by {unit}{of}{by}.", f"Make one group per {unit}{of}{by}.") + \
            self.pick(f" Work out the {m} of each group.", f" Then calculate the {m} for every group.")
        if q["sort"]:
            return text + " " + self.tail(self.metric(q["sort"]), "number", q["dir"], None, q["limit"])
        if q["period_unit"] in ("weekday", "hour"):
            return text + f" List the groups in the order of the {'week' if q['period_unit'] == 'weekday' else 'day'}."
        return text + self.pick(" List the groups from oldest to newest.", " Put them in order of time.")

    def core_percentage(self, q):
        rows, test = self.brief_rows(q) if q["filters"] else self.noun, self.being(q["part"])
        if q["unit"]:
            x = self.measure(q["unit"])
            return self.pick((f"percentage of the total {x} of {rows} that comes from those that {test}", "figure"),
                             (f"share in percent of the total {x} of {rows} that comes from the ones that {test}", "figure"),
                             (f"what percentage of the total {x} of {rows} comes from those that {test}", "question"))
        return self.pick((f"percentage of {rows} that {test}", "figure"), (f"share of {rows} that {test}, in percent", "figure"),
                         (f"what percentage of {rows} {test}", "question"), (f"what percent of {rows} {test}", "question"))

    def steps_percentage(self, q):
        x = f"add up the {self.measure(q['unit'])} of" if q["unit"] else "count"
        return f"{self.start(self.trades(q))} " + self.pick(
            f"Then {x} the ones that {self.being(q['part'])}, and show that as a percentage of all of them.",
            f"Next, {x} those that {self.being(q['part'])}. Give the result as a percentage of the whole selection.")

    def having_rows(self, q):
        """'have more than 5 buy trades', or None if the threshold is not on the number of rows."""
        if q["having"] == "COUNT(*)":
            return f"{self.bound(q)} {self.brief_rows(q)}"
        return None

    def core_count_groups(self, q):
        (key, keys), rows = self.names(q["key"]), self.having_rows(q)
        if rows:
            return self.pick((f"how many {keys} have {rows}", "question"), (f"number of {keys} with {rows}", "figure"))
        test = f"{self.metric(self.grammar.aliases[q['having']])} is {self.bound(q)}"
        return self.pick((f"how many {keys} there are whose {test}{self.among(q)}", "indirect"),
                         (f"number of {keys} whose {test}{self.among(q)}", "figure"),
                         (f"count of {keys} whose {test}{self.among(q)}", "figure"))

    def steps_count_groups(self, q):
        test = f"{self.metric(self.grammar.aliases[q['having']])} is {self.bound(q)}"
        return f"{self.start(self.trades(q))} Group them by {self.col(q['key'])}. " + self.pick(
            f"Keep the groups whose {test}, and count how many are left.", f"Then count the groups whose {test}.")

    def only(self, q):
        """The kind of rows that the groups have nothing else than, or None."""
        column, op, values = q["part"]
        return self.kind_of_rows((column, "=", values)) if op == "<>" else None

    def core_groups_without(self, q):
        only = self.only(q)
        if only:
            (_, keys), among = self.names(q["key"]), self.scope(q)
            deals = [f"which {keys} only {do} {only}{among}" for do, _ in self.grammar.schema.config.get("actions", [])]
            return self.pick((f"which {keys} only have {only}{among}", "question"), (f"{keys} with only {only}{among}", "list"),
                             (f"{keys} that have nothing but {only}{among}", "list"), (f"which {keys} have {only} and no others{among}", "question"),
                             (f"{keys} that exclusively have {only}{among}", "list"), *[(d, "question") for d in deals])
        (_, keys), rows, among = self.names(q["key"]), self.kind_of_rows(q["part"]), self.scope(q)
        return self.pick((f"which {keys} have no {rows}{among}", "question"), (f"{keys} without any {rows}{among}", "list"),
                         (f"{keys} that have no {rows}{among}", "list"), (f"which {keys} don't have any {rows}{among}", "question"),
                         (f"which {keys} never had any {rows}{among}", "question"))

    def steps_groups_without(self, q):
        only = self.only(q)
        if only:
            return f"{self.start(self.trades(q))} Group them by {self.col(q['key'])}. " + self.pick(
                f"Keep only the groups that have nothing but {only}.", f"List the groups in which there are only {only}.")
        return f"{self.start(self.trades(q))} Group them by {self.col(q['key'])}. " + self.pick(
            f"Drop every group that has {self.kind_of_rows(q['part'])}, and list what is left.",
            f"List only the groups without any {self.kind_of_rows(q['part'])}.")

    def core_groups_with_both(self, q):
        (_, keys), among = self.names(q["key"]), self.scope(q)
        both = self.two_kinds(q)
        return self.pick((f"which {keys} have both {both}{among}", "question"), (f"{keys} with both {both}{among}", "list"),
                         (f"{keys} that have both {both}{among}", "list"))

    def steps_groups_with_both(self, q):
        return f"{self.start(self.trades(q))} Group them by {self.col(q['key'])}. " + \
            self.pick(f"List the groups that have both {self.two_kinds(q)}.", f"Keep only groups with both {self.two_kinds(q)}.")

    def two_kinds(self, q):
        parts = [self.kind_of_rows(q[p]) for p in ("part", "part2")]
        self.rng.shuffle(parts)
        return " and ".join(parts)

    def scope(self, q):
        return self.pick(f", looking only at {self.brief_rows(q)}", f", counting only {self.brief_rows(q)}") if q["filters"] else ""

    def core_first_last(self, q):
        which = {"MIN": ("first", "earliest"), "MAX": ("last", "latest", "most recent"), "both": ("first and last",)}[q["which"]]
        w, row = self.pick(*which), self.one_row(q["filters"])
        if not self.grammar.plain_date:
            w = {"first": "earliest", "last": "latest", "first and last": "earliest and latest"}.get(w, w)
            return f"{w} {self.col(q['day'])} of {self.brief_rows(q) if q['filters'] else 'all ' + self.noun}", \
                "figures" if q["which"] == "both" else "figure"
        kind = "figures" if q["which"] == "both" else "figure"
        options = [(f"{'dates' if q['which'] == 'both' else 'date'} of the {w} {row}", kind)]
        if q["which"] != "both":
            options += [(f"when was the {w} {row}", "asked"), (f"when the {w} {row} was", "indirect"),
                        *[(f"when did we {do} the {w} {row}", "asked") for do, _ in self.grammar.schema.config.get("actions", [])]]
        return self.pick(*options)

    def steps_first_last(self, q):
        w = {"MIN": "earliest", "MAX": "latest", "both": "earliest and the latest"}[q["which"]]
        return f"{self.start(self.trades(q))} " + self.pick(f"Then take the {w} {self.col(q['day'])}.",
                                                            f"Look for the {w} {self.col(q['day'])} among them.")

    def core_top_rows(self, q):
        x, most, n = self.col(q["value"]), "highest" if q["dir"] == "DESC" else "lowest", q["limit"]
        own = self.comparative(q["value"], q["dir"])
        if own and self.pick(True, True, False):
            if n == "1":
                return self.pick((f"which {self.one_row(q['filters'])} is the {own}", "question"), (f"name of the {own} {self.one_row(q['filters'])}", "figure"))
            return self.pick((f"{n} {own} {self.brief_rows(q)}", "list"), (f"which {n} {self.brief_rows(q)} are the {own}", "question"))
        if n == "1":
            row = self.one_row(q["filters"])
            return self.pick((f"which {row} has the {most} {x}", "question"), (f"{row}{',' if q['filters'] else ''} with the {most} {x}", "figure"),
                             (f"name of the {row} that has the {most} {x}", "figure"))
        rows, side = self.brief_rows(q), "top" if q["dir"] == "DESC" else "bottom"
        return self.pick((f"{side} {n} {rows} by {x}", "list"), (f"{n} {rows}{',' if q['filters'] else ''} with the {most} {x}", "list"),
                         (f"which {n} {rows} have the {most} {x}", "question"))

    def steps_top_rows(self, q):
        order, n = "highest to lowest" if q["dir"] == "DESC" else "lowest to highest", q["limit"]
        return f"{self.start(self.trades(q))} Sort them by {self.col(q['value'])} from {order}. " + (
            self.pick("Name the first one.", "Give the name of the one on top.") if n == "1" else
            self.pick(f"Name the first {n}, with their {self.col(q['value'])}.", f"List the names of the first {n}."))

    def named(self, q):
        """The row a lookup is about: 'Avatar' or 'the movie Avatar'."""
        column = self.grammar.schema.row_name
        name, one = self.value(column, q["name"]), next(o for o, many in self.grammar.rows if many == self.noun)
        clear = q["name"].lower() not in self.grammar.schema.known_values and re.search(r"[^\W\d]{3}", q["name"])
        return self.pick(name, name, f"the {one} {name}") if clear else f"the {one} named {name}"

    def core_lookup(self, q):
        row = self.named(q)
        if q["cols"] == "*":
            return self.pick((f"full details of {row}", "figures"), (f"complete record of {row}", "figure"), (f"details we have on {row}", "figures"))
        what, kind = self.cols(q["columns"]), "figure" if len(q["columns"]) == 1 else "figures"
        return self.pick((f"{what} of {row}", kind), (f"{what} of {row}", kind), (f"{what} for {row}", kind))

    def steps_lookup(self, q):
        what = "everything in its record" if q["cols"] == "*" else f"the {self.cols(q['columns'])}"
        return self.pick(f"Look up {self.named(q)}. Then show {what}.", f"Find {self.named(q)} and give me {what}.")

    def core_nth_group(self, q):
        m, (key, _), nth = self.metric(q["alias"]), self.names(q["key"]), self.ordinal(q)
        most = "highest" if q["dir"] == "DESC" else "lowest"
        if m.split()[0] in SUPERLATIVES:
            return f"{key} that comes {nth} when ranked by {m} from {'high to low' if q['dir'] == 'DESC' else 'low to high'}{self.among(q)}", "figure"
        return self.pick((f"{key} with the {nth} {most} {m}{self.among(q)}", "figure"),
                         (f"which {key} has the {nth} {most} {m}{self.among(q)}", "question"),
                         (f"which {key} ranks {nth} by {m}{'' if q['dir'] == 'DESC' else ', lowest first' + (',' if q['filters'] else '')}{self.among(q)}", "question"))

    def steps_nth_group(self, q):
        order = "highest to lowest" if q["dir"] == "DESC" else "lowest to highest"
        return f"{self.start(self.trades(q))} Work out the {self.metric(q['alias'])} for each {self.col(q['key'])}. " + \
            self.pick(f"Rank them from {order} and take the {self.ordinal(q)} one.", f"From {order}, show only the {self.ordinal(q)} in line.")

    def core_nth_row(self, q):
        x, most = self.col(q["value"]), "highest" if q["dir"] == "DESC" else "lowest"
        nth = self.ordinal(q)
        own = self.comparative(q["value"], q["dir"])
        if own and self.pick(True, False):
            return f"{nth} {own} {self.one_row(q['filters'])}", "figure"
        if self.pick(True, False):
            return f"{self.one_row(q['filters'])}{',' if q['filters'] else ''} with the {nth} {most} {x}", "figure"
        return f"{nth} {self.one_row(q['filters'])} when sorted by {x} from {'high to low' if q['dir'] == 'DESC' else 'low to high'}", "figure"

    def steps_nth_row(self, q):
        order = "highest to lowest" if q["dir"] == "DESC" else "lowest to highest"
        return f"{self.start(self.trades(q))} Sort them by {self.col(q['value'])} from {order}. " + \
            self.pick(f"Show only the {self.ordinal(q)} one.", f"Take just the {self.ordinal(q)} in line.")

    def core_exists(self, q):
        rows = self.brief_rows(q)
        return self.pick((f"are there any {rows}", "asked"), (f"are there {rows}", "asked"), (f"do we have any {rows}", "asked"), (f"is there any {self.one_row(q['filters'])}", "asked"),
                         *[(f"did we {do} any {rows}", "asked") for do, _ in self.grammar.schema.config.get("actions", [])],
                         *[(f"whether there are any {rows}", "indirect"), (f"if there are any {rows}", "indirect")] * 2)

    def steps_exists(self, q):
        return f"{self.start(self.trades(q))} " + self.pick("Tell me yes or no: is there at least one?", "Then answer yes if there are any, and no otherwise.",
                                                             "Say yes if anything is left, otherwise no.")

    def middle(self, q):
        """What the median is taken of."""
        x = self.col(q["value"])
        return self.pick(f"median {x}", f"median {x}", f"median of the {x}", f"middle {x} (median)")

    def core_median(self, q):
        x, among = self.middle(q), self.among(q)
        return self.pick((f"{x}{among}", "figure"), (f"{x}{among}", "figure"), (f"what the {x} is{among}", "indirect"),
                         (f"typical {self.col(q['value'])}, as the median,{among or ' for all ' + self.noun}", "figure"))

    def steps_median(self, q):
        x = self.col(q["value"])
        return f"{self.start(self.trades(q))} " + self.pick(f"Take the median of the {x}.", f"Line them up by {x} and take the middle value (the median).",
                                                            f"Work out the median {x}.")

    def core_median_groups(self, q):
        x, (key, keys), among = self.middle(q), self.names(q["key"]), self.among(q)
        tail = self.brief_tail(f"median {self.col(q['value'])}", "number", q["dir"], limit=q["limit"])
        return self.pick((f"{x} {self.pick('by', 'per', 'for each', 'of every')} {key}{among}{tail}", "figures"),
                         (f"{x} by {key}{among}{tail}", "figures"), (f"{keys} with their {x}{among}{tail}", "list"))

    def steps_median_groups(self, q):
        x, key = self.col(q["value"]), self.col(q["key"])
        return f"{self.start(self.trades(q))} Group them by {key} and take the median {x} of each group. " + \
            self.tail(f"median {x}", "number", q["dir"], key, q["limit"])

    def core_rows_per_group(self, q):
        (key, _), n, down, kind = self.names(q["key"]), q["n"], q["dir"] == "DESC", self.grammar.sort_kind[q["value"]]
        x, each = self.col(q["value"]), self.pick("for each", "for each", "per", "for every", "of each")
        one, plain = n == "1", kind == "date" and q["value"] == self.grammar.plain_date
        rows = self.one_row(q["filters"]) if one else self.brief_rows(q)
        many = "" if one else n + " "
        options = []
        if plain:
            for word in ("latest", "most recent", "last") if down else ("first", "earliest", "oldest"):
                options.append((f"{word if one or word != 'last' else 'last'} {many}{rows}", 2))
        elif kind == "date":
            options.append((f"{many}{rows}{',' if q['filters'] else ''} with the {'latest' if down else 'earliest'} {x}", 2))
        else:
            own = self.comparative(q["value"], q["dir"])
            if own:
                options.append((f"{many}{own} {rows}", 3))
            options.append((f"{many}{rows}{',' if q['filters'] else ''} with the {self.pick('highest', 'largest') if down else self.pick('lowest', 'smallest')} {x}", 2))
            if not one:
                options.append((f"{'top' if down else 'bottom'} {many}{rows} by {x}", 2))
        text = self.rng.choices([o for o, _ in options], [w for _, w in options])[0]
        kind = "figure" if one else "list"
        return self.pick((f"{text}, {each} {key}" if q["filters"] or " by " in text or " with " in text else f"{text} {each} {key}", kind), (f"{text}, one per {key}" if one else f"{text}, {each} {key}", kind))

    def steps_rows_per_group(self, q):
        x, down, n = self.col(q["value"]), q["dir"] == "DESC", q["n"]
        order = ("newest to oldest" if down else "oldest to newest") if self.grammar.sort_kind[q["value"]] == "date" else "highest to lowest" if down else "lowest to highest"
        return f"{self.start(self.trades(q))} Within each {self.col(q['key'])}, sort them by {x} from {order}. " + (
            self.pick("Keep the first one of each.", "Show only the one on top.") if n == "1" else self.pick(f"Keep the first {n} of each.", f"Show only {n} of each."))

    def spread(self, q):
        """'below 100, 100 to 500, and 500 or more'"""
        cuts = [self.number(q["value"], c) for c in q["cuts"]]
        parts = [self.pick("under", "below", "less than") + f" {cuts[0]}"] + [f"{a} to {b}" for a, b in zip(cuts, cuts[1:])] + \
            [self.pick(f"{cuts[-1]} or more", f"{cuts[-1]} and up", f"{cuts[-1]}+")]
        return self.pick(", ".join(parts), ", ".join(parts[:-1]) + (" and " if len(parts) == 2 else ", and ") + parts[-1])

    def core_value_ranges(self, q):
        m, x, among, spread = self.metric(q["alias"]), self.col(q["value"]), self.among(q), self.spread(q)
        options = [(f"{m} by {x} range{among}: {spread}", "figures"), (f"{m} per {x} bracket ({spread}){among}", "figures"),
                   (f"{m}{among}, split by {x} into {spread}", "figures")]
        if q["metric"] == "COUNT(*)":
            options += [(f"how many {self.brief_rows(q)} have a {x} of {spread}, each counted separately", "question"),
                        (f"distribution of {self.brief_rows(q)} over {x} ranges {spread}", "figure")]
        return self.pick(*options)

    def steps_value_ranges(self, q):
        x = self.col(q["value"])
        return f"{self.start(self.trades(q))} " + self.pick(f"Sort them into {x} buckets: {self.spread(q)}.", f"Split them by {x}: {self.spread(q)}.") + \
            f" Give the {self.metric(q['alias'])} of each " + self.pick("bucket.", "range.", "part.")

    def core_running_groups(self, q):
        (unit, of), m, (key, keys), among = self.unit(q), self.metric(q["alias"]), self.names(q["key"]), self.among(q)
        return self.pick((f"{self.pick('running total', 'cumulative total')} of the {m} by {unit}{of} for each {key}{among}", "figure"),
                         (f"{m} per {unit}{of} and {key} with a running total within each {key}{among}", "figures"),
                         (f"how the {m} adds up {unit} by {unit}{' by ' + of[4:] if of else ''} for each {key}{among}", "indirect"),
                         (f"cumulative {m} by {unit}{of}, separately per {key}{among}", "figures"))

    def steps_running_groups(self, q):
        (unit, of), m, key = self.unit(q), self.metric(q["alias"]), self.col(q["key"])
        return f"{self.start(self.trades(q))} Get the {m} for each {key} and {unit}{of}. " + \
            self.pick(f"Then add a running total that starts over for every {key}.", f"Next to it, show the running total within the {key}.")

    def two_times(self, q):
        """('this month', 'last month', '') or ('March 2024', 'April 2024', ' by ship date')."""
        names, column = [], q["part"][0]
        for part in ("part", "part2"):
            _, op, values = q[part]
            own = self.period(column, *values) if op == "BETWEEN" and not read_moment(values[0]) else None
            start = None if own else read_moment(values[0])
            require(own or start, "a period that has no name")
            names.append(re.sub(r"^the (?=month of|year)", "", own) if own else self.when(column, self.pick(f"last {start[0]}", f"last {start[0]}", f"the previous {start[0]}")
                                                    if op == "BETWEEN" else self.pick(f"this {start[0]}", f"this {start[0]}", f"this {start[0]} so far")))
        return (*names, "" if column in self.grammar.plain_dates else f" by {self.col(column)}")

    def period_metric(self, q):
        wanted = "COUNT(*)" if q["value"] == "1" else f"SUM({q['value']})"
        return self.metric(next(alias for expression, alias in self.grammar.aliases.items() if expression == wanted))

    def core_two_periods(self, q):
        (a, b, by), m, among = self.two_times(q), self.period_metric(q), self.among(q)
        versus = self.pick("vs", "versus", "compared to", "against", "and")
        options = [(f"{m}{among}{by}: {a} {versus} {b}", "figure"), (f"{m}{among}{by} for {a} {versus} {b}", "figure"),
                   (f"{m} in {a} {versus} {b}{by}{among}" if not a.startswith("this") else f"{m} {a} {versus} {b}{by}{among}", "figure"),
                   (f"how the {m}{among}{by} compares between {a} and {b}", "indirect"), (f"compare the {m}{among}{by} of {a} with {b}", "question"),
                   ]
        if STYLES_IN_ORDER[self.style] in ("report", "short"):
            options.append((f"{a} {versus} {b}{by}: {m}{among}", "figure"))
        if q["value"] == "1":
            rows = self.brief_rows(q)
            options += [(f"whether there were more {rows}{by} in {a} or in {b}", "indirect"), (f"were there more {rows}{by} in {a} or in {b}", "asked")]
            if not by:
                options += [(f"did we {do} more {rows} in {a} or in {b}", "asked") for do, _ in self.grammar.schema.config.get("actions", [])]
        text, kind = self.pick(*options)
        return re.sub(r"\bin (?=this|last|the previous)", "", text), kind

    def steps_two_periods(self, q):
        a, b, by = self.two_times(q)
        return f"{self.start(self.trades(q))} Get the {self.period_metric(q)}{by} twice: " + self.pick(f"first for {a}, then for {b}.", f"once for {a} and once for {b}.")

    def core_random_rows(self, q):
        n = q["limit"]
        if n == "1":
            return self.pick(f"a random {self.one_row(q['filters'])}", f"a randomly chosen {self.one_row(q['filters'])}"), "rows"
        rows = self.brief_rows(q)
        return self.pick((f"{n} random {rows}", "rows"), (f"a random sample of {n} {rows}", "rows"), (f"{n} randomly picked {rows}", "rows"))

    def steps_random_rows(self, q):
        return f"{self.start(self.trades(q))} " + (self.pick("Pick one at random.", "Then choose a random one.") if q["limit"] == "1" else
                                                    self.pick(f"Pick {q['limit']} at random.", f"Then draw a random sample of {q['limit']}."))

    def core_ratio(self, q):
        first, second = self.kind_of_rows(q["part"]), self.kind_of_rows(q["part2"])
        among = self.scope(q)
        if q["unit"] != "1":
            x = self.measure(q["unit"])
            return self.pick(f"ratio of the total {x} of {first} to that of {second}{among}", f"ratio between the total {x} of {first} and the total {x} of {second}{among}"), "figure"
        column, spelled = q["part"][0], [self.value(q[p][0], q[p][2][0]) for p in ("part", "part2")]
        options = [(f"ratio of {first} to {second}{among}", "figure"), (f"ratio between {first} and {second}{among}", "figure"),
                   (f"how many {first} are there for every {self.one_row([q['part2']])}{among}", "question")]
        if self.grammar.schema.setting(column, "adjective") and not self.unclear(spelled):
            options += [(f"{spelled[0]} to {spelled[1]} ratio{self.among(q)}", "figure"), (f"{spelled[0]}/{spelled[1]} ratio{self.among(q)}", "figure")] * 2
        return self.pick(*options)

    def steps_ratio(self, q):
        first, second = self.kind_of_rows(q["part"]), self.kind_of_rows(q["part2"])
        how = f"Add up the {self.measure(q['unit'])}" if q["unit"] != "1" else "Count the rows"
        return f"{self.start(self.trades(q))} {how} of {first}, and the same for {second}. " + self.pick("Divide the first by the second.", "The answer is the first divided by the second.")

    def per(self, q):
        """What an average is taken over: ('day', 'daily')."""
        if q["period"]:
            unit, of = self.unit(q)
            return unit + of, unit + "ly" if not of else None
        if q["key"] == self.grammar.plain_date:
            return self.pick(("day", "daily"), (self.col(q["key"]), "daily"))
        return self.col(q["key"]), None

    def core_average_per(self, q):
        (unit, every), among = self.per(q), self.among(q)
        if q["alias"] == self.grammar.aliases["COUNT(*)"]:
            rows = self.brief_rows(q)
            return self.pick((f"average number of {rows} per {unit}", "figure"), (f"how many {rows} are there per {unit} on average", "question"),
                             (f"how many {rows} do we have per {unit} on average", "question"),
                             *[(f"how many {rows} do we {do} per {unit} on average", "question") for do, _ in self.grammar.schema.config.get("actions", [])],
                             *([(f"average {every} number of {rows}", "figure")] if every else []))
        m = self.metric(q["alias"])
        return self.pick((f"{m} per {unit}, averaged over all {plural(unit) if ' of ' not in unit else unit.replace(' of ', 's of ', 1)}{among}", "figure"),
                         (f"average {m} per {unit}{among}", "figure"), *([(f"average {every} {m}{among}", "figure")] * 2 if every else []))

    def steps_average_per(self, q):
        unit, _ = self.per(q)
        return f"{self.start(self.trades(q))} Work out the {self.metric(q['alias'])} for each {unit}. " + self.pick(
            "Then take the average of those totals.", "The answer is the average of these results.")

    def core_period_change(self, q):
        (unit, of), m, among = self.unit(q), self.metric(q["alias"]), self.among(q)
        if q["plain"]:
            return self.pick(f"{m} per {unit}{of} with the change from the previous {unit}{among}", f"{unit} over {unit} change in {m}{' by ' + of[4:] if of else ''}{among}",
                             f"{m} by {unit}{of} and the difference with the {unit} before{among}"), "figure"
        return self.pick(f"{m} per {unit}{of} with the percent change from the previous {unit}{among}", f"{unit} over {unit} growth in {m}, in percent{', by ' + of[4:] if of else ''}{among}",
                         f"{unit}ly growth rate of {m} in percent{', by ' + of[4:] if of else ''}{among}"), "figure"

    def steps_period_change(self, q):
        (unit, of), m = self.unit(q), self.metric(q["alias"])
        extra = "how much it changed" if q["plain"] else self.pick("by how many percent it changed", "the change in percent")
        return f"{self.start(self.trades(q))} Get the {m} for each {unit}{of}. Next to it, show {extra} compared to the {unit} before. Go from oldest to newest."

    # ---- compact alternatives; the entries belong to styles 0-5 ----

    def buy_sell_split_compact(self, q):
        t, key, x = self.trades(q), self.col(q["key"]), self.measure(q["value"])
        names = {"bought": f"{x} bought", "sold": f"{x} sold", "net": f"net {x}"}
        rule = self.pick("buy to cover counts as bought and short sell as sold", "bought includes buy to cover, sold includes short sell")
        return [
            f"Report {x} bought, {x} sold and net {x} (bought minus sold) by {key} for {t}; {rule}.",
            f"How do buying and selling compare per {key} in {t}? Show the {x} bought, the {x} sold and bought minus sold ({rule}).",
            f"{self.ask()} net out buys against sells per {key} for {t}? I want the {x} bought, the {x} sold and bought minus sold, where {rule}.",
            f"{key}: {x} bought, {x} sold, net (bought - sold). Data: {t}. Note: {rule}.",
            f"I'm netting buys against sells for {t}. By {key}, give me the {x} bought, the {x} sold and bought minus sold; {rule}.",
            f"{self.start(t)} Sum the {x} bought and the {x} sold for each {key}, where {rule}. The net is bought minus sold.",
        ][self.style] + " " + self.tail(names[q["sort"]], "number", q["dir"], key, q["limit"])

    def top_n_per_group_compact(self, q):
        t, m, n = self.trades(q), self.metric(q["alias"]), q["n"]
        (key, keys), (item, items) = self.names(q["key"]), self.names(q["item"])
        top = f"{'top' if q['dir'] == 'DESC' else 'bottom'} {n}"
        order = f"{'highest' if q['dir'] == 'DESC' else 'lowest'} first"
        many = item if n == "1" else items
        return [
            f"Get the {top} {many} by {m} in each {key} for {t}, with the {m} and rank ({order}, ties by {item}). Sort by {key}, then rank.",
            f"What are the {top} {many} by {m} per {key} for {t}? Rank them {order} with ties by {item}, show the {m} and rank, and order by {key} and rank.",
            f"{self.ask()} pull the {top} {many} per {key} by {m} for {t}? Ranked {order}, ties by {item}, showing {m} and rank, in order of {key} and rank.",
            f"{top} {many} by {m} within {key}. {t}. Ranked {order}, ties by {item}. Columns: {key}, {item}, {m}, rank. Order: {key}, rank.",
            f"I'm putting together the {top} {many} by {m} for every {key}, from {t}. Rank {order}, use {item} for ties, include the {m} and rank, and go by {key}, then rank.",
            f"{self.start(t)} Calculate the {m} per {key} and {item}. Rank {order} inside each {key}, ties by {item}. Keep the {top}, showing {m} and rank, by {key} and rank.",
        ][self.style]

    def above_average_compact(self, q):
        t, key = self.trades(q), self.col(q["key"])
        x, unit, factor = self.measure(q["value"]), self.measure(q["unit"]), q["factor"]
        than = "above" if factor == "1" else f"over {factor} times"
        count = f"{self.grammar.noun} count"
        return [
            f"Per {key}, count {self.noun} with {a(x)} {than} the {key}'s own average and sum their {unit} (total {unit}), all within {t}.",
            f"Per {key}, how many {self.noun} are {than} the {key}'s average {x}, and what is their total {unit}, if everything is based on {t}?",
            f"{self.ask()} check, per {key}, how many {self.noun} have {a(x)} {than} the average of that {key}, with their total {unit}? Base it all on {t}.",
            f"{key}: count and total {unit} of {self.noun} with {x} {than} the {key}'s average. Based on {t}.",
            f"I'm looking for outliers in {t}: per {key}, the count and total {unit} of those with {a(x)} {than} the {key}'s average.",
            f"{self.start(t)} Average the {x} within each {key}. Flag those {than} their {key}'s average. Report the count and total {unit} of flagged ones per {key}.",
        ][self.style] + " " + self.tail(count, "number", q["dir"], key, q["limit"])

    def share_of_total_compact(self, q):
        t, m, (key, keys) = self.trades(q), self.metric(q["alias"]), self.names(q["key"])
        return [
            f"Show the {m} and percentage share of each {key} for {t}.",
            f"What share of the whole, in percent, does each {key} have by {m} for {t}? Show the {m} too.",
            f"{self.ask()} give me the {m} by {key} for {t}, with each one's percentage of the total?",
            f"{m} and % of total per {key}. Data: {t}.",
            f"I want to know how the {m} of {t} is divided over the {keys}: the {m} and the percentage of the total for each.",
            f"{self.start(t)} Per {key}, get the {m}, then turn it into a percentage of the sum over all {keys}. Show both.",
        ][self.style] + " " + self.tail("percentage of the total", "number", q["dir"], key, q["limit"])

    def running_total_compact(self, q):
        t, m = self.trades(q), self.metric(q["alias"])
        day, days_word = ("date", "dates") if self.grammar.plain_date else self.names(q["day"])
        if q["lag"]:
            extra = f"the change from the previous {day}"
        elif q["preceding"]:
            extra = f"a moving average over the last {q['window']} {days_word} with data (including the current one)"
        else:
            extra = f"the running total so far"
        return [
            f"Show the {m} per {day} plus {extra} for {t}, by {day}.",
            f"How does the {m} develop per {day} for {t}? Add {extra}, and go by {day}.",
            f"{self.ask()} chart out the {m} per {day} for {t} and add {extra}? In {day} order, please.",
            f"{m} per {day} and {extra}. {t}. By {day}.",
            f"I'm following {t} over time: the {m} per {day}, and {extra}, sorted by {day}.",
            f"{self.start(t)} Get the {m} per {day}, add {extra}, and sort by {day}.",
        ][self.style]

    def compare_periods_compact(self, q):
        t, m, (key, keys) = self.trades(q), self.metric(q["alias"]), self.names(q["key"])
        by = "" if self.grammar.plain_date else f" (by {self.col(q['day'])})"
        start, middle, end = (self.day(q["day"], q[part]) for part in ("start", "middle", "end"))
        first, second = f"{start} until just before {middle}", f"{middle} until just before {end}{by}"
        return [
            f"Compare the {m} per {key} for {t}: {first} versus {second}. Show both values and the later minus the earlier, for {keys} found in both.",
            f"For {t}, how does the {m} per {key} in {first} compare with {second}? Give both and the later minus the earlier, for {keys} found in both.",
            f"{self.ask()} compare {first} with {second} on {m} per {key}, for {t}? Both values and the later minus the earlier, only {keys} found in both.",
            f"{m} per {key}: {first} vs {second}. {t}. Both values, later minus earlier. Only {keys} found in both.",
            f"I'm comparing two periods for {t}, {first} and {second}. Per {key}, I need the {m} in each and the later minus the earlier, for {keys} found in both.",
            f"{self.start(t)} Get the {m} per {key} for {first}, and again for {second}. Join the two on {key}, dropping {keys} missing from either, and subtract the earlier from the later. Show all three.",
        ][self.style] + " " + self.tail("the change", "number", q["dir"], key)


# ---- how people really type ----

SMALL_NUMBERS = dict(zip("2 3 4 5 6 7 8 9 10 12 15 20".split(), "two three four five six seven eight nine ten twelve fifteen twenty".split()))
ORDINALS = {2: "second", 3: "third", 4: "fourth", 5: "fifth", 10: "tenth"}
SHORTER = {"average": "avg", "maximum": "max", "minimum": "min", "please": "pls", "you": "u", "percentage": "pct",
           "and": "&", "without": "w/o", "thanks": "thx"}


def long_number(text):
    """Other ways to write a whole number: 10,000, 10k, 1.5 million."""
    if not re.fullmatch(r"[1-9]\d{3,}", text):
        return []
    value, options = int(text), [f"{int(text):,}"]
    for size, names in ((10 ** 12, ("T", " trillion")), (10 ** 9, ("B", " billion")), (10 ** 6, ("M", " million")), (1000, ("k",))):
        if value >= size:
            if value % (size // 100) == 0:
                short = f"{value // size}.{value % size * 100 // size:02d}".rstrip("0").rstrip(".")
                options += [short + name for name in names]
            break
    return options


def misspelled(word, rng):
    """The word with two letters swapped, one left out or one doubled."""
    at = rng.randint(1, len(word) - 3)
    return rng.choice([word[:at] + word[at + 1] + word[at] + word[at + 2:], word[:at] + word[at + 1:], word[:at] + word[at] + word[at:]])


def careless(text, rng, used, grammar):
    """The text as typed in a hurry. Values stay readable: they lose at most their capitals, and
    only where that cannot make them unclear."""
    keep, exact = [], set()
    for label, values in used.items():
        keep += values
        if label.endswith("_pattern") or label in grammar.schema.case_matters and label not in grammar.schema.times:
            exact |= values
    # the capitals of a repeated spelling matter if they do for any of its columns
    pattern = "|".join(sorted(map(re.escape, keep), key=len, reverse=True))
    pieces = re.split(rf'("[^"]*"|(?<!\w)(?:{pattern})(?!\w))' if keep else r'("[^"]*")', text)
    lower, shorter, bare = rng.random() < 0.6, rng.random() < 0.4, rng.random() < 0.4
    names = [i for i in range(1, len(pieces), 2) if re.search(r"[^\W\d_]{6}", pieces[i]) and pieces[i].strip('"') not in exact]
    wrong = rng.choice(names) if names and rng.random() < grammar.settings["value_typos"] else None
    for i, piece in enumerate(pieces):
        if i == wrong:
            label = next((c for c, values in used.items() if c in grammar.schema.categories and piece.strip('"') in values), None)
            if label:
                m = max(re.finditer(r"[^\W\d_]+", piece), key=lambda m: len(m[0]))
                new = piece[:m.start()] + misspelled(m[0], rng) + piece[m.end():]
                if new.strip('"').lower() not in grammar.schema.known_values:
                    pieces[i] = piece = new
                    used[label].add(piece.strip('"'))
        if bare and re.fullmatch(r"(?:today|yesterday|(?:last|this) (?:week|month|quarter|year))'s", piece):
            pieces[i] = piece = piece.replace("'", "")
            used[next(c for c, values in used.items() if any(v.replace("'", "") == piece for v in values))].add(piece)
        if i % 2:
            if lower and piece not in exact and not (piece[0] == '"' and piece.strip('"') in exact):
                pieces[i] = piece.lower()
            continue
        if lower:
            piece = piece.lower()
        if bare:
            piece = re.sub(r"(?<=[a-z])'(?=(s|t|d|m|re)\b)", "", piece)
        if shorter:
            piece = re.sub(r"\w+", lambda m: SHORTER.get(m[0], m[0]) if rng.random() < 0.7 else m[0], piece)
        pieces[i] = piece
    if rng.random() < 0.5:
        spots = [(i, m) for i in range(0, len(pieces), 2) for m in re.finditer(r"\b[a-z]{6,}\b", pieces[i])]
        if spots:
            i, m = rng.choice(spots)
            pieces[i] = pieces[i][:m.start()] + misspelled(m[0], rng) + pieces[i][m.end():]
    text = "".join(pieces)
    plain = clean(text)
    if rng.random() < 0.7 and re.search(r"[\w\"][.?!]$", plain) and not plain.lower().endswith(tuple(v.lower() for v in keep if not v[-1].isalnum())):
        text = text[:-1]
    return text


# ---- putting it together ----

def translate(sql, grammar, styles):
    """Return (one text per style, [start, end, handle, column, value] of the values in each, (masked query, masked text) of each)."""
    sql, end = sql.strip().rstrip(";").rstrip(), ";" if sql.strip().endswith(";") else ""
    name, q = grammar.parse(sql)
    rng, used, marks = random.Random(sql + end), defaultdict(set), []
    texts, spans, masked, noise = [], [], [], grammar.settings["typing_noise"]
    ordered = grammar.canonical(sql)
    for style in styles:
        for _ in range(5):  # very short queries can come out the same in two styles
            text = Writer(STYLES_IN_ORDER.index(style), rng, grammar, used, marks).write(name, q)
            if style in ("question", "conversational", "direct", "short") and rng.random() < noise:
                text = careless(text, rng, used, grammar)
            if clean(text) not in texts:
                break
        found = mentions(text, marks)
        text, handles = clean(text), name_handles(found)
        texts.append(text)
        spans.append([[start, stop, handle, grammar.schema.product_alias if role == "*" else role, shown_value(kind, value)]
                      for (start, stop, kind, role, value), handle in zip(found, handles)])
        hidden, at = "", 0
        for (start, stop, *_), handle in zip(found, handles):
            hidden += text[at:start] + "${" + handle + "}"
            at = stop
        masked.append((grammar.mask(ordered, found, handles) + end, hidden + text[at:]))
    return texts, spans, masked


worker = {}


def start_worker(schema, styles):
    worker.update(grammar=Grammar(schema), styles=styles)


def work(sql):
    """Return (query, texts, positions of the values, masked pairs, error) for one line; blank lines give None."""
    sql = sql.strip()
    if not sql:
        return None
    try:
        return (sql, *translate(sql, worker["grammar"], worker["styles"]), None)
    except UnsupportedQuery as error:
        return sql, None, None, None, str(error)


def write_files(queries, schema, styles, paths):
    """Word every query and write the files; returns how many. Files are only replaced when all went well."""
    partial = {name: path.with_name(path.name + ".partial") for name, path in paths.items()}
    count, errors, seen, unclear = 0, [], {}, []
    with Pool(min(8, os.cpu_count() or 1), start_worker, (schema, styles)) as pool, \
            open(partial["queries"], "w", encoding="utf-8") as sql_file, \
            open(partial["texts"], "w", newline="", encoding="utf-8") as text_file, \
            open(partial["entities"], "w", encoding="utf-8") as entity_file, \
            open(partial["masked"], "w", newline="", encoding="utf-8") as masked_file:
        writer = csv.writer(text_file)
        writer.writerow(["query"] + [f"natural_language_{i + 1}" for i in range(len(styles))])
        masked_writer = csv.writer(masked_file)
        masked_writer.writerow(["masked_query", "masked_natural_language"])
        for number, result in enumerate(pool.imap(work, queries, chunksize=500), 1):  # keeps the order
            if result is None:
                continue
            sql, texts, entities, masked, error = result
            if error:
                errors.append(f"line {number}: {error}: {sql[:120]}")
                continue
            sql_file.write(sql + "\n")
            writer.writerow([sql] + texts)
            entity_file.write(json.dumps(entities, ensure_ascii=False, separators=(",", ":")) + "\n")
            for hidden, text in masked:
                known = seen.setdefault(hash(text), hash(hidden))
                if known == hash(hidden) and hash((text, hidden)) not in seen:
                    seen[hash((text, hidden))] = None
                    masked_writer.writerow([hidden, text])
                elif known != hash(hidden):
                    unclear.append((text, hidden))
            count += 1
    if errors:
        for path in partial.values():
            path.unlink()
        raise SystemExit("\n".join(errors[:20]) + f"\n{len(errors)} queries not understood; nothing written")
    for name, path in paths.items():
        os.replace(partial[name], path)
    print(f"Masked: {len(seen) // 2} different texts out of {count * len(styles)}"
          + (f"; left out {len(unclear)} that could mean two things, such as: {unclear[0][0]}" if unclear else ""))
    return count


def main():
    parser = argparse.ArgumentParser(description="Generate SQL queries with English questions for the table in a CSV file.",
                                     epilog="The settings file is explained at the top of generate.py.")
    parser.add_argument("csv", nargs="?", type=Path, default=MAIN_TABLE, help="the table (default trades.csv)")
    parser.add_argument("-c", "--config", type=Path, help="settings (default config.json, or <csv name>_config.json)")
    parser.add_argument("-o", "--output", type=Path, help="folder for the results (default: next to the CSV)")
    parser.add_argument("-n", "--count", type=int, help="number of queries, instead of the one in the settings")
    parser.add_argument("--seed", type=int, help="instead of the one in the settings")
    parser.add_argument("-t", "--table", help="table name in the SQL, instead of the one in the settings")
    parser.add_argument("--config-only", action="store_true", help="create the settings, or check them, and stop")
    parser.add_argument("--translate", type=Path, metavar="FILE", help="word the queries in this file (one per line)")
    args = parser.parse_args()
    for path in filter(None, (args.csv, args.translate)):
        if not path.is_file():
            parser.error(f"{path} does not exist")
    if args.count is not None and args.count < 1:
        parser.error("--count must be at least 1")
    if args.output and not args.output.is_dir():
        parser.error(f"{args.output} is not a folder")

    prefix = "" if args.csv.resolve() == MAIN_TABLE else args.csv.stem + "_"
    folder = args.output or args.csv.resolve().parent
    config_path = args.config or args.csv.resolve().with_name(prefix + "config.json")
    if args.config and not args.config.is_file():
        parser.error(f"{args.config} does not exist")
    if args.translate:
        prefix = args.translate.stem + "_"  # keeps the generated files
    paths = {"queries": folder / (prefix + "queries.sql"), "texts": folder / (prefix + "natural_languages.csv"),
             "entities": folder / (prefix + "entites.txt"),
             "masked": folder / (prefix + "masked.csv")}

    table_rng = random.Random(0)  # which rows are sampled
    schema, data = prepare(args.csv, config_path, args.table, table_rng)
    print(f"Table {schema.table}:")
    for kind in KINDS:
        if schema.of_kind(kind):
            print(f"  {kind + ':':<11}{', '.join(schema.of_kind(kind))}")
    Grammar(schema)  # reports problems with names before the work starts
    settings = generation_settings(schema.config)
    generator = QueryGenerator(schema, *data, random.Random(settings["seed"] if args.seed is None else args.seed))
    if args.config_only:
        print(f"The settings in {config_path} are fine")
        return
    if args.translate:
        with open(args.translate, encoding="utf-8") as source:
            count = write_files(source, schema, settings["styles"], paths)
    else:
        wanted = args.count or settings["count"]
        count = write_files((sql + ";" for sql in generator.generate(wanted)), schema, settings["styles"], paths)
        if count < wanted:
            print(f"Note: this table only gave {count} different queries, not {wanted}")
    print(f"Wrote {count} queries with {len(settings['styles'])} texts each:")
    for path in paths.values():
        print(f"  {path}")


if __name__ == "__main__":
    main()
