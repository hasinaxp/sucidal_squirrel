"""Turn a value as somebody typed it into the value in the database: apple -> Apple Inc., 10k -> 10000,
5 march 2024 -> 2024-03-05. Plain rules and a list of the names in the table; nothing is trained."""
import re
from collections import defaultdict
from decimal import Decimal

from generate import MONTHS, OWN_TYPES, SMALL_NUMBERS, SOME_YEAR, WEEKDAYS, YEARS, calendar_period, plain_day, shift_day, slug

THIS_YEAR, LAST_YEAR = YEARS
WORDS = {word: int(number) for number, word in SMALL_NUMBERS.items()}
WORDS.update(zip("one eleven thirteen fourteen sixteen seventeen eighteen nineteen thirty forty fifty hundred thousand".split(),
                 (1, 11, 13, 14, 16, 17, 18, 19, 30, 40, 50, 100, 1000)))
ORDINALS = {w: i for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth".split(), 1)}
SIZES = {"": 1, "k": 10**3, "thousand": 10**3, "m": 10**6, "mn": 10**6, "million": 10**6, "b": 10**9, "bn": 10**9, "billion": 10**9}
MONTH = "(?P<month>" + "|".join(f"{m[:3].lower()}(?:{m[3:].lower()}|t)?\\.?" if m != "May" else "may" for m in MONTHS) + ")"
DAY = r"(?P<day>\d{1,2})(?:st|nd|rd|th)?"
BETWEEN = r"\s*(?: until the end of | up to and including | through | until | till | to | and |-|–)\s*"


def kind_of(column):
    """The type that handles of this column have."""
    return slug(column) + ("_name" if slug(column) in OWN_TYPES else "")


# ---- numbers and hours ----

def read_number(text):
    text = text.strip().lower()
    if text in WORDS or text in ORDINALS:
        return str(WORDS.get(text) or ORDINALS[text])
    match = re.fullmatch(r"[$€£¥₹]?\s*(-?(?:\d{1,3}(?:,\d{2,3})*,\d{3}|\d+)?(?:\.\d+)?)\s*([a-z]*|%)", text)
    if not match or not re.search(r"\d", match[1]):
        return None
    number, unit = Decimal(match[1].replace(",", "")), match[2]
    if unit in ("st", "nd", "rd", "th", "%"):
        unit = ""
    if unit not in SIZES:
        return None
    if unit == "":
        return match[1].replace(",", "")  # as written: 2.50 stays 2.50
    number = f"{number * SIZES[unit]:f}"
    return number.rstrip("0").rstrip(".") if "." in number else number


def read_hour(text):
    text = text.strip().lower()
    if text in ("noon", "midday", "midnight"):
        return "00" if text == "midnight" else "12"
    match = re.fullmatch(r"(\d{1,2})(?::00)?\s*([ap])\.?m\.?|(\d{1,2}):00", text)
    if not match:
        return None
    hour = int(match[3]) if match[3] else int(match[1]) % 12 + (12 if match[2] == "p" else 0)
    return f"{hour:02d}" if hour <= 24 else None


# ---- dates ----

def month_number(text):
    return next(i for i, m in enumerate(MONTHS, 1) if text.startswith(m[:3].lower()))


def day_text(year, month, day):
    """2024-03-05, or None if there is no such day; the year may be a placeholder."""
    try:
        text = f"{year}-{month:02d}-{day:02d}"
        plain_day(text)
        return text
    except ValueError:
        return None


def full_period(year, month, months):
    """First and last day of so many months from this one."""
    first = f"{year}-{month:02d}-01"
    _, last = calendar_period(plain_day(first)[0], months)
    return first, f"{year}{str(last)[4:]}"


def split_year(text):
    """'5 march of last year' -> ('5 march', '${lastyear()}'); None without a year."""
    match = re.fullmatch(r"(.*?)(?:^|[\s,]+)(?:of\s+)?(this year|the year|last year|(?:year )?(?:19|20)\d\d)", text)
    if not match:
        return text, None
    return match[1].strip(" ,"), {"this year": THIS_YEAR, "the year": THIS_YEAR, "last year": LAST_YEAR}.get(match[2], match[2][-4:])


def read_part(text):
    """(year, month, day) of one end of a range, each None if it is not there; None if this is no date."""
    whole = read_exact_day(text, True)
    if whole:
        return whole[:4], int(whole[5:7]), int(whole[8:10])
    rest, year = split_year(text.strip(" ,"))
    rest = re.sub(rf"^(?:{'|'.join(WEEKDAYS).lower()}),?\s+", "", rest)
    rest = re.sub(r"^the ", "", rest)
    if not rest:
        return (year, None, None) if year else None
    for pattern in (rf"{DAY}(?: of)? {MONTH}", rf"{MONTH} {DAY}", MONTH, DAY):
        match = re.fullmatch(pattern, rest)
        if match:
            found = match.groupdict()
            return year, month_number(found["month"]) if found.get("month") else None, int(found["day"]) if found.get("day") else None
    return None


def read_exact_day(text, day_first):
    """A date in numbers, also 5-Mar-2024."""
    match = re.fullmatch(r"(\d{4})([-/.])(\d{1,2})\2(\d{1,2})", text)
    if match:
        return day_text(match[1], int(match[3]), int(match[4]))
    match = re.fullmatch(rf"(\d{{1,2}})-{MONTH}-(\d{{4}})", text)
    if match:
        return day_text(match[3], month_number(match["month"]), int(match[1]))
    match = re.fullmatch(r"(\d{1,2})([-/.])(\d{1,2})\2(\d{4}|\d\d)", text)
    if match:
        year, a, b = match[4] if len(match[4]) == 4 else "20" + match[4], int(match[1]), int(match[3])
        day, month = (a, b) if day_first else (b, a)
        return day_text(year, month, day) or day_text(year, day, month)  # 3/15/2024 can only be read one way
    return None


def read_date(text, day_first=True):
    """('day', '2024-03-05'), ('period', '2024-03-01/2024-03-31') or None."""
    text = re.sub(r"\s+", " ", text.strip().strip('"').lower())
    text = re.sub(r"^(?:the )?(?:month of |year (?=\d))?", "", text)
    exact = read_exact_day(text, day_first)
    if exact:
        return "day", exact

    def period(first, last):
        return ("period", f"{first}/{last}") if first and last and first <= last else None

    match = re.fullmatch(r"(\d{4})-(\d\d)|(\d{1,2})/(\d{4})", text)
    if match and 1 <= int(match[2] or match[3]) <= 12:
        return period(*full_period(match[1] or match[4], int(match[2] or match[3]), 1))
    match = re.fullmatch(r"week (?:of|starting|beginning|from)(?: on)? (.+)", text)
    if match:
        found = read_date(match[1], day_first)
        return period(found[1], shift_day(found[1], 6)) if found and found[0] == "day" else None
    rest, year = split_year(text)
    match = re.fullmatch(r"(?:q([1-4])|(first|second|third|fourth) quarter|h([12])|(first|second) half)", rest)
    if match:
        months = 3 if match[1] or match[2] else 6
        number = int(match[1] or match[3] or ORDINALS[match[2] or match[4]])
        return period(*full_period(year or THIS_YEAR, (number - 1) * months + 1, months))
    part = read_part(text)
    if part and (part[0] or part[1]):
        year, month, day = part[0] or THIS_YEAR, part[1], part[2]
        if day:
            found = day_text(year, month, day) if month else None
            return ("day", found) if found else None
        return period(*full_period(year, month or 1, 1 if month else 12))
    for match in re.finditer(BETWEEN, text):  # 5 to 12 march 2024, march 5 to 12, january to march, 2022 to 2024
        a, b = read_part(text[:match.start()]), read_part(text[match.end():])
        if not a or not b:
            continue
        end_year = b[0] or a[0] or THIS_YEAR
        start_year = a[0] or end_year
        start_month, end_month = a[1] or (b[1] if a[2] else None), b[1] or (a[1] if b[2] else None)
        if bool(a[2]) != bool(b[2]) or bool(start_month) != bool(end_month) or a[2] and not start_month:
            continue
        if a[2]:
            return period(day_text(start_year, start_month, a[2]), day_text(end_year, end_month, b[2]))
        size = 1 if start_month else 12
        return period(full_period(start_year, start_month or 1, size)[0], full_period(end_year, end_month or 1, size)[1])
    return None


# ---- names ----

def plain(text):
    """Without the differences that nobody means: capitals, quotes, points, dashes."""
    return re.sub(r"[\W_]+", " ", text.lower().replace("'", "")).strip()


def distance(a, b, most):
    """Letters to add, drop, change or swap to get from a to b; most + 1 if there are more than `most`."""
    if abs(len(a) - len(b)) > most:
        return most + 1
    before, row = None, list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            cost = min(row[j] + 1, new[j - 1] + 1, row[j - 1] + (x != y))
            if i > 1 and j > 1 and x == b[j - 2] and a[i - 2] == y:
                cost = min(cost, before[j - 2] + 1)
            new.append(cost)
        if min(new) > most:
            return most + 1
        before, row = row, new
    return row[-1]


class Names:
    """The names in the table with their spellings: {"company_name": {"apple": ["Apple Inc."], ...}, ...}."""

    def __init__(self, spellings):
        self.spellings = spellings

    @classmethod
    def from_table(cls, schema, values):
        result = {}
        for column in schema.categories:
            known = defaultdict(list)
            for value in values[column]:
                for spelling in [value] + schema.spellings(column, value):
                    if value not in known[plain(spelling)]:
                        known[plain(spelling)].append(value)
            result[kind_of(column)] = dict(known)
        return cls(result)

    def find(self, kind, text, ranking=()):
        """(kind, value, how) for a name; the value is None if it is unknown or could be several.

        ranking: all kinds, the most likely one according to the tagger first."""
        if kind not in self.spellings:  # a column with too many different values to list, such as a URL
            return kind, text.strip('"'), "as typed"
        name = plain(text)
        others = sorted((k for k in self.spellings if k != kind), key=lambda k: ranking.index(k) if k in ranking else len(ranking))
        exact = lambda k: self.choose(self.spellings.get(k, {}).get(name, ()), text)
        if exact(kind):
            return kind, exact(kind), "exact"
        found = [(k, exact(k)) for k in others if exact(k)]
        if found and (len(found) == 1 or ranking):  # the list knows better what this is than the tagger
            return (*found[0], "exact")
        if found:
            return kind, None, "could be " + " or ".join(k for k, _ in found)
        for search in (self.similar, self.part_of):
            options = search(kind, name)
            if len(options) > 1:
                return kind, None, "could be " + ", ".join(sorted(options)[:4])
            if options:
                return kind, options.pop(), "similar"
            found = [(k, v) for k in others for v in search(k, name)]
            if len(found) == 1:
                return (*found[0], "similar")
        return kind, None, "not in the table"

    def overlooked(self, text):
        """[(start, end, kind)] of names that are written out in a piece of text without tags."""
        words, result, i = list(re.finditer(r"\w+(?:'\w+)?", text)), [], 0
        if not hasattr(self, "clear"):  # the names that can only be one thing and are no everyday words
            owners = defaultdict(set)
            for kind, spellings in self.spellings.items():
                for spelling in spellings:
                    owners[spelling].add(kind)
            self.clear = {s: min(kinds) for s, kinds in owners.items() if len(kinds) == 1 and len(self.spellings[min(kinds)]) >= 20
                          and re.search(r"[^\W\d]{4}", s)}
            self.longest = max((len(s.split()) for s in self.clear), default=0)
        while i < len(words):
            for size in range(min(self.longest, len(words) - i), 0, -1):
                start, end = words[i].start(), words[i + size - 1].end()
                if plain(text[start:end]) in self.clear:
                    result.append((start, end, self.clear[plain(text[start:end])]))
                    i += size - 1
                    break
            i += 1
        return result

    @staticmethod
    def choose(values, text):
        """The only value, or the one that is written the same if they differ in capitals."""
        return values[0] if len(values) == 1 else next((v for v in values if v == text.strip('"')), None)

    def similar(self, kind, name):
        """Values with the fewest typing mistakes, at most one, or two in a long name."""
        most = 0 if len(name) < 4 else 1 if len(name) < 9 else 2
        best = set()
        for spelling, values in self.spellings.get(kind, {}).items() if most else ():
            d = distance(name, spelling, most)
            if d < most:
                most, best = d, set()
            if d == most:
                best.update(values)
        return best

    def part_of(self, kind, name):
        """Values that have all these words: goldman -> Goldman Sachs."""
        wanted = set(name.split())
        if not wanted or len(name) < 3:
            return set()
        return {v for spelling, values in self.spellings.get(kind, {}).items() if wanted <= set(spelling.split()) for v in values}


def resolve(kind, text, names, day_first=True, hours_before=(), ranking=()):
    """(kind, value, how) of a tagged piece of text; the kind can turn out to be another one."""
    text = text.strip()
    if kind == "text":
        return kind, text.strip('"'), "exact"
    if kind == "number":
        value = read_number(text)
    elif kind == "hour":
        value = read_hour(text)
        if value == "00" and hours_before and hours_before[-1] not in ("00", "24"):
            value = "24"  # from 8pm to midnight
    elif kind in ("day", "period"):
        kind, value = read_date(text, day_first) or (kind, None)
    else:
        return names.find(kind, text, ranking)
    return kind, value, "exact" if value is not None else "not understood"
