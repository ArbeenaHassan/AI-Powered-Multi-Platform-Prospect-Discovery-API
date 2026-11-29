import re
import unicodedata
from urllib.parse import urlsplit


def normalized(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def contains(text: str, value: str) -> bool:
    """Exact, word-bounded, case/Unicode-insensitive phrase containment."""
    term = normalized(value)
    return bool(term) and bool(
        re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", normalized(text))
    )


def quoted(quote: str, text: str) -> bool:
    """A non-empty quote occurs verbatim in text, ignoring only Unicode form, case and
    whitespace differences (composed vs decomposed accents look identical to readers)."""
    snippet = normalized(quote)
    return bool(snippet) and snippet in normalized(text)


def display_name(name: str) -> str:
    """Drop punctuation-only parts ("Shravani ." -> "Shravani"); keep initials like "S.N."."""
    return " ".join(part for part in name.split() if any(char.isalnum() for char in part))


def word_forms(word: str) -> set[str]:
    """A word plus its candidate singular forms (games->game, cities->city, coaches->coach)."""
    forms = {word}
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        forms.add(word[:-1])
    if len(word) > 4 and word.endswith("es"):
        forms.add(word[:-2])
    if len(word) > 4 and word.endswith("ies"):
        forms.add(word[:-3] + "y")
    return forms


def same_word(left: str, right: str) -> bool:
    return bool(word_forms(left) & word_forms(right))


def words(text: str) -> list[str]:
    return re.findall(r"\w+", normalized(text))


def mentions(text: str, term: str) -> bool:
    """True when every word of term occurs in text, tolerating simple plurals and order."""
    wanted = words(term)
    present = words(text)
    return bool(wanted) and all(any(same_word(w, p) for p in present) for w in wanted)


def ascii_folded(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


# Legal suffixes and generic category words that do not identify an organization's domain.
GENERIC_ORG_WORDS = frozenset(
    {
        "the",
        "and",
        "of",
        "inc",
        "llc",
        "ltd",
        "limited",
        "group",
        "company",
        "co",
        "corp",
        "plc",
        "gmbh",
        "pvt",
        "private",
        "agency",
        "services",
        "solutions",
        "international",
        "restaurant",
        "cafe",
    }
)
# Second-level labels under country TLDs (example.co.uk -> registrable label "example").
SECOND_LEVEL = frozenset({"co", "com", "org", "net", "ac", "gov", "edu", "ltd", "plc"})


def site_label(url: str) -> str:
    """The registrable domain label: www.oldstreetclinic.co.uk -> oldstreetclinic."""
    labels = (urlsplit(url).hostname or "").removeprefix("www.").split(".")
    if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in SECOND_LEVEL:
        labels = labels[:-1]
    return labels[-2] if len(labels) >= 2 else labels[0]


TRANSLITERATION = str.maketrans({"\u00e4": "ae", "\u00f6": "oe", "\u00fc": "ue", "\u00df": "ss"})


def spellings(word: str) -> set[str]:
    """ASCII spellings a domain may use for a word: M?ller -> {muller, mueller}."""
    return {
        re.sub(r"[^a-z0-9]", "", ascii_folded(candidate))
        for candidate in (word, word.translate(TRANSLITERATION))
    } - {""}


def name_in_host(url: str, organization: str) -> bool:
    """An organization's own site begins its domain with the organization's leading
    distinctive word and contains at least two thirds of its distinctive words."""
    label = site_label(url)
    tokens = label.split("-")
    compact = label.replace("-", "")
    name = normalized(organization).replace("'", "").replace("\u2019", "")
    distinctive = [
        spelled
        for word in re.findall(r"\w+", name)
        if (spelled := spellings(word))
        and not spelled & GENERIC_ORG_WORDS
        and (len(word) >= 2 or word.isdigit())
    ]
    if not distinctive or not any(
        token.startswith(spelling) for token in tokens for spelling in distinctive[0]
    ):
        return False
    # Location suffixes ("Palazzo Versace Dubai") may be absent from the domain.
    required = -(-2 * len(distinctive) // 3)
    matched = sum(any(spelling in compact for spelling in word) for word in distinctive)
    return matched >= required
