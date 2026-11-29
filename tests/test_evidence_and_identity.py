import pytest

from app.platforms.registry import canonical_url, profile_platform
from app.schemas import (
    ContactClaim,
    IdentityLinkClaim,
    Intent,
    Platform,
    ProfileClaim,
    SearchResult,
    ValidatedProfile,
)
from app.services.deduplication_service import consolidate
from app.services.profile_extractor import validate_profile
from app.utils.normalizers import mentions, name_in_host
from app.utils.validators import public_email, public_phone, public_whatsapp, safe_url


def source(
    text: str, url: str = "https://www.linkedin.com/in/alex-example", index: int = 0
) -> SearchResult:
    return SearchResult(
        source_id=index,
        url=url,
        title="Alex Example",
        text=text,
        discovery_platform=Platform.GOOGLE,
    )


def checked(
    claim: ProfileClaim, intent: Intent, text: str, url: str, index: int
) -> ValidatedProfile:
    profile = validate_profile(claim, source(text, url, index), intent)
    assert profile is not None
    return profile


@pytest.mark.parametrize(
    "change",
    [
        {"name": "Invented Person"},
        {"interest_quote": "football"},
        {"audience_quote": "owner"},
        {"location": "Paris", "location_quote": "Paris"},
        {"location": "UK", "location_quote": "UK"},
        {"location": None, "location_quote": ""},
        {"target_type": "business"},
        {"relevant": False},
        {"is_profile": False},
        {"location_country_code": "CA"},
    ],
)
def test_ungrounded_claims_rejected(
    claim: ProfileClaim, intent: Intent, change: dict[str, object]
) -> None:
    altered = ProfileClaim.model_validate(claim.model_dump() | change)
    text = "Alex Example is a startup founder in London, UK."
    assert validate_profile(altered, source(text), intent) is None


def test_contacts_need_subject_evidence_and_are_never_guessed(
    claim: ProfileClaim, intent: Intent
) -> None:
    text = (
        "Alex Example is a startup founder in London. "
        "Alex Example contact: alex@public-example.org and +44 20 7946 0958. "
        "Alex Example WhatsApp: https://wa.me/442079460958 "
        "Other Person contact: other@public-example.org."
    )
    claim.contacts = [
        ContactClaim(
            kind="email",
            value="alex@public-example.org",
            quote="Alex Example contact: alex@public-example.org and +44 20 7946 0958.",
        ),
        ContactClaim(
            kind="phone",
            value="+44 20 7946 0958",
            quote="Alex Example contact: alex@public-example.org and +44 20 7946 0958.",
        ),
        ContactClaim(
            kind="whatsapp",
            value="https://wa.me/442079460958",
            quote="Alex Example WhatsApp: https://wa.me/442079460958",
        ),
        ContactClaim(
            kind="email",
            value="other@public-example.org",
            quote="Other Person contact: other@public-example.org.",
        ),
        ContactClaim(
            kind="email",
            value="guessed@public-example.org",
            quote="Alex Example contact: guessed@public-example.org",
        ),
    ]
    profile = validate_profile(claim, source(text), intent)
    assert profile is not None
    assert [(link.platform, link.link) for link in profile.prospect.social_link] == [
        (Platform.LINKEDIN, "https://www.linkedin.com/in/alex-example"),
        (Platform.EMAIL, "mailto:alex@public-example.org"),
        (Platform.PHONE, "tel:+442079460958"),
        (Platform.WHATSAPP, "https://wa.me/442079460958"),
    ]


def test_same_name_and_city_is_not_identity(claim: ProfileClaim, intent: Intent) -> None:
    text = "Alex Example is a startup founder in London."
    first = checked(claim, intent, text, "https://www.linkedin.com/in/alex-example", 0)
    second = checked(claim, intent, text, "https://www.instagram.com/alex-example", 1)
    assert len(consolidate([first, second], 25)) == 2
    assert len(consolidate([first, first], 25)) == 1


@pytest.mark.parametrize(
    "first_url,second_url",
    [
        ("https://x.com/alex_example", "https://twitter.com/alex_example"),
        (
            "https://m.facebook.com/profile.php?id=123",
            "https://www.facebook.com/profile.php?id=123",
        ),
    ],
)
def test_platform_aliases_do_not_duplicate_a_profile(
    claim: ProfileClaim, intent: Intent, first_url: str, second_url: str
) -> None:
    text = "Alex Example is a startup founder in London."
    first = checked(claim, intent, text, first_url, 0)
    second = checked(claim, intent, text, second_url, 1)
    prospects = consolidate([first, second], 25)
    assert len(prospects) == 1
    assert prospects[0].social_link[0].link == first_url


def test_platform_aliases_preserve_distinct_profile_ids(
    claim: ProfileClaim, intent: Intent
) -> None:
    text = "Alex Example is a startup founder in London."
    first = checked(claim, intent, text, "https://m.facebook.com/profile.php?id=123", 0)
    second = checked(claim, intent, text, "https://www.facebook.com/profile.php?id=456", 1)
    assert len(consolidate([first, second], 25)) == 2


def test_regional_linkedin_profile_is_validated(claim: ProfileClaim, intent: Intent) -> None:
    text = "Alex Example is a startup founder in London."
    profile = checked(claim, intent, text, "https://uk.linkedin.com/in/alex-example", 0)
    assert profile.prospect.social_link[0].platform == Platform.LINKEDIN
    assert profile.prospect.social_link[0].link == "https://uk.linkedin.com/in/alex-example"


def test_individual_and_business_do_not_merge_on_shared_contact(
    claim: ProfileClaim, intent: Intent
) -> None:
    intent.target_type = "either"
    text = (
        "Alex Example is a startup founder in London. "
        "Alex Example contact: alex@public-example.org."
    )
    claim.contacts = [
        ContactClaim(
            kind="email",
            value="alex@public-example.org",
            quote="Alex Example contact: alex@public-example.org.",
        )
    ]
    individual = checked(
        claim.model_copy(deep=True), intent, text, "https://www.linkedin.com/in/alex-example", 0
    )
    business_claim = claim.model_copy(deep=True)
    business_claim.target_type = "business"
    business = checked(
        business_claim, intent, text, "https://www.linkedin.com/company/alex-example", 1
    )
    assert len(consolidate([individual, business], 25)) == 2


def test_explicit_crosslink_merges(claim: ProfileClaim, intent: Intent) -> None:
    text = "Alex Example is a startup founder in London."
    other_url = "https://www.instagram.com/alex-example"
    identity_quote = "Alex Example official social: " + other_url
    claim.identity_links = [IdentityLinkClaim(url=other_url, quote=identity_quote)]
    first = checked(
        claim,
        intent,
        text + " " + identity_quote,
        "https://www.linkedin.com/in/alex-example",
        0,
    )
    second = checked(claim, intent, text, other_url, 1)
    merged = consolidate([first, second], 25)
    assert len(merged) == 1
    assert len(merged[0].social_link) == 2
    assert len(consolidate([first, second, second], 25)) == 1


def test_transitive_ambiguous_merges_are_prevented(claim: ProfileClaim, intent: Intent) -> None:
    text = "Alex Example is a startup founder in London."
    a_url = "https://www.linkedin.com/in/alex-example"
    b_url = "https://www.instagram.com/alex-example"
    c_url = "https://x.com/alex-example"
    a_quote = "Alex Example official social: " + b_url
    b_quote = "Alex Example official social: " + c_url
    claim.identity_links = [IdentityLinkClaim(url=b_url, quote=a_quote)]
    a = checked(claim, intent, text + " " + a_quote, a_url, 0)
    claim.identity_links = [IdentityLinkClaim(url=c_url, quote=b_quote)]
    b = checked(claim, intent, text + " " + b_quote, b_url, 1)
    c = checked(claim, intent, text, c_url, 2)
    assert len(consolidate([a, b, c], 25)) == 2


def test_third_party_crosslink_not_identity(claim: ProfileClaim, intent: Intent) -> None:
    text = "Alex Example is a startup founder in London."
    other_url = "https://www.instagram.com/alex-example"
    mention = "Alex Example recommends: " + other_url
    claim.identity_links = [IdentityLinkClaim(url=other_url, quote=mention)]
    first = checked(
        claim, intent, text + " " + mention, "https://www.linkedin.com/in/alex-example", 0
    )
    second = checked(claim, intent, text, other_url, 1)
    assert len(consolidate([first, second], 25)) == 2


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/profile",
        "http://[::1]/",
        "http://169.254.169.254/latest",
        "http://localhost/",
        "http://host.internal/",
        "https://user:pass@example.org/",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://example.org:8080/",
        "https://example.org/\\evil",
        "https://example.org/%2e%2e/private",
        "https://example.org/\nheader",
        "https://example.org/../private",
    ],
)
def test_unsafe_urls_rejected(url: str) -> None:
    assert safe_url(url) is None


@pytest.mark.parametrize(
    "url",
    [
        "https://www.linkedin.com/posts/alex-example",
        "https://www.instagram.com/p/123",
        "https://www.instagram.com/accounts",
        "https://x.com/alex/status/123",
        "https://www.facebook.com/groups/123",
        "https://www.youtube.com/watch?v=123",
        "https://www.google.com/search?q=people",
        "https://m.linkedin.com/posts/alex-example",
        "https://rocketreach.co/alex-example-email_8639538",
        "https://theorg.com/org/acme/person/alex-example",
        "https://www.crunchbase.com/person/alex-example",
    ],
)
def test_not_profile_urls_rejected(url: str, claim: ProfileClaim, intent: Intent) -> None:
    assert (
        validate_profile(claim, source("Alex Example is a startup founder in London.", url), intent)
        is None
    )


def test_url_and_contact_normalization() -> None:
    assert safe_url("https://www.instagram.com/alex/?utm_source=foo#bio") == (
        "https://www.instagram.com/alex"
    )
    assert public_email("invalid@") is None
    assert public_phone("+1 123", "US") is None
    assert public_whatsapp("https://api.whatsapp.com/send?phone=442079460958&text=hello") == (
        "https://wa.me/442079460958"
    )
    assert public_whatsapp("https://wa.me/1234567") is None
    assert public_whatsapp("https://evil.example/send?phone=442079460958") is None


def test_website_profile_query_identity_is_preserved() -> None:
    assert safe_url("https://public-example.org/profile?member=123&utm_source=ad") == (
        "https://public-example.org/profile?member=123"
    )
    assert safe_url("https://public-example.org/profile?member=%0a123") is None


@pytest.mark.parametrize(
    "text,term,expected",
    [
        ("Lifelong football fans club", "fan", True),
        ("Founder of a digital growth agency", "digital agency", True),
        ("Digital marketing founder", "marketing digital", True),
        ("Fantasy league founder", "fan", False),
        ("Restaurant critic", "restaurant owner", False),
    ],
)
def test_evidence_terms_tolerate_plurals_and_order_only(
    text: str, term: str, expected: bool
) -> None:
    assert mentions(text, term) is expected


@pytest.mark.parametrize("name", ["Adam B.", "A. Bradley", "Adam", "J Smith"])
def test_abbreviated_individual_names_rejected(
    claim: ProfileClaim, intent: Intent, name: str
) -> None:
    claim.name = name
    claim.name_quote = name
    text = f"{name} is a startup founder in London."
    assert validate_profile(claim, source(text), intent) is None


def test_full_name_with_middle_initial_accepted(claim: ProfileClaim, intent: Intent) -> None:
    claim.name = claim.name_quote = "Alex J. Example"
    assert (
        validate_profile(claim, source("Alex J. Example is a startup founder in London."), intent)
        is not None
    )


@pytest.mark.parametrize(
    "city,state,aliases,location,expected",
    [
        ("New York", "New York", ["NYC", "Brooklyn"], "Cazenovia, New York", False),
        ("New York", "New York", ["NYC", "Brooklyn"], "Brooklyn, New York", True),
        ("New York", "New York", ["NYC"], "New York, New York, United States", True),
        ("Washington", "District of Columbia", ["Washington DC"], "Seattle, Washington", False),
        (
            "Washington",
            "District of Columbia",
            ["Washington DC"],
            "Washington DC-Baltimore Area",
            True,
        ),
        ("London", None, ["Westminster"], "Greater London, England", True),
    ],
)
def test_city_state_homonyms_require_specific_city(
    claim: ProfileClaim,
    intent: Intent,
    city: str,
    state: str | None,
    aliases: list[str],
    location: str,
    expected: bool,
) -> None:
    intent.location.city, intent.location.state = city, state
    intent.location.aliases = aliases
    intent.location.country_code = None
    claim.location = claim.location_quote = location
    claim.location_country_code = None
    text = f"Alex Example is a startup founder in {location}."
    assert (validate_profile(claim, source(text), intent) is not None) is expected


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://www.instagram.com/chefsperxos?hl=en", "https://www.instagram.com/chefsperxos"),
        ("https://uk.linkedin.com/in/alex?trk=x", "https://uk.linkedin.com/in/alex"),
        (
            "https://www.facebook.com/profile.php?id=123",
            "https://www.facebook.com/profile.php?id=123",
        ),
        ("https://public-example.org/team?member=7", "https://public-example.org/team?member=7"),
    ],
)
def test_social_display_parameters_are_canonicalized(url: str, expected: str) -> None:
    assert canonical_url(url) == expected


@pytest.mark.parametrize(
    "url,name,expected",
    [
        ("https://www.duomodubai.com/contact", "Duomo", True),
        ("https://www.palazzoversace.ae/dining", "Palazzo Versace Dubai", True),
        # Conservative: descriptive words must also appear, so this owned site is not assumed.
        ("https://massimos.ae/", "Massimo's Italian Restaurant", False),
        ("https://massimositalian.ae/", "Massimo's Italian Restaurant", True),
        ("https://hunterdigitalmarketing.com/about", "HUNTER Digital", True),
        ("https://www.addresshotels.com/pepe-cucina", "Pepe Cucina", False),
        ("https://digitalmarketing.example/", "Digital Silk", False),
        ("https://silk.example/", "Digital Silk", False),
    ],
)
def test_own_site_requires_distinctive_name_in_host(url: str, name: str, expected: bool) -> None:
    assert name_in_host(url, name) is expected


def business_claim(claim: ProfileClaim) -> ProfileClaim:
    claim.name = claim.name_quote = "Duomo"
    claim.target_type = "business"
    claim.interest_quote = "an authentic Italian restaurant"
    claim.audience_quote = "Book a table"
    claim.location = claim.location_quote = "Dubai"
    claim.location_country_code = None
    claim.contacts = [
        ContactClaim(kind="phone", value="+971 4 278 4800", quote="Call +971 4 278 4800"),
        ContactClaim(kind="email", value="book@duomodubai.com", quote="Email book@duomodubai.com"),
    ]
    return claim


def test_business_contacts_on_own_site_are_published_by_the_business(
    claim: ProfileClaim, intent: Intent
) -> None:
    intent.target_type = "business"
    intent.interest_terms, intent.audience_terms = ["italian"], ["restaurant"]
    intent.location.city, intent.location.aliases = "Dubai", []
    intent.location.country_code = "AE"
    text = (
        "Duomo is an authentic Italian restaurant in Dubai. Book a table. "
        "Call +971 4 278 4800. Email book@duomodubai.com"
    )
    own = validate_profile(
        business_claim(claim), source(text, "https://www.duomodubai.com/"), intent
    )
    assert own is not None
    assert [(link.platform, link.link) for link in own.prospect.social_link] == [
        (Platform.GOOGLE, "https://www.duomodubai.com/"),
        (Platform.PHONE, "tel:+97142784800"),
        (Platform.EMAIL, "mailto:book@duomodubai.com"),
    ]
    hosted = validate_profile(
        business_claim(claim), source(text, "https://www.hotels.example/duomo"), intent
    )
    # A hosting hotel's page is neither the business's website nor its contact source.
    assert hosted is None


@pytest.mark.parametrize("name", ["Startup Founder", "Startup Founders Club", "Founder London"])
def test_account_labels_made_of_query_words_are_not_person_names(
    claim: ProfileClaim, intent: Intent, name: str
) -> None:
    claim.name = claim.name_quote = name
    text = f"{name} is a startup founder in London."
    assert validate_profile(claim, source(text), intent) is None


def test_third_party_listicle_is_not_a_business_website(
    claim: ProfileClaim, intent: Intent
) -> None:
    intent.target_type = "business"
    intent.interest_terms, intent.audience_terms = ["italian"], ["restaurant"]
    intent.location.city, intent.location.aliases = "Dubai", []
    intent.location.country_code = "AE"
    text = (
        "Duomo is an authentic Italian restaurant in Dubai. Book a table. "
        "Call +971 4 278 4800. Email book@duomodubai.com"
    )
    listicle = "https://www.luxurytravel.example/best-italian-restaurants-in-dubai"
    assert validate_profile(business_claim(claim), source(text, listicle), intent) is None


def test_personal_website_requires_the_persons_name_in_host(
    claim: ProfileClaim, intent: Intent
) -> None:
    text = "Alex Example is a startup founder in London."
    assert validate_profile(claim, source(text, "https://alexexample.example/"), intent)
    assert validate_profile(claim, source(text, "https://news.example/alex"), intent) is None


@pytest.mark.parametrize(
    "city,aliases,location",
    [
        ("Washington DC", ["Washington, D.C.", "DC"], "Washington, D.C."),
        ("Washington DC", ["Washington, D.C.", "DC"], "Washington, DC, USA"),
    ],
)
def test_comma_aliases_match_full_location(
    claim: ProfileClaim, intent: Intent, city: str, aliases: list[str], location: str
) -> None:
    intent.location.city, intent.location.state, intent.location.aliases = city, None, aliases
    intent.location.country_code = None
    claim.location = claim.location_quote = location
    claim.location_country_code = None
    text = f"Alex Example is a startup founder in {location}."
    assert validate_profile(claim, source(text), intent) is not None


def test_country_only_query_accepts_city_in_that_country(
    claim: ProfileClaim, intent: Intent
) -> None:
    intent.location.city = intent.location.state = None
    intent.location.country, intent.location.country_code = "India", "IN"
    claim.location = claim.location_quote = "Mumbai, Maharashtra"
    claim.location_country_code = "IN"
    text = "Alex Example is a startup founder in Mumbai, Maharashtra."
    assert validate_profile(claim, source(text), intent) is not None
    claim.location_country_code = None
    assert validate_profile(claim, source(text), intent) is None


@pytest.mark.parametrize(
    "text,term",
    [
        ("I build mobile games", "mobile game"),
        ("we love movies", "movie"),
        ("best cafes", "cafe"),
        ("two cities", "city"),
        ("sports coaches", "coach"),
    ],
)
def test_plural_forms_match(text: str, term: str) -> None:
    assert mentions(text, term)


@pytest.mark.parametrize(
    "url",
    [
        "https://www.facebook.com/story.php?story_fbid=1&id=2",
        "https://www.facebook.com/permalink.php?story_fbid=1&id=2",
        "https://www.facebook.com/photo.php?fbid=1",
        "https://www.facebook.com/photo/?fbid=1",
        "https://www.facebook.com/marketplace",
    ],
)
def test_facebook_content_urls_are_not_profiles(url: str) -> None:
    assert profile_platform(canonical_url(url)) is None


@pytest.mark.parametrize(
    "url,name",
    [
        ("https://www.keller.de/", "M\u00fcller GmbH"),
        ("https://www.timeoutdubai.com/restaurants/best", "Dubai Restaurant"),
        ("https://marketplacereviews.com/ace", "Ace Cafe"),
    ],
)
def test_unrelated_hosts_are_not_own_sites(url: str, name: str) -> None:
    assert not name_in_host(url, name)


@pytest.mark.parametrize(
    "url,name",
    [
        ("https://mueller.example/", "M\u00fcller"),
        ("https://www.muller-bakery.example/", "M\u00fcller Bakery"),
        ("https://7management.me/team", "7 Management"),
        ("https://www.dentalclinic.london/contact-us", "Dental Clinic London"),
        ("https://www.oldstreetdentalclinic.co.uk/", "Old Street Dental Clinic"),
    ],
)
def test_own_sites_still_match(url: str, name: str) -> None:
    assert name_in_host(url, name)


def test_whatsapp_number_requires_an_explicit_whatsapp_label(
    claim: ProfileClaim, intent: Intent
) -> None:
    text = (
        "Alex Example is a startup founder in London. "
        "Alex Example WhatsApp: 07383 338 172. Alex Example office: 020 7946 0958."
    )
    claim.contacts = [
        ContactClaim(
            kind="whatsapp", value="07383 338 172", quote="Alex Example WhatsApp: 07383 338 172"
        ),
        # Unlabelled number claimed as WhatsApp: guessing, so rejected.
        ContactClaim(
            kind="whatsapp", value="020 7946 0958", quote="Alex Example office: 020 7946 0958"
        ),
    ]
    profile = validate_profile(claim, source(text), intent)
    assert profile is not None
    assert [(link.platform, link.link) for link in profile.prospect.social_link[1:]] == [
        (Platform.WHATSAPP, "https://wa.me/447383338172"),
    ]
