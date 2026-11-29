from app.platforms.registry import profile_platform
from app.schemas import (
    ContactClaim,
    Intent,
    Platform,
    ProfileClaim,
    Prospect,
    SearchResult,
    SocialLink,
    ValidatedProfile,
)
from app.services.relevance_service import is_relevant
from app.utils.normalizers import contains, display_name, name_in_host, normalized, quoted
from app.utils.validators import (
    public_email,
    public_phone,
    public_whatsapp,
    safe_url,
    whatsapp_number,
)


def validated_contacts(
    name: str,
    contacts: list[ContactClaim],
    source: SearchResult,
    region: str | None,
    own_site: bool = False,
) -> list[SocialLink]:
    """Keep well-formed contacts quoted verbatim with the subject's name, or published on
    the subject business's own website (where every listed contact is the business's)."""
    links: list[SocialLink] = []
    for contact in contacts[:10]:
        if (
            not quoted(contact.quote, source.text)
            or not (own_site or contains(contact.quote, name))
            or not contains(contact.quote, contact.value)
        ):
            continue
        link: str | None
        match contact.kind:
            case "email":
                link = public_email(contact.value)
                platform = Platform.EMAIL
            case "phone":
                link = public_phone(contact.value, region)
                platform = Platform.PHONE
            case "whatsapp":
                # A plain number counts only when the quote itself labels it WhatsApp.
                link = public_whatsapp(contact.value) or (
                    whatsapp_number(contact.value, region)
                    if contains(contact.quote, "whatsapp")
                    else None
                )
                platform = Platform.WHATSAPP
        if link and not any(existing.link == link for existing in links):
            links.append(SocialLink(platform=platform, link=link))
    return links


def validate_profile(
    claim: ProfileClaim, source: SearchResult, intent: Intent
) -> ValidatedProfile | None:
    platform = profile_platform(source.url)
    if platform is None or platform == Platform.WHATSAPP:
        return None
    name = claim.name.strip()
    # "Google" results must be the subject's OWN website, never an article or listing about it.
    if platform == Platform.GOOGLE and not name_in_host(source.url, name):
        return None
    if not is_relevant(claim, source, intent):
        return None
    shown_name = display_name(name)
    if not shown_name:
        return None
    links = [SocialLink(platform=platform, link=source.url)]
    own_site = (
        claim.target_type == "business"
        and platform == Platform.GOOGLE
        and name_in_host(source.url, name)
    )
    for contact in validated_contacts(
        name, claim.contacts, source, intent.location.country_code, own_site
    ):
        if contact.link not in {existing.link for existing in links}:
            links.append(contact)
    identity_links: list[str] = []
    for identity in claim.identity_links[:10]:
        url = safe_url(identity.url)
        if (
            url
            and quoted(identity.quote, source.text)
            and contains(identity.quote, name)
            and contains(identity.quote, identity.url)
            and any(contains(identity.quote, signal) for signal in ("official", "my profile"))
            and profile_platform(url) not in {None, Platform.GOOGLE, Platform.WHATSAPP}
        ):
            identity_links.append(url)
    return ValidatedProfile(
        prospect=Prospect(name=shown_name, location=claim.location, social_link=links),
        source=source,
        score=3 + int(bool(claim.location)) + int(len(links) > 1),
        identity_links=identity_links,
        evidence=claim,
    )


def identity_name(profile: ValidatedProfile) -> str:
    return normalized(profile.prospect.name)
