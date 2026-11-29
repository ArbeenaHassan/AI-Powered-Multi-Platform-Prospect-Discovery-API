from app.platforms.registry import profile_identity_key
from app.schemas import Platform, Prospect, ValidatedProfile
from app.services.profile_extractor import identity_name
from app.utils.normalizers import normalized

SHARED_MAILBOXES = {"info", "hello", "contact", "support", "sales", "team", "admin", "office"}


def identity_emails(profile: ValidatedProfile) -> set[str]:
    return {
        item.link
        for item in profile.prospect.social_link
        if item.platform == Platform.EMAIL
        and (
            profile.evidence.target_type == "business"
            or item.link.removeprefix("mailto:").split("@")[0].casefold() not in SHARED_MAILBOXES
        )
    }


def same_identity(left: ValidatedProfile, right: ValidatedProfile) -> bool:
    left_key = profile_identity_key(left.source.url)
    right_key = profile_identity_key(right.source.url)
    if left_key == right_key:
        return True
    if identity_name(left) != identity_name(right):
        return False
    if left.evidence.target_type != right.evidence.target_type:
        return False
    # Same name/location/handle is NOT identity proof. Require an explicit cross-link
    # or shared, subject-attributed email; a shared switchboard is not sufficient.
    if (
        left.prospect.location
        and right.prospect.location
        and normalized(left.prospect.location) != normalized(right.prospect.location)
    ):
        return False
    left_emails = identity_emails(left)
    right_emails = identity_emails(right)
    if left_emails & right_emails:
        return True
    return right_key in {profile_identity_key(url) for url in left.identity_links} or left_key in {
        profile_identity_key(url) for url in right.identity_links
    }


def consolidate(profiles: list[ValidatedProfile], limit: int) -> list[Prospect]:
    groups: list[list[ValidatedProfile]] = []
    for profile in sorted(profiles, key=lambda item: (-item.score, item.source.source_id)):
        existing = next(
            (
                group
                for group in groups
                if any(
                    profile_identity_key(member.source.url)
                    == profile_identity_key(profile.source.url)
                    for member in group
                )
            ),
            None,
        )
        if existing is not None:
            continue
        compatible = [
            group for group in groups if all(same_identity(profile, member) for member in group)
        ]
        if len(compatible) == 1:
            compatible[0].append(profile)
        else:
            groups.append([profile])
    prospects: list[Prospect] = []
    for group in groups[:limit]:
        first = group[0].prospect
        links = {link.link: link for member in group for link in member.prospect.social_link}
        prospects.append(
            Prospect(
                name=first.name,
                location=next(
                    (member.prospect.location for member in group if member.prospect.location), None
                ),
                social_link=list(links.values()),
            )
        )
    return prospects
