import unicodedata
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DiscoveryRequest(StrictModel):
    query: str = Field(
        min_length=5,
        max_length=500,
        strict=True,
        examples=["Football lovers in Washington DC in USA"],
    )

    @field_validator("query")
    @classmethod
    def clean_query(cls, value: str) -> str:
        if any(unicodedata.category(char).startswith("C") for char in value):
            raise ValueError("Control and invisible formatting characters are not allowed")
        value = " ".join(value.split())
        if len(value) < 5 or not any(char.isalpha() for char in value):
            raise ValueError("Provide a meaningful audience and location query")
        return value


class Platform(StrEnum):
    GOOGLE = "Google"
    LINKEDIN = "LinkedIn"
    X = "X"
    YOUTUBE = "YouTube"
    INSTAGRAM = "Instagram"
    WHATSAPP = "WhatsApp"
    FACEBOOK = "Facebook"
    EMAIL = "Email"
    THREADS = "Threads"
    PHONE = "Phone"


class SocialLink(StrictModel):
    platform: Platform
    link: str


class Prospect(StrictModel):
    name: str = Field(min_length=1, max_length=200)
    location: str | None
    social_link: list[SocialLink] = Field(min_length=1)


class DiscoveryResponse(StrictModel):
    success: Literal[True] = True
    query: str
    total_prospects: int
    prospects: list[Prospect]
    warnings: list[str] = Field(default_factory=list)


class ErrorDetail(StrictModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(StrictModel):
    success: Literal[False] = False
    error: ErrorDetail


class Location(StrictModel):
    city: str | None
    state: str | None
    country: str | None
    country_code: str | None
    aliases: list[str]


class Intent(StrictModel):
    allowed: bool
    reason: str
    interest: str
    audience: str
    location: Location
    target_type: Literal["individual", "business", "either"]
    interest_terms: list[str]
    audience_terms: list[str]


class SearchResult(StrictModel):
    source_id: int
    url: str
    title: str
    text: str
    discovery_platform: Platform


class ContactClaim(StrictModel):
    kind: Literal["email", "phone", "whatsapp"]
    value: str
    quote: str


class IdentityLinkClaim(StrictModel):
    url: str
    quote: str


class ProfileClaim(StrictModel):
    source_id: int
    name: str
    name_quote: str
    location: str | None
    location_quote: str
    location_country_code: str | None
    organization: str | None
    organization_quote: str
    interest_quote: str
    audience_quote: str
    target_type: Literal["individual", "business"]
    is_profile: bool
    relevant: bool
    contacts: list[ContactClaim]
    identity_links: list[IdentityLinkClaim]


class Extraction(StrictModel):
    profiles: list[ProfileClaim]


class IdentityClaim(StrictModel):
    prospect_id: int
    source_id: int
    same_person: bool
    name_quote: str
    organization_quote: str
    location: str | None
    location_quote: str
    contacts: list[ContactClaim]


class IdentityMatches(StrictModel):
    matches: list[IdentityClaim]


class ValidatedProfile(StrictModel):
    prospect: Prospect
    source: SearchResult
    score: int
    identity_links: list[str]
    # Retained in memory for verification, never written to application logs.
    evidence: ProfileClaim


class DiscoveryOutcome(StrictModel):
    profiles: list[ValidatedProfile]
    prospects: list[Prospect]
    warnings: list[str]
