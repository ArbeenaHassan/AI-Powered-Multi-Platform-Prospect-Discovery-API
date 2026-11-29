# AI-Powered Multi-Platform Prospect Discovery API

A Python 3.12 / FastAPI service that turns a natural-language query such as
*"Football lovers in Washington DC in USA"* into a structured list of real,
publicly indexed prospects, with their social profiles and published contact details.

**Live API:** <https://prospect-discovery.onrender.com/docs> (Swagger UI; authorize
with the `X-API-Key` shared privately with evaluators. The free instance may take
about a minute to wake up on the first request.)

```http
POST http://localhost:4000/prospect-discovery
Content-Type: application/json

{"query": "Football lovers in Washington DC in USA"}
```

**Design principle: evidence over volume.** The LLM interprets the query and
proposes evidence; deterministic code then accepts a prospect only if the name,
interest, audience, location and every contact are quoted **verbatim** from an
authorized search result. Nothing is generated, guessed, scraped from private pages,
or obtained by bypassing authentication.

---

## Contents

1. [Quick start](#1-quick-start)
2. [API](#2-api)
3. [Actual live results](#3-actual-live-results)
4. [Architecture and project structure](#4-architecture-and-project-structure)
5. [Discovery sources and supported platforms](#5-discovery-sources-and-supported-platforms)
6. [Relevance, consolidation and contact validation](#6-relevance-consolidation-and-contact-validation)
7. [Reliability, rate limits and caching](#7-reliability-rate-limits-and-caching)
8. [Security and responsible use](#8-security-and-responsible-use)
9. [LLM comparison and recommendation](#9-llm-comparison-and-recommendation)
10. [Testing and verification](#10-testing-and-verification)
11. [Deployment](#11-deployment)

---

## 1. Quick start

Requires Python 3.12 (pinned in [.python-version](.python-version)).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --require-hashes -r requirements.lock
Copy-Item .env.example .env          # then add your keys to .env (never commit it)
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 4000 --workers 1 --no-proxy-headers --log-config logging.json
```

Open **http://localhost:4000/docs** for interactive Swagger documentation.

### Free API keys (no credit card)

| Key | Where | Free allowance |
|---|---|---|
| `GEMINI_API_KEY` | [Google AI Studio](https://aistudio.google.com/apikey) - use a Free Tier project | Free-tier rate limits; account/region eligibility applies |
| `TAVILY_API_KEY` | [Tavily dashboard](https://app.tavily.com) - Researcher plan | 1,000 search credits / month |
| `YOUTUBE_API_KEY` (optional) | [Google Cloud](https://console.cloud.google.com/apis/library/youtube.googleapis.com) - enable YouTube Data API v3, create an API key restricted to it | 100 channel searches / day |
| `DISCOVERY_API_KEY` | Generate yourself: `python -c "import secrets; print(secrets.token_urlsafe(32))"` | Protects your deployed endpoint |

A cold discovery request uses 9-14 Tavily credits (9 platform searches plus up to
5 enrichment look-ups), so the free plan supports roughly 70 cold requests a month.
Quota exhaustion returns an explicit error; nothing silently switches to a paid plan.
Gemini free-tier prompts may be used by Google to improve its products, so the
service only ever sends the query and public search snippets.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` / `SEARCH_PROVIDER` | `gemini` / `tavily` | Selected providers (`openai` / `brave` also supported) |
| `GEMINI_MODEL` / `GEMINI_FALLBACK_MODEL` | `gemini-3.5-flash-lite` / `gemini-3.6-flash` | Primary model and same-provider fallback (blank disables) |
| `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_FALLBACK_MODEL` | - / `gpt-6.1-terra` / - | Optional paid alternative |
| `BRAVE_SEARCH_API_KEY`, `BRAVE_STORAGE_ALLOWED` | - / `false` | Optional alternative search; caching only with storage rights |
| `DISCOVERY_API_KEY` | - | Optional locally; **required (>= 32 chars) in production** |
| `ENVIRONMENT` | `development` | `production` fails closed without keys or with wildcard hosts |
| `ALLOWED_HOSTS` | `localhost,127.0.0.1,testserver` | Explicit `Host` header allow-list |
| `RESULTS_PER_SEARCH`, `MAX_CANDIDATES`, `MAX_PROSPECTS` | 10, 60, 25 | Discovery bounds |
| `ENRICHMENT_PROSPECTS` | 5 | Prospects enriched with one extra look-up each (0 disables) |
| `REQUEST_TIMEOUT_SECONDS`, `RATE_LIMIT_PER_MINUTE`, `MAX_ACTIVE_REQUESTS` | 120, 10, 2 | Deadlines and admission control |
| `CACHE_TTL_SECONDS`, `CACHE_MAX_ENTRIES` | 300, 100 | In-memory caching |

---

## 2. API

### Request

```powershell
$body = @{ query = "Startup founders in London UK" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:4000/prospect-discovery `
  -ContentType application/json -Headers @{ "X-API-Key" = $env:DISCOVERY_API_KEY } -Body $body
```

`X-API-Key` is required whenever `DISCOVERY_API_KEY` is set (always in production);
Swagger's **Authorize** button accepts it. The body must be JSON `{"query": "..."}`
with 5-500 printable characters and no other fields.

### Response

```json
{
  "success": true,
  "query": "Dental clinics in London UK",
  "total_prospects": 1,
  "prospects": [
    {
      "name": "Old Street Dental Clinic",
      "location": "London, EC1V 9HX",
      "social_link": [
        {"platform": "Google", "link": "https://www.oldstreetdentalclinic.co.uk/"},
        {"platform": "Phone", "link": "tel:+442072535982"},
        {"platform": "Email", "link": "mailto:info@oldstreetdentalclinic.co.uk"}
      ]
    }
  ],
  "warnings": []
}
```

This is a real result from a 2026-11-29 live query (truncated to one of five prospects).

Output rules, as specified by the assessment:

- `name` is required and copied verbatim from the source; `location` is the observed
  location text, or `null`.
- `social_link` is always an array of `{platform, link}` using the assessment's
  platform names: `Google`, `LinkedIn`, `X`, `YouTube`, `Instagram`, `WhatsApp`,
  `Facebook`, `Email`, `Threads`.
- Email and phone details are inside `social_link` (rule 6). Emails use `mailto:`,
  WhatsApp uses `https://wa.me/<number>`.
- **Phone numbers use `"platform": "Phone"` with an E.164 `tel:` link.** The
  assessment requires phones in `social_link` but defines no phone platform name.
  Omitting phones would break rule 6, and relabelling a plain phone as `WhatsApp`
  would claim the number uses WhatsApp - the kind of guess Section 4 forbids. A
  `WhatsApp` link is emitted only when the source itself publishes one.
- `warnings` lists platforms whose search failed for this request, so partial
  coverage is never presented as complete. An empty list means every source answered.

An empty `prospects` array means *no sufficiently evidenced match in this bounded
search*, not that no such people exist.

**Relevance and verification in the response.** The specified output structure has no
relevance or confidence field, so relevance is enforced as a filter rather than a
score: every returned prospect has passed the interest, audience, location, identity
and authenticity checks in [Section 6](#6-relevance-consolidation-and-contact-validation),
and anything that fails is excluded. Within a prospect:

- **Verified from source text:** the name, the location and every Email, Phone and
  WhatsApp value are quoted verbatim from the indexed public page or official API
  record they come from; each profile link is the source URL itself.
- **Validated inference:** when one prospect carries links from several platforms,
  combining them is an identity inference, made only on strong signals (same profile,
  an explicit "official" cross-link, a shared personal email, or the same full name
  *and* organization with no conflicting location). Phone numbers are normalized to
  international format; nothing else is transformed.

### Errors

Every error has the same shape and a request ID matching the `X-Request-ID` header:

```json
{"success": false, "error": {"code": "unauthorized", "message": "A valid X-API-Key header is required", "request_id": "..."}}
```

| HTTP | Meaning |
|---|---|
| 400 | Repeated `Content-Type` or `Content-Encoding` header (ambiguous request) |
| 401 | Missing or invalid `X-API-Key` |
| 408 / 413 / 415 | Body read timeout / body over 4 KB / non-JSON or compressed body |
| 422 | Invalid body, meaningless or disallowed query, or model refusal |
| 429 | Per-client rate limit or concurrent capacity reached (`Retry-After: 60`) |
| 499 | Client disconnected; in-flight discovery was cancelled |
| 502 | LLM unavailable or returned invalid structured data |
| 503 | Provider keys not configured, or every platform search failed |
| 504 | 120-second discovery deadline exceeded |
| 500 | Unexpected error (no internal details are returned) |

---

## 3. Actual live results

Final cold run of the submitted build on **2026-11-29** through the real
authenticated endpoint ([scripts/verify_live.py](scripts/verify_live.py)), using
Gemini 3.5 Flash-Lite, Tavily basic search and the official YouTube Data API.

| Test query | Prospects | Platforms returned | Time |
|---|---:|---|---:|
| Football lovers in Washington DC in USA | 1 | LinkedIn | 19.8 s |
| Digital marketing agency owners in New York USA | 3 | LinkedIn | 31.9 s |
| Startup founders in London UK | 5 | LinkedIn, X | 25.1 s |
| Cricket lovers in Ahmedabad India | 1 | LinkedIn | 22.3 s |
| Restaurant owners in Dubai UAE | 1 | LinkedIn | 18.0 s |

All requests returned HTTP 200 with no platform warnings. A London founder was
consolidated into one prospect across X and LinkedIn. In other live runs, agency
owners were also consolidated with their own agency websites and published phone
numbers (see [docs/verification.txt](docs/verification.txt)).

**Other platforms, from targeted live queries on the same pipeline:**

| Platform | Live query | Result |
|---|---|---|
| YouTube | Cricket YouTubers in Ahmedabad India | A creator channel whose own description names the person, "Ahmedabad, Gujarat, India" and cricket content (official YouTube Data API) |
| Instagram, Threads, Facebook | Car rental companies in Dubai UAE | 10 businesses, several merged across Facebook, Instagram, X, Threads and their own websites |
| Email, Phone | Dental clinics in Ahmedabad India | A clinic with its website, Facebook page, 2 phone numbers and 2 emails published on its own pages |
| WhatsApp | (several business queries) | None found: businesses usually expose WhatsApp as a button that search snippets omit, so this path is covered by tests only |

Live hardening checks: a repeated `Content-Type` header returned 400 and a query
targeting people by religion returned 422 without any search.

**Results vary between runs.** Search ranking and LLM proposals differ each time,
and few public profiles state an interest like "football lover in DC" explicitly;
weak candidates are rejected rather than guessed, so the enthusiast queries can
return zero prospects on some runs. Earlier runs, counts and every defect found
along the way are recorded in [docs/verification.txt](docs/verification.txt).

- Server log of the final run (token counts, timings, request IDs; no personal
  data): [docs/logs/live-run-2026-11-29.log](docs/logs/live-run-2026-11-29.log).
- Swagger screenshot: [docs/screenshots/swagger.png](docs/screenshots/swagger.png).

Results are authorized search-index evidence, not independently verified identity,
consent or contact deliverability. Review before outreach.

---

## 4. Architecture and project structure

```text
POST /prospect-discovery
  -> body size/type checks -> API-key auth -> rate limit + capacity admission
  -> QueryService       LLM -> {interest, audience, city/state/country, target type, terms}
  -> SearchService      9 platform searches (paced 1 req/s, 1 bounded retry each);
                        YouTube via the official Data API when a key is configured
  -> RelevanceService   one batched LLM call proposes verbatim evidence per result
  -> profile_extractor  deterministic checks: own URL, name, quotes, location, contacts
  -> EnrichmentService  1 look-up per top prospect: other own profiles + contacts
  -> deduplication      conservative identity merge
  -> Pydantic-validated JSON response
```

```text
app/
  main.py                  FastAPI app, lifecycle, auth, deadlines, disconnect handling
  config.py                Validated settings; production fails closed
  schemas.py               Strict request/response, intent and evidence models
  security.py              Streaming body limits, safety headers, admission control
  errors.py
  platforms/               One module per platform (independent, pluggable)
    base.py                ProfileAdapter: search query + public-profile URL rules
    google.py linkedin.py x_platform.py youtube.py instagram.py
    facebook.py threads.py whatsapp.py email.py
    registry.py            Adapter registration, URL -> platform, canonical identity keys
  services/
    query_service.py       Natural-language query understanding
    search_service.py      Tavily / Brave search transport, pacing, retries
    youtube_service.py     Official YouTube Data API v3 channel discovery
    relevance_service.py   Evidence classification prompt + deterministic relevance
    profile_extractor.py   Profile and contact validation
    enrichment_service.py  Cross-platform profile and contact enrichment
    deduplication_service.py  Identity resolution and consolidation
    prospect_service.py    Orchestration, single-flight, caches
    llm_service.py         Provider-neutral structured LLM interface + OpenAI
    gemini_service.py      Gemini JSON-Schema integration with fallback model
  utils/
    validators.py          URL safety, email, phone (libphonenumber), WhatsApp, names
    normalizers.py         Unicode normalization, phrase/term matching, domain matching
scripts/  verify_live.py (live evidence capture)  smoke_api.py (deployment smoke test)
tests/    unit, contract and full-pipeline tests (no network)
```

**Adding a platform:** create `app/platforms/<name>.py` exposing `ADAPTER`
(hosts, public-profile path pattern, search filter; override methods for special
rules as [linkedin.py](app/platforms/linkedin.py) and
[facebook.py](app/platforms/facebook.py) do) and register it in
[registry.py](app/platforms/registry.py). Search providers are likewise swappable
behind `SearchService`, LLM providers behind `StructuredLLM`.

---

## 5. Discovery sources and supported platforms

All discovery uses **authorized search APIs** (Tavily by default, Brave optional).
No platform page is fetched directly, no login is used, and no private data is
accessed; BeautifulSoup only cleans HTML from API-supplied snippets.

| Platform | How it is discovered | What is accepted | Limitation |
|---|---|---|---|
| Google | General web search (see note) | The subject's **own** website - its host must carry the subject's name | Articles, listings, directories and data brokers are rejected |
| LinkedIn | Domain-filtered search, incl. regional hosts (`uk.`, `ae.`) | `/in/` people, `/company/` businesses | Unindexed or private profiles are invisible |
| X | Domain-filtered search (x.com, twitter.com) | Public user handles | Posts and native X search API not used |
| YouTube | **Official YouTube Data API v3** channel search (`type=channel` + channel details) when `YOUTUBE_API_KEY` is set; otherwise domain-filtered web search | Channel handles and `/channel/UC...` pages, using the channel's own title, description and country | Web search alone returns only videos (20/20 `/watch` pages in probes), which are rejected; free quota is 100 searches/day, and exhaustion is reported as a platform warning |
| Instagram | Domain-filtered search | Public profile roots | Posts, reels and login pages excluded |
| Facebook | Domain-filtered search | Profiles, pages, numeric-ID profiles | Groups, events and posts excluded |
| Threads | Domain-filtered search (.net/.com) | Public `@handle` pages | - |
| WhatsApp | Searches for published click-to-chat links | `wa.me` links, or numbers the source explicitly labels "WhatsApp", attributed to the subject | Never inferred from an unlabelled phone number. **No live result yet:** businesses usually expose WhatsApp as a button, which indexed snippets omit; tested with unit tests only |
| Email | Searches for published contact pages | Addresses quoted with the subject, or on the business's own site | Format-validated only, not deliverability-checked |

**Google note.** Google's [Custom Search JSON API](https://developers.google.com/custom-search/v1/overview)
is closed to new customers and is being discontinued on January 1, 2027, and
scraping Google results would breach its terms. "Google" discovery (publicly
indexed profiles and websites) is therefore served by Tavily's independent web
index, and the `Google` platform label marks the subject's own website, as the
assessment's output format requires.

**Native social APIs** for people search are not publicly available (LinkedIn,
Instagram, Facebook, Threads) or are paid and restricted (X); the assessment allows
"permitted search APIs", so each platform is reached through domain-filtered search
of public indexed pages.

---

## 6. Relevance, consolidation and contact validation

### Query understanding

Real Gemini output for the assignment's example query (live, 2026-11-29):

```json
{
  "interest": "Football",
  "audience": "Football lovers",
  "location": {
    "city": "Washington",
    "state": "District of Columbia",
    "country": "United States",
    "country_code": "US",
    "aliases": ["Washington DC", "Washington, D.C."]
  },
  "target_type": "individual",
  "interest_terms": ["football", "soccer", "football fan", "football club"],
  "audience_terms": ["fan", "supporter", "player", "coach", "enthusiast"]
}
```

This matches the assignment's expected understanding, plus fields the pipeline
uses downstream: city aliases (so "Washington DC" and "Washington, D.C." both
match), an ISO country code, and literal evidence terms used for search and for
deterministic relevance checks. All five test queries produce the expected
audiences ("Digital marketing agency owners", "Startup founders", "Cricket
lovers", "Restaurant owners") with correct city, state and country.

The LLM returns a strict schema: interest, audience, city/state/country plus ISO
country code, city aliases (abbreviations and boroughs only), target type
(`individual`/`business`), and literal evidence terms. Meaningless queries and
requests for private lookups, minors, stalking or sensitive traits are refused
(HTTP 422). Targeting people by sensitive traits or as minors is also enforced in code, on
the raw query and the model's interpretation of the audience, so a rephrased
query cannot talk the model past the policy. Businesses serving such groups
(clinics, children's dentists, bookstores) remain allowed. Search phrases are generated deterministically from this intent - no
hardcoded queries.

### Evidence-based relevance

The LLM sees each search result as untrusted data and may only reference it by
`source_id`; it never supplies URLs. A prospect is accepted only when code confirms:

- The URL is a public profile on a supported platform, or the subject's own website.
- The name occurs in the source and is a full name: abbreviations ("Adam B.") and
  account labels built from query words ("Cricket Fan") are rejected.
- Interest and audience quotes are verbatim (ignoring only Unicode form, case and
  whitespace) and contain the intent's terms
  (plural- and word-order-tolerant).
- The observed location is quoted verbatim, matches the requested **city** in its
  most specific component (so "Cazenovia, New York" is not New York City and
  "Seattle, Washington" is not Washington DC), and its country does not conflict.

### Consolidation (same person across platforms)

Profiles merge only on strong identity evidence, never on name alone:

1. Same canonical profile (X/Twitter and mobile/desktop aliases collapse; tracking
   parameters such as `?hl=en` are removed).
2. An explicit "official profile" cross-link quoted from the source.
3. A shared, subject-attributed personal email (shared mailboxes do not count).
4. **Enrichment:** for each top prospect with a quoted organization, one look-up
   searches `"<full name>" <organization> <city>`. A result attaches only if it
   repeats the **same full name and same organization** verbatim, its location does
   not conflict, it adds at most one link per platform, and - for websites - the
   host carries the organization's name (shortest path preferred, so `/about` beats
   a blog post).

Different people with the same name stay separate; people and businesses never
merge; every member of a merged group must match every other member.

### Public contact information

Only contacts quoted verbatim in the source text are kept:

- Individuals: the quote must contain both the person's name and the contact.
- Businesses: contacts may also come from the business's **own** website (host
  carries its name). Hotel, mall, directory or platform pages hosting the business
  never qualify.
- Emails are syntax-validated, phones are validated and normalized to E.164 with
  libphonenumber (using the query's country), WhatsApp links must be `wa.me` with a
  valid number, or a number the quoted text itself labels "WhatsApp". Nothing is
  inferred, completed or guessed.

---

## 7. Reliability, rate limits and caching

- **Independent failures:** each platform search fails on its own and is reported
  in `warnings`; the request fails (503) only when every search fails. Enrichment
  failures keep the validated prospects and add a warning.
- **Timeouts and retries:** explicit HTTP timeouts; one bounded retry for 429/5xx
  honoring `Retry-After` (max 5 s); Gemini falls back to `gemini-3.6-flash` on
  failure, but never on a safety refusal; 120-second end-to-end deadline.
- **Cancellation:** if the client disconnects, the in-flight discovery is cancelled
  so it stops consuming quota and capacity.
- **Rate limiting:** search calls paced to 1/s; 10 requests/min per client;
  2 concurrent discoveries; single-flight execution bounds provider spend.
- **Caching:** complete results and parsed intents are cached in memory for 5 minutes
  (100 entries, keyed by SHA-256 of the query). Cache hits are served without waiting
  for in-flight work. Partial results are never cached.
- **Scale:** controls are in-process, so run a single worker; multi-instance
  deployments would move limits and caches to Redis or an API gateway.

---

## 8. Security and responsible use

- Secrets only in environment variables (`SecretStr`) and sent only in request
  headers (never URLs), `.env` is Git-ignored;
  production refuses to start without provider keys, a 32+ character API key, or
  with wildcard hosts. API keys are compared in constant time.
- Outbound requests go only to fixed provider endpoints; result URLs are never
  fetched (no SSRF surface), redirects are disabled, proxies from the environment
  are ignored.
- Request bodies are capped at 4 KB (including chunked streams), read within 10 s,
  must be uncompressed JSON, and must match a strict schema; repeated content headers
  are rejected so no parser ambiguity reaches the app.
- Search text is treated as untrusted data in prompts, and every LLM claim is
  re-checked against the source text, which defeats prompt-injected fake profiles.
- URLs are validated (http/https, no credentials, no IPs or internal hosts, no
  path traversal), and search-operator characters are stripped from LLM-derived
  search phrases.
- Logs contain request IDs, error categories, token counts and timings - never
  keys, queries, names or contacts. Error responses never expose internals.
- Responses carry `Cache-Control: no-store`, `X-Content-Type-Options: nosniff` and
  `Referrer-Policy: no-referrer`; hosts are allow-listed; forwarded headers are
  not trusted.
- Dependencies are hash-pinned ([requirements.lock](requirements.lock)) and audited
  with pip-audit; code is scanned with Bandit.
- Public data is not consent to marketing: respect platform terms, privacy and
  anti-spam law, and opt-outs.

---

## 9. LLM comparison and recommendation

Prices from official provider pages, checked 2026-11-28/29, USD per 1M tokens
(standard tier, excluding caching discounts).

| Provider / model | Input / output price | Context window | Structured JSON | Speed | Fit for this service |
|---|---|---|---|---|---|
| **Google Gemini 3.5 Flash-Lite** (selected) | Free tier; paid $0.30 / $2.50 | 1,048,576 in / 65,536 out | JSON Schema (`responseJsonSchema`) | **Measured:** 1.1-8.2 s per call | Built for high-volume extraction; free tier; met all evidence checks live |
| Google Gemini 3.6 Flash (fallback) | Free tier; paid $0.75 / $3.75 (rises 2027-01-01) | 1M in / 64K out | JSON Schema | Provider: balanced speed/intelligence (not measured) | Stronger same-provider fallback |
| OpenAI GPT-6.1 Terra (implemented alternative) | $1.00 / $5.00 | 1,050,000 | Strict structured outputs | Provider: fast, efficient (not measured) | Paid alternative with fallback `gpt-5.4-mini` |
| OpenAI GPT-5.4 mini | $0.75 / $4.50 | 400,000 | Strict structured outputs | Provider: low latency (not measured) | Cost-oriented paid option |
| Anthropic Claude Haiku 5.5 | $0.10 / $0.50 (prompts <= 100k) | 1M | `output_config.format` | Provider: fastest Claude tier (not measured) | Lowest paid token price; adapter not implemented |

Older budget models were excluded: OpenAI marks GPT-4.1 mini and GPT-5 mini
deprecated, and Google limits Gemini 2.5 Flash-Lite to existing users.

### Final recommendation

| Item | Value |
|---|---|
| Provider / model | **Google Gemini, `gemini-3.5-flash-lite`** |
| Fallback | `gemini-3.6-flash` (same provider, automatic on failure, never on refusal) |
| Measured input tokens / request | ~9,000-25,000 (intent ~380; evidence classification 8,200-19,700; enrichment 400-5,100) |
| Measured output tokens / request | ~500-3,000 |
| LLM cost / request | **$0 on the free tier**; ~$0.004-$0.015 at paid rates |
| Search cost / request | 9-14 Tavily credits: free up to 1,000/month, then $0.008/credit (~$0.07-$0.11) |
| Response time | **Measured 12-36 s end-to-end** per cold request (3 LLM calls + 9-14 searches paced at 1/s); cache hits return immediately |
| Why | Lowest cost (free) with the speed and structured-output reliability the task needs; accuracy is enforced by deterministic checks rather than a larger model |

Accuracy was not benchmarked across providers (no labelled dataset); the
measured figures above are from the live runs, and provider-stated speeds are
labelled as such. A fair benchmark would run each model on the same labelled
queries and compare evidence-supported precision, false merges, schema failures
and p50/p95 latency.

### Balancing accuracy, speed and cost

- **Deterministic validation instead of LLM judgement** for URLs, quotes, names,
  locations, contacts and identity - the LLM only proposes, so a small model suffices.
- **Few, batched calls:** one intent call, one classification call for all results,
  one enrichment call for all prospects.
- **Compact inputs:** snippets cleaned and capped at 1,800 characters, non-profile
  URLs dropped before the LLM sees them, minimal reasoning.
- **Caching:** intent and complete results cached for 5 minutes; repeats cost nothing.
- **Cheap search:** Tavily basic depth (1 credit), no AI answers or raw-page extraction.
- **Escalate selectively:** use the fallback or a larger model only on failure.

Sources: [Gemini 3.5 Flash-Lite](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite),
[Gemini 3.6 Flash](https://aistudio.google.com/docs/models/gemini-3.6-flash),
[Gemini structured output](https://aistudio.google.com/docs/structured-output),
[Gemini billing](https://aistudio.google.com/docs/billing),
[GPT-6.1 Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra),
[GPT-5.4 mini](https://developers.openai.com/api/docs/models/gpt-5.4-mini),
[Claude models](https://platform.claude.com/docs/en/models/overview),
[Claude pricing](https://platform.claude.com/docs/en/about-claude/pricing),
[Tavily credits](https://docs.tavily.com/documentation/api-credits),
[Brave Search API](https://brave.com/search/api/).

---

## 10. Testing and verification

```powershell
.\.venv\Scripts\python.exe -m pip install --require-hashes -r requirements-dev.lock
.\.venv\Scripts\python.exe -m pytest --cov=app        # 230 tests, ~96% coverage
.\.venv\Scripts\python.exe -m ruff check app tests scripts
.\.venv\Scripts\python.exe -m ruff format --check app tests scripts
.\.venv\Scripts\python.exe -m mypy app scripts        # strict
.\.venv\Scripts\python.exe -m bandit -r app scripts -q
.\.venv\Scripts\python.exe -m pip_audit -r requirements.lock --disable-pip
```

Tests never touch the network. They run the full HTTP pipeline for all five
assignment queries with both provider pairs, and cover fabricated sources, injected
contacts, wrong geography, city/state homonyms, abbreviated and generic names,
same-name collisions, ambiguous and transitive merges, URL safety, directory and
article rejection, enrichment identity rules, provider failures, model fallback and
refusal, quotas, deadlines, client disconnects, caching, body limits, auth, rate-limit
recovery and bounded client tracking, retry exhaustion, cache expiry, Unicode name forms
and internationalized domains.
[tests/test_prospect_discovery.py](tests/test_prospect_discovery.py) holds the
end-to-end API tests.

Live checks (use your keys and quota):

```powershell
.\.venv\Scripts\python.exe -m scripts.smoke_api --require-auth   # no provider calls
.\.venv\Scripts\python.exe -m scripts.verify_live                # 5 real queries -> evidence/
```

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs all
quality gates and starts the production command in development and production
modes for smoke checks.

---

## 11. Deployment

**Deployed at:** <https://prospect-discovery.onrender.com>
(endpoint `POST /prospect-discovery`, docs at `/docs`, health at `/health`).
A live `POST /prospect-discovery` request for "Football lovers in Washington DC in USA"
returned HTTP 200 with a real, evidence-validated LinkedIn prospect.

[render.yaml](render.yaml) deploys the service on Render's native Python runtime:

1. Push this repository to GitHub.
2. In Render: **New -> Blueprint**, select the repository.
3. Enter `GEMINI_API_KEY`, `TAVILY_API_KEY`, optionally `YOUTUBE_API_KEY`, and
   `ALLOWED_HOSTS=<your-service>.onrender.com`. Render generates `DISCOVERY_API_KEY`.
4. Deploy, then verify:
   `python -m scripts.smoke_api --base-url https://<your-service>.onrender.com --require-auth`.

The build installs the hash-verified lock; the start command is the same
`uvicorn` command verified locally and in CI. Render terminates HTTPS. Behind
Render's proxy all clients may share one rate-limit bucket because forwarded
headers are deliberately not trusted; the API key is the access control. The free
plan sleeps when idle, so the first request after a pause is slower.

Share the demo `DISCOVERY_API_KEY` with evaluators privately and rotate it afterwards.
