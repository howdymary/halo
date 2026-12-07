# GPU price and evidence coverage

The initial audit found 489,641 price candidates and three qualified archived
evidence records, but no verified historical seven-day forecasting joins.
Collection and the reference pilot are implemented; no model improvement has
been measured.

| Retained input | Audit result |
|---|---|
| Upstream prices | 436 Parquet snapshots; 8,401,376 source rows scanned; 486,341 selected A100/H100 rows across AWS, Azure, GCP, Lambda, Nebius and Runpod |
| Legacy benchmark | 3,204 date-only collector medians, kept separate from exact contracts |
| Archived price index | August 24 capture: 295 offers across 34 providers; 96 A100/H100 candidates have unverified historical units and incomplete contracts |
| Provider rate cards | 37 review candidates; missing region, allocation or column identity prevents numeric-label promotion |
| Evidence audit | 2,266 candidates; three reviewed archived source bodies qualify as evidence, with training/release rights still pending |
| Joined cases | Zero qualified price records, origin packets or social training cases; 32,800 contract/origin pairs lack qualified history |
| Historical X query checks | 2,040 returned posts across 106 bounded calls; 99 fall outside requested intervals and are quarantined |

All October partition dates exist, so missing files alone do not explain the
gap. Of the 436 retained objects, 196 were modified after their labeled date.
Current S3 integrity metadata verifies the retrieved object, not its historical
public availability. The remaining objects also need independent availability
proof before use in a historical forecast. Archived page capture dates and
announced effective dates remain separate; a future price column cannot become
the observed price on its earlier page-capture date.

The private audit contains immutable raw inputs, normalized candidates,
contract/date coverage, gap rows and a hash manifest. Its 750 artifacts occupy
about 1.99 GB; large source/data files remain outside git. The manifest covers
749 files and has SHA256
`eb9f18a944dd0cf2f25a0a105616b58647b2279c6c5f59efee4e6825277c842b`.
Private volume: `halo-competition-howdymary`, prefix
`/social-forecast/halo-social-forecast-v1/audits/audit-1796617847576418551`.

## X attention feed

The expanded feed contains 1,886 distinct posts from 2,140 source records and
1,063 authors. Of these, 175 meet an exploratory attention threshold and 142
also match rental-price or capacity terms. The thresholds are at least 100
likes, 25 reposts, or 10,000 views. Text matching still needs semantic review.
Forty posts have unknown interaction counts; they remain null.

Counters were captured on December 7 UTC. They do not describe how popular an
old post was before its forecast cutoff. The feed preserves short excerpts,
original links and whole captured metric snapshots. Raw bodies, edit references
and capture provenance stay private. High engagement prioritizes review; future
paired forecasts must establish any predictive value. Daily intake now keeps
two broad and two engagement-filtered searches as separate strata.

## Prospective operation

The deployed Modal app `halo-gpu-social-study` captures prices and news metadata
at 17:30 UTC, attempts issuance at 19:10, and settles matured labels at 00:10.
One shared worker serializes writes. The X heartbeat runs at 09:00 Pacific and
depends on desktop availability. Missed runs remain gaps. The first live price
response contained 617 offers but advertised a December 5 snapshot; zero rows
qualified as fresh. The first live GDELT request failed and was recorded.

The operational pilot is locked for eight on-demand contracts across AWS and
Azure, with 55 daily origins from December 8 through January 31. Its first
seven-day target could mature on December 16 UTC if the required captures and
issuance succeed. Reference code and numerical settings are frozen; missing
history uses a flagged fallback. This pilot permits no confirmatory claim.

The draft main study proposes 26 weekly origins from February 7 through August
1, with analysis no earlier than August 10. Before registration it requires
qualified history, at least three providers, sufficient price variation, actual
frozen base/trained artifacts, and a development power assessment. Assess a
separate spot or marketplace cohort because stable on-demand rate cards may
give persistence little forecasting error to improve.

The remaining work is to obtain independent historical price-vintage proof,
resolve missing contract fields and source rights, add a third qualified
provider, annotate permitted evidence, and train matched price-only/social
models. New captures can support future cases; they cannot repair old cutoffs
by backdating observation times.

## Verification and limits

The required Halo image passed Ruff and all 196 tests. The feed also passed
browser checks for filtering all posts, author search, pagination and narrow
layout. Raw source retrieval does not establish source truth or reuse rights.
Protected existing outcome panels were not changed. No public release or new
training result is claimed.

The Firecrawl lifetime limit is 6,000 gross credits, including a conservative
175-credit initial debit. The prospective ledger confirms 20 credits spent,
zero open holds, and 5,805 credits remaining under its 5,825-credit cap. Daily
spending is capped at 40. Refunds do not expand these limits. Modal and Firecrawl
are the substantive platforms used in this phase; the track remains ft-hf on
Qwen/Qwen3.5-4B.
