# Council Direction Review — Full Fund Analysis Layer

## Question

Should the research layer expand from the 47-fund smoke queue to the full
2,091-fund history / 752 provisional retail-candidate universe?

## Evidence consulted

- 3,252 TEFAS records in the point-in-time snapshot.
- 2,091 YAT/BYF funds with 1,257 daily observations across five years; the
  latest coverage audit has zero request errors.
- 752 `retail_candidate_unverified` rows remain provisional; 1,339 other
  history rows remain retained for survivorship/lifecycle analysis.
- The 1-year and 5-year top-five-per-category queues overlap in only 13/47
  funds (27.7%).
- KAP is complete only for the 47-fund smoke queue; Ziraat's official branch
  table covers 41 codes and is not proof of mobile/internet availability.

## Council verdict

`CONTINUE_WITH_CONSTRAINTS`

The broad direction is right only as an auditable analysis layer. The 47 list
must not be used as the research universe or as a recommendation list. Ranking
must be point-in-time and keyed by fund × rolling horizon × channel/investability
× tax scenario, with unknowns retained rather than silently excluded.

## Stop doing now

- Treating the top-five-per-category queue as representative.
- Ranking on current labels or full-sample gross return.
- Applying one tax rate to historical returns or inferring Ziraat access from
  TEFAS membership.

## First next step

Freeze the full master panel and run a pre-registered rolling baseline across
all 752 provisional retail candidates, with 1/3/5-year availability flags and
explicit KAP/Ziraat/tax unknown states.

## Kill / stop condition

Do not publish or promote a ranking if at least 95% of the intended candidate
cells cannot obtain leakage-free NAV, metadata, access and tax evidence, or if
any apparent category advantage fails three rolling out-of-sample periods after
fees, valör and tax stress.

`promotion_allowed: false` remains mandatory.
