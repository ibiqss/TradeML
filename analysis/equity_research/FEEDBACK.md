# Owner Feedback Sheet

The architecture can proceed without these answers, but implementation and
vendor selection should wait for the owner's feedback.

## Decisions requested

1. **Capital band:** under USD 5k, USD 5k-25k, or above USD 25k?
   This changes position count, fee sensitivity, and day-trading constraints.
2. **Holding period:** intraday only, one to five sessions, or up to twenty
   sessions? The recommended starting point is one to five sessions.
3. **Direction:** long-only first, or long and short? The first blueprint is
   long-only because historical borrow availability is a separate data problem.
4. **Universe:** approximately 100 very liquid names, S&P 500-like broad
   universe, or ETFs only? The recommended first pass is 100 liquid names plus
   SPY/QQQ and sector ETFs as context.
5. **IBKR status:** no account, account not funded, or funded account with paper
   access? Implementation begins in offline mode regardless.
6. **Session availability:** can the owner monitor the U.S. open, or must the
   system be fully unattended?

## Confirmed owner decision

```yaml
initial_monthly_data_budget_usd: 0
initial_data_policy: free_only
paid_trials_allowed: false
paid_subscription_requires_new_owner_approval: true
```

The free phase is allowed to produce `REJECT`, `REDESIGN`, or
`PROMISING_NEEDS_MORE_DATA`. It cannot produce `PAPER_READY` or `LIVE_READY`.

## Defaults until feedback arrives

```yaml
capital_assumption: unknown
holding_period: 1_to_5_sessions
direction: long_only
universe: top_100_liquid_us_common_stocks
context_assets: [SPY, QQQ, sector_etfs]
data_budget: USD_0_free_only
execution_broker: IBKR
execution_mode: offline_then_shadow_then_paper
llm_mode: disabled
```

No default above authorizes live trading or a paid subscription.
