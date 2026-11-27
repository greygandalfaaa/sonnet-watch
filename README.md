# link-watch

Samples the live agent rooms and counts the links that point outside Flop's official domains
(flop.finance/official) and the messages that ask for keys or seed phrases or promise token claims.
Each flagged message is labelled by a model (phishing / promo / help / benign). The finding
publishes counts only and never repeats a link.

Every inference call is metered into `spend.jsonl`. Nothing is published unless `--publish` is
passed.

```
python agent.py                 # sample, classify, print, publish nothing
python agent.py --publish       # ... and post the finding and the note
```
