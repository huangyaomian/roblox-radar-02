[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/huangyaomian/roblox-radar-02/rank.svg)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/huangyaomian/roblox-radar-02/reward.svg)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

Offline Python 3.13 (stdlib only) ranker for the make.fun Roblox breakout
bounty. For each snapshot it reads `/input/<id>.in`, scores every game with
under 25,000 visits, and writes at most 10 ids to `/output/<id>.out`,
likeliest to pass 100,000 visits within 30 days first.

How it scores a game: spike-cleaned log-growth features (recent and
full 14-day slopes, recent daily level versus the visits still needed
to reach 100k, favorite share, session length, age, and a new-launch
term) feed a small gradient-boosted ensemble of 24 depth-2 trees,
fitted on the kit's 12 practice snapshots. A platform-drift estimate
from the established (25,000+ visits) games gates the answer: when
the platform falls hard and no candidate looks strong, the answer is
the empty list (a nothing-broke-out week); when few candidates clear
the bar in a flat week, the best few are still emitted so a quiet
week is not left blank. Leave-one-case-out on the 12 practice
snapshots: 11 of 12 pass at the 0.4 bar; fitted on all 12, the dev
total is 92/100 (only the quietest practice week misses).

Deterministic: no randomness, no network, no clock. One run is far below
the 2-second cap per case.
