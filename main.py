"""Undervisited Radar: rank the next Roblox breakout (make.fun).

Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out. Python 3.13, standard library only, deterministic:
no randomness, no network, no clock.

Method (fitted on the kit's 12 practice snapshots; see README):
per-game features describe spike-cleaned log growth (recent and full
14-day slopes), the recent daily level against the visits still needed
to reach 100k, favorite share, session length, age, and a new-launch
term. A small gradient-boosted ensemble of 24 depth-2 trees turns them
into a breakout probability. The platform drift of the established
games (25k+ visits) estimates the week type and gates the answer: when
the platform falls hard and no candidate looks strong, the answer is
the empty list; when few candidates clear the bar in a flat week, the
best few are still emitted so a quiet week is not left blank.
"""

import glob
import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# small numeric helpers (stdlib only)
# ---------------------------------------------------------------------------


def _log1p_safe(x):
    return math.log(x) if x > 1.0 else 0.0


def _median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(vals[mid])
    return (float(vals[mid - 1]) + float(vals[mid])) / 2.0


def _log_slope(series):
    """Slope of a least-squares line through log(max(1, v)) vs day index."""
    n = len(series)
    if n < 2:
        return 0.0
    ys = [_log1p_safe(float(v)) for v in series]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = 0.0
    num = 0.0
    for i, y in enumerate(ys):
        dx = i - mx
        den += dx * dx
        num += dx * (y - my)
    return num / den if den else 0.0


def _platform_drift(games):
    """Log-slope of the established games' total daily visits.

    The big games carry the week type: viral weeks drift up, quiet
    weeks drift down, nothing-broke-out weeks fall hardest.
    """
    big = [g for g in games if g.get("visits", 0) >= 25000]
    if not big:
        big = games
    ndays = 0
    for g in big:
        daily = g.get("daily_visits") or []
        if ndays == 0 or len(daily) < ndays:
            ndays = len(daily)
    if ndays == 0:
        return 0.0
    totals = []
    for day in range(ndays):
        total = 0.0
        for g in big:
            daily = g.get("daily_visits") or []
            if day < len(daily):
                total += float(daily[day])
        totals.append(total)
    return _log_slope(totals)


# ---------------------------------------------------------------------------
# per-game features
# ---------------------------------------------------------------------------


def _features(game, drift):
    """Spike-aware growth features for one eligible game.

    Daily counts carry three traps: a single-day spike that fades
    within days, a launch jump (zeros, then a flat plateau) whose
    14-day slope looks huge while the recent slope is ~0, and plain
    noise. So the raw series is cleaned before any slope is taken:
    each day is capped at 3x the median positive day, and slopes are
    also taken on a 3-day smoothed series.
    """
    daily = [float(v) for v in (game.get("daily_visits") or [])]
    if not daily:
        daily = [0.0]
    n = len(daily)
    positive = [v for v in daily if v > 0]
    med_pos = _median(positive) if positive else 0.0
    cap = 3.0 * med_pos if med_pos > 1.0 else 3.0
    clean = [min(v, cap) for v in daily]
    smooth = []
    for i in range(n):
        window = clean[max(0, i - 2):i + 1]
        smooth.append(sum(window) / len(window))

    first_nz = 0
    for i, v in enumerate(daily):
        if v > 0:
            first_nz = i
            break

    last3 = _median(daily[-3:])
    last3c = _median(clean[-3:])
    last7 = _median(daily[-7:])
    first7 = _median(daily[:7])
    visits = float(game.get("visits", 0))
    need = (100000.0 - visits) / 30.0
    if need < 1.0:
        need = 1.0
    fav = float(game.get("favorites", 0)) / visits if visits > 0 else 0.0
    sess = float(game.get("avg_session_min", 0.0))
    age = float(game.get("days_since_release", 1))
    if age < 1.0:
        age = 1.0
    med_all = _median(daily)
    spike = max(daily) / med_all if med_all > 1.0 else max(daily) / 1.0
    spike2 = max(daily) / last3c if last3c > 1.0 else max(daily) / 1.0
    argmax = 0
    best = daily[0]
    for i, v in enumerate(daily):
        if v > best:
            best = v
            argmax = i

    s14 = _log_slope(clean)
    s7 = _log_slope(clean[-7:])
    s14sm = _log_slope(smooth)
    s7sm = _log_slope(smooth[-7:])
    tail = clean[first_nz:]
    s_nz = _log_slope(tail) if len(tail) >= 3 else s14
    log_last3 = math.log(last3c) if last3c > 1.0 else 0.0
    ratio = last3c / need if need > 1.0 else last3c
    log_ratio = math.log(ratio) if ratio > 0.01 else math.log(0.01)
    log_last7 = math.log(last7) if last7 > 1.0 else 0.0
    log_first7 = math.log(first7) if first7 > 1.0 else 0.0
    growth_mult = last3c / first7 if first7 > 1.0 else last3c
    log_vis = math.log(visits) if visits > 1.0 else 0.0

    return [
        s14,
        s7,
        s14sm,
        s7sm,
        s_nz,
        s7 - s14,
        log_last3,
        log_ratio,
        log_last7,
        fav,
        sess,
        math.log(age),
        1.0 if age <= 7.0 else 0.0,
        min(spike, 10.0),
        min(spike2, 10.0),
        float(14 - argmax),
        float(first_nz),
        first7,
        log_first7,
        growth_mult,
        drift,
        log_vis,
        s7 * log_last3,
        fav * s7,
        sess * s7,
        s7sm * log_last3,
    ]


# ---------------------------------------------------------------------------
# model: 24 depth-2 gradient-boosted trees
# ---------------------------------------------------------------------------
# Fitted on the kit's 12 practice snapshots (2,325 eligible games, 68
# breakouts) with scikit-learn's GradientBoostingClassifier
# (n_estimators=24, learning_rate=0.15, max_depth=2,
# min_samples_leaf=20, subsample=0.8, random_state=0), then exported
# here as nested tuples. Each tree is (feature, threshold, left, right)
# for a split node or a plain number for a leaf. Feature indices follow
# the order of _features' return list. BASE is the log prior odds.
# The pure-Python traversal below reproduces the fitted classifier's
# probabilities to within 1e-12 on every practice game.

_BASE = -3.5022840716414296
_LR = 0.15

_TREES = [
    (4, 0.14688729494810104, (4, 0.1010243110358715, -0.8445089636653931, 1.7176328906924507), (8, 5.628835916519165, 1.5950619426364658, 20.102654486694963)),
    (4, 0.10304059460759163, (5, 0.9425290524959564, -0.7922596692915398, 2.943473747450976), (8, 6.143097877502441, 0.24794460187343434, 2.3127420721728873)),
    (7, -1.6440564393997192, (4, 0.1886850744485855, -0.7332260065634091, 1.360254649592391), (4, 0.07847574725747108, 0.09028738319022073, 1.878368717319066)),
    (23, 0.008494605775922537, (7, -1.3955523371696472, -0.8409626150505792, 0.7870544541461615), (5, 0.021470224484801292, 2.530713575696632, 0.29727802942627324)),
    (4, 0.07847574725747108, (23, 0.09382658451795578, -0.7602655546351175, 3.123598112149914), (18, 5.55833888053894, 0.3979743321350896, 4.406549315336889)),
    (15, 1.5, (10, 19.449999809265137, 0.14658338267049684, 3.012581984774292), (4, 0.15712305903434753, -0.5161433508717267, -0.8451612269442785)),
    (4, 0.1886850744485855, (7, -1.4002464413642883, -0.5372597797055382, 1.237967853947979), (19, 5.965909004211426, 3.310962084887727, 0.21722225486843677)),
    (20, 0.0178413400426507, (21, 10.067220211029053, -0.7233406854649235, 4.018321465322454), (23, 0.049721620976924896, 0.16960082169783033, 4.8709264134151855)),
    (6, 5.847160816192627, (24, 19.938831329345703, -0.6816928144980154, 2.0769439187827397), (2, 0.321771577000618, 1.2806657498273712, -0.5937235474287508)),
    (23, 0.008074418175965548, (4, 0.15256012231111526, -0.5687723762007747, -1.4436146328288575), (13, 7.118746042251587, 1.5787978227749357, 0.03117350901980728)),
    (9, 0.055826377123594284, (8, 6.692034482955933, -0.592603463328215, -1.2331861052939856), (4, 0.10304059460759163, -0.12766455813218652, 1.2206251577912866)),
    (23, 0.11283932253718376, (10, 16.550000190734863, -0.5463640053855959, 0.7739152650281708), 2.133377407800279),
    (9, 0.055826377123594284, (6, 7.120841979980469, -0.6976700831405008, -1.7190315526659858), (4, 0.10706020891666412, 0.004129808126683656, 0.9748943431035624)),
    (16, 12.5, (8, 5.114990711212158, -0.7360810593567856, 0.41377868805049944), (23, 0.026949319057166576, -1.0414640946758713, 2.6402300329885375)),
    (7, -2.645056962966919, (25, 0.4608737826347351, -0.45809260319816364, -1.0723884650001563), (4, 0.10112244263291359, -0.1650282173928941, 0.5885111283505414)),
    (23, 0.11719484254717827, (5, 0.8732655644416809, 0.0023865473558261573, -1.4007674730519455), 1.7181406289745793),
    (6, 6.273783922195435, (4, 0.15046847611665726, -0.6656407167165593, 0.5225085275579593), (11, 3.1567740440368652, 0.017048775422670543, 1.8046027285847446)),
    (6, 6.280394077301025, (20, 0.0178413400426507, -0.8993108570849856, 0.48479060623035275), (9, 0.020946665666997433, -1.704393206723877, 0.7116902708632198)),
    (23, 0.11248086392879486, (19, 722.0, 0.004742053823934315, -1.3109267798002526), 1.1640321434808554),
    (23, 0.1151234470307827, (19, 722.0, -0.1984019162521225, -1.2267320295564237), 0.6648237571296403),
    (4, 0.1886850744485855, (4, 0.17766782641410828, -0.16306766376256696, -0.9531959245567941), (22, 1.4814354181289673, 1.2487035305146472, -0.3777408303285888)),
    (9, 0.05582530051469803, (8, 6.752202272415161, -0.4596756002806575, -1.5812031617271272), (7, -1.3307169079780579, 0.2743704248114015, 1.2099041477011994)),
    (4, 0.1886850744485855, (6, 6.280394077301025, -0.42741200501183857, 0.5171800042300768), (4, 0.22867079824209213, 1.3698626371312899, -0.3394101920563367)),
    (9, 0.0652339830994606, (6, 6.848484992980957, -0.30066932005674457, -1.5181497736616074), (20, 0.0178413400426507, 0.025818739771594077, 1.1785351661927204)),
]


def _tree_value(node, feats):
    while isinstance(node, tuple):
        feat, threshold, left, right = node
        node = left if feats[feat] <= threshold else right
    return node


def _probability(feats):
    total = _BASE
    for tree in _TREES:
        total += _LR * _tree_value(tree, feats)
    if total >= 0.0:
        return 1.0 / (1.0 + math.exp(-total))
    exp_total = math.exp(total)
    return exp_total / (1.0 + exp_total)


# ---------------------------------------------------------------------------
# selection
# ---------------------------------------------------------------------------

# A pick must clear this probability to be listed on its own merit.
_PICK = 0.12
# Rescue tier: in a week that is not falling hard, a short list of the
# best few is still better than nothing when nobody clears _PICK.
_RESCUE = 0.05
# Below this drift the week looks like a nothing-broke-out week, and
# the list stays empty unless one candidate looks very strong.
_FALLING = -0.009
_STRONG = 0.40


def _rank(games):
    """Return the ranked list of game ids for one snapshot."""
    drift = _platform_drift(games)
    scored = []
    for game in games:
        if game.get("visits", 0) >= 25000:
            continue
        feats = _features(game, drift)
        scored.append((_probability(feats), game.get("id")))
    scored.sort(key=lambda item: (-item[0], item[1]))
    if not scored:
        return []
    if drift <= _FALLING and scored[0][0] < _STRONG:
        return []
    picks = [gid for prob, gid in scored if prob >= _PICK][:10]
    if len(picks) < 3 and drift > _FALLING and scored[0][0] >= _RESCUE:
        for prob, gid in scored:
            if len(picks) >= 4:
                break
            if prob >= _RESCUE and gid not in picks:
                picks.append(gid)
    return picks[:10]


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def _find_case():
    """Locate the snapshot to read and the answer path to write.

    The grader mounts one case at /input/<id>.in and expects
    /output/<id>.out. Two positional arguments override both paths,
    which is how the entry is run locally.
    """
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    inputs = sorted(glob.glob("/input/*.in"))
    if not inputs:
        raise SystemExit("no input file found under /input")
    in_path = inputs[0]
    case_id = os.path.splitext(os.path.basename(in_path))[0]
    return in_path, "/output/" + case_id + ".out"


def main():
    in_path, out_path = _find_case()
    with open(in_path, "r", encoding="utf-8") as handle:
        snapshot = json.load(handle)
    games = snapshot.get("games", [])
    ranked = _rank(games)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump({"ranked": ranked}, handle)
        handle.write("\n")


if __name__ == "__main__":
    main()
