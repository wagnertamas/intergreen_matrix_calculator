from sumo_morl.estimators import EntryIOEstimator, LaneLoopEstimator, LoopSample


def _s(r=0, o=0.0):
    return LoopSample(r, o)


def test_queue_builds_in_red_and_clears_in_green():
    e = LaneLoopEstimator(advance_dist=90)
    for t in range(40):                      # piros: 4 s-onként érkezik egy jármű
        e.update(_s(1 if t % 4 == 0 else 0), _s(), green=False)
    assert 8 <= e.queue <= 10
    assert e.stops == 10
    for t in range(30):                      # zöld: 2 s-onként távozik egy jármű
        e.update(_s(), _s(1 if t % 2 == 0 and t < 20 else 0), green=True)
    assert e.queue == 0
    assert e.delay_vs > 0


def test_spillback_extends_queue_beyond_detector():
    e = LaneLoopEstimator(advance_dist=30)
    for t in range(60):
        e.update(_s(1 if t % 5 == 0 else 0), _s(), green=False)
    for t in range(30):                      # a hurok foglalt marad: a sor túlnyúlik
        e.update(_s(0, 1.0), _s(), green=False)
    assert e.blocked
    assert e.queue > e.capacity


def test_entry_io_never_negative():
    e = EntryIOEstimator()
    assert e.update(_s(0), _s(2)) == 0
