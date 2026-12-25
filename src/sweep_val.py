from sweep import run_set, make_test

SEED_VAL = 54321                      # must differ from the test seed (12345)
assert SEED_VAL != 12345

if __name__ == "__main__":
    pts = make_test(m=10, seed=SEED_VAL)
    assert len(pts) == 1024
    run_set(pts, "val", "data/raw_val.csv")
