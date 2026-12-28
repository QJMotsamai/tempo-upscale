from tempo_upscale.config import build_ladder, parse_target_height


def test_360_to_8k_ladder_geometry():
    ladder = build_ladder(640, 360, "8k")
    assert [r.height for r in ladder.rungs] == [
        720, 1080, 1440, 1800, 2160, 2520, 2880, 3240, 3600, 3960, 4320
    ]
    assert [r.width for r in ladder.rungs] == [
        1280, 1920, 2560, 3200, 3840, 4480, 5120, 5760, 6400, 7040, 7680
    ]
    assert all(r.width % 2 == 0 and r.height % 2 == 0 for r in ladder.rungs)
    assert ladder.target_width == 7680
    assert ladder.target_height == 4320


def test_standard_and_nonstandard_targets():
    assert len(build_ladder(640, 360, "1080p")) == 2
    custom = build_ladder(640, 360, 1000)
    assert custom.target_height == 1000
    assert custom.rungs[-1].height == 1000
    assert custom.rungs[-1].width % 2 == 0
    assert parse_target_height("auto", 360) == 720


def test_invalid_targets_are_rejected():
    try:
        build_ladder(640, 360, "240p")
    except ValueError:
        pass
    else:
        raise AssertionError("downscale target should be rejected")
