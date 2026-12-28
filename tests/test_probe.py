from tempo_upscale.probe import build_probe_report, parse_frame_rate


METADATA = {
    "width": 640,
    "height": 360,
    "pix_fmt": "yuv420p",
    "codec_name": "h264",
    "fps": 30.0,
    "duration_seconds": 10.0,
    "frames": 300,
    "bit_rate": 1_000_000,
    "file_size_bytes": 1_250_000,
}


def test_probe_report_has_estimates_and_recommendation():
    report = build_probe_report(METADATA, target="8k")
    assert report["requested_rungs"] == 11
    assert report["recommended_rungs"] == 2
    assert report["target_width"] == 7680
    assert report["est_seconds"] > 0
    assert report["worst_case_seconds"] > report["est_seconds"]
    assert report["est_disk_gb"] > 0
    assert report["est_work_disk_gb"] > report["est_disk_gb"]
    assert report["warnings"]


def test_probe_report_standard_target():
    report = build_probe_report(METADATA, target="1080p")
    assert report["requested_rungs"] == 2
    assert report["recommended_target"] == "1080p"
    assert not report["warnings"]


def test_frame_rate_parser():
    assert parse_frame_rate("30000/1001") == 30000 / 1001
    assert parse_frame_rate("0/0") == 0
