import json

from tempo_upscale.chunker import Job, is_complete, mark_complete, write_concat_list
from tempo_upscale.config import build_ladder
from tempo_upscale.ffmpeg_fallback import build_filtergraph


def test_fallback_graph_has_stepped_spline_and_dither():
    ladder = build_ladder(640, 360, "1080p")
    graph = build_filtergraph(
        ladder,
        filters={"deblock", "hqdn3d", "cas", "unsharp", "noise"},
    )
    assert "scale=1280:720:flags=spline" in graph
    assert "scale=1920:1080:flags=spline" in graph
    assert "cas=" in graph
    assert "format=yuv420p10le" in graph
    assert "noise=" in graph


def test_resume_marker_and_concat_list(tmp_path):
    output = tmp_path / "chunk_0001_up.mkv"
    output.write_bytes(b"video")
    job = Job(source=tmp_path / "chunk_0001.mkv", output=output, marker=output.with_suffix(".mkv.done"))
    assert not is_complete(job)
    mark_complete(job, {"frames_written": 10})
    assert is_complete(job)
    changed_job = Job(source=job.source, output=job.output, marker=job.marker, signature="different")
    assert not is_complete(changed_job)
    list_path = tmp_path / "concat.txt"
    write_concat_list([output], list_path)
    assert "file '" in list_path.read_text()
