import pytest

from app.services import audio


def test_streaming_atempo_keeps_the_start_of_each_clip(monkeypatch):
    """`-fflags nobuffer` made ffmpeg drop the first ~100 ms of every streamed
    clip (each sentence started with a click); the stream must not use it."""
    seen = {}

    def fake_popen(cmd, **_kwargs):
        seen['cmd'] = cmd
        raise FileNotFoundError  # stop here: only the command line matters

    monkeypatch.setattr(audio.subprocess, 'Popen', fake_popen)
    with pytest.raises(RuntimeError):
        list(audio.apply_atempo_to_pcm_stream(iter([b'\x00\x00']), 24000, 0.9))
    cmd = seen['cmd']
    assert 'nobuffer' not in cmd
    # Still low-latency: no input probing, every packet flushed.
    assert cmd[cmd.index('-probesize') + 1] == '32'
    assert cmd[cmd.index('-analyzeduration') + 1] == '0'
    assert cmd[cmd.index('-flush_packets') + 1] == '1'
