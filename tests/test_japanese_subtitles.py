import json
import subprocess

import pytest
from test_file_dubbing import (
    SCRIPT,
    FakeEmbeddings,
    FakeGemma,
    FakeTranscriber,
    FakeTranslator,
    FakeTTS,
    exact_reference_check,  # noqa: F401  (fixture)
    fake_reference_conversion,  # noqa: F401  (autouse fixture)
    fake_separation,  # noqa: F401  (autouse fixture)
    write_srt,
    write_video,
)
from transiroyt import dubbing_media
from transiroyt.config import Settings
from transiroyt.dubbing_options import FileDubbingOptions
from transiroyt.errors import FileDubbingError
from transiroyt.file_dubbing import FileDubber
from transiroyt.japanese_subtitles import MAX_CHARACTERS, subtitle_cues
from transiroyt.session_models import Segment
from transiroyt.subtitle_files import parse_srt


def streams(path):
    info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]))
    return [(stream["codec_name"], stream.get("tags", {}).get("language")) if stream["codec_type"] == "subtitle"
            else stream["codec_name"] for stream in info["streams"]]


def track_text(path):
    return subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:s:0", "-f", "srt", "-"],
                          check=True, capture_output=True, text=True).stdout


def test_long_lines_split_at_sentences_then_clauses_with_proportional_time():
    sentence = "これは字幕に一度では収まらないほど長い一つ目の文で、読みやすさのために読点で区切ります。"
    cues = subtitle_cues([(10.0, 20.0, f"{sentence}短い文。🤭"), (0.0, 2.0, "はい。")], 30.0)
    assert [cue.text for cue in cues] == ["はい。", "これは字幕に一度では収まらないほど長い一つ目の文で、",
                                          "読みやすさのために読点で区切ります。短い文。"]
    assert all(len(cue.text) <= MAX_CHARACTERS for cue in cues)
    assert (cues[1].start, cues[2].end) == (10.0, 20.0)
    assert cues[1].end == pytest.approx(10.0 + 10.0 * len(cues[1].text) / len(sentence + "短い文。"))


def test_short_lines_are_held_to_read_but_never_over_the_next_or_the_end():
    cues = subtitle_cues([(1.0, 1.3, "当たり。"), (1.6, 2.0, "よし。"), (9.8, 9.9, "終わり。")], 10.0)
    assert [(cue.start, cue.end) for cue in cues] == [(1.0, 1.6), (1.6, 2.6), (9.8, 10.0)]


def test_a_dub_running_into_the_next_line_ends_where_that_line_starts():
    long = "吹き替えの再生が遅れて次の行の字幕の時刻まで続いてしまう長い一文です。続きの文。"
    cues = subtitle_cues([(10.0, 16.0, long), (13.0, 15.0, "次の行。")], 20.0)
    assert [cue.text for cue in cues] == ["吹き替えの再生が遅れて次の行の字幕の時刻まで続いてしまう長い一文です。",
                                          "次の行。", "続きの文。"]
    assert all(cue.end > cue.start for cue in cues)
    assert all(a.end <= b.start for a, b in zip(cues, cues[1:], strict=False))


def test_subtitles_only_needs_a_format_and_writes_an_srt_output(tmp_path):
    video, srt = tmp_path / "v.mkv", tmp_path / "v.srt"
    video.write_bytes(b"x")
    srt.write_text("")
    with pytest.raises(FileDubbingError, match="形式"):
        FileDubbingOptions(video, srt, tmp_path / "o.mp4", dub=False).validate()
    with pytest.raises(FileDubbingError, match=r"\.srt"):
        FileDubbingOptions(video, srt, tmp_path / "o.mp4", dub=False, japanese_subtitles="srt").validate()
    with pytest.raises(FileDubbingError, match=r"\.mp4"):
        FileDubbingOptions(video, srt, tmp_path / "o.srt", japanese_subtitles="srt").validate()
    # The SRT beside the dub would overwrite the source subtitles.
    with pytest.raises(FileDubbingError, match="入力ファイル"):
        FileDubbingOptions(video, srt, tmp_path / "v.mp4", japanese_subtitles="srt").validate()
    options = FileDubbingOptions(video, srt, tmp_path / "o.ja.srt", dub=False, japanese_subtitles="srt")
    options.validate()
    assert options.japanese_subtitle_file == tmp_path / "o.ja.srt"


@pytest.mark.parametrize("subtitles", ["srt", "track"])
async def test_subtitles_only_translates_without_speakers_or_voices(tmp_path, subtitles, fake_separation):  # noqa: F811
    video, srt = tmp_path / "in.mp4", tmp_path / "in.srt"
    write_video(video)
    write_srt(srt)
    output = tmp_path / ("out.ja.srt" if subtitles == "srt" else "out.mp4")
    translator, progress = FakeTranslator(), []
    report = await FileDubber(Settings(data=tmp_path / "data"),
                              FileDubbingOptions(video, srt, output, dub=False, japanese_subtitles=subtitles),
                              lambda *event: progress.append(event[0]), gemma=FakeGemma(),
                              translator=translator).run()

    assert fake_separation.calls == 0
    assert {stage for stage in progress} <= {"prepare", "translation", "mix", "done"}
    # No speaker analysis: the translator sees no speaker labels.
    assert {item.speaker for items, _, _ in translator.batches for item in items} == {None}
    assert report["mode"] == "subtitles" and report["speakers"] == {}
    assert report["summary"] == {**report["summary"], "segments": 6, "ready": 6, "skipped": 0}
    assert json.loads(output.with_suffix(".dubbing.json").read_text())["output"] == str(output)
    expected = [(start, end, f"訳{len(text)}。") for _, start, end, text in SCRIPT]
    if subtitles == "srt":
        written = output.read_text(encoding="utf-8")
        assert not output.with_suffix(".mp4").exists()
    else:
        assert streams(output) == ["h264", "aac", ("mov_text", "jpn")]
        written = track_text(output)
    assert [(cue.start, cue.end, cue.text) for cue in parse_srt(written)] == pytest.approx(expected)
    assert report["japanese_subtitles"] == {"format": subtitles, "file": str(output) if subtitles == "srt" else None,
                                            "cues": 6, "lines": 6, "untranslated_lines": 0}


async def test_subtitles_only_keeps_failed_lines_out_of_the_subtitles(tmp_path):
    video, srt, output = tmp_path / "in.mp4", tmp_path / "in.srt", tmp_path / "out.ja.srt"
    write_video(video)
    write_srt(srt)

    class PartialTranslator(FakeTranslator):
        async def translate_batch(self, language, items, before, after):
            result = await super().translate_batch(language, items, before, after)
            return {key: text for key, text in result.items() if key != 2}

    report = await FileDubber(Settings(data=tmp_path / "data"),
                              FileDubbingOptions(video, srt, output, dub=False, japanese_subtitles="srt"),
                              gemma=FakeGemma(), translator=PartialTranslator()).run()
    assert report["summary"] == {**report["summary"], "ready": 5, "skipped": 1}
    assert report["segments"][2]["skip_reason"] == "translation_failed"
    cues = parse_srt(output.read_text(encoding="utf-8"))
    assert len(cues) == 5 and all(cue.text.startswith("訳") for cue in cues)
    assert SCRIPT[2][1] not in [cue.start for cue in cues]


@pytest.mark.parametrize("subtitles", ["srt", "track"])
@pytest.mark.usefixtures("exact_reference_check")
async def test_dub_carries_japanese_subtitles_of_the_dubbed_text(tmp_path, subtitles):
    video, srt, output = tmp_path / "in.mp4", tmp_path / "in.srt", tmp_path / "out.ja.mp4"
    write_video(video)
    write_srt(srt)
    tts = FakeTTS()
    report = await FileDubber(Settings(data=tmp_path / "data"),
                              FileDubbingOptions(video, srt, output, japanese_subtitles=subtitles),
                              gemma=FakeGemma(tts=tts), embeddings=FakeEmbeddings(), translator=FakeTranslator(),
                              tts=tts, transcriber=FakeTranscriber(tts)).run()

    assert report["mode"] == "dub" and report["summary"]["ready"] == 6
    if subtitles == "srt":
        assert streams(output) == ["h264", "aac"]
        written = (tmp_path / "out.ja.srt").read_text(encoding="utf-8")
    else:
        assert streams(output) == ["h264", "aac", ("mov_text", "jpn")]
        written = track_text(output)
        assert not (tmp_path / "out.ja.srt").exists()
    cues = parse_srt(written)
    # Each subtitle is shown while its dub plays.
    assert [(cue.start, cue.text) for cue in cues] == pytest.approx(
        [(segment["start"], segment["text"]) for segment in report["segments"]], abs=0.001)


async def test_a_video_without_the_requested_subtitle_track_never_replaces_the_output(tmp_path):
    video, output = tmp_path / "in.mp4", tmp_path / "out.mp4"
    write_video(video, seconds=1.0)
    temporary = tmp_path / ".out.partial.mp4"
    temporary.write_bytes(video.read_bytes())
    with pytest.raises(FileDubbingError, match="字幕トラック"):
        await dubbing_media._finish(temporary, output, subtitles=True)
    assert not output.exists()


async def test_dub_subtitles_cover_lines_left_in_the_original_voice(tmp_path):
    video, srt = tmp_path / "in.mp4", tmp_path / "in.srt"
    video.write_bytes(b"x")
    srt.write_text("")
    translator = FakeTranslator()
    dubber = FileDubber(Settings(data=tmp_path / "data"),
                        FileDubbingOptions(video, srt, tmp_path / "out.mp4", japanese_subtitles="srt"),
                        gemma=FakeGemma(), translator=translator)
    segments = [Segment(0, 1.0, 3.0, "Dubbed line.", text="吹き替えた行。", state="ready",
                        playback_start=1.4, playback_end=3.6),
                Segment(1, 4.0, 6.0, "Garbled take.", text="崩れた行。", state="skipped",
                        skip_reason="speech_verification_failed"),
                Segment(2, 7.0, 8.0, "No reference.", state="skipped", skip_reason="speaker_unknown"),
                Segment(3, 9.0, 10.0, "Untranslated.", state="skipped", skip_reason="translation_failed")]
    cues = await dubber._japanese_subtitle_cues(FakeGemma(), segments, [None] * 4, "en", 12.0, tmp_path)

    # The dubbed line follows its dub; the others keep their source times. Only
    # the line skipped before translation is translated now; a failed one gets no subtitle.
    assert [(cue.start, cue.end, cue.text) for cue in cues] == [
        (1.4, 3.6, "吹き替えた行。"), (4.0, 6.0, "崩れた行。"), (7.0, 8.0, f"訳{len('No reference.')}。")]
    assert [item.key for items, _, _ in translator.batches for item in items] == [2]
    assert segments[2].text is None and segments[2].state == "skipped"
    assert dubber._japanese_subtitles == {"format": "srt", "file": str(tmp_path / "out.srt"), "cues": 3,
                                          "lines": 3, "untranslated_lines": 1}


async def test_subtitles_only_never_invokes_shortening_engine(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    from transiroyt.task_routing import TaskRoute, TaskRoutingConfig, save_routes

    data = tmp_path / "data"
    data.mkdir()
    save_routes(data, TaskRoutingConfig(
        enabled=True,
        language=TaskRoute(chain=["gemma"]),
        translation=TaskRoute(chain=["bing", "plamo"]),
        shortening=TaskRoute(chain=["gemma"]),
    ))
    video, srt, output = tmp_path / "in.mp4", tmp_path / "in.srt", tmp_path / "out.ja.srt"
    write_video(video, seconds=4.0)
    srt.write_text("1\n00:00:00,200 --> 00:00:00,900\nThis short caption has many words in Japanese.\n",
                   encoding="utf-8")
    long_japanese = "これは発話の秒数よりもずっと長い日本語の字幕訳ですが、字幕のみでは短縮しません。"
    monkeypatch.setattr("transiroyt.anonymous_translation.translate_text",
                        AsyncMock(return_value=long_japanese))
    seen = []
    dubber = FileDubber(
        Settings(data=data),
        FileDubbingOptions(video, srt, output, source_language="en", dub=False, japanese_subtitles="srt"),
        progress=lambda stage, fraction, message, model=None: seen.append((stage, message, model)),
    )
    dubber.task_router.local.complete = AsyncMock(side_effect=AssertionError("Gemma must not run"))
    dubber.task_router.plamo.translate = AsyncMock(side_effect=AssertionError("PLaMo fallback must not run"))

    report = await dubber.run()
    assert dubber.task_router.local.complete.await_count == 0
    assert all("Gemma" not in (model or "") and "Gemma" not in message for _, message, model in seen)
    assert report["summary"]["ready"] == 1
    written = "".join(cue.text for cue in parse_srt(output.read_text(encoding="utf-8")))
    assert written == long_japanese
