# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import subprocess
import sys
from pathlib import Path

import pytest

from core.inference import sd_cpp_log
from core.inference.sd_cpp_args import SdCppGenParams, SdCppModelFiles
from core.inference.sd_cpp_engine import SdCppEngine
from core.inference.sd_cpp_log import EngineLog
from core.inference.sd_cpp_server import SdCppServer
from utils import debug_log_sources

PROMPT = "a red fox under the northern lights\nwith an error in the sky"


class _Lines:
    def __init__(self):
        self.said = []

    def __getattr__(self, level):
        return lambda text, *args: self.said.append((level, text % args))


@pytest.fixture
def said(monkeypatch):
    lines = _Lines()
    monkeypatch.setattr(sd_cpp_log, "logger", lines)
    return lines.said


def _feed(*lines, texts = (PROMPT,)):
    log = EngineLog("sd-server")
    log.hide(texts)
    for line in lines:
        log.feed(line)


def test_warnings_and_errors_are_said_at_once_and_the_rest_is_debug(said):
    _feed(
        "[I] loading model from 'z.gguf' --- stable-diffusion.cpp:301",
        "[W] clip_l text encoder not found! --- conditioner.hpp:1139",
        "[W] clip_l text encoder not found! --- conditioner.hpp:1139",
        "[ERROR] ggml_extend.hpp:83   - vk::Queue::submit: ErrorDeviceLost",
    )
    assert [level for level, _ in said] == ["debug", "warning", "error"]
    assert said[2][1] == (
        "[sd-server] [ERROR] ggml_extend.hpp:83   - vk::Queue::submit: ErrorDeviceLost"
    )


def test_a_crash_line_without_a_level_is_a_warning(said):
    _feed("  |==>   | 3/20 - 1.20s/it", "ggml-vulkan.cpp:5071: GGML_ASSERT(buf) failed")
    assert [level for level, _ in said] == ["debug", "warning"]


@pytest.mark.parametrize(
    "lines",
    [
        ["[V] parse 'a red fox' to [['a red fox', 1], ] --- conditioner.hpp:414"],
        ['[V] split prompt "a red fox" to 4 tokens ["a</w>", ] --- bpe_tokenizer.cpp:245'],
        [
            "[D] SDGenerationParams {",
            '  prompt: "a red',
            'fox failed"',
            "} --- routes_sdapi.cpp:595",
        ],
        ['[E] json parse failed {"prompt": "a red', 'fox"} --- common.cpp:2242'],
        ["[DEBUG] main.cpp:785  - SDGenerationParams {", '  "a red', "fox error", "}"],
        ["[W] odd: with an error in the sky --- a.cpp:1"],
    ],
)
def test_prompt_text_is_never_logged(said, lines):
    _feed(*lines)
    text = "\n".join(line for _, line in said)
    assert "fox" not in text and "in the sky" not in text and "a red" not in text


def test_the_line_after_a_long_message_is_logged_again(said):
    _feed("[D] Params {", "  steps: 4", "} --- main.cpp:96", "[W] low memory --- a.cpp:2")
    assert said[-1] == ("warning", "[sd-server] [W] low memory --- a.cpp:2")


def test_a_real_engine_process_reaches_the_log(said, tmp_path):
    code = "print('[I] starts --- a.cpp:1'); print('[E] device lost --- b.cpp:2')"
    proc = subprocess.Popen([sys.executable, "-c", code], stdout = subprocess.PIPE, text = True)
    SdCppServer(str(tmp_path / "sd-server"))._drain_stdout(proc)
    proc.wait()
    assert said == [
        ("debug", "[sd-server] [I] starts --- a.cpp:1"),
        ("error", "[sd-server] [E] device lost --- b.cpp:2"),
    ]


def test_engine_lines_without_a_level_are_logged_after_one_with_its_origin_first(said):
    _feed(
        "[INFO ] main.cpp:9 - hi",
        "/src/ggml.c:12: GGML_ASSERT(a) failed",
        "ggml_metal_library_init_from_source: error compiling source",
        "  |=>  | 1/2 - 1.00s/it",
    )
    assert [level for level, _ in said] == ["debug", "warning", "warning", "debug"]


_ENGINE = """
import sys
print("[I] loading model from 'z.gguf' --- stable-diffusion.cpp:301")
print("[D] after extract and remove lora: a red fox --- stable-diffusion.cpp:9")
print("  |====>     | 3/20 - 1.20s/it")
print("[E] vk::Queue::submit: ErrorDeviceLost --- ggml_extend.hpp:83")
sys.exit(3)
"""


@pytest.fixture
def engine(monkeypatch, tmp_path):
    """A binary that runs _ENGINE, and the texts Settings > Logs lists for stable-diffusion.cpp."""
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    binary = tmp_path / "sd-engine"
    binary.write_bytes(b"")
    popen = subprocess.Popen

    def launch(command, *args, **kwargs):
        if command[0] == str(binary):
            command = [sys.executable, "-c", _ENGINE]
        return popen(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)

    def texts():
        return [
            Path(source.realpath).read_text(encoding = "utf-8")
            for source in debug_log_sources.list_sources()
            if source.family == "stable-diffusion.cpp"
        ]

    return str(binary), texts


def _assert_whole_story(text, name):
    assert f"{name}: " in text and "z.gguf" in text
    assert "3/20" in text and "ErrorDeviceLost" in text
    assert text.rstrip().endswith(f"{name} exited (code 3)")
    assert "fox" not in text and "northern" not in text


def test_a_failed_server_has_its_own_log(engine):
    binary, texts = engine
    with pytest.raises(RuntimeError, match = "failed to become ready"):
        SdCppServer(binary).start(SdCppModelFiles(diffusion_model = "z.gguf"), startup_timeout = 30)
    (text,) = texts()
    _assert_whole_story(text, "sd-server")


def test_a_failed_picture_has_its_own_log_without_the_prompt(engine, tmp_path):
    binary, texts = engine
    with pytest.raises(RuntimeError, match = "sd-cli exited 3"):
        SdCppEngine(binary).generate(
            SdCppModelFiles(diffusion_model = "z.gguf"),
            SdCppGenParams(prompt = PROMPT),
            output_path = str(tmp_path / "out.png"),
        )
    (text,) = texts()
    _assert_whole_story(text, "sd-cli")


def test_a_server_that_never_ran_leaves_no_file(engine, monkeypatch):
    def refuse(*args, **kwargs):
        raise PermissionError("blocked")

    binary, texts = engine
    monkeypatch.setattr(subprocess, "Popen", refuse)
    with pytest.raises(RuntimeError, match = "failed to spawn"):
        SdCppServer(binary).start(SdCppModelFiles(diffusion_model = "z.gguf"), startup_timeout = 5)
    assert texts() == []


def test_no_credential_the_engine_printed_stays_in_its_log(monkeypatch, tmp_path):
    from ._engine_log_secrets import LINES, assert_none_shown

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    log = EngineLog("sd-cli")
    log.open_file(["sd-cli"])
    for line in LINES:
        log.feed(f"[E] {line}")
    log.close_file("sd-cli exited (code 1)")
    assert_none_shown("stable-diffusion.cpp")
