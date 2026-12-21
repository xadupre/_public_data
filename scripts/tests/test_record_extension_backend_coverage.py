from __future__ import annotations

import datetime as dt
import os
import sys

from onnx import TensorProto, helper

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import record_extension_backend_coverage as rebc  # noqa: E402


def _test(name, op_type):
    value = helper.make_tensor_value_info("x", TensorProto.UINT8, [None])
    graph = helper.make_graph(
        [helper.make_node(op_type, ["x"], ["y"])], name, [value], [value]
    )
    return {"name": name, "model": helper.make_model(graph), "data_sets": []}


def _discover(kind):
    return [
        _test("test_abs", "Abs"),
        _test("test_image_decoder_png", "ImageDecoder"),
        _test("test_image_decoder_bmp", "ImageDecoder"),
    ]


def _run_tests(tests, rtol, atol, backend):
    return [
        {
            "success": test["name"].endswith("png"),
            "error": "" if test["name"].endswith("png") else "boom",
        }
        for test in tests
    ]


def test_kernel_images_payload_selects_image_decoder_and_keeps_last_pass():
    previous = {
        "tests": [
            {
                "name": "test_image_decoder_bmp",
                "onnx_light_kernel_images_last_pass_date": "2026-12-01T00:00:00Z",
                "onnx_light_kernel_images_last_pass_version": "0.2.15",
            }
        ]
    }
    payload = rebc.build_payload(
        "onnx-light-kernel-images",
        discover=_discover,
        run_tests=_run_tests,
        versions={"onnx_light_kernel_images": "0.2.16"},
        now=dt.datetime(2026, 12, 21, tzinfo=dt.timezone.utc),
        previous=previous,
    )

    assert payload["totals"] == {"onnx_light_kernel_images": {"pass": 1, "fail": 1}}
    rows = {row["name"]: row for row in payload["tests"]}
    assert set(rows) == {"test_image_decoder_png", "test_image_decoder_bmp"}
    assert (
        rows["test_image_decoder_png"]["onnx_light_kernel_images_last_pass_version"]
        == "0.2.16"
    )
    failed = rows["test_image_decoder_bmp"]
    assert failed["onnx_light_kernel_images"] is False
    assert failed["onnx_light_kernel_images_error"] == "boom"
    assert failed["onnx_light_kernel_images_last_pass_date"] == "2026-12-01T00:00:00Z"
    assert "onnx_light" not in failed
