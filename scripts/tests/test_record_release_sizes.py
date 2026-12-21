from __future__ import annotations

import csv

import record_release_sizes as rrs


def _release(tag, date, *names):
    return {
        "tag_name": tag,
        "published_at": date,
        "assets": [
            {"name": name, "size": 100 + i, "browser_download_url": f"https://x/{name}"}
            for i, name in enumerate(names)
        ],
    }


def _libraries(asset):
    return [("_ext.so", 7), ("libcore.so", 11)]


def _rows(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_linux_wheels_keep_cp312_linux_wheels_x86_64_first():
    release = _release(
        "0.2.15",
        "2026-12-17T00:00:00Z",
        "onnx_light_cuda-0.2.15-cp312-cp312-manylinux_2_28_aarch64.whl",
        "onnx_light_cuda-0.2.15-cp313-cp313-manylinux_2_28_x86_64.whl",
        "onnx_light_cuda-0.2.15-cp312-cp312-win_amd64.whl",
        "onnx_light_cuda-0.2.15-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
    )
    names = [w["name"] for w in rrs.linux_wheels("onnx-light-cuda", release)]
    assert names == [
        "onnx_light_cuda-0.2.15-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
        "onnx_light_cuda-0.2.15-cp312-cp312-manylinux_2_28_aarch64.whl",
    ]


def test_record_sizes_extends_history_without_duplicates(tmp_path):
    project = "onnx-light-kernel-images"
    folder = tmp_path / project
    folder.mkdir()
    (folder / "wheel_sizes.csv").write_text(
        "date,commit,run_id,size,name\n"
        "2026-12-10T00:00:00Z,abc,1,90,onnx_light_kernel_images-0.2.14-cp312-cp312-linux_x86_64.whl\n"
    )
    releases = [
        _release(
            "0.2.13",
            "2026-12-01T00:00:00Z",
            "onnx_light_kernel_images-0.2.13-cp312-cp312-linux_aarch64.whl",
        ),
        _release(
            "0.2.15",
            "2026-12-18T00:00:00Z",
            "onnx_light_kernel_images-0.2.15-cp312-cp312-linux_aarch64.whl",
        ),
    ]

    for _ in range(2):
        recorded = rrs.record_sizes(
            project, str(tmp_path), releases, lambda tag: f"sha-{tag}", _libraries
        )

    assert recorded == []
    wheels = _rows(folder / "wheel_sizes.csv")
    assert [row["name"] for row in wheels][1:] == [
        "onnx_light_kernel_images-0.2.15-cp312-cp312-linux_aarch64.whl"
    ]
    assert wheels[-1]["commit"] == "sha-0.2.15"
    assert [(r["name"], r["size"]) for r in _rows(folder / "so_sizes.csv")] == [
        ("_ext.so (aarch64)", "7"),
        ("libcore.so (aarch64)", "11"),
    ]


def test_onnx_light_reduced_wheels_get_their_own_history(tmp_path):
    release = _release(
        "0.2.16",
        "2026-12-20T00:00:00Z",
        "onnx_light-0.2.16-0reduced-cp312-cp312-manylinux_2_28_x86_64.whl",
        "onnx_light-0.2.16-0reduced-cp312-cp312-musllinux_1_2_x86_64.whl",
        "onnx_light-0.2.16-cp312-cp312-manylinux_2_28_x86_64.whl",
    )

    rrs.record_sizes(
        "onnx-light", str(tmp_path), [release], lambda tag: "sha", _libraries
    )

    folder = tmp_path / "onnx-light"
    assert [r["name"] for r in _rows(folder / "wheel_sizes.csv")] == [
        "onnx_light-0.2.16-cp312-cp312-manylinux_2_28_x86_64.whl"
    ]
    assert [r["name"] for r in _rows(folder / "wheel_sizes_reduced.csv")] == [
        "onnx_light-0.2.16-0reduced-cp312-cp312-manylinux_2_28_x86_64.whl"
    ]


def test_onnx_light_records_releases_older_than_its_history(tmp_path):
    folder = tmp_path / "onnx-light"
    folder.mkdir()
    (folder / "wheel_sizes.csv").write_text(
        "date,commit,run_id,size,name\n"
        "2026-12-10T00:00:00Z,abc,1,90,onnx_light-0.2.14-cp312-cp312-linux_x86_64.whl\n"
    )
    old = _release(
        "0.1.0",
        "2026-06-01T00:00:00Z",
        "onnx_light-0.1.0-cp312-cp312-manylinux_2_28_x86_64.whl",
    )

    for _ in range(2):
        rrs.record_sizes(
            "onnx-light", str(tmp_path), [old], lambda tag: "sha", _libraries
        )

    assert [r["name"] for r in _rows(folder / "wheel_sizes.csv")][1:] == [
        "onnx_light-0.1.0-cp312-cp312-manylinux_2_28_x86_64.whl"
    ]


def test_yobx_records_its_pure_python_wheel_with_the_historical_layout(tmp_path):
    project = "yet-another-onnx-builder"
    folder = tmp_path / project
    folder.mkdir()
    (folder / "wheel_sizes.csv").write_text(
        "date,commit,size,name\n"
        "2026-12-15T00:00:00Z,abc,90,yet_another_onnx_builder-0.2.4-py3-none-any.whl\n"
    )
    release = _release(
        "0.2.0",
        "2026-10-24T00:00:00Z",
        "yet_another_onnx_builder-0.2.0.tar.gz",
        "yet_another_onnx_builder-0.2.0-py3-none-any.whl",
    )

    def no_library(asset):
        raise AssertionError("pure Python wheels have no shared library")

    rrs.record_sizes(project, str(tmp_path), [release], lambda tag: "sha", no_library)

    assert _rows(folder / "wheel_sizes.csv")[-1] == {
        "date": "2026-10-24T00:00:00Z",
        "commit": "sha",
        "size": "101",
        "name": "yet_another_onnx_builder-0.2.0-py3-none-any.whl",
    }
    assert not (folder / "so_sizes.csv").exists()
