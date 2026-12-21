import pytest

from onnx_release import wheel_url


def release_with_assets(*names: str) -> dict:
    return {
        "tag_name": "0.2.13",
        "assets": [
            {
                "name": name,
                "browser_download_url": f"https://github.com/xadupre/example/releases/download/0.2.13/{name}",
            }
            for name in names
        ],
    }


@pytest.mark.parametrize("project", ["onnx-light", "onnx-light-cpu"])
def test_select_full_linux_wheel(project):
    prefix = f"{project.replace('-', '_')}-0.2.13"
    full = f"{prefix}-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
    release = release_with_assets(
        f"{prefix}-0reduced-cp312-cp312-manylinux_2_28_x86_64.whl",
        f"{prefix}-cp312-cp312-manylinux_2_28_aarch64.whl",
        f"{prefix}-cp312-cp312-musllinux_1_2_x86_64.whl",
        f"{prefix}-cp313-cp313-manylinux_2_28_x86_64.whl",
        full,
    )
    assert wheel_url(project, release).endswith(f"/{full}")


@pytest.mark.parametrize(
    "platforms",
    [(), ("manylinux_2_27_x86_64", "manylinux_2_28_x86_64")],
)
def test_reject_missing_or_ambiguous_full_wheel(platforms):
    release = release_with_assets(
        *(f"onnx_light-0.2.13-cp312-cp312-{platform}.whl" for platform in platforms)
    )
    with pytest.raises(ValueError, match=rf"Release 0\.2\.13:.*found {len(platforms)}"):
        wheel_url("onnx-light", release)


def test_select_linux_wheel_for_another_machine():
    name = "onnx_light_kernel_images-0.2.15-cp312-cp312-linux_aarch64.whl"
    release = release_with_assets(
        name, "onnx_light_kernel_images-0.2.15-cp312-cp312-win_arm64.whl"
    )
    assert wheel_url("onnx-light-kernel-images", release, "aarch64").endswith(
        f"/{name}"
    )
