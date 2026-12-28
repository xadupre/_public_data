import struct
from types import SimpleNamespace

import pytest

from record_onnx_light_benchmark import _cc_data_sets_to_python


class Tensor:
    def __init__(self, value, data_type=1):
        self.data_type = data_type
        self.shape = [1]
        self._data = (
            struct.pack("<q", value) if data_type == 7 else struct.pack("<f", value)
        )

    def raw_data(self):
        return self._data

    def string_data(self):
        raise AssertionError("string_data should not be used")


def _graph_input(name, is_map=False):
    return SimpleNamespace(
        name=name,
        type=SimpleNamespace(has_map_type=lambda: is_map),
    )


def test_cc_data_sets_use_names_from_dataset_not_tensor():
    np = pytest.importorskip("numpy")
    pytest.importorskip("onnx")
    test_case = SimpleNamespace(
        model=SimpleNamespace(
            graph=SimpleNamespace(
                input=[
                    _graph_input("left"),
                    _graph_input("right"),
                    _graph_input("lookup", is_map=True),
                ]
            )
        ),
        data_sets=[
            SimpleNamespace(
                input_names=["right", "left"],
                inputs=[Tensor(2.0), Tensor(1.0)],
                map_names=["lookup"],
                maps=[SimpleNamespace(keys=Tensor(3, data_type=7), values=Tensor(4.0))],
            )
        ],
    )

    data_sets = _cc_data_sets_to_python(test_case)

    assert len(data_sets) == 1
    inputs, outputs = data_sets[0]
    np.testing.assert_array_equal(inputs[0], [1.0])
    np.testing.assert_array_equal(inputs[1], [2.0])
    np.testing.assert_array_equal(inputs[2], [3])
    np.testing.assert_array_equal(inputs[3], [4.0])
    assert outputs == []
