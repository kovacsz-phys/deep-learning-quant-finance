import numpy as np
import tensorflow as tf


def test_tensorflow_version():
    assert tf.__version__ == "2.22.0"


def test_tensorflow_cpu_available():
    devices = tf.config.list_physical_devices("CPU")
    assert len(devices) >= 1


def test_tensorflow_matrix_multiplication():
    a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    b = tf.constant([[5.0, 6.0], [7.0, 8.0]])

    result = tf.matmul(a, b).numpy()

    expected = np.array([
        [19.0, 22.0],
        [43.0, 50.0],
    ])

    np.testing.assert_allclose(result, expected)


def test_numpy_tensorflow_interoperability():
    values = np.array([1.0, 2.0, 3.0])

    tensor = tf.convert_to_tensor(values)
    result = tensor.numpy()

    np.testing.assert_array_equal(result, values)
