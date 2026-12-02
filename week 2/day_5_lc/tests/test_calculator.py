import pytest

from tools.calculator import add, subtract, multiply, divide


def test_add():
    assert add.invoke({"a": 10, "b": 5}) == 15


def test_subtract():
    assert subtract.invoke({"a": 10, "b": 5}) == 5


def test_multiply():
    assert multiply.invoke({"a": 10, "b": 5}) == 50


def test_divide():
    assert divide.invoke({"a": 10, "b": 5}) == 2


def test_divide_by_zero():
    with pytest.raises(ValueError):
        divide.invoke({"a": 10, "b": 0})