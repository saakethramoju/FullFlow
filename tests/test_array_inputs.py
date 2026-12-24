"""A constructor input written as a StateArray is a StateArray, however it is given.

``x: StateArray[3]`` is always a StateArray of three States, and ``x: StateArray`` one with
the size of what it is given. Numbers become new States, States that are passed in stay
the same ones, and one State that holds an array, or an expression, is followed. The
components are written four ways, because Python keeps annotations as objects, as text,
or does not look at them until they are asked for.
"""

import importlib.util
import sys

import numpy as np
import pytest

from fullflow import Lookup, Network, State, StateArray, SteadyState, Transient
from fullflow.Engine import runtime
from fullflow.Engine.runtime import python_notes
from fullflow.Exceptions import UnassignedStateError

HEADS = {
    # Annotations are objects, made where the constructor is defined
    "objects": "from fullflow import Component, Network, State, StateArray",
    # Annotations are text
    "text": "from __future__ import annotations\nfrom fullflow import Component, Network, State, StateArray",
    # Text, with names that are only imported for type checking
    "hidden": (
        "from __future__ import annotations\n"
        "from typing import TYPE_CHECKING\n"
        "from fullflow import Component, State\n"
        "if TYPE_CHECKING:\n"
        "    from fullflow import Network, StateArray"
    ),
    # Not text, and not looked at until they are asked for: the names are still not there
    "late": (
        "from typing import TYPE_CHECKING\n"
        "from fullflow import Component, State\n"
        "if TYPE_CHECKING:\n"
        "    from fullflow import Network, StateArray"
    ),
}

BODY = '''
from typing import Annotated, Optional, Union

import numpy as np


class Sized(Component):
    def __init__(self, name: str, network: Network, x: StateArray[3] = None, matrix: StateArray[2, 2] = None):
        self.setup()


class Unsized(Component):
    def __init__(self, name: str, network: Network, x: StateArray = None):
        self.setup()


class Needed(Component):
    def __init__(self, name: str, network: Network, x: StateArray, y: StateArray[2]):
        self.setup()


class Written(Component):
    def __init__(
        self,
        name: str,
        network: Network,
        either: StateArray | None = None,
        sized_either: StateArray[3] | None = None,
        optional: Optional[StateArray] = None,
        union: Union[None, StateArray[2]] = None,
        noted: Annotated[StateArray[3], "m"] = None,
        quoted: "StateArray[2]" = None,
        several: list[StateArray] = None,
        named: dict[str, StateArray] = None,
        plain: State = None,
        number: float = 1.0,
        bare=None,
    ):
        self.setup()


class Defaults(Component):
    def __init__(
        self,
        name: str,
        network: Network,
        offset: StateArray[3] = (0.0, 0.0, 0.0),
        scale: StateArray = (1.0, 2.0),
        *,
        gain: StateArray[2] = np.array([3.0, 4.0]),
    ):
        self.setup()


class Body(Component):
    """A point mass on a spring, pushed by a force."""

    def __init__(
        self,
        name: str,
        network: Network,
        mass: State,
        force: StateArray[3],
        stiffness: StateArray[3, 3],
        position: StateArray[3] = (0.0, 0.0, 0.0),
        velocity: StateArray[3] = (0.0, 0.0, 0.0),
        offset: StateArray[3] = (0.0, 0.0, 0.0),
        acceleration: StateArray[3] = None,
        energy: State = None,
        gain: StateArray = 1.0,
    ):
        self.setup()

    def evaluate_states(self):
        pull = self.stiffness.value @ (self.position.value - self.offset.value)
        self.acceleration.value = (self.force.value - pull) / self.mass.value * float(self.gain.value)
        self.energy.value = 0.5 * self.mass.value * float(np.dot(self.velocity.value, self.velocity.value))

    @property
    def dynamics(self):
        return [(self.position, self.velocity), (self.velocity, self.acceleration)]


class Spring(Component):
    """Where a mass on a spring comes to rest under a force."""

    def __init__(
        self,
        name: str,
        network: Network,
        force: StateArray[3],
        stiffness: StateArray[3, 3],
        position: StateArray[3] = (0.0, 0.0, 0.0),
        offset: StateArray[3] = (0.0, 0.0, 0.0),
        error: StateArray[3] = None,
    ):
        self.setup()

    def evaluate_states(self):
        self.error.value = self.stiffness.value @ (self.position.value - self.offset.value) - self.force.value

    @property
    def balances(self):
        return [(self.position, self.error)]
'''

WAYS = [way for way in HEADS if way != "late" or sys.version_info >= (3, 14)]


@pytest.fixture(scope="module", params=WAYS)
def kinds(request, tmp_path_factory):
    """The components above, in a file of their own for each way annotations are kept."""
    name = f"array_inputs_{request.param}"
    path = tmp_path_factory.mktemp(name) / f"{name}.py"
    path.write_text(HEADS[request.param] + "\n" + BODY)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[name]


def members(array):
    return [array[index] for index in np.ndindex(array.shape)]


# ---------------------------------------------------------------------------
# What an input becomes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["Sized", "Unsized"])
@pytest.mark.parametrize("given", [
    (1.0, 2.0, 3.0),
    [1.0, 2.0, 3.0],
    [1, 2, 3],
    np.array([1.0, 2.0, 3.0]),
    np.array([1, 2, 3]),
    np.array([1.0, 2.0, 3.0], dtype=np.float32),
], ids=["tuple", "list", "whole numbers", "array", "array of whole numbers", "array of short numbers"])
def test_numbers_become_a_new_state_for_each(kinds, kind, given):
    network = Network("Numbers")
    first = getattr(kinds, kind)("First", network, x=given)
    second = getattr(kinds, kind)("Second", network, x=given)

    assert type(first.x) is StateArray and first.x.shape == (3,)
    assert all(type(member) is State and type(member.value) is float for member in members(first.x))
    assert first.x.value.tolist() == [1.0, 2.0, 3.0]
    assert not {id(member) for member in members(first.x)} & {id(member) for member in members(second.x)}

    # Each one can be set by itself, and what was given is not changed
    first.x[1].value = 20.0
    assert first.x.value.tolist() == [1.0, 20.0, 3.0] and second.x.value.tolist() == [1.0, 2.0, 3.0]
    assert list(given) == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("kind", ["Sized", "Unsized"])
def test_states_in_a_list_stay_the_same_ones(kinds, kind):
    network = Network("List")
    first, last = State(1.0), State()
    made = getattr(kinds, kind)("Made", network, x=[first, 2.0, last])

    assert type(made.x) is StateArray and made.x.shape == (3,)
    assert made.x[0] is first and made.x[2] is last
    assert type(made.x[1]) is State and made.x[1].value == 2.0
    assert not made.x.is_assigned

    # Still connected, both ways
    last.value = 3.0
    first.value = 10.0
    assert made.x.value.tolist() == [10.0, 2.0, 3.0]
    made.x.value = [4.0, 5.0, 6.0]
    assert (first.value, last.value) == (4.0, 6.0)


@pytest.mark.parametrize("kind", ["Sized", "Unsized"])
def test_a_state_array_stays_the_same_object(kinds, kind):
    network = Network("Same")
    array = StateArray.full(3, 2.0)
    one = getattr(kinds, kind)("One", network, x=array)
    two = getattr(kinds, kind)("Two", network, x=array)

    assert one.x is array and two.x is array
    one.x.value = [1.0, 2.0, 3.0]
    assert two.x.value.tolist() == [1.0, 2.0, 3.0] and array[2].value == 3.0


@pytest.mark.parametrize("kind", ["Sized", "Unsized"])
def test_one_state_that_holds_an_array_is_followed(kinds, kind):
    network = Network("Whole")
    whole = State(np.array([1.0, 2.0, 3.0]))
    made = getattr(kinds, kind)("Made", network, x=whole)

    assert type(made.x) is StateArray and made.x.shape == (3,)
    assert all(type(member) is State for member in members(made.x))
    assert made.x.value.tolist() == [1.0, 2.0, 3.0] and made.x[2].value == 3.0

    whole.value = np.array([4.0, 5.0, 6.0])
    assert made.x.value.tolist() == [4.0, 5.0, 6.0] and made.x[0].value == 4.0

    # It follows what it was given, so it can only be read
    with pytest.raises(AttributeError):
        made.x.value = [0.0, 0.0, 0.0]
    with pytest.raises(AttributeError):
        made.x[0].value = 0.0
    assert whole.value.tolist() == [4.0, 5.0, 6.0]


@pytest.mark.parametrize("kind", ["Sized", "Unsized"])
def test_an_expression_is_followed(kinds, kind):
    network = Network("Expression")
    velocity = StateArray.full(3, 2.0)
    rotation = State(np.eye(3))
    doubled = getattr(kinds, kind)("Doubled", network, x=2.0 * velocity)
    turned = getattr(kinds, kind)("Turned", network, x=rotation @ velocity)

    for made, expected in ((doubled, [4.0, 4.0, 4.0]), (turned, [2.0, 2.0, 2.0])):
        assert type(made.x) is StateArray and made.x.shape == (3,)
        assert all(type(member) is State for member in members(made.x))
        assert made.x.value.tolist() == expected

    velocity[1].value = 5.0
    assert doubled.x.value.tolist() == [4.0, 10.0, 4.0] and doubled.x[1].value == 10.0
    assert turned.x.value.tolist() == [2.0, 5.0, 2.0]
    with pytest.raises(AttributeError):
        doubled.x.value = [0.0, 0.0, 0.0]


def test_an_expression_with_no_value_yet_is_followed_where_a_size_is_written(kinds):
    network = Network("Later")
    velocity = StateArray([State(), State(), State()])
    made = kinds.Sized("Made", network, x=2.0 * velocity)

    assert type(made.x) is StateArray and made.x.shape == (3,)
    with pytest.raises(UnassignedStateError):
        made.x.value
    velocity.value = [1.0, 2.0, 3.0]
    assert made.x.value.tolist() == [2.0, 4.0, 6.0]

    with pytest.raises(TypeError, match="Other: x needs a size, such as StateArray\\[3\\]"):
        kinds.Unsized("Other", network, x=2.0 * StateArray([State(), State(), State()]))


def test_left_out_with_a_size_it_is_empty_states_to_fill(kinds):
    network = Network("Empty")
    made = kinds.Sized("Made", network)

    assert type(made.x) is StateArray and made.x.shape == (3,)
    assert type(made.matrix) is StateArray and made.matrix.shape == (2, 2)
    assert all(type(member) is State and not member.is_assigned for member in members(made.x) + members(made.matrix))
    assert len({id(member) for member in members(made.x) + members(made.matrix)}) == 7
    assert type(made.matrix[0]) is StateArray and type(made.matrix[0, 1]) is State

    made.x.value = [1.0, 2.0, 3.0]
    made.matrix[1, 0].value = 5.0
    assert made.x[2].value == 3.0 and not made.matrix.is_assigned

    # The same when nothing is given by name
    again = kinds.Sized("Again", network, x=None, matrix=None)
    assert again.x.shape == (3,) and again.x[0] is not made.x[0]


def test_left_out_with_no_size_it_is_one_empty_state_as_before(kinds):
    network = Network("Before")
    made = kinds.Unsized("Made", network)
    assert type(made.x) is State and not made.x.is_assigned

    written = kinds.Written("Written", network)
    for name in ("either", "optional"):
        assert type(getattr(written, name)) is State and not getattr(written, name).is_assigned


@pytest.mark.parametrize("given, shape", [
    ((1.0, 2.0), "(2,)"),
    (np.zeros(4), "(4,)"),
    (np.eye(3), "(3, 3)"),
    (5.0, "()"),
    (State(5.0), "()"),
    (StateArray.full(2, 1.0), "(2,)"),
    (State(np.zeros(4)), "(4,)"),
    (2.0 * StateArray.full((3, 3), 1.0), "(3, 3)"),
], ids=["tuple", "array", "matrix", "number", "State of a number", "StateArray", "State of an array", "expression"])
def test_the_wrong_size_is_an_error_that_names_the_component_and_the_input(kinds, given, shape):
    network = Network("Wrong")
    message = f"Made: x has to have the shape (3,), and was given {shape}."
    with pytest.raises(ValueError) as error:
        kinds.Sized("Made", network, x=given)
    assert str(error.value) == message
    # The component that could not be made is not left in the network
    assert network.component_list == []


def test_one_empty_state_is_an_error(kinds):
    network = Network("Empty State")
    with pytest.raises(TypeError) as error:
        kinds.Sized("Made", network, x=State())
    assert str(error.value) == "Made: x was given one empty State. Give it a StateArray, or leave it out."
    with pytest.raises(TypeError) as error:
        kinds.Unsized("Made", network, x=State())
    assert str(error.value) == "Made: x needs a size, such as StateArray[3], to follow a State with no value yet."
    assert network.component_list == []


@pytest.mark.parametrize("given, kind, words", [
    ("abc", TypeError, "members must be numbers or scalar States"),
    ([1.0, "b", 3.0], TypeError, "members must be numbers or scalar States"),
    ([[1.0, 2.0], [3.0]], ValueError, "ragged"),
    ([State(np.zeros(2)), 1.0, 2.0], TypeError, "numeric scalar values"),
    ({"a": 1.0}, TypeError, "members must be numbers or scalar States"),
], ids=["text", "text in a list", "ragged", "a State of an array in a list", "dict"])
@pytest.mark.parametrize("name", ["Sized", "Unsized"])
def test_what_cannot_be_a_state_array_is_an_error(kinds, name, given, kind, words):
    network = Network("Cannot")
    with pytest.raises(kind) as error:
        getattr(kinds, name)("Made", network, x=given)
    assert str(error.value).startswith("Made: x ") and words in str(error.value)
    assert network.component_list == []


def test_a_state_that_holds_no_numbers_cannot_be_followed(kinds):
    network = Network("Text")
    with pytest.raises(TypeError) as error:
        kinds.Unsized("Made", network, x=State("abc"))
    assert str(error.value) == "Made: x cannot follow what it was given. StateArray requires numeric values."
    with pytest.raises(TypeError) as error:
        kinds.Sized("Made", network, x=State(["a", "b", "c"]))
    assert str(error.value) == "Made: x cannot follow what it was given. StateArray requires numeric values."
    assert network.component_list == []


def test_an_input_with_no_size_takes_the_size_of_what_it_is_given(kinds):
    network = Network("Sizes")
    assert kinds.Unsized("Two", network, x=(1.0, 2.0)).x.shape == (2,)
    assert kinds.Unsized("Matrix", network, x=np.eye(3)).x.shape == (3, 3)
    assert kinds.Unsized("Nested", network, x=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).x.shape == (2, 3)
    assert kinds.Unsized("Whole", network, x=State(np.zeros((2, 2)))).x.shape == (2, 2)
    assert kinds.Unsized("None", network, x=[]).x.shape == (0,)

    # One number is a StateArray of one State with no axes
    for given in (5.0, 5, np.float64(5.0), State(5.0), np.array(5.0)):
        one = kinds.Unsized("One", network, x=given)
        assert type(one.x) is StateArray and one.x.shape == () and float(one.x.value) == 5.0
        network.remove_component(one)


def test_inputs_that_have_to_be_given(kinds):
    network = Network("Needed")
    made = kinds.Needed("Made", network, [1.0, 2.0, 3.0], State(np.array([4.0, 5.0])))
    assert made.x.shape == (3,) and made.y.value.tolist() == [4.0, 5.0]
    with pytest.raises(TypeError):
        kinds.Needed("Missing", network, [1.0, 2.0, 3.0])


def test_writing_to_an_input_that_follows_a_state_names_it(kinds):
    network = Network("Written to")
    made = kinds.Sized("Made", network, x=State(np.zeros(3)))
    with pytest.raises(AttributeError, match="Made:x\\[0\\].*can only be read"):
        made.x.value = [1.0, 2.0, 3.0]
    # The State that is followed is named as it was before
    whole = State(np.zeros(3))
    kinds.Sized("Later", network, x=whole)
    assert "Later:x" in whole.labels


# ---------------------------------------------------------------------------
# How an input is written
# ---------------------------------------------------------------------------


def test_other_ways_of_writing_a_state_array(kinds):
    network = Network("Written")
    left_out = kinds.Written("Left out", network)

    assert type(left_out.sized_either) is StateArray and left_out.sized_either.shape == (3,)
    assert type(left_out.union) is StateArray and left_out.union.shape == (2,)
    assert type(left_out.noted) is StateArray and left_out.noted.shape == (3,)
    assert type(left_out.quoted) is StateArray and left_out.quoted.shape == (2,)

    given = kinds.Written(
        "Given", network, either=(1.0, 2.0), sized_either=[1.0, 2.0, 3.0], optional=np.zeros(4),
        union=State(np.array([1.0, 2.0])), noted=(1.0, 2.0, 3.0), quoted=(1.0, 2.0),
    )
    for name, shape in (("either", (2,)), ("sized_either", (3,)), ("optional", (4,)), ("union", (2,)),
                        ("noted", (3,)), ("quoted", (2,))):
        assert type(getattr(given, name)) is StateArray and getattr(given, name).shape == shape, name

    for name in ("union", "noted", "quoted", "sized_either"):
        with pytest.raises(ValueError, match=f"Wrong: {name} has to have the shape"):
            kinds.Written("Wrong", network, **{name: np.zeros(5)})


def test_inputs_that_are_not_written_as_a_state_array_are_as_before(kinds):
    network = Network("As before")
    array = StateArray.full(3, 1.0)
    made = kinds.Written(
        "Made", network, several=[array, array], named={"a": array}, plain=(1.0, 2.0, 3.0), number=(1.0, 2.0), bare=array,
    )

    # A list or a dict of StateArrays is one State that holds it
    assert type(made.several) is State and made.several.value[0] is array
    assert type(made.named) is State and made.named.value["a"] is array
    # Numbers for any other input are one State
    assert type(made.plain) is State and made.plain.value == (1.0, 2.0, 3.0)
    assert type(made.number) is State and made.number.value == (1.0, 2.0)
    # A StateArray is kept wherever it is given
    assert made.bare is array

    left_out = kinds.Written("Left out", network)
    for name in ("several", "named", "plain", "bare"):
        assert type(getattr(left_out, name)) is State and not getattr(left_out, name).is_assigned
    assert left_out.number.value == 1.0


def test_two_components_with_the_same_default_do_not_share_states(kinds):
    network = Network("Defaults")
    first = kinds.Defaults("First", network)
    second = kinds.Defaults("Second", network)

    for name, values in (("offset", [0.0, 0.0, 0.0]), ("scale", [1.0, 2.0]), ("gain", [3.0, 4.0])):
        one, two = getattr(first, name), getattr(second, name)
        assert type(one) is StateArray and one.value.tolist() == values
        assert not {id(member) for member in members(one)} & {id(member) for member in members(two)}

    first.offset.value = [1.0, 2.0, 3.0]
    first.gain[0].value = 30.0
    assert second.offset.value.tolist() == [0.0, 0.0, 0.0] and second.gain.value.tolist() == [3.0, 4.0]
    assert kinds.Defaults("Third", network).gain.value.tolist() == [3.0, 4.0]


def test_members_are_named_after_the_component_and_the_input(kinds):
    network = Network("Names")
    made = kinds.Sized("Made", network, x=(1.0, 2.0, 3.0))
    assert "Made:x[1]" in repr(made.x[1]) and "Made:matrix[1,0]" in repr(made.matrix[1, 0])


def table(time):
    return {"gain": 2.0 * time, "arm": np.array([time, 2.0 * time, 3.0 * time])}


def test_what_a_lookup_gives_is_followed(kinds):
    network = Network("Table")
    time = State(0.5)
    lookup = Lookup("Table", network, table, time=time, outputs=("gain", "arm"))
    arm = kinds.Sized("Arm", network, x=lookup.arm)
    gain = kinds.Unsized("Gain", network, x=lookup.gain)

    assert type(arm.x) is StateArray and arm.x.value.tolist() == [0.5, 1.0, 1.5]
    assert type(gain.x) is StateArray and gain.x.shape == () and float(gain.x.value) == 1.0
    time.value = 2.0
    assert arm.x.value.tolist() == [2.0, 4.0, 6.0] and arm.x[2].value == 6.0
    assert float(gain.x.value) == 4.0


# ---------------------------------------------------------------------------
# The size, where it is written
# ---------------------------------------------------------------------------


def test_a_size_is_written_in_brackets():
    assert StateArray[3].__origin__ is StateArray and StateArray[3].__args__ == (3,)
    assert StateArray[3, 3].__args__ == (3, 3)
    assert (StateArray[3] | None).__args__[0] == StateArray[3]
    # The class is still made and asked about as before
    array = StateArray([State(1.0), State(2.0)])
    assert isinstance(array, StateArray) and array.shape == (2,)


@pytest.mark.parametrize("size", ["3.0", "'three'", "-1", "True", "3, 2.5"])
def test_a_size_that_is_not_whole_numbers_is_an_error(tmp_path, size):
    path = tmp_path / "wrong_size.py"
    path.write_text(
        "from fullflow import Component, Network, StateArray\n\n\n"
        "class Wrong(Component):\n"
        f"    def __init__(self, name: str, network: Network, x: StateArray[{size}] = None):\n"
        "        self.setup()\n"
    )
    spec = importlib.util.spec_from_file_location("wrong_size", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    network = Network("Wrong size")
    with pytest.raises(TypeError, match="Wrong: x has a size that is not whole numbers"):
        module.Wrong("Made", network)
    assert network.component_list == []


def test_an_annotation_that_cannot_be_read_is_left_alone(tmp_path):
    path = tmp_path / "words.py"
    path.write_text(
        "from __future__ import annotations\n"
        "from fullflow import Component\n\n\n"
        "class Words(Component):\n"
        "    def __init__(self, name, network, x: 'a StateArray of positions' = None, y: Missing[StateArray] = None,\n"
        "                 z: Missing | StateArray[2] = None, w: missing.StateArray = None):\n"
        "        self.setup()\n"
    )
    spec = importlib.util.spec_from_file_location("words", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    made = module.Words("Made", Network("Words"), x=(1.0, 2.0))
    assert type(made.x) is State and made.x.value == (1.0, 2.0)
    assert type(made.y) is State and type(made.w) is State
    # A name that is not there does not hide the StateArray next to it
    assert type(made.z) is StateArray and made.z.shape == (2,)


# ---------------------------------------------------------------------------
# StateArray itself
# ---------------------------------------------------------------------------


def test_a_state_array_is_made_from_plain_numbers():
    array = StateArray([0.0, 0.0, 1.0])
    assert array.shape == (3,) and array.value.tolist() == [0.0, 0.0, 1.0]
    assert all(type(member) is State for member in members(array))

    mixed = StateArray([[State(1.0), 2], [np.float64(3.0), True]])
    assert mixed.shape == (2, 2) and mixed.value.tolist() == [[1.0, 2.0], [3.0, 1.0]]
    assert mixed[1, 1].value is True

    assert StateArray(np.arange(6.0).reshape(2, 3)).shape == (2, 3)
    assert StateArray(4.0).shape == () and StateArray(np.array(4.0)).shape == ()
    with pytest.raises(TypeError, match="numbers or scalar States"):
        StateArray(["a"])
    with pytest.raises(TypeError):
        StateArray([1.0 + 2.0j])


def test_from_input_by_itself():
    assert StateArray.from_input(None, 3).shape == (3,)
    assert StateArray.from_input(None, (2, 2)).shape == (2, 2)
    assert StateArray.from_input((1.0, 2.0)).value.tolist() == [1.0, 2.0]
    array = StateArray.full(2, 1.0)
    assert StateArray.from_input(array) is array and StateArray.from_input(array, 2) is array
    with pytest.raises(TypeError, match="needs a value, or a size"):
        StateArray.from_input(None)
    with pytest.raises(ValueError, match="has to have the shape"):
        StateArray.from_input(array, 3)


# ---------------------------------------------------------------------------
# Solves
# ---------------------------------------------------------------------------

FORCES = ["numbers", "list", "array", "states", "state array", "whole", "expression"]


def body(kinds, force):
    network = Network("Arrays")
    thrust = State(3.0)
    base = StateArray([State(1.0), State(-2.0), thrust])
    given = {
        "numbers": (1.0, -2.0, 3.0),
        "list": [1.0, -2.0, 3.0],
        "array": np.array([1.0, -2.0, 3.0]),
        "states": [State(1.0), -2.0, thrust],
        "state array": base,
        "whole": State(np.array([1.0, -2.0, 3.0])),
        "expression": 0.5 * base + base * 0.5,
    }[force]
    stiffness = {
        "whole": State(4.0 * np.eye(3)),
        "expression": 2.0 * StateArray(2.0 * np.eye(3)),
    }.get(force, 4.0 * np.eye(3))
    made = kinds.Body("Body", network, mass=2.0, force=given, stiffness=stiffness, offset=[0.1, 0.0, -0.1])
    # A member can be tracked before it has a value
    assert not made.acceleration[0].is_assigned
    network.track("position", made.position)
    network.track("x", made.position[0])
    network.track("ax", made.acceleration[0])
    network.track("energy", made.energy)
    return network


def tracks(network, compiled):
    saved = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        solver = Transient(network)
        result = solver.solve(dt=0.01, t_final=0.5, history="tracked")
        notes = python_notes(solver._cache())
        if compiled:
            # Every component is in the code, not one of them left to Python
            entry = solver._cache().__dict__.get("_compiled_transient")
            assert entry is not None and entry[1] is not None and not entry[1].python_steps
    finally:
        runtime.COMPILED = saved
    return {name: np.asarray(track["values"]) for name, track in result["tracked"].items()}, notes


def by_hand(steps, dt=0.01):
    """Backward Euler for the mass on its spring, with plain arrays."""
    force, offset, mass, stiffness = np.array([1.0, -2.0, 3.0]), np.array([0.1, 0.0, -0.1]), 2.0, 4.0
    position, velocity = np.zeros(3), np.zeros(3)
    for _ in range(steps):
        velocity = (velocity + dt * (force - stiffness * (position - offset)) / mass) / (1.0 + dt * dt * stiffness / mass)
        position = position + dt * velocity
    return position


@pytest.mark.parametrize("force", FORCES)
def test_a_transient_takes_every_kind_of_input_in_python(kinds, force):
    python, _ = tracks(body(kinds, force), False)
    assert python["position"].shape == (51, 3) and python["ax"].shape == (51,)
    assert python["position"][-1] == pytest.approx(by_hand(50), rel=1e-9)
    assert python["x"] == pytest.approx(python["position"][:, 0], abs=0.0)


@pytest.mark.parametrize("force", FORCES)
def test_a_transient_takes_every_kind_of_input_compiled(kinds, force):
    pytest.importorskip("llvmlite")
    python, _ = tracks(body(kinds, force), False)
    code, notes = tracks(body(kinds, force), True)
    assert notes == []
    for name in python:
        assert code[name] == pytest.approx(python[name], rel=1e-12, abs=1e-14), name


@pytest.mark.parametrize("force", ["numbers", "whole", "expression"])
@pytest.mark.parametrize("compiled", [False, True])
def test_a_steady_solve_takes_array_inputs(kinds, force, compiled):
    stiffness = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 2.0]])
    base = StateArray([1.0, -2.0, 3.0])
    given = {"numbers": (1.0, -2.0, 3.0), "whole": State(np.array([1.0, -2.0, 3.0])), "expression": 2.0 * base - base}[force]
    saved = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        network = Network("Rest")
        spring = kinds.Spring("Spring", network, force=given, stiffness=stiffness, offset=[0.1, 0.0, -0.1])
        SteadyState(network).solve()
    finally:
        runtime.COMPILED = saved
    expected = np.linalg.solve(stiffness, np.array([1.0, -2.0, 3.0])) + np.array([0.1, 0.0, -0.1])
    assert spring.position.value == pytest.approx(expected, rel=1e-9)
    assert spring.error.value == pytest.approx(np.zeros(3), abs=1e-9)
