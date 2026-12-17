"""Parsing of the `@pyramid` group of `nitorch register`."""
import pytest

from nitorch.core.cli import ParseError
from nitorch.cli.registration.register.parser import parser

BASE = ['@loss', 'mse', '@@fix', 'fix.nii', '@@mov', 'mov.nii']


def parse_pyramid(*args):
    return parser.parse(BASE + list(args)).pyramid


@pytest.mark.parametrize('args,name,levels', [
    ([], 'gaussian', [range(3)]),
    (['@pyramid'], 'gaussian', [range(3)]),
    (['@pyramid', ':5'], 'gaussian', [range(5)]),
    (['@pyramid', '3'], 'gaussian', [3]),
    (['@pyramid', '0', '2', '4'], 'gaussian', [0, 2, 4]),
    (['@pyramid', ':5', '--mode', 'median'], 'median', [range(5)]),
    (['@pyramid', '1:3', '--mode', 's'], 'stride', [range(1, 3)]),
    (['@pyramid', '1:4', '@affine', 'rigid'], 'gaussian', [range(1, 4)]),
])
def test_pyramid_positional_levels(args, name, levels):
    pyramid = parse_pyramid(*args)
    assert pyramid.name == name
    assert pyramid.levels == levels


@pytest.mark.parametrize('args,name,levels', [
    (['@pyramid', '--levels', ':5'], 'gaussian', [range(5)]),
    (['@pyramid', '-l', '2'], 'gaussian', [2]),
    (['@pyramid', 'median', '--levels', ':5'], 'median', [range(5)]),
    (['@pyramid', 'm'], 'median', [range(3)]),
])
def test_pyramid_legacy_syntax(args, name, levels):
    pyramid = parse_pyramid(*args)
    assert pyramid.name == name
    assert pyramid.levels == levels


def test_pyramid_keys_unchanged():
    pyramid = parse_pyramid('@pyramid', ':5', '--mode', 'median')
    assert {'name', 'levels'} <= set(pyramid)
    assert not {'mode', 'legacy_levels'} & set(pyramid)


@pytest.mark.parametrize('args', [
    ['@pyramid', 'median', ':3', '--mode', 'stride'],
    ['@pyramid', ':3', '--levels', '2'],
])
def test_pyramid_conflicts(args):
    with pytest.raises(ParseError):
        parse_pyramid(*args)
