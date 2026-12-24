import pytest

from xdsl.ir.affine import AffineMap
from xdsl.parser import AffineParser, ParserState
from xdsl.utils.exceptions import ParseError
from xdsl.utils.lexer import Input
from xdsl.utils.mlir_lexer import MLIRLexer


@pytest.mark.parametrize(
    "text, expected_map, expected_names",
    [
        # Only constants
        ("[3, 7]", AffineMap.from_callable(lambda: (3, 7)), ()),
        # Just SSA dims
        (
            "[%i0, %i1]",
            AffineMap.from_callable(lambda d0, d1: (d0, d1), dim_symbol_split=(2, 0)),
            ("%i0", "%i1"),
        ),
        # SSA dim & constant
        (
            "[%i0, 7]",
            AffineMap.from_callable(lambda d0: (d0, 7), dim_symbol_split=(1, 0)),
            ("%i0",),
        ),
        # SSA dims + const sums
        (
            "[%i0 + 3, %i1 + 7]",
            AffineMap.from_callable(
                lambda d0, d1: (d0 + 3, d1 + 7), dim_symbol_split=(2, 0)
            ),
            ("%i0", "%i1"),
        ),
        # SSA dim and dim + const
        (
            "[%i0, %i1 + 7]",
            AffineMap.from_callable(
                lambda d0, d1: (d0, d1 + 7), dim_symbol_split=(2, 0)
            ),
            ("%i0", "%i1"),
        ),
        # constant + d1, d1 + const
        (
            "[3 + %i1, %i1 + 7]",
            AffineMap.from_callable(
                lambda d0: (3 + d0, d0 + 7), dim_symbol_split=(1, 0)
            ),
            ("%i1",),
        ),
        # Mix of constant + dim0 * const + dim1
        (
            "[3 + %i0 * 7 + %i1, 7]",
            AffineMap.from_callable(
                lambda d0, d1: (3 + d0 * 7 + d1, 7), dim_symbol_split=(2, 0)
            ),
            ("%i0", "%i1"),
        ),
        # A symbol operand is wrapped in `symbol(...)` and follows the dims
        (
            "[%i0 + symbol(%n)]",
            AffineMap.from_callable(lambda d0, s0: (d0 + s0,), dim_symbol_split=(1, 1)),
            ("%i0", "%n"),
        ),
        (
            "[symbol(%n) + %i0, %i1]",
            AffineMap.from_callable(
                lambda d0, d1, s0: (s0 + d0, d1), dim_symbol_split=(2, 1)
            ),
            ("%i0", "%i1", "%n"),
        ),
    ],
)
def test_parse_affine_map_of_ssa_ids(
    text: str, expected_map: AffineMap, expected_names: tuple[str, ...]
):
    parser = AffineParser(ParserState(MLIRLexer(Input(text, ""))))
    amap, spans = parser.parse_affine_map_of_ssa_ids()

    assert amap == expected_map
    assert tuple(span.text for span in spans) == expected_names


def test_parse_affine_map_of_ssa_ids_dim_and_symbol_clash():
    parser = AffineParser(ParserState(MLIRLexer(Input("[%i0 + symbol(%i0)]", ""))))
    with pytest.raises(ParseError, match="both as a dimension and a symbol"):
        parser.parse_affine_map_of_ssa_ids()
