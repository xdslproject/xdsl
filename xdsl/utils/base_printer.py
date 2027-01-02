from __future__ import annotations

import sys
from collections.abc import Callable, Generator, Iterable
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from io import BufferedIOBase, RawIOBase, TextIOBase
from typing import IO, Any, Generic, NamedTuple, cast, overload

from typing_extensions import TypeVar

from xdsl.utils.identity import identity
from xdsl.utils.lexer import ContentT, Offset


@dataclass(eq=False, repr=False, init=False)
class BasePrinter(Generic[ContentT]):
    """
    Print native content to a text or binary stream, defaulting to stdout.

    Standard text streams use `identity`, and standard binary streams use `str.encode`
    (UTF-8). Custom streams require an explicit `encode` function.
    """

    stream: IO[ContentT]
    """Output stream, defaulting to stdout at construction time."""

    newline: ContentT
    indent_num_spaces: int
    _indent: int
    _current_line: int
    _current_column: Offset
    _space: ContentT
    _encode: Callable[[str], ContentT]

    class _PendingMessage(NamedTuple):
        """
        A deferred message to be printed after the line it concerns.
        """

        text: str
        begin_pos: int
        """
        Start column within the original line that the messge concerns.
        """
        end_pos: int
        """
        End column within the original line that the messge concerns.
        """
        indent: int
        """
        Indentation at which all lines of the message will be printed.
        """

    _pending_messages: list[_PendingMessage]

    @overload
    def __init__(
        self: BasePrinter[str],
        stream: IO[str] | None = None,
        encode: Callable[[str], str] | None = None,
        *,
        indent_num_spaces: int = 2,
    ) -> None: ...

    @overload
    def __init__(
        self,
        stream: IO[ContentT],
        encode: Callable[[str], ContentT] | None = None,
        *,
        indent_num_spaces: int = 2,
    ) -> None: ...

    def __init__(
        self,
        stream: IO[Any] | None = None,
        encode: Callable[[str], str | bytes] | None = None,
        *,
        indent_num_spaces: int = 2,
    ) -> None:
        if stream is None:
            stream = sys.stdout
            if encode is None:
                encode = identity
        if encode is None:
            if isinstance(stream, TextIOBase):
                encode = identity
            elif isinstance(stream, BufferedIOBase | RawIOBase):
                encode = str.encode
            else:
                raise TypeError("encode must be supplied for custom streams")
        self.stream = cast(IO[ContentT], stream)
        self._encode = cast(Callable[[str], ContentT], encode)
        self.indent_num_spaces = indent_num_spaces
        self._indent = 0
        self._current_line = 0
        self._current_column = 0
        self._pending_messages = []
        self.newline = self._encode("\n")
        self._space = self._encode(" ")

    def _write(self, content: ContentT) -> None:
        self.stream.write(content)

    def print_string(self, text: str, *, indent: int | None = None) -> None:
        """Print Python text using the configured encoding function."""
        self.print_content(self._encode(text), indent=indent)

    def print_content(self, text: ContentT, *, indent: int | None = None) -> None:
        """
        Print native content without encoding or decoding.

        This function takes into account indentation level when
        printing new lines.
        If the indentation level is specified as 0, the string is printed as-is, if `None`
        then the `Printer` instance's indentation level is used.
        """

        num_newlines = text.count(self.newline)

        if not num_newlines:
            self._current_column += len(text)
            self._write(text)
            return

        indent = self._indent if indent is None else indent
        lines = cast(list[ContentT], text.split(self.newline))

        if indent == 0 and not self._pending_messages:
            self._current_line += num_newlines
            self._current_column = len(lines[-1])
            self._write(text)
            return

        # Indentation and pending messages can change the line and column.
        self._write(lines[0])
        self._current_column += len(lines[0])
        for line in lines[1:]:
            self._print_new_line(indent=indent)
            self._write(line)
            self._current_column += len(line)

    T = TypeVar("T")

    def print_list(
        self, elems: Iterable[T], print_fn: Callable[[T], Any], delimiter: str = ", "
    ) -> None:
        for i, elem in enumerate(elems):
            if i:
                self.print_string(delimiter)
            print_fn(elem)

    @contextmanager
    def delimited(self, start: str, end: str) -> Generator[None, None, None]:
        self.print_string(start)
        yield
        self.print_string(end)

    def in_angle_brackets(self) -> AbstractContextManager[None]:
        return self.delimited("<", ">")

    def in_braces(self) -> AbstractContextManager[None]:
        return self.delimited("{", "}")

    def in_parens(self) -> AbstractContextManager[None]:
        return self.delimited("(", ")")

    def in_square_brackets(self) -> AbstractContextManager[None]:
        return self.delimited("[", "]")

    def _print_pending_messages(self) -> None:
        """Start each message on a fresh line."""
        if self._pending_messages:
            # Clear the queue first, since printing messages also prints newlines.
            messages = self._pending_messages
            self._pending_messages = []
            for message in messages:
                with self.indented(message.indent - self._indent):
                    self._print_new_line()
                    self._print_message(message)

    def _print_new_line(self, indent: int | None = None) -> None:
        self._print_pending_messages()
        indent = self._indent if indent is None else indent
        # Prints a newline, bypassing the `print_string` method
        self._write(self.newline)
        self._current_line += 1
        num_spaces = indent * self.indent_num_spaces
        # Prints indentation, bypassing the `print_string` method
        self._write(self._space * num_spaces)
        self._current_column = num_spaces

    @contextmanager
    def indented(self, amount: int = 1):
        """
        Increases the indentation level by the provided amount
        for the duration of the context.

        Only affects new lines printed within the context.
        """

        self._indent += amount
        try:
            yield
        finally:
            self._indent -= amount

    def _print_message(self, message: _PendingMessage) -> None:
        """
        Print a message at the start of a line, without leading or trailing newlines.
        The span of the message to be underlined is represented as [begin_pos, end_pos).
        """
        indent_size = self._indent * self.indent_num_spaces
        lines = message.text.split("\n")
        end_pos = max(message.end_pos, max(map(len, lines)) + indent_size + 2)
        first_line = (
            (message.begin_pos - indent_size) * "-"
            + (message.end_pos - message.begin_pos) * "^"
            + (end_pos - message.end_pos) * "-"
        )
        self.print_string(first_line)
        self._print_new_line()
        for message_line in lines:
            self.print_string("| ")
            self.print_string(message_line)
            self._print_new_line()
        self.print_string("-" * (end_pos - indent_size))
