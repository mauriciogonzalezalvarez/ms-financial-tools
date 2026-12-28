"""Core Stock domain entity.

Design note:
    The prompt states: "Assume each Stock has a 'Current Price' method that
    receives the last available price." To honor that contract cleanly while
    supporting read-only inspection inside calculations, ``current_price`` acts
    as a validated setter-getter:
      - ``stock.current_price(Decimal("185.50"))`` updates and returns the price.
      - ``stock.current_price()`` returns the last known price.
    All monetary values are stored as ``Decimal`` to eliminate binary
    floating-point rounding drift during portfolio valuation and rebalancing.
"""

from __future__ import annotations

from decimal import Decimal

from ms_financial_tools.exceptions import DomainValidationError

PriceInput = Decimal | int | float | str


def to_decimal(value: PriceInput, *, field_name: str = "value") -> Decimal:
    """Convert numeric or string input to a finite ``Decimal`` without float artifacts."""
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, (int, str)):
        try:
            result = Decimal(value)
        except Exception as exc:
            raise DomainValidationError(
                f"Invalid decimal value for '{field_name}': {value!r}."
            ) from exc
    elif isinstance(value, float):
        # Converting via str(float) avoids binary representation noise like 0.1000000000000000055.
        result = Decimal(str(value))
    else:
        raise DomainValidationError(f"Unsupported type for '{field_name}': {type(value).__name__}.")

    if not result.is_finite():
        raise DomainValidationError(f"'{field_name}' must be a finite number.")
    return result


class Stock:
    """Represents a tradable equity instrument and its last available market price."""

    def __init__(self, symbol: str, last_price: PriceInput | None = None) -> None:
        normalized = symbol.strip().upper()
        if not normalized:
            raise DomainValidationError("Stock symbol must be a non-empty string.")
        self._symbol: str = normalized
        self._last_price: Decimal | None = None
        if last_price is not None:
            self.current_price(last_price)

    @property
    def symbol(self) -> str:
        """Normalized uppercase ticker symbol (e.g., ``'META'``, ``'AAPL'``)."""
        return self._symbol

    def current_price(self, last_price: PriceInput | None = None) -> Decimal:
        """Receive/update the last available price, or return the last stored price.

        Parameters
        ----------
        last_price:
            Optional latest market price. When provided, it must be strictly
            positive and updates the stock's stored price.

        Returns
        -------
        Decimal
            The current (latest available) positive price of the stock.

        Raises
        ------
        DomainValidationError
            If ``last_price`` is non-positive, non-finite, or if no price has
            ever been supplied before reading.
        """
        if last_price is not None:
            price = to_decimal(last_price, field_name=f"{self._symbol}.last_price")
            if price <= Decimal("0"):
                raise DomainValidationError(
                    f"Price for '{self._symbol}' must be strictly positive, got {price}."
                )
            self._last_price = price

        if self._last_price is None:
            raise DomainValidationError(
                f"No current price available for '{self._symbol}'. "
                "Call current_price(last_price) first."
            )
        return self._last_price

    def __repr__(self) -> str:
        price_str = str(self._last_price) if self._last_price is not None else "None"
        return f"Stock(symbol={self._symbol!r}, last_price={price_str})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Stock):
            return NotImplemented
        return self._symbol == other._symbol

    def __hash__(self) -> int:
        return hash(self._symbol)
