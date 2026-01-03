"""Currency exchange tool using Frankfurter API.

This tool provides real-time currency exchange rates following the
official A2A SDK patterns with LangChain @tool decorator.
"""

import httpx
from langchain_core.tools import tool


@tool
def get_exchange_rate(
    currency_from: str = 'USD',
    currency_to: str = 'EUR',
    currency_date: str = 'latest',
) -> dict:
    """Use this to get current exchange rate between two currencies.

    Args:
        currency_from: The currency code to convert from (e.g., "USD", "EUR").
        currency_to: The currency code to convert to (e.g., "EUR", "INR").
        currency_date: The date for the exchange rate in YYYY-MM-DD format,
            or "latest" for the most recent rate. Defaults to "latest".

    Returns:
        A dictionary containing the exchange rate data with keys:
        - amount: The base amount (always 1.0)
        - base: The source currency code
        - date: The date of the exchange rate
        - rates: Dictionary with target currency and its rate
        
        Or an error dictionary with key 'error' if the request fails.
        
    Examples:
        >>> get_exchange_rate("USD", "EUR")
        {'amount': 1.0, 'base': 'USD', 'date': '2024-01-15', 'rates': {'EUR': 0.92}}
        
        >>> get_exchange_rate("USD", "INR", "2024-01-01")
        {'amount': 1.0, 'base': 'USD', 'date': '2024-01-01', 'rates': {'INR': 83.25}}
    """
    try:
        response = httpx.get(
            f'https://api.frankfurter.app/{currency_date}',
            params={'from': currency_from, 'to': currency_to},
            timeout=10.0
        )
        response.raise_for_status()

        data = response.json()
        if 'rates' not in data:
            return {'error': 'Invalid API response format - missing rates data.'}
        
        return data
        
    except httpx.HTTPStatusError as e:
        return {'error': f'API request failed with status {e.response.status_code}: {e}'}
    except httpx.HTTPError as e:
        return {'error': f'Network error occurred: {e}'}
    except ValueError:
        return {'error': 'Invalid JSON response from API.'}
    except Exception as e:
        return {'error': f'Unexpected error: {e}'}
