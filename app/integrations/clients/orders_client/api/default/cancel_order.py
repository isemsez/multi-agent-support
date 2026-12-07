from http import HTTPStatus
from typing import Any, cast
from urllib.parse import quote

import httpx2

from ... import errors
from ...client import AuthenticatedClient, Client
from ...models.cancel_order_request import CancelOrderRequest
from ...models.cancel_order_response import CancelOrderResponse
from ...models.error_body import ErrorBody
from ...types import UNSET, Response, Unset


def _get_kwargs(
    order_id: str,
    *,
    body: CancelOrderRequest,
    x_customer_id: None | str | Unset = UNSET,
    idempotency_key: None | str | Unset = UNSET,
) -> dict[str, Any]:
    headers: dict[str, Any] = {}
    if not isinstance(x_customer_id, Unset):
        headers["X-Customer-Id"] = x_customer_id

    if not isinstance(idempotency_key, Unset):
        headers["Idempotency-Key"] = idempotency_key

    _kwargs: dict[str, Any] = {
        "method": "post",
        "url": "/orders/{order_id}/cancel".format(
            order_id=quote(str(order_id), safe=""),
        ),
    }

    _kwargs["json"] = body.to_dict()

    headers["Content-Type"] = "application/json"

    _kwargs["headers"] = headers
    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Any | CancelOrderResponse | ErrorBody | None:
    if response.status_code == 200:
        response_200 = CancelOrderResponse.from_dict(response.json())

        return response_200

    if response.status_code == 400:
        response_400 = ErrorBody.from_dict(response.json())

        return response_400

    if response.status_code == 404:
        response_404 = ErrorBody.from_dict(response.json())

        return response_404

    if response.status_code == 409:
        response_409 = ErrorBody.from_dict(response.json())

        return response_409

    if response.status_code == 422:
        response_422 = cast(Any, None)
        return response_422

    if response.status_code == 503:
        response_503 = ErrorBody.from_dict(response.json())

        return response_503

    if client.raise_on_unexpected_status:
        raise errors.UnexpectedStatus(response.status_code, response.content)
    else:
        return None


def _build_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Response[Any | CancelOrderResponse | ErrorBody]:
    return Response(
        status_code=HTTPStatus(response.status_code),
        content=response.content,
        headers=response.headers,
        parsed=_parse_response(client=client, response=response),
    )


def sync_detailed(
    order_id: str,
    *,
    client: AuthenticatedClient | Client,
    body: CancelOrderRequest,
    x_customer_id: None | str | Unset = UNSET,
    idempotency_key: None | str | Unset = UNSET,
) -> Response[Any | CancelOrderResponse | ErrorBody]:
    """Cancel Order

    Args:
        order_id (str):
        x_customer_id (None | str | Unset): Customer the order must belong to
        idempotency_key (None | str | Unset):
        body (CancelOrderRequest):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[Any | CancelOrderResponse | ErrorBody]
    """

    kwargs = _get_kwargs(
        order_id=order_id,
        body=body,
        x_customer_id=x_customer_id,
        idempotency_key=idempotency_key,
    )

    response = client.get_httpx_client().request(
        **kwargs,
    )

    return _build_response(client=client, response=response)


def sync(
    order_id: str,
    *,
    client: AuthenticatedClient | Client,
    body: CancelOrderRequest,
    x_customer_id: None | str | Unset = UNSET,
    idempotency_key: None | str | Unset = UNSET,
) -> Any | CancelOrderResponse | ErrorBody | None:
    """Cancel Order

    Args:
        order_id (str):
        x_customer_id (None | str | Unset): Customer the order must belong to
        idempotency_key (None | str | Unset):
        body (CancelOrderRequest):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Any | CancelOrderResponse | ErrorBody
    """

    return sync_detailed(
        order_id=order_id,
        client=client,
        body=body,
        x_customer_id=x_customer_id,
        idempotency_key=idempotency_key,
    ).parsed


async def asyncio_detailed(
    order_id: str,
    *,
    client: AuthenticatedClient | Client,
    body: CancelOrderRequest,
    x_customer_id: None | str | Unset = UNSET,
    idempotency_key: None | str | Unset = UNSET,
) -> Response[Any | CancelOrderResponse | ErrorBody]:
    """Cancel Order

    Args:
        order_id (str):
        x_customer_id (None | str | Unset): Customer the order must belong to
        idempotency_key (None | str | Unset):
        body (CancelOrderRequest):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[Any | CancelOrderResponse | ErrorBody]
    """

    kwargs = _get_kwargs(
        order_id=order_id,
        body=body,
        x_customer_id=x_customer_id,
        idempotency_key=idempotency_key,
    )

    response = await client.get_async_httpx_client().request(**kwargs)

    return _build_response(client=client, response=response)


async def asyncio(
    order_id: str,
    *,
    client: AuthenticatedClient | Client,
    body: CancelOrderRequest,
    x_customer_id: None | str | Unset = UNSET,
    idempotency_key: None | str | Unset = UNSET,
) -> Any | CancelOrderResponse | ErrorBody | None:
    """Cancel Order

    Args:
        order_id (str):
        x_customer_id (None | str | Unset): Customer the order must belong to
        idempotency_key (None | str | Unset):
        body (CancelOrderRequest):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Any | CancelOrderResponse | ErrorBody
    """

    return (
        await asyncio_detailed(
            order_id=order_id,
            client=client,
            body=body,
            x_customer_id=x_customer_id,
            idempotency_key=idempotency_key,
        )
    ).parsed
