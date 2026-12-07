from http import HTTPStatus
from typing import Any

import httpx2

from ... import errors
from ...client import AuthenticatedClient, Client
from ...models.eligibility_request import EligibilityRequest
from ...models.eligibility_response import EligibilityResponse
from ...models.error_body import ErrorBody
from ...types import UNSET, Response, Unset


def _get_kwargs(
    *,
    body: EligibilityRequest,
    x_customer_id: None | str | Unset = UNSET,
) -> dict[str, Any]:
    headers: dict[str, Any] = {}
    if not isinstance(x_customer_id, Unset):
        headers["X-Customer-Id"] = x_customer_id

    _kwargs: dict[str, Any] = {
        "method": "post",
        "url": "/refunds/eligibility",
    }

    _kwargs["json"] = body.to_dict()

    headers["Content-Type"] = "application/json"

    _kwargs["headers"] = headers
    return _kwargs


def _parse_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> EligibilityResponse | ErrorBody | None:
    if response.status_code == 200:
        response_200 = EligibilityResponse.from_dict(response.json())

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
        response_422 = ErrorBody.from_dict(response.json())

        return response_422

    if response.status_code == 502:
        response_502 = ErrorBody.from_dict(response.json())

        return response_502

    if response.status_code == 503:
        response_503 = ErrorBody.from_dict(response.json())

        return response_503

    if client.raise_on_unexpected_status:
        raise errors.UnexpectedStatus(response.status_code, response.content)
    else:
        return None


def _build_response(
    *, client: AuthenticatedClient | Client, response: httpx2.Response
) -> Response[EligibilityResponse | ErrorBody]:
    return Response(
        status_code=HTTPStatus(response.status_code),
        content=response.content,
        headers=response.headers,
        parsed=_parse_response(client=client, response=response),
    )


def sync_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: EligibilityRequest,
    x_customer_id: None | str | Unset = UNSET,
) -> Response[EligibilityResponse | ErrorBody]:
    """Check Eligibility

    Args:
        x_customer_id (None | str | Unset): Customer the order must belong to
        body (EligibilityRequest):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[EligibilityResponse | ErrorBody]
    """

    kwargs = _get_kwargs(
        body=body,
        x_customer_id=x_customer_id,
    )

    response = client.get_httpx_client().request(
        **kwargs,
    )

    return _build_response(client=client, response=response)


def sync(
    *,
    client: AuthenticatedClient | Client,
    body: EligibilityRequest,
    x_customer_id: None | str | Unset = UNSET,
) -> EligibilityResponse | ErrorBody | None:
    """Check Eligibility

    Args:
        x_customer_id (None | str | Unset): Customer the order must belong to
        body (EligibilityRequest):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        EligibilityResponse | ErrorBody
    """

    return sync_detailed(
        client=client,
        body=body,
        x_customer_id=x_customer_id,
    ).parsed


async def asyncio_detailed(
    *,
    client: AuthenticatedClient | Client,
    body: EligibilityRequest,
    x_customer_id: None | str | Unset = UNSET,
) -> Response[EligibilityResponse | ErrorBody]:
    """Check Eligibility

    Args:
        x_customer_id (None | str | Unset): Customer the order must belong to
        body (EligibilityRequest):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        Response[EligibilityResponse | ErrorBody]
    """

    kwargs = _get_kwargs(
        body=body,
        x_customer_id=x_customer_id,
    )

    response = await client.get_async_httpx_client().request(**kwargs)

    return _build_response(client=client, response=response)


async def asyncio(
    *,
    client: AuthenticatedClient | Client,
    body: EligibilityRequest,
    x_customer_id: None | str | Unset = UNSET,
) -> EligibilityResponse | ErrorBody | None:
    """Check Eligibility

    Args:
        x_customer_id (None | str | Unset): Customer the order must belong to
        body (EligibilityRequest):

    Raises:
        errors.UnexpectedStatus: If the server returns an undocumented status code and Client.raise_on_unexpected_status is True.
        httpx2.TimeoutException: If the request takes longer than Client.timeout.

    Returns:
        EligibilityResponse | ErrorBody
    """

    return (
        await asyncio_detailed(
            client=client,
            body=body,
            x_customer_id=x_customer_id,
        )
    ).parsed
