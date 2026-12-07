from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeVar

from attrs import define as _attrs_define
from attrs import field as _attrs_field

from ..models.eligibility_response_code import EligibilityResponseCode

T = TypeVar("T", bound="EligibilityResponse")


@_attrs_define
class EligibilityResponse:
    """
    Attributes:
        eligible (bool):
        code (EligibilityResponseCode):
        max_amount (float):
        currency (str):
        policy_ref (str):
    """

    eligible: bool
    code: EligibilityResponseCode
    max_amount: float
    currency: str
    policy_ref: str
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        eligible = self.eligible

        code = self.code.value

        max_amount = self.max_amount

        currency = self.currency

        policy_ref = self.policy_ref

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "eligible": eligible,
                "code": code,
                "max_amount": max_amount,
                "currency": currency,
                "policy_ref": policy_ref,
            }
        )

        return field_dict

    @classmethod
    def from_dict(cls: type[T], src_dict: Mapping[str, Any]) -> T:
        d = dict(src_dict)
        eligible = d.pop("eligible")

        code = EligibilityResponseCode(d.pop("code"))

        max_amount = d.pop("max_amount")

        currency = d.pop("currency")

        policy_ref = d.pop("policy_ref")

        eligibility_response = cls(
            eligible=eligible,
            code=code,
            max_amount=max_amount,
            currency=currency,
            policy_ref=policy_ref,
        )

        eligibility_response.additional_properties = d
        return eligibility_response

    @property
    def additional_keys(self) -> list[str]:
        return list(self.additional_properties.keys())

    def __getitem__(self, key: str) -> Any:
        return self.additional_properties[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.additional_properties[key] = value

    def __delitem__(self, key: str) -> None:
        del self.additional_properties[key]

    def __contains__(self, key: str) -> bool:
        return key in self.additional_properties
