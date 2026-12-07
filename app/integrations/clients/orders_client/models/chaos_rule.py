from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeVar

from attrs import define as _attrs_define
from attrs import field as _attrs_field

from ..models.chaos_rule_mode import ChaosRuleMode
from ..types import UNSET, Unset

T = TypeVar("T", bound="ChaosRule")


@_attrs_define
class ChaosRule:
    """
    Attributes:
        target (str):
        mode (ChaosRuleMode | Unset):  Default: ChaosRuleMode.OK.
        scope (str | Unset):  Default: '*'.
        latency_ms (int | Unset):  Default: 0.
        times (int | Unset):  Default: 0.
    """

    target: str
    mode: ChaosRuleMode | Unset = ChaosRuleMode.OK
    scope: str | Unset = "*"
    latency_ms: int | Unset = 0
    times: int | Unset = 0
    additional_properties: dict[str, Any] = _attrs_field(init=False, factory=dict)

    def to_dict(self) -> dict[str, Any]:
        target = self.target

        mode: str | Unset = UNSET
        if not isinstance(self.mode, Unset):
            mode = self.mode.value

        scope = self.scope

        latency_ms = self.latency_ms

        times = self.times

        field_dict: dict[str, Any] = {}
        field_dict.update(self.additional_properties)
        field_dict.update(
            {
                "target": target,
            }
        )
        if mode is not UNSET:
            field_dict["mode"] = mode
        if scope is not UNSET:
            field_dict["scope"] = scope
        if latency_ms is not UNSET:
            field_dict["latency_ms"] = latency_ms
        if times is not UNSET:
            field_dict["times"] = times

        return field_dict

    @classmethod
    def from_dict(cls: type[T], src_dict: Mapping[str, Any]) -> T:
        d = dict(src_dict)
        target = d.pop("target")

        _mode = d.pop("mode", UNSET)
        mode: ChaosRuleMode | Unset
        if isinstance(_mode, Unset):
            mode = UNSET
        else:
            mode = ChaosRuleMode(_mode)

        scope = d.pop("scope", UNSET)

        latency_ms = d.pop("latency_ms", UNSET)

        times = d.pop("times", UNSET)

        chaos_rule = cls(
            target=target,
            mode=mode,
            scope=scope,
            latency_ms=latency_ms,
            times=times,
        )

        chaos_rule.additional_properties = d
        return chaos_rule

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
