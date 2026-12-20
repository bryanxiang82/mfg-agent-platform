"""Who is asking: the principal a conversation runs on behalf of.

Groups are departments and roles from the identity provider (e.g. AD groups
such as "quality" or "engineering"). Data access is decided by groups; the
runtime passes the principal to tools that declare a `principal` parameter,
so the model can neither see nor change it.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Principal:
    user_id: str
    groups: frozenset[str] = field(default_factory=frozenset)

    def can_access(self, allowed_groups: frozenset[str] | set[str] | list[str]) -> bool:
        """Empty allowed_groups means every signed-in user."""
        return not allowed_groups or bool(self.groups & set(allowed_groups))

    def to_dict(self) -> dict:
        return {"user_id": self.user_id, "groups": sorted(self.groups)}

    @classmethod
    def from_dict(cls, data: dict) -> Principal:
        return cls(data["user_id"], frozenset(data.get("groups", ())))


def as_principal(actor: Principal | str) -> Principal:
    return actor if isinstance(actor, Principal) else Principal(actor)
