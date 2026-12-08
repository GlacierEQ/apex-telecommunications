from __future__ import annotations

from dataclasses import dataclass

from .telecom_math import erlang_b, normalize_e164


@dataclass(frozen=True)
class CarrierRoute:
    provider_name: str
    prefix: str
    cost_per_min: float
    latency_ms: float
    max_channels: int
    active_channels: int = 0
    asr_ratio: float = 0.99

    def __post_init__(self) -> None:
        if not self.provider_name.strip():
            raise ValueError("Provider name is required")
        if not self.prefix.startswith("+"):
            raise ValueError("Route prefix must start with '+'")
        if self.cost_per_min < 0.0 or self.latency_ms < 0.0:
            raise ValueError("Cost and latency must be non-negative")
        if self.max_channels <= 0 or self.active_channels < 0:
            raise ValueError("Invalid channel counts")
        if not (0.0 <= self.asr_ratio <= 1.0):
            raise ValueError("ASR ratio must be in [0.0, 1.0]")

    @property
    def blocking_probability(self) -> float:
        return erlang_b(float(self.active_channels), self.max_channels)

    @property
    def available_channels(self) -> int:
        return max(0, self.max_channels - self.active_channels)

    def score(self, cost_weight: float = 0.5, latency_weight: float = 0.3, quality_weight: float = 0.2) -> float:
        normalized_cost = self.cost_per_min * 100.0
        normalized_latency = self.latency_ms / 100.0
        quality_penalty = (1.0 - self.asr_ratio) * 100.0
        return (
            cost_weight * normalized_cost
            + latency_weight * normalized_latency
            + quality_weight * quality_penalty
        )


class CarrierRouter:
    def __init__(self) -> None:
        self._routes: list[CarrierRoute] = []

    def add_route(self, route: CarrierRoute) -> None:
        self._routes.append(route)

    def select_routes(
        self,
        destination_number: str,
        default_country_code: str = "1",
        max_blocking: float = 0.05,
    ) -> list[CarrierRoute]:
        e164 = normalize_e164(destination_number, default_country_code=default_country_code)
        candidates = [
            route
            for route in self._routes
            if e164.startswith(route.prefix)
            and route.available_channels > 0
            and route.blocking_probability <= max_blocking
        ]
        if not candidates:
            return []
        max_prefix_len = max(len(route.prefix) for route in candidates)
        longest_matches = [route for route in candidates if len(route.prefix) == max_prefix_len]
        return sorted(longest_matches, key=lambda r: (r.score(), r.provider_name))
