"""
Forgalmi mennyiségek becslése kizárólag hurokdetektorokból.

Az irodalmi áttekintés (input-output: Sharma–Bullock–Bonneson 2007,
sokkhullám: Liu et al. 2009, Horváth–Tettamanti 2021) alapján egy sávra:

* ``LaneLoopEstimator`` – egy stopvonali + egy advance hurok, másodpercenkénti
  eseményadat (felfutó élek, foglaltság) és a sáv jelzésállapota alapján
  becsüli:

  - a sorhosszt [jármű] (input-output + nullázás + sokkhullám-kiterjesztés,
    ha a sor túlnyúlik az advance hurkon),
  - a késést (a becsült sor időintegrálja) [jármű*s],
  - a megállások számát (sorba / pirosba érkező járművek),
  - az áteresztett járműveket (stopvonali számlálás).

* ``EntryIOEstimator`` – a ``DetectorReader`` jelenlegi módszere: belépő és
  stopvonali hurok különbsége (összehasonlítási alap).

Az osztályok semmilyen SUMO "belső igazságot" nem használnak, így közvetlenül
beépíthetők a megfigyelésbe és a jutalomba.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class LoopSample:
    """Egy hurok egy másodperces mintája."""

    rising: int          # felfutó élek (új járművek) száma
    occupancy: float     # foglaltság [0..1]


@dataclass
class LaneLoopEstimator:
    """Sorhossz, késés és megállás becslése stopvonali + advance hurokból.

    Args:
        advance_dist: az advance hurok távolsága a stopvonaltól [m].
        free_speed: szabad haladási sebesség [m/s].
        jam_spacing: járműhossz + álló követési távolság [m] (1/k_j).
        sat_headway: telítési követési idő [s]; ennél nagyobb stopvonali
            időköz zöldben = a sor elfogyott.
        block_seconds: ennyi folyamatos advance-foglaltság után tekintjük úgy,
            hogy a sor elérte az advance hurkot [s].
        flow_alpha: az érkezési forgalom exponenciális simítási tényezője.
        discharge_wave: az oldódási hullám sebessége zöld elején [m/s]; a
            hullám által még el nem ért járművek állnak (Liu et al. 2009).
        fill: ha az advance és a stopvonal közti becsült járműszám eléri a
            tárolókapacitás ennyiszeresét (pirosban), a sor elérte a hurkot.
    """

    advance_dist: float
    free_speed: float = 13.89
    jam_spacing: float = 7.0
    sat_headway: float = 3.0
    block_seconds: int = 3
    flow_alpha: float = 0.02
    fill: float = 1.0
    discharge_wave: float = 3.0

    # belső állapot
    n_io: float = field(default=0.0, init=False)
    queue: float = field(default=0.0, init=False)
    extra: float = field(default=0.0, init=False)
    stop_gap: float = field(default=0.0, init=False)
    green_time: float = field(default=0.0, init=False)
    queue_at_green: float = field(default=0.0, init=False)
    total: float = field(default=0.0, init=False)
    adv_busy: int = field(default=0, init=False)
    blocked: bool = field(default=False, init=False)
    arrival_rate: float = field(default=0.1, init=False)
    delay_vs: float = field(default=0.0, init=False)
    stops: float = field(default=0.0, init=False)
    throughput: float = field(default=0.0, init=False)

    def __post_init__(self):
        self.horizon = int(np.ceil(self.advance_dist / self.free_speed)) + 1
        self._recent = deque([0] * self.horizon, maxlen=self.horizon)  # legújabb a végén
        self.capacity = self.advance_dist / self.jam_spacing

    def _in_transit(self) -> float:
        """Az advance hurkon már átment, de a sor végét még el nem ért járművek."""
        to_tail = max(0.0, self.advance_dist - self.total * self.jam_spacing)
        n_sec = int(round(to_tail / self.free_speed))
        if n_sec <= 0:
            return 0.0
        return float(sum(list(self._recent)[-n_sec:]))

    def update(self, adv: LoopSample, stop: LoopSample, green: bool, dt: float = 1.0) -> float:
        """Egy másodperc feldolgozása; visszaadja a becsült sorhosszt [jármű]."""
        # --- sorba / pirosba érkezők = megállások
        if adv.rising and ((not green) or self.queue > 0.5 or self.blocked):
            self.stops += adv.rising
        # --- input-output az advance és a stopvonal között
        self.n_io = max(0.0, self.n_io + adv.rising - stop.rising)
        self.throughput += stop.rising
        self._recent.append(adv.rising)
        in_transit = self._in_transit()

        # --- nullázás: zöldben hosszú stopvonali időköz -> nincs sor
        self.stop_gap = 0.0 if (stop.rising or stop.occupancy > 0.5) else self.stop_gap + dt
        if green and self.stop_gap >= self.sat_headway:
            self.n_io = min(self.n_io, in_transit)
            self.blocked, self.extra = False, 0.0

        # --- túlnyúlás (Liu et al. 2009 "A" és "B" töréspont, input-output telítődéssel kiegészítve)
        self.adv_busy = self.adv_busy + 1 if adv.occupancy >= 0.99 else 0
        full = self.n_io >= self.fill * self.capacity
        if not self.blocked and not green and (self.adv_busy >= self.block_seconds or full):
            self.blocked = True           # A pont: a sor elérte a hurkot
            self.extra = 0.0
        if not self.blocked and not green:   # pirosban az advance csak érkezőket lát
            a = self.flow_alpha
            self.arrival_rate = (1 - a) * self.arrival_rate + a * adv.rising / dt
        if self.blocked:
            if not green:
                # pirosban a sorvég a hurok mögött w = q/(k_j - k_a) sebességgel hátrál
                q = max(self.arrival_rate, 1e-3)
                kj = 1.0 / self.jam_spacing
                ka = min(q / self.free_speed, 0.9 * kj)
                self.extra += q * kj / (kj - ka) * dt
            self.extra = max(0.0, self.extra - adv.rising)   # akik átjutottak a hurkon
            if green and self.extra <= 0.0:
                self.blocked = False      # B pont: a túlnyúló sor felszívódott
        if self.blocked:
            base = max(self.n_io, self.capacity)
        else:
            base = max(0.0, self.n_io - in_transit)
        self.total = base + self.extra
        if green:
            if self.green_time == 0.0:
                self.queue_at_green = self.queue
            self.green_time += dt
            waiting = max(0.0, self.queue_at_green - self.green_time * self.discharge_wave / self.jam_spacing)
            self.queue = min(self.total, waiting)
        else:
            self.green_time = 0.0
            self.queue = self.total
        self.delay_vs += self.queue * dt
        return self.queue


@dataclass
class EntryIOEstimator:
    """Belépő és stopvonali hurok különbsége (a jelenlegi ``DetectorReader`` módszere)."""

    n: float = 0.0

    def update(self, entry: LoopSample, stop: LoopSample) -> float:
        self.n = max(0.0, self.n + entry.rising - stop.rising)
        return self.n
