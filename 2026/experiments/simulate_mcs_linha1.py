"""Simulador da Linha 1-Azul (Metrô de São Paulo) para teste de estresse do framework MCS.

Modela a dinâmica física de 23 estações (Tucuruvi -> Jabaquara), acoplamento de dwell time,
formação de train bunching e a penalidade temporal Phi(Delta t, y) quando T_max é definido
como o percentil 95 do SLA de headway entre trens (~135 s).
"""

from __future__ import annotations

import json
import math
import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


DATA_PATH = Path(__file__).parent / "linha1_azul_data.json"
OUT_PATH = Path(__file__).parent / "results_linha1_azul.json"

DT = 5.0  # passo de simulação (segundos)
WARMUP_S = 900.0  # 15 min de aquecimento
EVAL_S = 4500.0  # 75 min de avaliação em horário de pico
TOTAL_S = WARMUP_S + EVAL_S


def poisson_sample(lam: float, rng: random.Random) -> int:
    """Amostragem exata de Poisson (Knuth) para taxas baixas/médias."""
    if lam <= 0.0:
        return 0
    if lam > 30.0:
        return max(0, int(round(rng.gauss(lam, math.sqrt(lam)))))
    l_exp = math.exp(-lam)
    k = 0
    p = 1.0
    while p > l_exp:
        k += 1
        p *= rng.random()
    return k - 1


def percentile(values: List[float], p: float) -> float:
    """Calcula o percentil p (0-100) com interpolação linear."""
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


@dataclass
class Train:
    train_id: int
    station_idx: int
    time_to_next_s: float
    dwelling: bool = False
    dwell_remaining_s: float = 0.0
    load_pax: float = 0.0
    last_departure_s: float = 0.0
    current_action: str = "dispatch"


@dataclass
class PolicySpec:
    name: str
    num_signals: int
    signal_keys: List[str]
    base_latency_s: float
    tail_sigma: float
    uses_absence_invariant: bool
    hysteresis_delta: float


POLICIES: Dict[str, PolicySpec] = {
    "no_control": PolicySpec(
        name="Sem Controle (Dispatch Cego)",
        num_signals=0,
        signal_keys=[],
        base_latency_s=0.5,
        tail_sigma=0.1,
        uses_absence_invariant=False,
        hysteresis_delta=0.0,
    ),
    "full_context": PolicySpec(
        name="Contexto Completo (S, n=7)",
        num_signals=7,
        signal_keys=[
            "s1_h_front",
            "s2_h_back",
            "s3_q_next",
            "s4_load",
            "s5_heartbeat",
            "s6_hist_dw",
            "s7_ext_api",
        ],
        base_latency_s=25.0,
        tail_sigma=0.65,
        uses_absence_invariant=False,
        hysteresis_delta=0.0,
    ),
    "mcs_star": PolicySpec(
        name="Núcleo Mínimo (MCS*, k=4)",
        num_signals=4,
        signal_keys=[
            "s1_h_front",
            "s2_h_back",
            "s3_q_next",
            "s5_heartbeat",
        ],
        base_latency_s=2.5,
        tail_sigma=0.15,
        uses_absence_invariant=True,
        hysteresis_delta=0.12,
    ),
}


def compute_monthly_opex(
    data: dict, signal_keys: List[str], decisions_in_eval: int
) -> Tuple[float, Dict[str, float]]:
    """Calcula OPEX mensal paramétrico (USD/mês) para um conjunto de sinais."""
    meta = data["metadata"]
    num_stations = len(data["stations"])
    op_hours = float(meta["operating_hours_per_day"]) * float(meta["operating_days_per_month"])
    monthly_decisions = decisions_in_eval * (3600.0 / EVAL_S) * op_hours
    k_dec = monthly_decisions / 1000.0

    sig_costs = data["cost_model_usd_month"]["signals"]
    breakdown: Dict[str, float] = {}
    total = 0.0
    for sk in signal_keys:
        c = sig_costs[sk]
        cost = float(c["fixed_usd"]) + num_stations * float(c["per_station_usd"]) + k_dec * float(c["per_1k_decisions_usd"])
        breakdown[sk] = round(cost, 2)
        total += cost
    return round(total, 2), breakdown


@dataclass
class SimResult:
    policy_key: str
    scenario: str
    t_max_s: float
    mean_latency_s: float
    p95_latency_s: float
    timeout_rate: float
    headway_mean_s: float
    headway_p95_s: float
    headway_cv: float
    mean_queue_pax: float
    max_queue_pax: float
    crush_rate: float
    loss_phys: float
    loss_phi: float
    loss_total: float
    infra_cost: float


def sample_control_latency(
    spec: PolicySpec, scenario: str, rng: random.Random
) -> float:
    """Amostra latência operacional total do ciclo (telemetria + pipeline + CCO + atuação)."""
    if spec.name.startswith("Sem Controle"):
        return 0.5
    if spec.name.startswith("Núcleo Mínimo"):
        return max(0.8, rng.gauss(spec.base_latency_s, 0.4))

    # Contexto Completo (S): sofre com tail latency de joins históricos/APIs e validação humana CCO
    if scenario == "pico_nominal":
        # Regime nominal: ~25s (raramente chega perto de 135s)
        return spec.base_latency_s * math.exp(rng.gauss(0.0, 0.30))
    # Choque de demanda ou falha de sensor: fila cognitiva no CCO + contenção de pipeline
    return (spec.base_latency_s * 3.4) * math.exp(rng.gauss(0.0, spec.tail_sigma))


def choose_action(
    spec: PolicySpec,
    h_front: float,
    h_back: float,
    q_next_obs: float,
    q_max: float,
    load_ratio: float,
    sensor_stale: bool,
    nominal_headway: float,
    prev_action: str,
) -> Tuple[str, float]:
    """Seleciona ação discreta em A = {dispatch, hold, express} com histerese opcional."""
    if spec.name.startswith("Sem Controle"):
        return "dispatch", 0.0

    # Guardrail 4 / Invariante s_5: se sensor de estação está mudo, não confiar em Q=0
    if sensor_stale and spec.uses_absence_invariant:
        q_ratio = 0.65  # fallback conservador de pico na Sé
    else:
        q_ratio = q_next_obs / q_max

    # Score aditivo estilo EBM (Guardrail 1)
    hold_score = 0.0
    if h_front < 0.78 * nominal_headway and h_back > 1.15 * nominal_headway:
        hold_score = min(1.0, (0.85 * nominal_headway - h_front) / 40.0 + 0.35)

    express_score = 0.0
    if h_front > 1.35 * nominal_headway and load_ratio > 0.85 and q_ratio < 0.25:
        express_score = 0.75

    dispatch_score = 0.40

    scores = {
        "dispatch": dispatch_score,
        "hold": hold_score,
        "express": express_score,
    }
    best_action = max(scores, key=scores.get)

    # Guardrail 3: histerese para evitar oscilação na fronteira
    if best_action != prev_action and (scores[best_action] - scores[prev_action]) <= spec.hysteresis_delta:
        best_action = prev_action

    hold_extra = 0.0
    if best_action == "hold":
        # Segura proporcionalmente à diferença de headway para equalizar espaçamento
        hold_extra = min(35.0, max(10.0, 0.45 * (h_back - h_front)))

    return best_action, hold_extra


def run_simulation(
    data: dict,
    policy_key: str,
    scenario: str,
    t_max_s: float,
    seed: int = 42,
) -> SimResult:
    rng = random.Random(seed)
    meta = data["metadata"]
    stations = data["stations"]
    num_stations = len(stations)
    spec = POLICIES[policy_key]

    c_train = float(meta["train_crush_capacity_pax"])
    gamma_door = float(meta["door_flow_throughput_pax_s"])
    d0 = float(meta["door_fixed_overhead_s"])
    alpha_dwell = float(meta["alpha_dwell_s_per_pax"])
    run_time = float(meta["inter_station_run_time_s"])
    q_crit = float(meta["platform_crit_threshold_pax"])
    q_max = float(meta["platform_max_capacity_pax"])
    h_nom = float(meta["programmed_peak_headway_s"])

    # 23 trens espaçados uniformemente a cada 120s (ciclo de 2760s)
    num_trains = 23
    trains: List[Train] = []
    for k in range(num_trains):
        trains.append(
            Train(
                train_id=k,
                station_idx=k % num_stations,
                time_to_next_s=0.0,
                dwelling=True,
                dwell_remaining_s=d0,
                load_pax=c_train * 0.35,
                last_departure_s=-k * h_nom,
            )
        )

    queues = [120.0 for _ in range(num_stations)]
    last_train_visit = [-h_nom for _ in range(num_stations)]

    latencies: List[float] = []
    timeouts = 0
    decisions = 0
    headways: List[float] = []
    queue_samples: List[float] = []
    crush_steps = 0
    total_station_steps = 0
    loss_phys_acc = 0.0
    loss_phi_acc = 0.0

    kappa = 18.0  # escala da penalidade temporal Phi
    w_wait = 0.05
    w_crush = 0.015
    w_skip = 0.8

    steps = int(TOTAL_S / DT)
    for step in range(steps):
        t = step * DT
        in_eval = t >= WARMUP_S

        # Taxa de chegada por estação conforme cenário
        lambdas: List[float] = []
        for idx, st in enumerate(stations):
            lam = float(st["peak_lambda_pax_s"])
            if scenario == "choque_demanda" and 1800.0 <= t <= 3600.0:
                # Pico extremo em Luz (id 9) e Sé (id 11) — ex. evento + falha CPTM
                if st["id"] in (9, 11):
                    lam *= 2.3
                elif st["id"] in (10, 15, 16):
                    lam *= 1.4
            lambdas.append(lam)

        # Falha silenciosa de sensor na Sé (idx 10) durante 15 min no cenário 3
        sensor_failed_se = scenario == "falha_sensor" and (2100.0 <= t <= 3000.0)

        # 1) Chegada de passageiros nas plataformas
        for i in range(num_stations):
            arrivals = poisson_sample(lambdas[i] * DT, rng)
            queues[i] += arrivals

        # 2) Perturbação inicial de dwell no cenário de choque de demanda (t = 1850s)
        if scenario == "choque_demanda" and abs(t - 1850.0) < DT:
            trains[5].dwell_remaining_s += 30.0

        # 3) Dinâmica dos trens
        for idx_t, tr in enumerate(trains):
            if tr.dwelling:
                tr.dwell_remaining_s -= DT
                if tr.dwell_remaining_s <= 0.0:
                    # Fim do embarque base -> época de decisão t_0
                    lead_tr = trains[(idx_t - 1) % num_trains]
                    tail_tr = trains[(idx_t + 1) % num_trains]

                    # Headways aproximados em segundos ao longo do anel
                    cycle_s = num_stations * (run_time + 25.0)
                    pos_tr = tr.station_idx * (run_time + 25.0)
                    pos_lead = lead_tr.station_idx * (run_time + 25.0) - lead_tr.time_to_next_s
                    pos_tail = tail_tr.station_idx * (run_time + 25.0) - tail_tr.time_to_next_s

                    h_front = (pos_lead - pos_tr) % cycle_s
                    h_back = (pos_tr - pos_tail) % cycle_s
                    if h_front < 10.0:
                        h_front = 10.0
                    if h_back < 10.0:
                        h_back = 10.0

                    next_st = (tr.station_idx + 1) % num_stations
                    q_next_true = queues[next_st]
                    is_se_next = stations[next_st]["id"] == 11
                    sensor_stale = sensor_failed_se and is_se_next
                    # Se sensor falhou, telemetria reporta 0!
                    q_next_obs = 0.0 if sensor_stale else q_next_true

                    dt_ctrl = sample_control_latency(spec, scenario, rng)
                    timed_out = dt_ctrl >= t_max_s

                    if timed_out:
                        action = "dispatch"
                        hold_extra = 0.0
                    else:
                        action, hold_extra = choose_action(
                            spec=spec,
                            h_front=h_front,
                            h_back=h_back,
                            q_next_obs=q_next_obs,
                            q_max=q_max,
                            load_ratio=tr.load_pax / c_train,
                            sensor_stale=sensor_stale,
                            nominal_headway=h_nom,
                            prev_action=tr.current_action,
                        )

                    if in_eval and not spec.name.startswith("Sem Controle"):
                        decisions += 1
                        latencies.append(dt_ctrl)
                        if timed_out:
                            timeouts += 1
                            loss_phi_acc += 5000.0  # Timeout Fallback (Phi -> inf truncado)
                        else:
                            bar_lambda = sum(lambdas) / num_stations
                            loss_phi_acc += kappa * ((dt_ctrl / (t_max_s - dt_ctrl)) ** 2) * bar_lambda

                    if action == "hold" and hold_extra > 0.0:
                        tr.dwell_remaining_s = hold_extra
                        tr.current_action = "hold"
                    else:
                        # Parte para próxima estação
                        tr.dwelling = False
                        tr.current_action = action
                        tr.time_to_next_s = run_time
                        tr.station_idx = next_st
                        if in_eval and action == "express":
                            loss_phys_acc += w_skip * q_next_true
            else:
                tr.time_to_next_s -= DT
                if tr.time_to_next_s <= 0.0:
                    st_idx = tr.station_idx
                    hw = t - last_train_visit[st_idx]
                    last_train_visit[st_idx] = t
                    if in_eval and hw > 0.0:
                        headways.append(hw)

                    if tr.current_action == "express" and st_idx not in (0, 22):
                        # Pula estação sem abrir portas
                        tr.current_action = "dispatch"
                        tr.station_idx = (st_idx + 1) % num_stations
                        tr.time_to_next_s = run_time
                    else:
                        # Desembarque e embarque físicos (Eq. 2 e 3)
                        alight_r = float(stations[st_idx]["alight_ratio"])
                        alighting = tr.load_pax * alight_r
                        tr.load_pax = max(0.0, tr.load_pax - alighting)

                        free_cap = max(0.0, c_train - tr.load_pax)
                        # Janela efetiva de embarque ~20s-35s
                        boarding = min(queues[st_idx], free_cap, gamma_door * 30.0)
                        queues[st_idx] = max(0.0, queues[st_idx] - boarding)
                        tr.load_pax += boarding

                        dwell_s = d0 + alpha_dwell * (boarding + alighting)
                        tr.dwelling = True
                        tr.dwell_remaining_s = dwell_s

        if in_eval:
            for q in queues:
                queue_samples.append(q)
                total_station_steps += 1
                loss_phys_acc += w_wait * q
                if q > q_crit:
                    crush_steps += 1
                    loss_phys_acc += w_crush * ((q - q_crit) ** 2)

    hw_mean = statistics.mean(headways) if headways else h_nom
    hw_std = statistics.stdev(headways) if len(headways) > 1 else 0.0
    hw_cv = hw_std / hw_mean if hw_mean > 0 else 0.0
    hw_p95 = percentile(headways, 95.0)

    n_eval_steps = max(1, int(EVAL_S / DT))
    loss_phys_avg = loss_phys_acc / n_eval_steps
    loss_phi_avg = loss_phi_acc / max(1, decisions) if decisions > 0 else 0.0
    monthly_opex_usd, _ = compute_monthly_opex(data, spec.signal_keys, decisions)

    return SimResult(
        policy_key=policy_key,
        scenario=scenario,
        t_max_s=t_max_s,
        mean_latency_s=statistics.mean(latencies) if latencies else 0.0,
        p95_latency_s=percentile(latencies, 95.0),
        timeout_rate=(timeouts / decisions * 100.0) if decisions > 0 else 0.0,
        headway_mean_s=hw_mean,
        headway_p95_s=hw_p95,
        headway_cv=hw_cv,
        mean_queue_pax=statistics.mean(queue_samples) if queue_samples else 0.0,
        max_queue_pax=max(queue_samples) if queue_samples else 0.0,
        crush_rate=(crush_steps / total_station_steps * 100.0) if total_station_steps > 0 else 0.0,
        loss_phys=loss_phys_avg,
        loss_phi=loss_phi_avg,
        loss_total=loss_phys_avg + loss_phi_avg,
        infra_cost=monthly_opex_usd,
    )


def aggregate_mc(runs: List[SimResult]) -> Dict[str, float]:
    """Calcula média e desvio-padrão sobre N execuções Monte Carlo."""
    def ms(vals: List[float]) -> Tuple[float, float]:
        m = statistics.mean(vals)
        s = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return round(m, 2), round(s, 2)

    lat_p95_m, lat_p95_s = ms([r.p95_latency_s for r in runs])
    to_m, to_s = ms([r.timeout_rate for r in runs])
    cv_m, cv_s = ms([r.headway_cv for r in runs])
    opex_m, opex_s = ms([r.infra_cost for r in runs])
    lop_m, lop_s = ms([r.loss_total for r in runs])
    qmax_m, qmax_s = ms([r.max_queue_pax for r in runs])
    crush_m, crush_s = ms([r.crush_rate for r in runs])
    return {
        "policy_key": runs[0].policy_key,
        "scenario": runs[0].scenario,
        "t_max_s": runs[0].t_max_s,
        "n_seeds": len(runs),
        "p95_latency_mean": lat_p95_m,
        "p95_latency_std": lat_p95_s,
        "timeout_mean": to_m,
        "timeout_std": to_s,
        "hw_cv_mean": round(statistics.mean([r.headway_cv for r in runs]), 3),
        "hw_cv_std": round(statistics.stdev([r.headway_cv for r in runs]) if len(runs) > 1 else 0.0, 3),
        "opex_mean": opex_m,
        "opex_std": opex_s,
        "loss_total_mean": lop_m,
        "loss_total_std": lop_s,
        "loss_total_median": round(statistics.median([r.loss_total for r in runs]), 1),
        "max_queue_mean": qmax_m,
        "max_queue_std": qmax_s,
        "crush_mean": crush_m,
        "crush_std": crush_s,
    }


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    t_max_sla_p95 = float(data["metadata"]["sla_headway_p95_s"])
    n_seeds = 30

    scenarios = ["pico_nominal", "choque_demanda", "falha_sensor"]
    policy_keys = ["no_control", "full_context", "mcs_star"]

    mc_results: List[Dict[str, float]] = []
    for sc in scenarios:
        for pk in policy_keys:
            runs = [
                run_simulation(data, pk, sc, t_max_s=t_max_sla_p95, seed=100 + s)
                for s in range(n_seeds)
            ]
            mc_results.append(aggregate_mc(runs))

    print(f"\n=== Monte Carlo (N={n_seeds} seeds) | Linha 1-Azul | T_max = {t_max_sla_p95:.0f}s | C_max = ${data['metadata']['monthly_opex_ceiling_usd']:.0f}/mês ===")
    header = (
        f"{'Cenário':<16} {'Política':<28} {'Δt p95 (s)':<16} "
        f"{'Timeout %':<15} {'HW CV':<15} {'OPEX ($/mês)':<14} {'L_op med (méd±dp)':<22}"
    )
    print(header)
    print("-" * len(header))
    for r in mc_results:
        lat_str = f"{r['p95_latency_mean']:.1f}±{r['p95_latency_std']:.1f}"
        to_str = f"{r['timeout_mean']:.1f}±{r['timeout_std']:.1f}"
        cv_str = f"{r['hw_cv_mean']:.3f}±{r['hw_cv_std']:.3f}"
        op_str = f"${r['opex_mean']:.0f}"
        lop_str = f"{r['loss_total_median']:.0f} ({r['loss_total_mean']:.0f})"
        print(
            f"{r['scenario']:<16} {POLICIES[r['policy_key']].name:<28} {lat_str:<16} "
            f"{to_str:<15} {cv_str:<15} {op_str:<14} {lop_str:<22}"
        )

    # Varredura de sensibilidade de T_max (N=30 seeds)
    sweep_t_max = [60.0, 90.0, 120.0, 135.0, 150.0, 180.0, 240.0]
    sweep_results = []
    print(f"\n=== Sensibilidade a T_max (N={n_seeds} seeds, Cenário: choque_demanda) ===")
    print(f"{'T_max (s)':<10} {'S Timeout%':<16} {'S L_op med':<14} {'MCS* Timeout%':<16} {'MCS* L_op med':<14}")
    print("-" * 72)
    for tm in sweep_t_max:
        runs_s = [run_simulation(data, "full_context", "choque_demanda", t_max_s=tm, seed=100 + s) for s in range(n_seeds)]
        runs_m = [run_simulation(data, "mcs_star", "choque_demanda", t_max_s=tm, seed=100 + s) for s in range(n_seeds)]
        agg_s = aggregate_mc(runs_s)
        agg_m = aggregate_mc(runs_m)
        sweep_results.append({"t_max_s": tm, "full_context": agg_s, "mcs_star": agg_m})
        print(
            f"{tm:<10.0f} {agg_s['timeout_mean']:.1f}±{agg_s['timeout_std']:.1f}     "
            f"{agg_s['loss_total_median']:<14.1f} "
            f"{agg_m['timeout_mean']:.1f}±{agg_m['timeout_std']:.1f}     "
            f"{agg_m['loss_total_median']:<14.1f}"
        )

    OUT_PATH.write_text(
        json.dumps(
            {
                "n_seeds": n_seeds,
                "scenarios": mc_results,
                "t_max_sweep": sweep_results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nResultados Monte Carlo salvos em: {OUT_PATH}")


if __name__ == "__main__":
    main()
