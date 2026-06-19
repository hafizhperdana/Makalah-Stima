from dataclasses import dataclass
from importlib.util import find_spec
from math import floor, isinf
from pathlib import Path
from shutil import get_terminal_size
from textwrap import wrap
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


# ==========================================================
# Optimasi Prediktif Alokasi Anggaran Prioritas Pembangunan
# Berdasarkan Tren APBN 2020-2025 Menggunakan Dynamic Programming
# ==========================================================
# Catatan:
# - Data historis 2020-2025 berasal dari Nota Keuangan APBN 2025.
# - Prediksi 2026 adalah prediksi simulatif sederhana, bukan proyeksi resmi.
# - Benefit score adalah skor pemodelan, bukan angka resmi APBN.
# - Model ini dibuat untuk kebutuhan implementasi Strategi Algoritma.
# ==========================================================


@dataclass
class Sector:
    name: str
    budget_history_t: Dict[int, float]  # triliun rupiah, 2020-2025
    apbn_role: str

    # Skor kualitatif 1-5 berdasarkan konteks Nota Keuangan APBN 2025.
    urgency: float
    coverage: float
    strategic_impact: float
    feasibility: float  # 0-1

    # Batas teknis agar tambahan tidak terlalu besar secara simulatif.
    max_additional_t: int = 120


@dataclass
class ForecastResult:
    sector: str
    budget_2025_t: float
    forecast_2026_t: float
    predicted_growth_pct: float
    predicted_increase_t: float
    predicted_increase_ratio: float
    trend_need_score: float


@dataclass
class BenefitOption:
    sector: str
    additional_budget_t: int
    raw_benefit: int
    adjusted_benefit: int


# ==========================================================
# Utility
# ==========================================================


def floor_to_step(value: float, step: int) -> int:
    return max(0, floor(value / step) * step)


def compute_growth_rates(history: Dict[int, float]) -> Dict[int, float]:
    """Menghitung growth rate tahunan dari data historis."""
    years = sorted(history.keys())
    growth_rates: Dict[int, float] = {}

    for i in range(1, len(years)):
        previous_year = years[i - 1]
        year = years[i]
        previous_value = history[previous_year]
        current_value = history[year]

        if previous_value == 0:
            raise ValueError(f"Nilai anggaran tahun {previous_year} untuk sektor tidak boleh 0.")

        growth_rates[year] = (current_value - previous_value) / previous_value

    return growth_rates


def forecast_2026_budget(history: Dict[int, float]) -> Tuple[float, float, Dict[int, float]]:
    """
    Prediksi sederhana berbasis weighted growth.

    Rumus:
        g_hat_2026 = 0.50*g_2025 + 0.30*g_2024 + 0.20*avg_growth_2021_2025
        forecast_2026 = budget_2025 * (1 + g_hat_2026)

    Alasan:
    - Data hanya 6 titik, sehingga model forecasting dibuat sederhana.
    - Tahun terbaru diberi bobot lebih besar.
    """
    growth_rates = compute_growth_rates(history)
    avg_growth = sum(growth_rates.values()) / len(growth_rates)
    g_2025 = growth_rates[2025]
    g_2024 = growth_rates[2024]

    predicted_growth = 0.50 * g_2025 + 0.30 * g_2024 + 0.20 * avg_growth
    forecast = history[2025] * (1 + predicted_growth)

    return forecast, predicted_growth, growth_rates


def build_forecasts(sectors: List[Sector]) -> Tuple[List[ForecastResult], pd.DataFrame, pd.DataFrame]:
    """
    Membentuk prediksi 2026 untuk semua sektor dan menormalisasi trend need.
    """
    raw_results = []
    growth_rows = []

    for sector in sectors:
        forecast_2026_t, predicted_growth, growth_rates = forecast_2026_budget(sector.budget_history_t)
        budget_2025_t = sector.budget_history_t[2025]
        predicted_increase_t = max(0.0, forecast_2026_t - budget_2025_t)
        predicted_increase_ratio = predicted_increase_t / budget_2025_t if budget_2025_t > 0 else 0.0

        raw_results.append({
            "sector": sector.name,
            "budget_2025_t": budget_2025_t,
            "forecast_2026_t": forecast_2026_t,
            "predicted_growth_pct": predicted_growth * 100,
            "predicted_increase_t": predicted_increase_t,
            "predicted_increase_ratio": predicted_increase_ratio,
        })

        growth_row = {"Sektor": sector.name}
        for year, value in sector.budget_history_t.items():
            growth_row[str(year)] = value
        for year, growth in growth_rates.items():
            growth_row[f"Growth {year} (%)"] = growth * 100
        growth_rows.append(growth_row)

    max_ratio = max(item["predicted_increase_ratio"] for item in raw_results) or 1.0

    forecast_results: List[ForecastResult] = []
    forecast_rows = []

    for item in raw_results:
        trend_need_score = 1 + 4 * (item["predicted_increase_ratio"] / max_ratio)

        result = ForecastResult(
            sector=item["sector"],
            budget_2025_t=item["budget_2025_t"],
            forecast_2026_t=item["forecast_2026_t"],
            predicted_growth_pct=item["predicted_growth_pct"],
            predicted_increase_t=item["predicted_increase_t"],
            predicted_increase_ratio=item["predicted_increase_ratio"],
            trend_need_score=trend_need_score,
        )
        forecast_results.append(result)

        forecast_rows.append({
            "Sektor": result.sector,
            "APBN 2025 (T)": round(result.budget_2025_t, 1),
            "Prediksi 2026 (T)": round(result.forecast_2026_t, 1),
            "Prediksi Growth 2026 (%)": round(result.predicted_growth_pct, 2),
            "Prediksi Kenaikan (T)": round(result.predicted_increase_t, 1),
            "Rasio Kenaikan": round(result.predicted_increase_ratio, 4),
            "Trend Need Score": round(result.trend_need_score, 3),
        })

    return forecast_results, pd.DataFrame(growth_rows), pd.DataFrame(forecast_rows)


# ==========================================================
# Scoring dan Benefit Curve
# ==========================================================


def compute_priority_score(
    sector: Sector,
    trend_need_score: float,
    weights: Dict[str, float]
) -> float:
    """Menghitung priority score berbasis APBN-informed dimensions."""
    return (
        weights["urgency"] * sector.urgency
        + weights["coverage"] * sector.coverage
        + weights["strategic_impact"] * sector.strategic_impact
        + weights["trend_need"] * trend_need_score
    )


def generate_benefit_options(
    sector: Sector,
    forecast: ForecastResult,
    weights: Dict[str, float],
    budget_step_t: int,
    max_absorption_pct: float,
    marginal_base_multiplier: float,
    diminishing_factors: List[float]
) -> Tuple[List[BenefitOption], Dict[str, float]]:
    """
    Membentuk opsi benefit sektor.

    Effective cap:
        min(predicted increase cap, absorption cap, max additional cap)
    """
    priority_score = compute_priority_score(
        sector=sector,
        trend_need_score=forecast.trend_need_score,
        weights=weights,
    )

    absorption_cap_t = floor_to_step(sector.budget_history_t[2025] * max_absorption_pct, budget_step_t)
    predicted_cap_t = floor_to_step(forecast.predicted_increase_t, budget_step_t)
    effective_max_t = min(sector.max_additional_t, absorption_cap_t, predicted_cap_t)

    options: List[BenefitOption] = [
        BenefitOption(
            sector=sector.name,
            additional_budget_t=0,
            raw_benefit=0,
            adjusted_benefit=0,
        )
    ]

    cumulative_raw = 0.0
    cumulative_adjusted = 0.0
    steps = effective_max_t // budget_step_t

    for step_idx in range(1, steps + 1):
        factor_idx = min(step_idx - 1, len(diminishing_factors) - 1)
        diminishing_factor = diminishing_factors[factor_idx]

        marginal_raw = priority_score * marginal_base_multiplier * diminishing_factor
        marginal_adjusted = marginal_raw * sector.feasibility

        cumulative_raw += marginal_raw
        cumulative_adjusted += marginal_adjusted

        options.append(
            BenefitOption(
                sector=sector.name,
                additional_budget_t=step_idx * budget_step_t,
                raw_benefit=round(cumulative_raw),
                adjusted_benefit=round(cumulative_adjusted),
            )
        )

    diagnostics = {
        "priority_score": priority_score,
        "trend_need_score": forecast.trend_need_score,
        "predicted_cap_t": predicted_cap_t,
        "absorption_cap_t": absorption_cap_t,
        "effective_max_t": effective_max_t,
    }

    return options, diagnostics


def build_benefit_inputs(
    sectors: List[Sector],
    forecasts: List[ForecastResult],
    weights: Dict[str, float],
    budget_step_t: int,
    max_absorption_pct: float,
    marginal_base_multiplier: float,
    diminishing_factors: List[float]
) -> Tuple[Dict[str, Dict[int, int]], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    forecast_map = {forecast.sector: forecast for forecast in forecasts}

    benefit_map: Dict[str, Dict[int, int]] = {}
    scoring_rows = []
    option_rows = []
    cap_rows = []

    for sector in sectors:
        forecast = forecast_map[sector.name]
        options, diag = generate_benefit_options(
            sector=sector,
            forecast=forecast,
            weights=weights,
            budget_step_t=budget_step_t,
            max_absorption_pct=max_absorption_pct,
            marginal_base_multiplier=marginal_base_multiplier,
            diminishing_factors=diminishing_factors,
        )

        benefit_map[sector.name] = {
            option.additional_budget_t: option.adjusted_benefit for option in options
        }

        scoring_rows.append({
            "Sektor": sector.name,
            "Urgency": sector.urgency,
            "Coverage": sector.coverage,
            "Strategic Impact": sector.strategic_impact,
            "Trend Need": round(diag["trend_need_score"], 3),
            "Priority Score": round(diag["priority_score"], 3),
            "Feasibility": sector.feasibility,
            "Peran APBN": sector.apbn_role,
        })

        cap_rows.append({
            "Sektor": sector.name,
            "Predicted Increase Cap (T)": diag["predicted_cap_t"],
            "Absorption Cap (T)": diag["absorption_cap_t"],
            "Max Additional Cap (T)": sector.max_additional_t,
            "Effective Max Additional (T)": diag["effective_max_t"],
        })

        previous_adjusted = 0
        for option in options:
            marginal_adjusted = option.adjusted_benefit - previous_adjusted
            option_rows.append({
                "Sektor": option.sector,
                "Tambahan Anggaran (T)": option.additional_budget_t,
                "Raw Benefit": option.raw_benefit,
                "Adjusted Benefit": option.adjusted_benefit,
                "Marginal Adjusted Benefit": marginal_adjusted if option.additional_budget_t > 0 else 0,
            })
            previous_adjusted = option.adjusted_benefit

    return (
        benefit_map,
        pd.DataFrame(scoring_rows),
        pd.DataFrame(option_rows),
        pd.DataFrame(cap_rows),
    )


# ==========================================================
# Dynamic Programming
# ==========================================================


def dynamic_programming_allocation(
    sectors: List[Sector],
    benefit_map: Dict[str, Dict[int, int]],
    total_budget_t: int,
    budget_step_t: int,
    exact_budget: bool = True,
) -> Tuple[int, Dict[str, int], pd.DataFrame, pd.DataFrame]:
    """Multiple-choice knapsack dengan Dynamic Programming."""
    n = len(sectors)
    negative_infinity = float("-inf")

    dp = [[negative_infinity for _ in range(total_budget_t + 1)] for _ in range(n + 1)]
    choice: List[List[Optional[int]]] = [[None for _ in range(total_budget_t + 1)] for _ in range(n + 1)]

    dp[0][0] = 0
    if not exact_budget:
        for b in range(total_budget_t + 1):
            dp[0][b] = 0

    for i in range(1, n + 1):
        sector = sectors[i - 1]
        options = benefit_map[sector.name]

        for b in range(total_budget_t + 1):
            best_value = negative_infinity
            best_option: Optional[int] = None

            for additional_budget_t, benefit in options.items():
                if additional_budget_t <= b:
                    prev = dp[i - 1][b - additional_budget_t]
                    if not isinf(prev):
                        value = prev + benefit
                        if value > best_value:
                            best_value = value
                            best_option = additional_budget_t

            dp[i][b] = best_value
            choice[i][b] = best_option

    final_budget = total_budget_t
    if not exact_budget:
        final_budget = max(range(total_budget_t + 1), key=lambda b: dp[n][b])

    max_benefit = dp[n][final_budget]
    if isinf(max_benefit):
        raise ValueError(
            "Tidak ada solusi feasible. Coba turunkan fiscal_space_ratio atau periksa effective cap."
        )

    allocation: Dict[str, int] = {}
    remaining_budget = final_budget

    for i in range(n, 0, -1):
        selected = choice[i][remaining_budget]
        if selected is None:
            raise ValueError("Gagal merekonstruksi solusi optimal.")
        sector_name = sectors[i - 1].name
        allocation[sector_name] = selected
        remaining_budget -= selected

    allocation = dict(reversed(allocation.items()))

    # Tabel ringkas hanya pada kelipatan budget_step_t.
    budget_columns = list(range(0, total_budget_t + 1, budget_step_t))
    dp_rows = []
    choice_rows = []

    for i in range(n + 1):
        stage = "Awal" if i == 0 else sectors[i - 1].name
        dp_row = {"Stage": stage}
        choice_row = {"Stage": stage}

        for b in budget_columns:
            value = dp[i][b]
            dp_row[f"B={b}"] = None if isinf(value) else value
            choice_row[f"B={b}"] = choice[i][b]

        dp_rows.append(dp_row)
        choice_rows.append(choice_row)

    return int(max_benefit), allocation, pd.DataFrame(dp_rows), pd.DataFrame(choice_rows)


def make_result_table(
    sectors: List[Sector],
    benefit_map: Dict[str, Dict[int, int]],
    allocation: Dict[str, int],
    forecast_df: pd.DataFrame,
) -> pd.DataFrame:
    forecast_map = forecast_df.set_index("Sektor").to_dict("index")
    rows = []

    for sector in sectors:
        add_budget = allocation[sector.name]
        benefit = benefit_map[sector.name][add_budget]
        history_2025 = sector.budget_history_t[2025]
        forecast_2026 = forecast_map[sector.name]["Prediksi 2026 (T)"]

        rows.append({
            "Sektor": sector.name,
            "APBN 2025 (T)": round(history_2025, 1),
            "Prediksi 2026 (T)": forecast_2026,
            "Tambahan Optimal (T)": add_budget,
            "Anggaran Simulasi 2026 (T)": round(history_2025 + add_budget, 1),
            "Adjusted Benefit Score": benefit,
        })

    return pd.DataFrame(rows)


# ==========================================================
# Data Default
# ==========================================================


def get_default_sectors() -> List[Sector]:
    return [
        Sector(
            name="Pendidikan",
            budget_history_t={2020: 473.7, 2021: 479.6, 2022: 480.3, 2023: 513.4, 2024: 581.3, 2025: 724.3},
            apbn_role="Akses pendidikan, BOS, PIP, KIP Kuliah, peningkatan kualitas SDM",
            urgency=4.0,
            coverage=5.0,
            strategic_impact=5.0,
            feasibility=0.80,
            max_additional_t=120,
        ),
        Sector(
            name="Kesehatan",
            budget_history_t={2020: 172.3, 2021: 312.4, 2022: 188.1, 2023: 185.5, 2024: 187.6, 2025: 218.5},
            apbn_role="JKN, layanan kesehatan, transformasi kesehatan, penurunan stunting",
            urgency=5.0,
            coverage=5.0,
            strategic_impact=5.0,
            feasibility=0.85,
            max_additional_t=120,
        ),
        Sector(
            name="Perlindungan Sosial",
            budget_history_t={2020: 498.0, 2021: 468.2, 2022: 460.6, 2023: 436.2, 2024: 485.1, 2025: 503.2},
            apbn_role="PKH, bansos pangan, perlindungan kelompok miskin/rentan, daya beli",
            urgency=5.0,
            coverage=5.0,
            strategic_impact=4.5,
            feasibility=0.90,
            max_additional_t=120,
        ),
        Sector(
            name="Ketahanan Pangan",
            budget_history_t={2020: 74.5, 2021: 86.0, 2022: 88.8, 2023: 115.1, 2024: 115.3, 2025: 144.6},
            apbn_role="Produksi pangan, cadangan pangan, stabilitas harga, NTP, NTN",
            urgency=5.0,
            coverage=3.5,
            strategic_impact=4.5,
            feasibility=0.75,
            max_additional_t=120,
        ),
    ]


def get_default_weights() -> Dict[str, float]:
    return {
        "urgency": 0.25,
        "coverage": 0.20,
        "strategic_impact": 0.25,
        "trend_need": 0.30,
    }


def get_default_diminishing_factors() -> List[float]:
    return [1.00, 0.82, 0.65, 0.50, 0.38, 0.30, 0.24, 0.20, 0.16, 0.13, 0.10, 0.08]


# ==========================================================
# Output
# ==========================================================


def format_cell(value: Any) -> str:
    """Membersihkan tampilan nilai untuk tabel terminal."""
    if value is None:
        return "-"

    try:
        if pd.isna(value):
            return "-"
    except (TypeError, ValueError):
        pass

    if isinstance(value, str):
        return value

    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return str(value)

    if numeric_value.is_integer():
        return str(int(numeric_value))

    return f"{numeric_value:.3f}".rstrip("0").rstrip(".")


def column_is_numeric(values: List[str]) -> bool:
    values = [value for value in values if value != "-"]
    if not values:
        return False

    for value in values:
        try:
            float(value)
        except ValueError:
            return False

    return True


def render_table(df: pd.DataFrame) -> str:
    """Membuat tabel ASCII rapi tanpa dependency tambahan."""
    if df.empty:
        return "(tidak ada data)"

    headers = [str(column) for column in df.columns]
    rows = [
        [format_cell(row[column]) for column in df.columns]
        for _, row in df.iterrows()
    ]

    widths = []
    for column_idx, header in enumerate(headers):
        widths.append(max([len(header)] + [len(row[column_idx]) for row in rows]))

    align_right = [
        column_is_numeric([row[column_idx] for row in rows])
        for column_idx in range(len(headers))
    ]

    divider = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

    def format_row(cells: List[str], header: bool = False) -> str:
        formatted_cells = []
        for idx, cell in enumerate(cells):
            if align_right[idx] and not header:
                formatted_cells.append(cell.rjust(widths[idx]))
            else:
                formatted_cells.append(cell.ljust(widths[idx]))

        return "| " + " | ".join(formatted_cells) + " |"

    lines = [divider, format_row(headers, header=True), divider]
    lines.extend(format_row(row) for row in rows)
    lines.append(divider)

    return "\n".join(lines)


def print_section(title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))


def prepare_budget_history_display(budget_history_df: pd.DataFrame) -> pd.DataFrame:
    year_columns = ["2020", "2021", "2022", "2023", "2024", "2025"]
    display_df = budget_history_df[["Sektor"] + year_columns].copy()

    for column in year_columns:
        display_df[column] = display_df[column].map(lambda value: f"{value:.1f}")

    return display_df


def prepare_growth_display(budget_history_df: pd.DataFrame) -> pd.DataFrame:
    growth_columns = [column for column in budget_history_df.columns if column.startswith("Growth")]
    display_df = budget_history_df[["Sektor"] + growth_columns].copy()
    display_df = display_df.rename(columns={
        column: column.replace("Growth ", "G ").replace(" (%)", " (%)")
        for column in growth_columns
    })

    for column in display_df.columns:
        if column != "Sektor":
            display_df[column] = display_df[column].map(lambda value: f"{value:.2f}")

    return display_df


def prepare_forecast_display(forecast_df: pd.DataFrame) -> pd.DataFrame:
    display_df = forecast_df.rename(columns={
        "APBN 2025 (T)": "APBN 2025 (Rp T)",
        "Prediksi 2026 (T)": "Prediksi 2026 (Rp T)",
        "Prediksi Growth 2026 (%)": "Growth 2026 (%)",
        "Prediksi Kenaikan (T)": "Kenaikan (Rp T)",
        "Rasio Kenaikan": "Rasio",
    }).copy()

    return display_df


def prepare_scoring_display(scoring_df: pd.DataFrame) -> pd.DataFrame:
    display_df = scoring_df.drop(columns=["Peran APBN"]).rename(columns={
        "Strategic Impact": "Impact",
        "Trend Need": "Trend",
        "Priority Score": "Priority",
        "Feasibility": "Feasible",
    }).copy()

    display_df["Priority"] = display_df["Priority"].map(lambda value: f"{value:.3f}")
    display_df["Feasible"] = display_df["Feasible"].map(lambda value: f"{value:.2f}")

    return display_df


def prepare_caps_display(caps_df: pd.DataFrame) -> pd.DataFrame:
    return caps_df.rename(columns={
        "Predicted Increase Cap (T)": "Cap Prediksi (Rp T)",
        "Absorption Cap (T)": "Cap Serap (Rp T)",
        "Max Additional Cap (T)": "Cap Maks (Rp T)",
        "Effective Max Additional (T)": "Cap Efektif (Rp T)",
    })


def prepare_options_display(options_df: pd.DataFrame) -> pd.DataFrame:
    return options_df.rename(columns={
        "Tambahan Anggaran (T)": "Tambah (Rp T)",
        "Raw Benefit": "Raw",
        "Adjusted Benefit": "Adjusted",
        "Marginal Adjusted Benefit": "Marginal",
    })


def prepare_result_display(result_df: pd.DataFrame) -> pd.DataFrame:
    return result_df.rename(columns={
        "APBN 2025 (T)": "APBN 2025 (Rp T)",
        "Prediksi 2026 (T)": "Prediksi 2026 (Rp T)",
        "Tambahan Optimal (T)": "Tambah Optimal (Rp T)",
        "Anggaran Simulasi 2026 (T)": "Simulasi 2026 (Rp T)",
        "Adjusted Benefit Score": "Benefit",
    })


def print_sector_roles(scoring_df: pd.DataFrame) -> None:
    terminal_width = get_terminal_size(fallback=(120, 30)).columns
    sector_width = max(scoring_df["Sektor"].map(len))
    text_width = max(40, terminal_width - sector_width - 8)

    print("\nPeran APBN per sektor:")
    for _, row in scoring_df.iterrows():
        sector = row["Sektor"]
        role_lines = wrap(row["Peran APBN"], width=text_width) or [""]

        print(f"- {sector.ljust(sector_width)} : {role_lines[0]}")
        for line in role_lines[1:]:
            print(f"  {' ' * sector_width}   {line}")


def print_terminal_report(
    budget_history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    scoring_df: pd.DataFrame,
    caps_df: pd.DataFrame,
    options_df: pd.DataFrame,
    result_df: pd.DataFrame,
    dp_table: pd.DataFrame,
    total_budget_t: int,
    max_benefit: int,
) -> None:
    title = "OPTIMASI PREDIKTIF ALOKASI ANGGARAN PRIORITAS PEMBANGUNAN"
    print(title)
    print("=" * len(title))
    print("Catatan: prediksi 2026 dan benefit score bersifat simulatif, bukan proyeksi resmi APBN.")
    print(f"Fiscal space simulatif         : Rp{total_budget_t} T")
    print(f"Skor adjusted benefit maksimum : {max_benefit}")

    print_section("1. Data Historis APBN")
    print(render_table(prepare_budget_history_display(budget_history_df)))

    print_section("2. Growth Rate Historis")
    print(render_table(prepare_growth_display(budget_history_df)))

    print_section("3. Prediksi Anggaran 2026")
    print(render_table(prepare_forecast_display(forecast_df)))

    print_section("4. Skoring Sektor")
    print(render_table(prepare_scoring_display(scoring_df)))
    print_sector_roles(scoring_df)

    print_section("5. Batas Efektif Alokasi")
    print(render_table(prepare_caps_display(caps_df)))

    print_section("6. Opsi Benefit per Tambahan Anggaran")
    print(render_table(prepare_options_display(options_df)))

    print_section("7. Hasil Optimasi Dynamic Programming")
    print(render_table(prepare_result_display(result_df)))

    print_section("8. DP Table Ringkas")
    print(render_table(dp_table))


def save_output_files(
    output_path: str,
    budget_history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    scoring_df: pd.DataFrame,
    caps_df: pd.DataFrame,
    options_df: pd.DataFrame,
    result_df: pd.DataFrame,
    dp_table: pd.DataFrame,
    choice_table: pd.DataFrame,
) -> str:
    output_tables = {
        "Budget_History": budget_history_df,
        "Forecast_2026": forecast_df,
        "Sector_Scoring": scoring_df,
        "Effective_Caps": caps_df,
        "Benefit_Options": options_df,
        "DP_Result": result_df,
        "DP_Table": dp_table,
        "Choice_Table": choice_table,
    }

    if find_spec("openpyxl") is not None:
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            for sheet_name, df in output_tables.items():
                df.to_excel(writer, sheet_name=sheet_name, index=False)

        return f"File Excel berhasil dibuat: {Path(output_path).resolve()}"

    output_dir = Path(output_path).with_suffix("")
    output_dir.mkdir(exist_ok=True)

    for sheet_name, df in output_tables.items():
        df.to_csv(output_dir / f"{sheet_name}.csv", index=False)

    return (
        "Package 'openpyxl' belum terpasang, sehingga file Excel dilewati.\n"
        f"Hasil tetap disimpan sebagai CSV di folder: {output_dir.resolve()}\n"
        "Untuk membuat file Excel langsung, jalankan: pip install openpyxl"
    )


# ==========================================================
# Main Program
# ==========================================================


def main() -> None:
    sectors = get_default_sectors()
    weights = get_default_weights()

    budget_step_t = 10
    max_absorption_pct = 0.20
    fiscal_space_ratio = 0.60
    marginal_base_multiplier = 5.0
    diminishing_factors = get_default_diminishing_factors()

    # 1. Prediksi anggaran 2026 berdasarkan tren APBN 2020-2025.
    forecasts, budget_history_df, forecast_df = build_forecasts(sectors)

    # 2. Bentuk scoring, benefit curve, dan batas efektif alokasi.
    benefit_map, scoring_df, options_df, caps_df = build_benefit_inputs(
        sectors=sectors,
        forecasts=forecasts,
        weights=weights,
        budget_step_t=budget_step_t,
        max_absorption_pct=max_absorption_pct,
        marginal_base_multiplier=marginal_base_multiplier,
        diminishing_factors=diminishing_factors,
    )

    # 3. Fiscal space simulatif dihitung dari sebagian total effective cap.
    total_effective_cap = caps_df["Effective Max Additional (T)"].sum()
    total_budget_t = floor_to_step(total_effective_cap * fiscal_space_ratio, budget_step_t)

    if total_budget_t <= 0:
        raise ValueError("Total budget tambahan simulatif menjadi 0. Periksa data forecast/cap.")

    # 4. Optimasi menggunakan Dynamic Programming.
    max_benefit, allocation, dp_table, choice_table = dynamic_programming_allocation(
        sectors=sectors,
        benefit_map=benefit_map,
        total_budget_t=total_budget_t,
        budget_step_t=budget_step_t,
        exact_budget=True,
    )

    result_df = make_result_table(
        sectors=sectors,
        benefit_map=benefit_map,
        allocation=allocation,
        forecast_df=forecast_df,
    )

    # 5. Tampilkan output utama.
    print_terminal_report(
        budget_history_df=budget_history_df,
        forecast_df=forecast_df,
        scoring_df=scoring_df,
        caps_df=caps_df,
        options_df=options_df,
        result_df=result_df,
        dp_table=dp_table,
        total_budget_t=total_budget_t,
        max_benefit=max_benefit,
    )

    # 6. Simpan ke Excel atau CSV fallback.
    output_path = "hasil_predictive_dp_apbn.xlsx"
    save_message = save_output_files(
        output_path=output_path,
        budget_history_df=budget_history_df,
        forecast_df=forecast_df,
        scoring_df=scoring_df,
        caps_df=caps_df,
        options_df=options_df,
        result_df=result_df,
        dp_table=dp_table,
        choice_table=choice_table,
    )

    print(f"\n{save_message}")


if __name__ == "__main__":
    main()
