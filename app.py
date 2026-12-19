import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PREDICTION_COLUMN = "predicted_price"
BASELINE_LABEL = "Базовая выборка"
CURRENT_LABEL = "Новая выборка"
COLORS = {
    BASELINE_LABEL: "#3265A8",
    CURRENT_LABEL: "#D47731",
}


# 1. Загрузка предсказаний

def read_predictions(file):
    """Читает CSV и возвращает корректные числовые предсказания."""
    file.seek(0)
    data = pd.read_csv(file)

    if PREDICTION_COLUMN not in data.columns:
        raise ValueError(f"В CSV отсутствует столбец '{PREDICTION_COLUMN}'.")

    values = pd.to_numeric(data[PREDICTION_COLUMN], errors="coerce")
    values = values.to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(values)
    excluded = int((~valid).sum())

    if not valid.any():
        raise ValueError("CSV не содержит корректных числовых предсказаний.")

    return values[valid], excluded


# 2. Описательная статистика

def build_statistics(samples):
    rows = []

    for label, values in samples.items():
        rows.append({
            "Выборка": label,
            "Количество объектов": len(values),
            "Среднее": np.mean(values),
            "Медиана": np.median(values),
            "Ст. отклонение": np.std(values),
            "Минимум": np.min(values),
            "25%": np.quantile(values, 0.25),
            "75%": np.quantile(values, 0.75),
            "Максимум": np.max(values),
        })

    return pd.DataFrame(rows).set_index("Выборка").round(2)


# 3. Визуализация распределений

def plot_histogram(samples):
    """Строит гистограммы с общими интервалами и нормированными частотами."""
    combined = np.concatenate(list(samples.values()))
    bins = np.histogram_bin_edges(combined, bins=25)

    fig, ax = plt.subplots(figsize=(8, 4))
    for label, values in samples.items():
        ax.hist(
            values,
            bins=bins,
            weights=np.full(len(values), 100.0 / len(values)),
            histtype="stepfilled",
            alpha=0.35,
            edgecolor=COLORS[label],
            color=COLORS[label],
            linewidth=1.5,
            label=label,
        )

    ax.set_xlabel("Предсказанная стоимость")
    ax.set_ylabel("Доля объектов, %")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_ecdf(samples):
    """Эмпирическая функция распределения предсказаний."""
    fig, ax = plt.subplots(figsize=(8, 4))

    for label, values in samples.items():
        ordered = np.sort(values)
        cumulative = np.arange(1, len(ordered) + 1) / len(ordered)
        ax.step(
            np.r_[ordered[0], ordered],
            np.r_[0.0, cumulative] * 100,
            where="post",
            color=COLORS[label],
            linewidth=2,
            label=label,
        )

    ax.set_xlabel("Предсказанная стоимость")
    ax.set_ylabel("Доля объектов с ценой не выше X, %")
    ax.set_ylim(0, 102)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


# 4. Streamlit

def main():
    import streamlit as st

    st.set_page_config(page_title="Airbnb — анализ предсказаний", layout="wide")
    st.title("Airbnb — анализ предсказаний")
    st.caption("Загрузите два CSV со столбцом predicted_price для сравнения выборок.")

    col1, col2 = st.columns(2)
    with col1:
        baseline_file = st.file_uploader(
            "Базовая выборка (CSV)", type=["csv"], key="baseline"
        )
    with col2:
        current_file = st.file_uploader(
            "Новая выборка (CSV)", type=["csv"], key="current"
        )

    samples = {}

    for label, file in [
        (BASELINE_LABEL, baseline_file),
        (CURRENT_LABEL, current_file),
    ]:
        if file is None:
            continue

        try:
            values, excluded = read_predictions(file)
        except (ValueError, UnicodeError) as error:
            st.error(f"{label}: {error}")
            continue

        samples[label] = values
        if excluded:
            st.warning(f"{label}: исключено некорректных значений — {excluded}.")

    if not samples:
        st.info("Загрузите CSV с предсказаниями.")
        return

    st.subheader("Описательная статистика")
    st.dataframe(build_statistics(samples))

    st.subheader("Распределение предсказаний")
    graph1, graph2 = st.columns(2)

    with graph1:
        st.markdown("**Гистограмма**")
        fig = plot_histogram(samples)
        st.pyplot(fig)
        plt.close(fig)

    with graph2:
        st.markdown("**Накопленное распределение (ECDF)**")
        fig = plot_ecdf(samples)
        st.pyplot(fig)
        plt.close(fig)

    if len(samples) == 2:
        difference = (
            np.median(samples[CURRENT_LABEL])
            - np.median(samples[BASELINE_LABEL])
        )
        st.metric("Изменение медианы предсказаний", f"{difference:+.2f}")
        st.caption(
            "Различие распределений предсказаний само по себе "
            "не доказывает ухудшение качества модели."
        )


if __name__ == "__main__":
    main()
