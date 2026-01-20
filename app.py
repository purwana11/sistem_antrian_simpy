# app.py
# Streamlit DES (SimPy) untuk Simulasi Antrean IGD berbasis dataset er_data.csv
# Jalankan: streamlit run app.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import simpy

# ----------------------------
# Helper: Load + clean data
# ----------------------------
@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    # Kolom yang dipakai
    for col in ["WaitTime_Mins", "StaffOnDuty", "TriageLevel"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Shift"] = df["Shift"].astype(str).str.strip().str.title()
    if "Walkout_YN" in df.columns:
        df["Walkout_YN"] = df["Walkout_YN"].astype(str).str.strip().str.title()

    df = df.dropna(subset=["WaitTime_Mins", "StaffOnDuty", "TriageLevel", "Shift"])
    df["TriageLevel"] = df["TriageLevel"].astype(int)
    return df


# ----------------------------
# SimPy Simulation
# ----------------------------
def simulate_er_shift(
    n_patients: int,
    staff_capacity: int,
    mean_service_mins: float,
    shift_duration_mins: int,
    triage_levels: np.ndarray,
    seed: int = 42,
):
    """
    DES IGD:
    - Kedatangan disebar sepanjang shift (interarrival exponential)
    - Service time exponential(mean_service_mins)
    - PriorityResource: prioritas = TriageLevel (angka kecil lebih prioritas)
    Return: list wait times (menit)
    """
    rng = np.random.default_rng(seed)

    triage_levels = np.array(triage_levels, dtype=int)
    if len(triage_levels) != n_patients:
        # fallback jika panjang beda
        triage_levels = rng.integers(1, 4, size=n_patients)

    env = simpy.Environment()
    staff = simpy.PriorityResource(env, capacity=int(staff_capacity))

    wait_times = []

    mean_interarrival = shift_duration_mins / max(n_patients, 1)

    def patient_process(pid: int, triage_level: int):
        arrival_t = env.now
        with staff.request(priority=int(triage_level)) as req:
            yield req
            start_service_t = env.now
            wait_times.append(start_service_t - arrival_t)
            service_t = rng.exponential(mean_service_mins)
            yield env.timeout(service_t)

    def arrival_generator():
        for i in range(n_patients):
            env.process(patient_process(i, triage_levels[i]))
            dt = rng.exponential(mean_interarrival)
            yield env.timeout(dt)

    env.process(arrival_generator())
    env.run(until=shift_duration_mins * 5)  # buffer agar semua pasien selesai
    return wait_times


def run_replications(
    reps: int,
    n_patients: int,
    staff_capacity: int,
    mean_service_mins: float,
    shift_duration_mins: int,
    triage_levels: np.ndarray,
    base_seed: int = 1000,
):
    all_waits = []
    means = []
    medians = []

    for r in range(reps):
        waits = simulate_er_shift(
            n_patients=n_patients,
            staff_capacity=staff_capacity,
            mean_service_mins=mean_service_mins,
            shift_duration_mins=shift_duration_mins,
            triage_levels=triage_levels,
            seed=base_seed + r,
        )
        all_waits.extend(waits)
        means.append(float(np.mean(waits)) if len(waits) else 0.0)
        medians.append(float(np.median(waits)) if len(waits) else 0.0)

    return {
        "all_waits": np.array(all_waits, dtype=float),
        "mean_of_means": float(np.mean(means)) if means else 0.0,
        "std_of_means": float(np.std(means)) if means else 0.0,
        "mean_of_medians": float(np.mean(medians)) if medians else 0.0,
    }


# ----------------------------
# UI
# ----------------------------
st.set_page_config(page_title="Simulasi Antrean IGD (SimPy)", layout="wide")
st.title("Simulasi Antrean IGD (Discrete Event Simulation - SimPy)")

with st.sidebar:
    st.header("Data")
    data_path = st.text_input("Path dataset CSV", value="er_data.csv")
    shift_duration_mins = st.number_input("Durasi shift (menit)", min_value=60, max_value=1440, value=480, step=30)

    st.header("Simulasi")
    reps = st.slider("Jumlah replikasi (stabilkan hasil)", min_value=1, max_value=50, value=10)

    st.caption("Tip: Jika laptop lambat, turunkan replikasi.")

# Load data
try:
    df = load_data(data_path)
except Exception as e:
    st.error(f"Gagal membaca dataset. Pastikan file '{data_path}' ada. Error: {e}")
    st.stop()

# Pilih shift
shift_options = sorted(df["Shift"].unique().tolist())
if not shift_options:
    st.error("Kolom Shift kosong / tidak valid.")
    st.stop()

colA, colB = st.columns([1, 2])

with colA:
    shift_name = st.selectbox("Pilih Shift", shift_options, index=0)

sub = df[df["Shift"] == shift_name].copy()
n_patients_data = len(sub)
triage_levels = sub["TriageLevel"].values

base_staff = int(round(sub["StaffOnDuty"].mean()))
data_mean_wait = float(sub["WaitTime_Mins"].mean())
data_median_wait = float(sub["WaitTime_Mins"].median())

with colA:
    st.markdown("### Baseline dari Data")
    st.write(f"Jumlah pasien (baris data) pada shift ini: **{n_patients_data}**")
    st.write(f"Rata-rata staff (StaffOnDuty): **{base_staff}**")
    st.write(f"Mean Wait (data): **{data_mean_wait:.2f} menit**")
    st.write(f"Median Wait (data): **{data_median_wait:.2f} menit**")

with colA:
    st.markdown("### Kontrol What-if")
    staff_capacity = st.slider("Jumlah staff (simulasi)", min_value=1, max_value=max(20, base_staff + 10), value=base_staff)
    mean_service_mins = st.slider("Mean waktu layanan (menit)", min_value=1.0, max_value=120.0, value=20.0, step=1.0)

    # Opsional: ubah jumlah pasien yang disimulasikan
    n_patients_sim = st.slider("Jumlah pasien disimulasikan", min_value=max(10, int(0.2 * n_patients_data)),
                              max_value=max(20, int(2.0 * n_patients_data)),
                              value=n_patients_data, step=5)

    # Jika n_patients_sim beda dari panjang triage, sampling triage dari data
    if n_patients_sim != n_patients_data:
        rng = np.random.default_rng(123)
        triage_levels_sim = rng.choice(triage_levels, size=n_patients_sim, replace=True)
    else:
        triage_levels_sim = triage_levels

run_btn = colA.button("Jalankan Simulasi", type="primary")

with colB:
    st.markdown("### Visualisasi & Hasil")

    if run_btn:
        sim = run_replications(
            reps=reps,
            n_patients=n_patients_sim,
            staff_capacity=staff_capacity,
            mean_service_mins=mean_service_mins,
            shift_duration_mins=int(shift_duration_mins),
            triage_levels=triage_levels_sim,
        )

        # KPI
        k1, k2, k3 = st.columns(3)
        k1.metric("Mean Wait (Simulasi)", f"{sim['mean_of_means']:.2f} menit")
        k2.metric("Std Mean Wait (antar replikasi)", f"{sim['std_of_means']:.2f}")
        k3.metric("Median Wait (Simulasi)", f"{sim['mean_of_medians']:.2f} menit")

        st.markdown("#### Perbandingan Distribusi (Data vs Simulasi)")

        # Plot histogram data vs simulasi
        fig = plt.figure()
        plt.hist(sub["WaitTime_Mins"].values, bins=20, alpha=0.7, label="Data")
        plt.hist(sim["all_waits"], bins=20, alpha=0.7, label="Simulasi")
        plt.title(f"Distribusi Wait Time: Data vs Simulasi ({shift_name})")
        plt.xlabel("Menit")
        plt.ylabel("Frekuensi")
        plt.legend()
        st.pyplot(fig)

        # What-if curve cepat: staff range
        st.markdown("#### Kurva What-if: Dampak Jumlah Staff terhadap Mean Wait")
        staff_min = max(1, base_staff - 3)
        staff_max = base_staff + 5
        staff_grid = list(range(staff_min, staff_max + 1))

        means_grid = []
        for sc in staff_grid:
            sim_grid = run_replications(
                reps=max(3, reps // 2),
                n_patients=n_patients_sim,
                staff_capacity=sc,
                mean_service_mins=mean_service_mins,
                shift_duration_mins=int(shift_duration_mins),
                triage_levels=triage_levels_sim,
                base_seed=2000 + sc * 10,
            )
            means_grid.append(sim_grid["mean_of_means"])

        fig2 = plt.figure()
        plt.plot(staff_grid, means_grid, marker="o")
        plt.title(f"What-if ({shift_name}): Staff vs Mean Wait")
        plt.xlabel("Jumlah Staff")
        plt.ylabel("Mean Wait (menit)")
        st.pyplot(fig2)

        st.markdown("#### Catatan Interpretasi")
        st.write(
            "- Jika kurva turun tajam saat staff ditambah, berarti sistem awalnya **bottleneck** (overload).\n"
            "- Jika penurunan mulai melandai, berarti tambahan staff memberi **manfaat marginal** yang lebih kecil.\n"
            "- Karena dataset Anda bersifat simulasi/sintetis, narasi laporan sebaiknya menekankan *proxy data* dan *what-if analysis*."
        )
    else:
        st.info("Klik **Jalankan Simulasi** untuk melihat hasil dan grafik.")
