"""Sequential export of the Quinton notebook. Run from repository root."""

# %% [markdown]
# # Quinton injection-induced seismicity: reproducibility workflow
# 
# Section 7 compares voting weights using continuous out-of-fold cumulative seismic energy in Cycle 1. The minimum-MAE ratio is selected by default; the original 1:1:2 ratio remains available for comparison. The choice to explore energy metrics followed inspection of Cycle 2, so Cycle 2 comparisons are retrospective. Run with the original CSV; synthetic tests are not research data.

# %% [markdown]
# ## 1. Configuration and imports
# 
# Change paths and reproduction options here. All outputs are written to a portable output folder. `LEGACY` settings deliberately preserve the source behavior pending scientific review.

# %%
import os
import sys
import json
import hashlib
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, VotingClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import f1_score, confusion_matrix, balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
from lightgbm import LGBMClassifier

DATA_PATH = Path(os.environ.get('QUINTON_DATA', 'data/quinton_data_1.8_with_frac_filter.csv'))
OUTPUT_DIR = Path(os.environ.get('QUINTON_OUTPUT', 'outputs'))
FIGURE_DIR = OUTPUT_DIR / 'figures'
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DPI = int(os.environ.get('QUINTON_DPI', '600'))
SEED = 42
N_JOBS = int(os.environ.get('QUINTON_JOBS', '1'))
TRAIN_SHUTIN_DAY = 253
TEST_SHUTIN_DAY = 320
HF_START, HF_END = '2019-07-24', '2019-08-20'
CYCLE2_START = '2020-09-24'
LEGACY_DROP_FIRST_ROW = True
LEGACY_ZERO_HF = True
WEIGHT_VALUES = range(1, 5)
MANUSCRIPT_WEIGHTS = (1, 1, 2)
REFERENCE_WEIGHTS = MANUSCRIPT_WEIGHTS
# Toggle the optional training-window sensitivity experiment.
RUN_EXTENDED = os.environ.get('QUINTON_EXTENDED', '1') == '1'
RUN_SHAP = os.environ.get('QUINTON_SHAP', '1') == '1'
SHAP_MAX_SAMPLES = int(os.environ.get('QUINTON_SHAP_SAMPLES', '2000'))
SHAP_BACKGROUND = int(os.environ.get('QUINTON_SHAP_BACKGROUND', '150'))
input_cols = ['Elapsed Time', 'Cumulative Injection Volume', 'Daily Injection Pressure Delta']
output = 'equivalent_mag'
plt.rcParams.update({'font.family':'DejaVu Serif', 'axes.grid':False})
packages = ['numpy','pandas','scikit-learn','lightgbm','matplotlib','shap','scipy','statsmodels','seaborn']
versions = {'python':sys.version, **{p:version(p) for p in packages}}
(OUTPUT_DIR / 'environment.json').write_text(json.dumps(versions, indent=2))
print(versions)

# %% [markdown]
# ## 2. Load and validate daily input
# 
# The supplied HTML reads a preprocessed daily CSV, not the original earthquake and disposal records. Required columns are checked. The first row removal and 28-day zeroing are retained to preserve the legacy model; they require author confirmation.

# %%
if not DATA_PATH.is_file():
    raise FileNotFoundError(f'Missing required input: {DATA_PATH.resolve()}. Place the original CSV in data/ or set QUINTON_DATA.')
raw = pd.read_csv(DATA_PATH)
required = ['date','daily_volume','pressure','seismic_energy','equivalent_mag','mags']
missing = sorted(set(required) - set(raw.columns))
if missing:
    raise ValueError(f'Missing required CSV columns: {missing}')
raw['date'] = pd.to_datetime(raw['date'], errors='raise').dt.normalize()
if raw['date'].isna().any() or raw['date'].duplicated().any() or not raw['date'].is_monotonic_increasing:
    raise ValueError('Expected nonmissing, unique, chronologically sorted daily dates.')
for col in ['daily_volume','pressure','seismic_energy','equivalent_mag']:
    raw[col] = pd.to_numeric(raw[col], errors='raise')
    if not np.isfinite(raw[col].dropna()).all():
        raise ValueError(f'Nonfinite values in {col}')
raw = raw.iloc[1:].copy() if LEGACY_DROP_FIRST_ROW else raw.copy()
if raw.empty:
    raise ValueError('No daily rows after first-row handling.')
print('Input:', DATA_PATH, 'SHA256:', hashlib.sha256(DATA_PATH.read_bytes()).hexdigest())
print('Date range:', raw.date.min(), raw.date.max(), 'rows:', len(raw))
print('Missing numeric input counts:', raw[required[1:5]].isna().sum().to_dict())
(OUTPUT_DIR/'input_sha256.txt').write_text(hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()+'\n')

# %% [markdown]
# ## 3. Observed injection and seismicity overview
# 
# Original overview plot, before the legacy HF zeroing. It uses the daily input and individual magnitudes in `mags`.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.dates import DateFormatter
from matplotlib.ticker import LogLocator, LogFormatterSciNotation


# =============================================================================
# LOAD DATA
# =============================================================================

fdf = raw.copy()


# =============================================================================
# FUNCTIONS
# =============================================================================

def mag_to_energy_j(m):
    return 10 ** (1.5 * m + 4.8)


def ensure_list(x):

    if isinstance(x, (list, tuple, np.ndarray)):
        return list(x)

    if pd.isna(x) or x == '':
        return []

    if isinstance(x, str):

        import json

        try:
            return list(json.loads(x))

        except Exception:
            s = x.strip().strip('[]')
            return [float(t) for t in s.split(',')] if s else []

    return [x]


def rolling_smooth(y, w=3):

    if w <= 1:
        return np.asarray(y)

    return (
        pd.Series(y)
        .rolling(w, min_periods=1, center=True)
        .mean()
        .values
    )


# =============================================================================
# COLORS
# =============================================================================

COL_VOL  = 'tab:blue'
COL_ENG  = 'tab:green'
COL_PRES = 'tab:brown'
COL_MAG  = 'red'

LBL_VOL  = '#0D47A1'
LBL_ENG  = '#1B5E20'
LBL_PRES = '#4E342E'
LBL_MAG  = '#B71C1C'


# =============================================================================
# MAIN PLOT FUNCTION
# =============================================================================

def plot_seismic_final(
    fdf,
    min_mag=1.8,
    dot_size=15,
    log_energy=True,
    smooth_window=3,
    window_end=None
):

    # -------------------------------------------------------------------------
    # Prepare data
    # -------------------------------------------------------------------------

    df = fdf.copy()

    df['date'] = pd.to_datetime(df['date'])

    df = (
        df.sort_values('date')
        .reset_index(drop=True)
    )

    df['mags'] = df['mags'].apply(ensure_list)

    df['pressure'] = (
        pd.to_numeric(
            df['pressure'],
            errors='coerce'
        )
        .fillna(0)
    )

    df['daily_volume'] = (
        pd.to_numeric(
            df['daily_volume'],
            errors='coerce'
        )
        .fillna(0)
    )


    # -------------------------------------------------------------------------
    # Seismic energy
    # -------------------------------------------------------------------------

    if (
        'seismic_energy' not in df.columns
        or df['seismic_energy'].isna().any()
    ):

        df['seismic_energy'] = df['mags'].apply(
            lambda L: np.sum(
                [mag_to_energy_j(m) for m in L]
            )
        )


    # -------------------------------------------------------------------------
    # Cumulative volume and energy
    # -------------------------------------------------------------------------

    df['cum_volume'] = df['daily_volume'].cumsum()

    df['cum_energy'] = (
        df['seismic_energy']
        .fillna(0)
        .cumsum()
    )

    vol = rolling_smooth(
        df['cum_volume'],
        smooth_window
    )

    eng = rolling_smooth(
        df['cum_energy'],
        smooth_window
    )


    # -------------------------------------------------------------------------
    # Individual seismic events
    # -------------------------------------------------------------------------

    ev = []

    for _, r in df[['date', 'mags']].iterrows():

        for m in r['mags']:

            if m >= min_mag:

                ev.append({
                    'date': r['date'],
                    'mag': m
                })

    events = pd.DataFrame(ev)


    # =============================================================================
    # FIGURE
    # =============================================================================

    fig, (ax1, ax_p) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(12, 8.5),
        sharex=True,
        gridspec_kw={
            'height_ratios': [3, 1]
        }
    )

    ax1.grid(
        True,
        linestyle='--',
        alpha=0.25
    )

    ax1.margins(x=0.02)


    # =============================================================================
    # PANEL A
    # CUMULATIVE INJECTION VOLUME
    # =============================================================================

    l_vol, = ax1.plot(
        df['date'],
        vol,
        color=COL_VOL,
        linewidth=2.4,
        label='Cumulative Injected Volume'
    )

    ax1.set_ylabel(
        'Cumulative Injected Volume (bbl)',
        color=LBL_VOL,
        fontweight='bold'
    )

    ax1.tick_params(
        axis='y',
        labelcolor=LBL_VOL
    )


    # =============================================================================
    # CUMULATIVE SEISMIC ENERGY
    # =============================================================================

    ax2 = ax1.twinx()

    ax2.spines['right'].set_visible(True)

    ax2.spines['right'].set_linewidth(1.2)

    ax2.spines['right'].set_edgecolor(
        COL_ENG
    )

    l_eng, = ax2.plot(
        df['date'],
        eng,
        color=COL_ENG,
        linewidth=2.2,
        label='Cumulative Seismic Energy Released'
    )

    ax2.set_ylabel(
        'Cumulative Seismic Energy Released (J)',
        color=LBL_ENG,
        fontweight='bold'
    )

    ax2.tick_params(
        axis='y',
        labelcolor=LBL_ENG
    )

    if log_energy:

        ax2.set_yscale('log')

        ax2.yaxis.set_major_locator(
            LogLocator(numticks=8)
        )

        ax2.yaxis.set_major_formatter(
            LogFormatterSciNotation(10)
        )


    # =============================================================================
    # MAGNITUDE AXIS
    # =============================================================================

    ax3 = ax1.twinx()

    ax3.spines['right'].set_position(
        ('outward', 55)
    )

    ax3.spines['right'].set_visible(True)

    ax3.spines['right'].set_linewidth(1.2)

    ax3.spines['right'].set_edgecolor(
        COL_MAG
    )

    ax3.set_ylabel(
        'Magnitude',
        color=LBL_MAG,
        fontweight='bold'
    )

    ax3.tick_params(
        axis='y',
        colors=LBL_MAG
    )

    if not events.empty:

        ax3.scatter(
            events['date'],
            events['mag'],
            s=dot_size,
            facecolors='none',
            edgecolors=COL_MAG,
            linewidths=0.8,
            alpha=0.9,
            zorder=3
        )

        ax3.set_ylim(
            min_mag - 0.1,
            events['mag'].max() + 0.3
        )


    # =============================================================================
    # HF INTERVAL
    # =============================================================================

    HF_START = pd.Timestamp('2019-07-24')
    HF_END   = pd.Timestamp('2019-08-20')

    hf_span = ax1.axvspan(
        HF_START,
        HF_END,
        color='orange',
        alpha=0.25,
        label='HF Days'
    )


    # -------------------------------------------------------------------------
    # Panel A label
    # -------------------------------------------------------------------------

    ax3.text(
        0.01,
        0.97,
        '(a)',
        transform=ax3.transAxes,
        fontsize=11,
        fontweight='bold',
        va='top',
        ha='left',
        zorder=5
    )


    # =============================================================================
    # PANEL B
    # DAILY INJECTION PRESSURE
    # =============================================================================

    ax_p.fill_between(
        df['date'],
        df['pressure'],
        color=COL_PRES,
        alpha=0.30,
        zorder=1
    )

    ax_p.plot(
        df['date'],
        df['pressure'],
        color=COL_PRES,
        linewidth=1.2,
        label='Injection Pressure (psi)',
        zorder=2
    )

    ax_p.set_ylabel(
        'Daily Injection Pressure (psi)',
        color=LBL_PRES,
        fontweight='bold'
    )

    ax_p.tick_params(
        axis='y',
        labelcolor=LBL_PRES
    )


    # -------------------------------------------------------------------------
    # Pressure panel spines
    # -------------------------------------------------------------------------

    ax_p.spines['left'].set_visible(True)

    ax_p.spines['left'].set_linewidth(1.2)

    ax_p.spines['left'].set_edgecolor(
        COL_PRES
    )

    ax_p.spines['right'].set_visible(True)

    ax_p.spines['right'].set_linewidth(1.2)

    ax_p.spines['right'].set_edgecolor(
        COL_PRES
    )

    ax_p.grid(
        True,
        linestyle='--',
        alpha=0.25
    )

    ax_p.margins(x=0.02)


    # -------------------------------------------------------------------------
    # Same HF shading on pressure panel
    # -------------------------------------------------------------------------

    ax_p.axvspan(
        HF_START,
        HF_END,
        color='orange',
        alpha=0.25
    )


    # -------------------------------------------------------------------------
    # Pressure legend
    # -------------------------------------------------------------------------

    ax_p.legend(
        loc='upper right',
        frameon=True,
        fontsize=10
    )


    # -------------------------------------------------------------------------
    # Panel B label
    # -------------------------------------------------------------------------

    ax_p.text(
        0.01,
        0.92,
        '(b)',
        transform=ax_p.transAxes,
        fontsize=11,
        fontweight='bold',
        va='top',
        ha='left',
        zorder=5
    )


    # =============================================================================
    # X AXIS
    # =============================================================================

    ax_p.xaxis.set_major_formatter(
        DateFormatter('%m/%y')
    )

    for label in ax_p.get_xticklabels():

        label.set_rotation(0)

        label.set_horizontalalignment(
            'center'
        )


    # =============================================================================
    # WINDOW
    # =============================================================================

    if window_end is None:

        mask = np.ones(
            len(df),
            dtype=bool
        )

    else:

        window_end = pd.Timestamp(
            window_end
        )

        mask = (
            df['date'] <= window_end
        )

        ax1.set_xlim(
            df['date'].min(),
            window_end
        )


    # =============================================================================
    # VOLUME LIMIT
    # =============================================================================

    ymax_vol = df.loc[
        mask,
        'cum_volume'
    ].max()

    ax1.set_ylim(
        0,
        ymax_vol * 1.05
        if pd.notna(ymax_vol)
        else 1
    )


    # =============================================================================
    # ENERGY LIMIT
    # =============================================================================

    ymax_eng = df.loc[
        mask,
        'cum_energy'
    ].max()

    if log_energy:

        ymin_eng = (
            df.loc[
                mask,
                'cum_energy'
            ]
            .replace(0, np.nan)
            .min()
        )

        if (
            pd.isna(ymin_eng)
            or ymin_eng <= 0
        ):
            ymin_eng = 1e-6

        ax2.set_ylim(
            ymin_eng,
            ymax_eng * 1.05
            if pd.notna(ymax_eng)
            and ymax_eng > 0
            else 1
        )

    else:

        ax2.set_ylim(
            0,
            ymax_eng * 1.05
            if pd.notna(ymax_eng)
            else 1
        )


    # =============================================================================
    # PRESSURE LIMIT
    # =============================================================================

    ax_p.set_ylim(
        0,
        2500
    )


    # =============================================================================
    # TITLE
    # =============================================================================

    ax1.set_title(
        'Cumulative Injected Volume & Cumulative Seismic Energy Released with Magnitude Overlay'
    )


    # =============================================================================
    # TOP LEGEND
    #
    # HF DAYS FORCED TO APPEAR LAST
    # =============================================================================

    ax1.legend(
        handles=[
            l_vol,
            l_eng,
            hf_span
        ],

        labels=[
            'Cumulative Injected Volume',
            'Cumulative Seismic Energy Released',
            'Nearby Hydraulic Fracturing Days'
        ],

        loc='upper right',
        bbox_to_anchor=(1, 0.90),
        frameon=True,
        fontsize=10
    )


    # =============================================================================
    # X LABEL
    # =============================================================================

    ax_p.set_xlabel(
        'Date (MM/YY)',
        fontsize=11
    )


    # =============================================================================
    # SAVE AND SHOW
    # =============================================================================

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "first_pic.png",
        dpi=FIGURE_DPI,
        bbox_inches='tight'
    )

    plt.show()


# =============================================================================
# RUN
# =============================================================================

plot_seismic_final(
    fdf,
    min_mag=1.8,
    dot_size=25,
    log_energy=False,
    window_end='2022-10-31'
)

# %% [markdown]
# ## 4. Cycle preprocessing and feature construction
# 
# Legacy behavior: zero four fields during the HF interval (inclusive), fill missing numeric values with zero, construct daily grids and calculate cycle-specific elapsed time, cumulative injected volume and signed pressure differences. Class 0 includes equivalent magnitudes below 1.8.

# %%
fdf = raw.copy()
hf_mask = fdf['date'].between(HF_START, HF_END)
print('HF rows in input:', int(hf_mask.sum()))
print('Volume in HF window before zeroing:', fdf.loc[hf_mask,'daily_volume'].sum())
if LEGACY_ZERO_HF:
    fdf.loc[hf_mask, ['daily_volume','pressure','seismic_energy','equivalent_mag']] = 0
full_range = pd.date_range(fdf.date.min(), fdf.date.max(), freq='D')
fdf = fdf.set_index('date').reindex(full_range).rename_axis('date').reset_index()
num_cols = fdf.select_dtypes(include=[np.number]).columns
fdf[num_cols] = fdf[num_cols].fillna(0)
fdf['Unnamed: 0'] = np.arange(len(fdf))
fdf['Active_Injection'] = (fdf.daily_volume > 0).astype(int)

def prepare_cycle(frame):
    d = frame.copy()
    if d.empty:
        raise ValueError('Both injection cycles must contain data.')
    d['Cumulative Injection Volume'] = d.daily_volume.cumsum()
    d['Elapsed Time'] = (d.date - d.date.min()).dt.days + 1
    d['Daily Injection Pressure Delta'] = d.pressure.diff().fillna(0)
    d['Active_Injection'] = (d.daily_volume != 0).astype(int)
    return d

training_data = prepare_cycle(fdf.loc[fdf.date < CYCLE2_START])
testing_data = prepare_cycle(fdf.loc[fdf.date >= CYCLE2_START])

def bin_targets(y):
    y = np.asarray(y)
    return np.digitize(y, [1.8, 2.5, 3.0]).astype(int)

X_train, X_test = training_data[input_cols].copy(), testing_data[input_cols].copy()
y_train, y_test = training_data[output], testing_data[output]
y_train_classes, y_test_classes = bin_targets(y_train), bin_targets(y_test)
y_train_arr, y_test_arr = y_train_classes, y_test_classes
t_train = training_data['Elapsed Time'].to_numpy()
t_test = testing_data['Elapsed Time'].to_numpy()
assert training_data.date.max() < testing_data.date.min()
assert list(X_train.columns) == list(X_test.columns) == input_cols
assert np.isfinite(X_train.to_numpy()).all() and np.isfinite(X_test.to_numpy()).all()
assert np.array_equal(bin_targets([0,1.799,1.8,2.499,2.5,2.999,3]), [0,0,1,1,2,2,3])
print('Training:', len(X_train), np.bincount(y_train_classes,minlength=4))
print('Testing:', len(X_test), np.bincount(y_test_classes,minlength=4))
training_data.to_csv(OUTPUT_DIR/'training_daily.csv',index=False)
testing_data.to_csv(OUTPUT_DIR/'testing_daily.csv',index=False)

# %% [markdown]
# ## 5. First-cycle training plot
# 
# Original plot formatting, using the processed training cycle.

# %%
import matplotlib.pyplot as plt
import numpy as np

fig, (ax_energy, ax_pres, ax_train) = plt.subplots(
    nrows=3, 
    ncols=1, 
    figsize=(12, 11), 
    sharex=True, 
    gridspec_kw={'height_ratios': [1.5, 0.5, 0.5]}
)

# ── Top panel: Volume (left) & Seismic Energy (right) ────────────────────────
ax_energy.plot(
    training_data['Elapsed Time'], 
    training_data['Cumulative Injection Volume'], 
    label='Cumulative Injected Volume', 
    color='#1976D2',
    linestyle='--',
    linewidth=1.8,
    zorder=2
)
ax_energy.set_ylabel('Cumulative Injected Volume (bbl)', fontweight='bold', color='black')
ax_energy.tick_params(axis='y', labelcolor='black')

ax_vol = ax_energy.twinx()
ax_vol.plot(
    training_data['Elapsed Time'], 
    training_data['seismic_energy'].cumsum(), 
    label='Cumulative Seismic Energy Released', 
    color='#1976D2',
    linestyle='-',
    linewidth=2.5,
    zorder=3
)
ax_vol.set_ylabel('Cumulative Seismic Energy Released (J)', fontweight='bold', color='black')
ax_vol.tick_params(axis='y', labelcolor='black')

lines, labels = ax_energy.get_legend_handles_labels()
lines2, labels2 = ax_vol.get_legend_handles_labels()
ax_energy.legend(lines + lines2, labels + labels2, loc='upper left', frameon=True)
ax_energy.set_title(
    'First Injection Cycle Cumulative Injected Volume and Seismic Energy Released', 
    fontsize=14, fontweight='bold', pad=20
)
ax_energy.grid(True, linestyle='--', alpha=0.4)
ax_energy.set_xlim(0, training_data['Elapsed Time'].max())

# ── Middle panel: Daily Injection Pressure Variation ─────────────────────────
ax_pres.plot(
    training_data['Elapsed Time'],
    training_data['Daily Injection Pressure Delta'],
    color='#1976D2',
    linewidth=1.0,
    alpha=0.85
)
ax_pres.axhline(0, color='black', linewidth=0.7, linestyle='--', alpha=0.4)
ax_pres.set_ylabel('Daily Injection\nPressure Variation (psi)', fontweight='bold', color='black')
ax_pres.tick_params(axis='y', labelcolor='black')
ax_pres.grid(True, linestyle=':', alpha=0.5)

# ── Bottom panel: Training Classes ───────────────────────────────────────────
ax_train.step(
    training_data['Elapsed Time'], 
    y_train_classes, 
    where='post', 
    color='#1976D2', 
    linewidth=1.2
)
ax_train.set_xlabel('Elapsed Time (Days)', fontweight='bold', color='black')
ax_train.set_ylabel('Training Class', fontweight='bold', color='black')
ax_train.tick_params(axis='y', labelcolor='black')
ax_train.set_yticks(np.unique(y_train_classes))
ax_train.set_ylim(-0.5, np.max(y_train_classes) + 0.5)
ax_train.grid(True, which='both', linestyle=':', alpha=0.5)
ax_energy.text(0.01, 0.9, '(a)', transform=ax_energy.transAxes,
               fontsize=11, fontweight='bold', va='top', ha='left')
ax_pres.text(0.01, 0.95, '(b)', transform=ax_pres.transAxes,
             fontsize=11, fontweight='bold', va='top', ha='left')
ax_train.text(0.01, 0.95, '(c)', transform=ax_train.transAxes,
              fontsize=11, fontweight='bold', va='top', ha='left')
plt.tight_layout()

plt.savefig(
        FIGURE_DIR / "first_injection.png",
        dpi=FIGURE_DPI,
        bbox_inches='tight'
    )
plt.show()

# %% [markdown]
# ## 6. Magnitude and energy mapping
# 
# The forecast uses the hard-coded representative magnitudes in the source export. A Class 0 prediction maps directly to zero joules. Descriptive class summaries are separate from the fixed mapping.

# %%
def calculate_equivalent_energy(Mw):
    return 10.0 ** (1.5 * np.asarray(Mw) + 4.8)

REPRESENTATIVE_MAGNITUDES = {1:2.303, 2:2.743, 3:3.341}

def calculate_equivalent_energy_from_class(class_preds):
    labels = np.asarray(class_preds)
    if not np.isin(labels, [0,1,2,3]).all():
        raise ValueError('Unexpected seismic class.')
    result = np.zeros(labels.shape, dtype=float)
    for c, magnitude in REPRESENTATIVE_MAGNITUDES.items():
        result[labels == c] = calculate_equivalent_energy(magnitude)
    return result

assert calculate_equivalent_energy_from_class([0])[0] == 0
assert np.isclose(calculate_equivalent_energy(3), 10**9.3)
import numpy as np
import pandas as pd

def mag_to_energy(M):
    return 10 ** (1.5 * np.asarray(M) + 4.8)


def summarize_magnitudes(data, dataset_name):

    mags = data['equivalent_mag'].dropna().to_numpy(dtype=float)

    class_ranges = {
        1: mags[(mags >= 1.8) & (mags < 2.5)],
        2: mags[(mags >= 2.5) & (mags < 3.0)],
        3: mags[mags >= 3.0]
    }

    rows = []

    print(f"\n{'='*60}")
    print(dataset_name.upper())
    print(f"{'='*60}")

    for c, M in class_ranges.items():

        if len(M) == 0:
            print(f"\nClass {c}, n=0")
            continue

        E = mag_to_energy(M)

        # 1. Arithmetic mean magnitude
        mean_mag = np.mean(M)

        # 2. Mean energy converted back to equivalent magnitude
        mean_energy = np.mean(E)
        mean_energy_mag = (
            np.log10(mean_energy) - 4.8
        ) / 1.5

        # 3. Energy-weighted mean magnitude
        energy_weighted_mag = (
            np.sum(M * E) / np.sum(E)
        )

        # 4. Energy share of largest-energy day
        max_energy_share = (
            100 * np.max(E) / np.sum(E)
        )

        print(f"\nClass {c}, n={len(M)}")
        print(f"Arithmetic mean magnitude:        M{mean_mag:.3f}")
        print(f"Mean-energy equivalent magnitude: M{mean_energy_mag:.3f}")
        print(f"Energy-weighted mean magnitude:   M{energy_weighted_mag:.3f}")
        print(f"Largest day's energy share:       {max_energy_share:.1f}%")

        rows.append({
            'Dataset': dataset_name,
            'Class': c,
            'n': len(M),
            'Arithmetic Mean M': mean_mag,
            'Mean-Energy Equivalent M': mean_energy_mag,
            'Energy-Weighted Mean M': energy_weighted_mag,
            'Largest-Day Energy Share (%)': max_energy_share
        })

    return pd.DataFrame(rows)


# =============================================================================
# TRAINING
# =============================================================================

train_summary = summarize_magnitudes(
    training_data,
    'Training'
)

# =============================================================================
# TESTING
# =============================================================================

test_summary = summarize_magnitudes(
    testing_data,
    'Testing'
)

# =============================================================================
# COMBINED TABLE
# =============================================================================

summary_table = pd.concat(
    [train_summary, test_summary],
    ignore_index=True
)

display(
    summary_table.round(3)
)

summary_table.to_csv(OUTPUT_DIR/'class_magnitude_summary.csv',index=False)

# %% [markdown]
# ## 7. Voting-weight optimization using continuous out-of-fold seismic energy
# 
# Use the same 55 ratios, constituent models, four expanding-window chronological folds and fold-local sample balancing. Concatenate nonoverlapping validation predictions in chronological order, excluding the initial training-only block. Accumulate observed and predicted daily seismic energy from zero at the start of this validation period, without resets or temporal shifts between folds. Rank ratios by standard MAE (J) over the continuous cumulative curve; also report RMSE, R², absolute final energy error and the mean fold macro F1 scores (unchanged from the preceding version). Pooled out-of-fold F1 is reported separately. Exact MAE ties are resolved by higher mean fold Classes 1–3 F1, then simpler ratios. Fold-reset energy metrics are retained as diagnostics, not used for selection. The reference 1:1:2 is always reported. No Cycle 2 data enter the search; however, the investigation of energy metrics followed inspection of Cycle 2 and its comparison remains retrospective. Section 6's class-energy mapping is unchanged; confirm its provenance before claiming independent optimization. This is an expanding-window validation curve, not a single fixed model forecast.

# %%
def make_ensemble(weights):
    return VotingClassifier(estimators=[
        ('ada', AdaBoostClassifier(n_estimators=200, learning_rate=0.05, random_state=SEED)),
        ('rf', RandomForestClassifier(n_estimators=200,max_depth=10,min_samples_split=5,min_samples_leaf=2,class_weight=None,random_state=SEED,n_jobs=N_JOBS)),
        ('lgb', LGBMClassifier(n_estimators=200,learning_rate=0.05,num_leaves=31,max_depth=10,class_weight=None,random_state=SEED,n_jobs=N_JOBS,verbose=-1)),
    ], voting='soft', weights=weights, n_jobs=N_JOBS)

def phase_balanced_weights(y, days, shutin=TRAIN_SHUTIN_DAY):
    y, days = np.asarray(y), np.asarray(days)
    w = np.ones(len(y), dtype=float)
    for mask in (days <= shutin, days > shutin):
        if mask.any():
            w[mask] = compute_sample_weight('balanced', y[mask])
    return w

def f1_23(y_true,y_pred):
    return f1_score(y_true,y_pred,labels=[2,3],average='macro',zero_division=0)

def f1_123(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=[1, 2, 3], average="macro", zero_division=0)

from itertools import product
from math import gcd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Primary selection criterion. Set to "reference" to retain 1:1:2 for comparison.
WEIGHT_SELECTION = 'energy_mae'
REFERENCE_WEIGHTS = (1, 1, 2)
SELECTED_MODELS = ['ada', 'rf', 'lgb']
ratios = [w for w in product(WEIGHT_VALUES, repeat=3) if gcd(*w) == 1]
weight_columns = ['ada', 'rf', 'lgb']
if not np.array_equal(np.unique(y_train_classes), np.arange(4)):
    raise ValueError('The final model requires all four classes in Cycle 1.')

# Standard metrics; the supplied daily series determines the accumulation window.
def energy_metrics(actual_daily, predicted_classes):
    actual = np.cumsum(np.asarray(actual_daily, dtype=float))
    predicted = np.cumsum(calculate_equivalent_energy_from_class(predicted_classes))
    return {
        'energy_mae_J': mean_absolute_error(actual, predicted),
        'energy_rmse_J': np.sqrt(mean_squared_error(actual, predicted)),
        'energy_r2': r2_score(actual, predicted) if np.ptp(actual) > 0 else np.nan,
        'final_energy_abs_error_J': abs(predicted[-1] - actual[-1]),
    }

records, fold_details = [], []
validation_indices = []
oof_predictions = {w: [] for w in ratios}
train_energy = training_data.seismic_energy.to_numpy(dtype=float)
assert np.isfinite(train_energy).all() and (train_energy >= 0).all()
for fold, (tr, va) in enumerate(TimeSeriesSplit(n_splits=4).split(X_train), 1):
    assert tr.max() < va.min()
    y_tr, y_va = y_train_classes[tr], y_train_classes[va]
    if len(np.unique(y_tr)) < 2:
        raise ValueError(f'Fold {fold} has fewer than two training classes.')
    fitted = make_ensemble((1, 1, 1)).fit(
        X_train.iloc[tr], y_tr,
        sample_weight=phase_balanced_weights(y_tr, t_train[tr]))
    probs = np.stack([est.predict_proba(X_train.iloc[va]) for est in fitted.estimators_])
    assert probs.shape == (3, len(va), len(fitted.classes_))
    actual_energy = train_energy[va]
    validation_indices.append(va.copy())
    fold_details.append({'fold': fold, 'train_rows': len(tr), 'validation_rows': len(va),
                         'train_end_day': int(t_train[tr[-1]]), 'validation_start_day': int(t_train[va[0]]),
                         'actual_energy_J': actual_energy.sum(),
                         **{f'val_c{k}': int(np.sum(y_va == k)) for k in range(4)}})
    for w in ratios:
        pred = fitted.classes_[np.average(probs, axis=0, weights=w).argmax(axis=1)]
        oof_predictions[w].append(pred.copy())
        records.append({'fold': fold, 'ada': w[0], 'rf': w[1], 'lgb': w[2],
                        'c1_c2_c3_macro_f1': f1_123(y_va, pred),
                        'c2_c3_macro_f1': f1_23(y_va, pred),
                        'macro_f1': f1_score(y_va, pred, labels=[0,1,2,3], average='macro', zero_division=0),
                        **energy_metrics(actual_energy, pred)})

# Combine validation blocks before taking the cumulative sum.
# The first training-only block has no out-of-fold predictions and is excluded.
oof_idx = np.concatenate(validation_indices)
assert np.array_equal(oof_idx, np.arange(oof_idx[0], len(X_train)))
assert np.all(np.diff(t_train[oof_idx]) == 1), 'Expected consecutive daily observations.'
oof_days = t_train[oof_idx]
oof_actual_daily = train_energy[oof_idx]
oof_actual_curve = np.cumsum(oof_actual_daily)
oof_true = y_train_classes[oof_idx]
oof_predictions = {w: np.concatenate(parts) for w, parts in oof_predictions.items()}
assert all(len(p) == len(oof_idx) for p in oof_predictions.values())

search_results = pd.DataFrame(records)
f1_metrics = ['c1_c2_c3_macro_f1', 'c2_c3_macro_f1', 'macro_f1']
energy_metric_names = ['energy_mae_J', 'energy_rmse_J', 'energy_r2', 'final_energy_abs_error_J']
metrics = f1_metrics + energy_metric_names
# Retain mean-fold F1 for a like-for-like comparison with the previous notebook.
fold_scores = search_results.groupby(weight_columns, as_index=False)[metrics].mean()
fold_scores = fold_scores.rename(columns={m: 'mean_fold_' + m for m in energy_metric_names})
pooled_records = []
for w, pred in oof_predictions.items():
    pooled_records.append(dict(zip(weight_columns, w)) | {
        **energy_metrics(oof_actual_daily, pred),
        'pooled_c1_c2_c3_macro_f1': f1_123(oof_true, pred),
        'pooled_c2_c3_macro_f1': f1_23(oof_true, pred),
        'pooled_macro_f1': f1_score(oof_true, pred, labels=[0,1,2,3], average='macro', zero_division=0),
        'oof_predicted_final_energy_J': float(calculate_equivalent_energy_from_class(pred).sum()),
    })
scores = fold_scores.merge(pd.DataFrame(pooled_records), on=weight_columns, validate='one_to_one')
scores['weight_sum'] = scores[weight_columns].sum(axis=1)
# Rank by energy MAE. Break exact ties using F1, then simpler ratios.
scores = scores.sort_values(['energy_mae_J', 'c1_c2_c3_macro_f1', 'weight_sum', *weight_columns],
                            ascending=[True, False, True, True, True, True]).reset_index(drop=True)
scores.insert(0, 'rank', np.arange(1, len(scores) + 1))

def row_weights(row):
    return tuple(int(row[name]) for name in weight_columns)

cv_best_weights = row_weights(scores.iloc[0])
best_cv_score = float(scores.loc[0, 'energy_mae_J'])
reference = scores.loc[(scores[weight_columns].to_numpy() == REFERENCE_WEIGHTS).all(axis=1)].iloc[0]
if WEIGHT_SELECTION not in ('energy_mae', 'reference'):
    raise ValueError('WEIGHT_SELECTION must be energy_mae or reference.')
selected_weights = cv_best_weights if WEIGHT_SELECTION == 'energy_mae' else REFERENCE_WEIGHTS
selected_row = scores.loc[(scores[weight_columns].to_numpy() == selected_weights).all(axis=1)].iloc[0]
search_results.to_csv(OUTPUT_DIR/'fold_local_weight_search.csv', index=False)
scores.to_csv(OUTPUT_DIR/'weight_search_ranked.csv', index=False)
pd.DataFrame(fold_details).to_csv(OUTPUT_DIR/'weight_search_folds.csv', index=False)
print(f'Weight search: {len(ratios)} distinct ratios, 4 chronological folds')
print('Minimum cumulative energy MAE weights (ADA, RF, LGB):', cv_best_weights)
print('Final selected weights:', selected_weights)
print('Continuous OOF validation days:', int(oof_days[0]), 'to', int(oof_days[-1]), f'({len(oof_days)} days)')
print('Observed OOF final energy (J):', float(oof_actual_curve[-1]))
print('Best continuous OOF cumulative energy MAE (J):', best_cv_score)
print('Reference 1:1:2 energy MAE (J):', float(reference['energy_mae_J']))
print('Reference 1:1:2 rank:', int(reference['rank']))
print('Number of ratios tied for minimum MAE:', int((scores.energy_mae_J == best_cv_score).sum()))
display(scores[['rank', *weight_columns, *metrics, 'oof_predicted_final_energy_J']].head(10))
print('Reference 1:1:2 (always displayed):')
display(reference[['rank', *weight_columns, *metrics, 'oof_predicted_final_energy_J']].to_frame().T)

# Best configuration for each standard metric, independently.
leaders = []
for metric in metrics:
    valid = scores.dropna(subset=[metric])
    if valid.empty:
        continue
    row = valid.loc[valid[metric].idxmin() if 'error' in metric or 'mae' in metric or 'rmse' in metric else valid[metric].idxmax()]
    leaders.append({'metric': metric, 'weights': str(row_weights(row)), 'score': row[metric]})
metric_leaders = pd.DataFrame(leaders)
display(metric_leaders)
metric_leaders.to_csv(OUTPUT_DIR/'weight_metric_leaders.csv', index=False)
display(pd.DataFrame(fold_details))

# Compare continuous Cycle 1 OOF curves, including the original 1:1:2 ratio.
f1_best_weights = row_weights(scores.loc[scores.c1_c2_c3_macro_f1.idxmax()])
plot_ratios = {}
for label, w in [('MAE winner', cv_best_weights), ('F1 winner', f1_best_weights), ('Reference', REFERENCE_WEIGHTS)]:
    plot_ratios[w] = plot_ratios.get(w, '') + (' / ' if w in plot_ratios else '') + label
fig, ax = plt.subplots(figsize=(12, 5.5))
ax.step(oof_days, oof_actual_curve, where='post', color='black', lw=2, label='Observed')
for w, label in plot_ratios.items():
    curve = np.cumsum(calculate_equivalent_energy_from_class(oof_predictions[w]))
    ax.step(oof_days, curve, where='post', lw=1.7, label=f'{label} {w}')
for va in validation_indices[1:]:
    ax.axvline(t_train[va[0]], color='gray', ls='--', lw=0.9, alpha=0.6)
ax.set(title='Cycle 1: continuous out-of-fold cumulative seismic energy',
       xlabel='Elapsed time (days)', ylabel='Cumulative validation-period energy (J)')
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(FIGURE_DIR/'Cycle1_CV_Continuous_Energy_Comparison.png', dpi=FIGURE_DPI, bbox_inches='tight')
plt.show()
# Export auditable daily predictions for all 55 ratios, including fold boundaries.
oof_export = pd.DataFrame({'elapsed_day': oof_days, 'date': training_data.date.iloc[oof_idx].to_numpy(),
    'fold': np.concatenate([np.full(len(va), k) for k, va in enumerate(validation_indices, 1)]),
    'actual_class': oof_true, 'actual_daily_energy_J': oof_actual_daily,
    'actual_cumulative_energy_J': oof_actual_curve})
for w, pred in oof_predictions.items():
    suffix = '_'.join(map(str, w))
    oof_export[f'class_{suffix}'] = pred
    oof_export[f'cumulative_energy_J_{suffix}'] = np.cumsum(calculate_equivalent_energy_from_class(pred))
oof_export.to_csv(OUTPUT_DIR/'continuous_oof_predictions.csv', index=False)

sample_weights = phase_balanced_weights(y_train_classes, t_train)
model = make_ensemble(selected_weights).fit(X_train, y_train_classes, sample_weight=sample_weights)
best_voting = cycle1_model = model
y_pred_classes = model.predict(X_test)
y_proba = model.predict_proba(X_test)
base_proba = np.stack([model.named_estimators_[name].predict_proba(X_test) for name in SELECTED_MODELS])
np.testing.assert_allclose(y_proba,np.average(base_proba,axis=0,weights=model.weights),atol=1e-12)
np.testing.assert_allclose(y_proba.sum(axis=1),1,atol=1e-10)
np.testing.assert_array_equal(y_pred_classes,model.classes_[y_proba.argmax(axis=1)])
print('Final ensemble weights:', model.weights)
print('Actual/predicted counts:',np.bincount(y_test_classes,minlength=4),np.bincount(y_pred_classes,minlength=4))
print('Full-cycle unshifted C1–C3 macro F1:', f1_123(y_test_classes, y_pred_classes))
print('Full-cycle unshifted C2–C3 macro F1:',f1_23(y_test_classes,y_pred_classes))
params = {name:est.get_params(deep=False) for name,est in model.named_estimators_.items()}
(OUTPUT_DIR/'model_parameters.json').write_text(json.dumps({
    'weights': selected_weights,
    'normalized_weights': (np.asarray(selected_weights)/sum(selected_weights)).tolist(),
    'weight_selection': WEIGHT_SELECTION,
    'cv_ranking_metric': 'continuous_oof_cumulative_energy_mae_J',
    'cv_energy_mae_J': float(selected_row['energy_mae_J']),
    'cv_oof_start_day': int(oof_days[0]), 'cv_oof_end_day': int(oof_days[-1]),
    'cv_oof_observations': len(oof_days),
    'cv_c1_c2_c3_macro_f1': float(selected_row['c1_c2_c3_macro_f1']),
    'cv_c2_c3_macro_f1': float(selected_row['c2_c3_macro_f1']),
    'cv_rank': int(selected_row['rank']),
    'cv_best_weights': cv_best_weights,
    'cv_best_energy_mae_J': best_cv_score,
    'models': params}, indent=2, default=str))
predictions = pd.DataFrame({'date':testing_data.date,'elapsed_day':t_test,'actual_class':y_test_classes,'predicted_class':y_pred_classes})
for j,c in enumerate(model.classes_):
    predictions[f'p_class_{c}'] = y_proba[:,j]
predictions['predicted_energy_J'] = calculate_equivalent_energy_from_class(y_pred_classes)
predictions.to_csv(OUTPUT_DIR/'predictions.csv',index=False)
actual_final = float(testing_data.seismic_energy.sum())
pred_final = float(predictions.predicted_energy_J.sum())
print('Observed / modeled energy (J):',actual_final,pred_final)
print('Absolute percentage difference:',100*abs(pred_final-actual_final)/actual_final if actual_final else np.nan)

# Retrospective Cycle 2 comparison, not independent validation of weight choice.
comparison_rows = []
observed_curve = testing_data.seismic_energy.to_numpy().cumsum()
for label, weights, cv_row in [('CV best', cv_best_weights, scores.iloc[0]),
                               ('F1 winner', f1_best_weights, scores.loc[scores.c1_c2_c3_macro_f1.idxmax()]),
                               ('Reference 1:1:2', REFERENCE_WEIGHTS, reference)]:
    probability = np.average(base_proba, axis=0, weights=weights)
    pred = model.classes_[probability.argmax(axis=1)]
    energy = np.asarray(calculate_equivalent_energy_from_class(pred))
    counts = np.bincount(pred, minlength=4)
    comparison_rows.append({'configuration':label, 'weights':str(tuple(weights)),
        'cv_rank':int(cv_row['rank']), 'cv_c1_c2_c3_macro_f1':float(cv_row['c1_c2_c3_macro_f1']),
        'cv_c2_c3_macro_f1':float(cv_row['c2_c3_macro_f1']),
        'test_c1_c2_c3_macro_f1':f1_123(y_test_classes,pred),
        'test_c2_c3_macro_f1':f1_23(y_test_classes,pred),
        **{f'predicted_c{i}':int(counts[i]) for i in range(4)},
        'predicted_final_energy_J':float(energy.sum()),
        'final_energy_error_pct':100*abs(energy.sum()-actual_final)/actual_final if actual_final else np.nan,
        'cumulative_energy_curve_mae_J':float(np.mean(np.abs(energy.cumsum()-observed_curve)))})
weight_comparison = pd.DataFrame(comparison_rows)
weight_comparison.to_csv(OUTPUT_DIR/'weight_comparison.csv',index=False)
print('Cycle 2 comparison (unshifted; retrospective):')
display(weight_comparison)


# %% [markdown]
# ## 8. Temporal-shift sensitivity
# 
# This evaluates shifts on the second cycle itself; it is retrospective alignment, not an independently selected prospective forecast lag.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import f1_score

SHIFT_DAYS = range(0,61)
rows=[]

for s in SHIFT_DAYS:
    if s==0:
        yt,yp=y_test_classes,y_pred_classes
    else:
        yt,yp=y_test_classes[s:],y_pred_classes[:-s]

    rows.append({
        'Shift':s,
        'Class 2–3 Macro F1':f1_score(yt,yp,labels=[2,3],average='macro',zero_division=0)
    })

shift_scores=pd.DataFrame(rows)
best_shift=int(shift_scores.loc[shift_scores['Class 2–3 Macro F1'].idxmax(),'Shift'])
best_f1=shift_scores['Class 2–3 Macro F1'].max()

# display(shift_scores.round(3))

fig,ax=plt.subplots(figsize=(10,5))

ax.plot(
    shift_scores['Shift'],
    shift_scores['Class 2–3 Macro F1'],
    marker='o',markersize=4,linewidth=2,
    label='Class 2–3 Macro F1'
)

ax.axvline(
    best_shift,color='black',linestyle='--',
    label=f'Best Shift = {best_shift} Days'
)

ax.set_xlabel('Prediction Shift (Days)',fontweight='bold')
ax.set_ylabel('Macro F1 Score (Classes 2 and 3)',fontweight='bold')
ax.set_title('Temporal-Shift Sensitivity of Macro F1 for Seismicity Classes 2 and 3',fontweight='bold')

ax.set_xlim(0,50)
ax.set_xticks(np.arange(0,61,2))

ax.grid(True,linestyle='--',alpha=.35)
ax.legend(frameon=False)

plt.tight_layout()
plt.savefig(FIGURE_DIR/"Temporal_Shift_Class2_3_MacroF1.png",dpi=FIGURE_DPI,bbox_inches="tight")
plt.show()

print(f'Best shift: {best_shift} days')
print(f'Class 2–3 Macro F1: {best_f1:.3f}')

# %% [markdown]
# ## 9. Second-cycle validation figure
# 
# Preserves the source 30-day display shift and representative-energy plot.

# %%
import matplotlib.pyplot as plt
import numpy as np

# ── SETTINGS ──────────────────────────────────────────────────────────────────
PREDICTION_SHIFT_DAYS = 30

SHOW_ORIGINAL_IN_PANEL_A = True
SHOW_ORIGINAL_IN_PANEL_D = False

# '#D32F2F'

COLOR_ACTUAL =  '#D32F2F'
COLOR_PREDICTED = '#388E3C'
COLOR_VOLUME = '#D32F2F'

# ── PREDICTIONS ───────────────────────────────────────────────────────────────
y_pred_classes = model.predict(X_test)
y_proba = model.predict_proba(X_test)

time_actual = testing_data['Elapsed Time'].to_numpy()
time_shifted = time_actual + PREDICTION_SHIFT_DAYS

predicted_energy = np.where(
    y_pred_classes >= 1,
    calculate_equivalent_energy_from_class(y_pred_classes),
    0
)

cumulative_predicted_energy = predicted_energy.cumsum()

# ── FIGURE ────────────────────────────────────────────────────────────────────
fig, (ax_energy, ax_pres, ax_true, ax_pred) = plt.subplots(
    4, 1,
    figsize=(12, 14),
    sharex=True,
    gridspec_kw={'height_ratios': [1.5, 0.5, 0.5, 0.5]}
)

# =============================================================================
# (a) Cumulative Volume + Seismic Energy
# =============================================================================

ax_energy.plot(
    time_actual,
    testing_data['Cumulative Injection Volume'],
    color=COLOR_VOLUME,
    linestyle='--',
    linewidth=1.8,
    label='Cumulative Injected Volume'
)

ax_energy.set_ylabel(
    'Cumulative Injected Volume (bbl)',
    fontweight='bold'
)

ax_vol = ax_energy.twinx()

# Actual cumulative seismic energy
ax_vol.plot(
    time_actual,
    testing_data['seismic_energy'].cumsum(),
    color=COLOR_ACTUAL,
    linewidth=2.5,
    label='Actual Seismic Energy Released',
    zorder=4
)

# ── Original/unshifted forecast — subtle ─────────────────────────────────────
if SHOW_ORIGINAL_IN_PANEL_A:

    ax_vol.plot(
        time_actual,
        cumulative_predicted_energy,
        color=COLOR_PREDICTED,
        linestyle='--',
        linewidth=1.5,
        alpha=0.45,
        label='Forecasted Seismic Energy Released (Unshifted)',
        zorder=2
    )

# ── Shift-adjusted forecast — main forecast ──────────────────────────────────
ax_vol.plot(
    time_shifted,
    cumulative_predicted_energy,
    color=COLOR_PREDICTED,
    linestyle='-',
    linewidth=2.7,
    alpha=1.0,
    label=f'{PREDICTION_SHIFT_DAYS} Days Shifted Forecasted Seismic Energy Released',
    zorder=5
)

ax_vol.set_ylabel(
    'Cumulative Seismic Energy Released (J)',
    fontweight='bold'
)

# Combined legend
lines1, labels1 = ax_energy.get_legend_handles_labels()
lines2, labels2 = ax_vol.get_legend_handles_labels()

ax_energy.legend(
    lines1 + lines2,
    labels1 + labels2,
    loc='upper left',
    frameon=True,
    fontsize=9
)

ax_energy.set_title(
    'Actual vs. Forecasted Seismic Energy Release During the Second Injection Cycle',
    fontsize=14,
    fontweight='bold',
    pad=20
)

ax_energy.grid(
    True,
    linestyle='--',
    alpha=0.6
)

ax_energy.set_xlim(0, 600)

# =============================================================================
# (b) Daily Injection Pressure Variation
# =============================================================================

ax_pres.plot(
    time_actual,
    testing_data['Daily Injection Pressure Delta'],
    color=COLOR_ACTUAL,
    linewidth=1.0,
    alpha=0.85
)

ax_pres.axhline(
    0,
    color='black',
    linewidth=0.7,
    linestyle='--',
    alpha=0.4
)

ax_pres.set_ylabel(
    'Daily Injection\nPressure Variation (psi)',
    fontweight='bold'
)

ax_pres.grid(
    True,
    linestyle=':',
    alpha=0.5
)

# =============================================================================
# (c) Actual Classes
# =============================================================================

ax_true.step(
    time_actual,
    y_test_classes,
    where='post',
    color=COLOR_ACTUAL,
    linewidth=1.2
)

ax_true.set_ylabel(
    'Actual Class',
    fontweight='bold'
)

ax_true.set_yticks([0, 1, 2, 3])
ax_true.set_ylim(-0.5, 3.5)

ax_true.grid(
    True,
    linestyle=':',
    alpha=0.5
)

# =============================================================================
# (d) Predicted Classes
# =============================================================================

# Original predictions — optional
if SHOW_ORIGINAL_IN_PANEL_D:

    ax_pred.step(
        time_actual,
        y_pred_classes,
        where='post',
        color=COLOR_PREDICTED,
        linestyle='--',
        linewidth=1.0,
        alpha=0.45,
        label='Original Prediction'
    )

# Shifted predictions
ax_pred.step(
    time_shifted,
    y_pred_classes,
    where='post',
    color=COLOR_PREDICTED,
    linestyle='-',
    linewidth=1.4,
    label=f'Predicted Classes Shifted +{PREDICTION_SHIFT_DAYS} Days'
)

ax_pred.set_xlabel(
    'Elapsed Time (Days)',
    fontweight='bold'
)

ax_pred.set_ylabel(
    'Predicted Class',
    fontweight='bold'
)

ax_pred.set_yticks([0, 1, 2, 3])
ax_pred.set_ylim(-0.5, 3.5)

ax_pred.grid(
    True,
    linestyle=':',
    alpha=0.5
)

ax_pred.legend(
    loc='upper right',
    frameon=False,
    fontsize=9
)

# =============================================================================
# PANEL LABELS
# =============================================================================

for ax, label, ypos in zip(
    [ax_energy, ax_pres, ax_true, ax_pred],
    ['(a)', '(b)', '(c)', '(d)'],
    [0.85, 0.95, 0.95, 0.95]
):

    ax.text(
        0.01,
        ypos,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight='bold',
        va='top'
    )

# =============================================================================
# SAVE / SHOW
# =============================================================================

plt.tight_layout()

#     FIGURE_DIR / "Prediction_Validation_With_Shift.png",
#     dpi=FIGURE_DPI,
#     bbox_inches='tight'
# )

plt.savefig(FIGURE_DIR / "Prediction_Validation_With_Shift.png", dpi=FIGURE_DPI, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 10. Class distributions
# 
# Preserves the original strict elapsed day < 600 cutoff (days 1–599).

# %%
import matplotlib.pyplot as plt
import numpy as np

# ── Mask to first 600 days ────────────────────────────────────────────────────
DAY_LIMIT = 600

elapsed_test = testing_data['Elapsed Time'].values
pred_mask = elapsed_test < DAY_LIMIT          # aligns with y_pred_classes if it spans testing_data
true_mask = elapsed_test < DAY_LIMIT          # aligns with y_test_classes

# If y_pred_classes covers ONLY the predict window, replace pred_mask with the
# matching elapsed slice for that window instead of the full testing_data.
y_pred_plot = np.asarray(y_pred_classes)[pred_mask[:len(y_pred_classes)]]
y_test_plot = np.asarray(y_test_classes)[true_mask[:len(y_test_classes)]]

fig, axs = plt.subplots(2, 1, figsize=(12, 12), sharex=True)
bins = np.arange(-0.5, 4.5, 1)
class_labels = ['Class 0 (Meq0)', 'Class 1 (Meq1.8-Meq2.5)', 'Class 2 (Meq2.5-Meq3)', 'Class 3 (Meq3+)']
class_labels = [
    'Class 0 (Below M1.8)',
    r'Class 1 ($1.8 \leq M_{eq} < 2.5$)',
    r'Class 2 ($2.5 \leq M_{eq} < 3.0$)',
    r'Class 3 ($M_{eq} \geq 3.0$)'
]

data = [(y_pred_plot, 'Predicted Classes', '#388E3C'),
        (y_test_plot, 'Actual Classes',    '#D32F2F')]
handles = []
for ax, (y_data, title, color) in zip(axs, data):
    counts, _, patches = ax.hist(y_data, bins=bins, alpha=0.7, color=color,
                                 edgecolor='black', rwidth=0.8, label=title)
    # ax.set_title(f'Distribution of {title} (First {DAY_LIMIT} Days)',
    ax.set_title(f'Distribution of {title}',
                 fontsize=14, fontweight='bold', pad=12)
    ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax.set_xticks(range(4))
    ax.set_xticklabels(class_labels, fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    for count, patch in zip(counts, patches):
        if count > 0:
            ax.annotate(f'{int(count)}',
                        xy=(patch.get_x() + patch.get_width() / 2, count),
                        xytext=(0, 10), textcoords="offset points",
                        ha='center', va='bottom', fontsize=14,
                        fontweight='bold', color='black')
    handles.append(patches[0])
axs[-1].set_xlabel('Class Labels', fontsize=12, fontweight='bold')
axs[0].legend(handles, [d[1] for d in data],
              loc='upper right', fontsize=12, frameon=True,
              framealpha=0.9, edgecolor='#cccccc')
for ax in axs:
    ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
plt.tight_layout()

plt.savefig(FIGURE_DIR/"Class_Distribution_first600.png", dpi=FIGURE_DPI, bbox_inches='tight', facecolor='white')
plt.show()

# %% [markdown]
# ## 11. Shifted and tolerance-matched confusion matrices
# 
# Retains the original greedy ±7-day matching algorithm for comparison, not a standard daily classification metric. It can overwrite an existing predicted class; report unshifted exact metrics as well.

# %%
import numpy as np, matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, f1_score, balanced_accuracy_score

# ── SETTINGS ──────────────────────────────────────────────────────────────────
SHIFT_DAYS = 30
TOLERANCE_DAYS = 7
MAX_DAY = 600
CLASSES = [0,1,2,3]

# ── APPLY 30-DAY SHIFT ────────────────────────────────────────────────────────
y_true = np.asarray(y_test_classes)[SHIFT_DAYS:]
y_pred = np.asarray(y_pred_classes)[:-SHIFT_DAYS]
aligned_time = testing_data['Elapsed Time'].to_numpy()[SHIFT_DAYS:]

# ── KEEP ONLY FIRST 600 DAYS ──────────────────────────────────────────────────
mask = aligned_time <= MAX_DAY
y_true, y_pred, aligned_time = y_true[mask], y_pred[mask], aligned_time[mask]

# ── ±7-DAY SAME-CLASS TOLERANCE MATCHING ──────────────────────────────────────
y_pred_tol = y_pred.copy()
used_pred = set()

for i in np.where(y_true > 0)[0]:
    c = y_true[i]
    lo, hi = max(0, i-TOLERANCE_DAYS), min(len(y_pred), i+TOLERANCE_DAYS+1)
    candidates = [j for j in range(lo,hi) if y_pred[j] == c and j not in used_pred]

    if candidates:
        j = min(candidates, key=lambda x: abs(x-i))
        used_pred.add(j)
        if j != i: y_pred_tol[j] = 0
        y_pred_tol[i] = c

# ── CONFUSION MATRIX ──────────────────────────────────────────────────────────
cm = confusion_matrix(y_true, y_pred_tol, labels=CLASSES)

fig, ax = plt.subplots(figsize=(6,5))
ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, cmap='Greens', colorbar=False)

ax.set_title(f'Confusion Matrix: First {MAX_DAY} Days\n'
             f'{SHIFT_DAYS}-Day Shift with ±{TOLERANCE_DAYS}-Day Tolerance',
             fontweight='bold')
ax.set_xlabel('Predicted Class', fontweight='bold')
ax.set_ylabel('Actual Class', fontweight='bold')
plt.tight_layout()
plt.savefig(FIGURE_DIR / "Confusion_matrix_counts.png", dpi=FIGURE_DPI, bbox_inches="tight")
plt.show()

# ── SCORES ────────────────────────────────────────────────────────────────────
print(f"Evaluation period:      Day {aligned_time.min():.0f} to {aligned_time.max():.0f}")
print(f"Macro F1:               {f1_score(y_true,y_pred_tol,average='macro',zero_division=0):.3f}")
print(f"Class 1–3 Macro F1:     {f1_score(y_true,y_pred_tol,labels=[1,2,3],average='macro',zero_division=0):.3f}")
print(f"Balanced Accuracy:      {balanced_accuracy_score(y_true,y_pred_tol):.3f}")

print("\nActual / Predicted counts:")
for c in CLASSES:
    print(f"Class {c}: {np.sum(y_true==c)} / {np.sum(y_pred_tol==c)}")

# Row-normalized percentages
row_totals = cm.sum(axis=1, keepdims=True)
pct = np.divide(cm, row_totals, out=np.zeros_like(cm,dtype=float),
                where=row_totals!=0) * 100

fig, ax = plt.subplots(figsize=(7.5,6.5))

# COLOR BASED ON PERCENTAGE, NOT RAW COUNT
im = ax.imshow(pct, cmap='Blues', vmin=0, vmax=100)

cbar = plt.colorbar(im, ax=ax)
cbar.set_label('Percentage of Actual Class (%)', fontweight='bold')

for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        color = 'white' if pct[i,j] > 55 else 'black'
        ax.text(
            j, i,
            f'{cm[i,j]}\n({pct[i,j]:.1f}%)',
            ha='center', va='center',
            fontsize=11, color=color
        )

ax.set_xticks(range(len(CLASSES)), [f'Class {c}' for c in CLASSES])
ax.set_yticks(range(len(CLASSES)), [f'Class {c}' for c in CLASSES])

ax.set_xlabel('Predicted Class', fontweight='bold')
ax.set_ylabel('Actual Class', fontweight='bold')

ax.set_title(
    f'Confusion Matrix — {SHIFT_DAYS}-Day Shift with ±{TOLERANCE_DAYS}-Day Tolerance',
    fontweight='bold'
)

plt.tight_layout()
plt.savefig(FIGURE_DIR / "Confusion_matrix.png",
            dpi=FIGURE_DPI, bbox_inches='tight')
plt.show()

# %% [markdown]
# ## 12. SHAP dependence plots
# 
# The explainer receives the fitted ensemble probability function directly, using the Cycle 2 background. Additivity is checked numerically for all explained classes. Default background sample request is 150; SHAP may internally subsample depending on its version.

# %%
if RUN_SHAP:
    import matplotlib.pyplot as plt
    import shap
    import numpy as np
    import pandas as pd 
    
    # 1. The original order your model expects (do not change this)
    model_features = input_cols 
    best_voting = cycle1_model
    # 2. The order you want the rows to appear in the plot
    plot_features = [
        'Cumulative Injection Volume', 
        'Elapsed Time', 
        'Daily Injection Pressure Delta'
    ]
    
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 11,
        'axes.labelsize': 11,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'axes.linewidth': 0.8,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
    })
    
    def ensemble_predict_proba(data_np):
        # Construct DataFrame using the exact order the model was trained on
        df_in = pd.DataFrame(data_np, columns=model_features)
        return best_voting.predict_proba(df_in)
    
    X_sub = X_test.sample(n=min(SHAP_MAX_SAMPLES,len(X_test)), random_state=SEED)
    X_bg = X_test.sample(n=min(SHAP_BACKGROUND,len(X_test)), random_state=SEED)
    explainer = shap.Explainer(ensemble_predict_proba, X_bg.to_numpy())
    shap_values = explainer(X_sub.to_numpy())
    np.testing.assert_allclose(shap_values.base_values + shap_values.values.sum(axis=1),
                               best_voting.predict_proba(X_sub),atol=1e-6)
    target_classes = [2,3]
    n_rows, n_cols = len(plot_features),len(target_classes)
    class_data_cache = {c:(shap_values.values[:,:,list(best_voting.classes_).index(c)], X_sub.to_numpy()) for c in target_classes}
    all_shap_values = [item[0] for item in class_data_cache.values()]
    np.savez_compressed(OUTPUT_DIR/'shap_values.npz', values=shap_values.values, base_values=shap_values.base_values, rows=X_sub.index.to_numpy(), features=np.asarray(input_cols), classes=best_voting.classes_)
    # ── USER CONFIGURABLE Y-AXIS LIMITS ───────────────────────────────────────────
    Y_MAX = 0.35
    
    global_min_shap = np.min([np.min(sv) for sv in all_shap_values])
    Y_MIN = global_min_shap * 1.1 
    
    ylim_range = (Y_MIN, Y_MAX)
    # ──────────────────────────────────────────────────────────────────────────────
    
    # ── Figure ────────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10, 14),
                              sharex='row', sharey=True)
    
    # Loop over the custom plotting order
    for row_idx, feature_name in enumerate(plot_features):
        # Find the actual index of this feature in the SHAP arrays
        feat_idx = list(model_features).index(feature_name)
        
        for col_idx, cls in enumerate(target_classes):
            ax = axes[row_idx, col_idx]
            sv_cls, X_np = class_data_cache[cls]
    
            shap.dependence_plot(
                feat_idx,                       # <--- Use the real index for SHAP calculation
                sv_cls,
                X_np,
                feature_names=model_features,   # <--- Use the full original list
                interaction_index=None,
                ax=ax,
                show=False,
                alpha=1.0,        
                dot_size=8,
                color='#00600F'   
            )
    
            # ── Clean up spines ───────────────────────────────────────────────────
            ax.grid(False)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_linewidth(0.8)
            ax.spines['bottom'].set_linewidth(0.8)
    
            # ── Zero reference line ───────────────────────────────────────────────
            ax.axhline(0, color='black', linewidth=0.7, linestyle='--', alpha=0.4)
    
            ax.set_title("")
            ax.set_ylim(ylim_range)
            
            # ---> CHANGED LIMIT HERE <---
            if feature_name == 'Elapsed Time':
                ax.set_xlim(0, 600)
    
            # ── Column headers (top row only) ─────────────────────────────────────
            if row_idx == 0:
                ax.set_title(f"Target: Class {cls}", fontsize=13,
                             fontweight='bold', pad=12)
    
            # ── Y-axis label (left column only) ──────────────────────────────────
            if col_idx == 0:
                ax.set_ylabel("SHAP Value", fontsize=11, fontweight='bold')
            else:
                ax.set_ylabel("")
    
            # ── X-axis label — feature name ───────────────────────────────────────
            # display_name = feature_name.replace('Daily Injection Pressure Delta', 
            #                              'Daily Injection Pressure Variation (psi)')
            # display_name = feature_name.replace('Cumulative Injection Volume', 
            #                              'Cumulative Injected Volume (bbl)')
            # display_name = feature_name.replace('Elapsed Time', 
            #                              'Elapsed Time (days)')   
    
            label_map = {
        'Daily Injection Pressure Delta':
            'Daily Injection Pressure Variation (psi)',
    
        'Cumulative Injection Volume':
            'Cumulative Injected Volume (bbl)',
    
        'Elapsed Time':
            'Elapsed Time (days)'
    }
    
            display_name = label_map.get(feature_name, feature_name)
    
    
    
            
            ax.set_xlabel(display_name, fontsize=10, fontweight='bold')
            
            # ── Panel labels (a), (b), ... ────────────────────────────────────────
            panel_label = chr(ord('a') + row_idx * n_cols + col_idx)
            ax.text(0.02, 0.97, f'({panel_label})', transform=ax.transAxes,
                    fontsize=10, fontweight='bold', va='top', ha='left')
    
    plt.subplots_adjust(wspace=0.25, hspace=0.35,
                        left=0.10, right=0.95,
                        top=0.92, bottom=0.05)
    
    fig.suptitle('SHAP Dependence Plots for Higher Seismicity Classes',
                 fontsize=13, fontweight='bold', y=0.97)
    
    plt.savefig(FIGURE_DIR/"10_4_26_SHAP_Dependence_Paper 2 & 3.png", bbox_inches='tight',
                dpi=FIGURE_DPI, facecolor='white')
    plt.show()

# %% [markdown]
# ## 13. Class-specific SHAP contribution figures
# 
# Uses the same SHAP explanation as the dependence plots; with the full test set this covers every predicted Class 2/3 day.

# %%
if RUN_SHAP:
    import shap
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    current_features = list(input_cols)
    X_test_f = X_sub[current_features].copy()
    shap_values_all = shap_values
    # ── Build per-class SHAP dataframe ────────────────────────────────────────────
    def build_class_shap_df(target_class, time_col='Elapsed Time'):
        y_pred = best_voting.predict(X_test_f)
        cls_indices = np.where(y_pred == target_class)[0]
        if len(cls_indices) == 0:
            print(f"No Class {target_class} predictions found.")
            return None
        cls_idx_pos = list(best_voting.classes_).index(target_class)
        shap_vals = shap_values_all.values[cls_indices, :, cls_idx_pos]
        X_cls = X_test_f.iloc[cls_indices]
        df = pd.DataFrame(
            shap_vals,
            columns=[f"{col} (SHAP)" for col in current_features],
            index=X_cls.index
        )
        df['Total Influence (Sum)'] = df.sum(axis=1)
        df['Actual Elapsed Time (Days)'] = X_cls[time_col].values
        return df.sort_values(by='Actual Elapsed Time (Days)')
    
    exact_df_c2 = build_class_shap_df(2)
    exact_df_c3 = build_class_shap_df(3)
    
    # ── Stacked bar plotter ───────────────────────────────────────────────────────
    sns.set_theme(style="white", rc={"font.family": "serif"})
    
    def plot_professional_stacked_bars(df, class_label, save_name=None):
        if df is None:
            print(f"No data for Class {class_label}.")
            return
    
        def find_col(keywords):
            for c in df.columns:
                if all(k.lower() in c.lower() for k in keywords):
                    return c
            return None
    
        col_time     = find_col(["elapsed", "time", "shap"])
        col_pressure = find_col(["pressure"])
        col_volume   = find_col(["volume"])
        col_actual_time = find_col(["actual", "elapsed"])
    
        feature_cols = [col_time, col_pressure, col_volume]
        plot_df = df.sort_values(col_actual_time).copy()
    
        abs_vals = plot_df[feature_cols].abs().values
        perc_vals = np.divide(abs_vals, abs_vals.sum(axis=1,keepdims=True), out=np.zeros_like(abs_vals), where=abs_vals.sum(axis=1,keepdims=True)!=0)*100
        time_labels = plot_df[col_actual_time].astype(int).values
    
        fig, ax = plt.subplots(figsize=(12, 7), dpi=150)
        colors = ['#26A69A', '#FF7043', '#607D8B']
        labels = ['Elapsed Time', 'Daily Injection Pressure Variation', 'Cumulative Injected Volume']
    
        indices = np.arange(len(plot_df))
        bottom_val = np.zeros(len(plot_df))
        for i in range(3):
            ax.bar(indices, perc_vals[:, i], bottom=bottom_val,
                   color=colors[i], label=labels[i],
                   width=0.75, edgecolor='white', linewidth=0.8)
            bottom_val += perc_vals[:, i]
    
        ax.set_xticks(indices)
        ax.set_xticklabels(time_labels, rotation=45, ha='right', fontsize=10)
        ax.set_xlabel("Elapsed Time (Days)", fontsize=12, fontweight='bold', labelpad=10)
        ax.set_ylabel("Normalized SHAP Contribution (%)", fontsize=12, fontweight='bold', labelpad=10)
        ax.set_title(f"Evolving Feature Influence For Class {class_label} Predictions",
                     fontsize=15, fontweight='bold', pad=20, loc='left')
        ax.set_ylim(0, 100)
        sns.despine()
        ax.yaxis.grid(True, linestyle='--', alpha=0.3)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18),
                  ncol=3, frameon=False, fontsize=11)
        plt.tight_layout()
        if save_name:
            plt.savefig(FIGURE_DIR/save_name, dpi=FIGURE_DPI, bbox_inches='tight')
        plt.show()
    
    # ── Plots ─────────────────────────────────────────────────────────────────────
    plot_professional_stacked_bars(exact_df_c2, class_label=2, save_name="10_4_26_Class2_Professional_Bars 9 16.png")
    
    plot_professional_stacked_bars(exact_df_c3, class_label=3, save_name="9_16_26_Class3_Professional_Bars.png")

# %% [markdown]
# ## 14. Constant-rate injection with controlled pressure variation
# 
# Author-supplied scenario implementation (replaces the earlier pressure–flow-constrained experiment). The constant-rate profile preserves the initial and final cumulative volumes and the index of the first occurrence of the final volume from Cycle 2. One seeded uniform random pattern is scaled to pressure limits of ±5 to ±500 psi in 5 psi increments, with zero variation outside active scenario days. Predictions use the fitted Cycle 1 ensemble; the +30-day shift is applied only to the displayed predicted classes and cumulative energy curves. Sensitivity totals and class counts use the entire Cycle 2 horizon without shifting or truncation. The ±20 psi scenario is shown by default. This is a conditional model-based scenario, not causal evidence or an independently validated prospective forecast.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# =============================================================================
# USER CONFIGURATION — MAKE YOUR CHANGES HERE ONLY
# =============================================================================

CONFIG = {
    "figure_dir": FIGURE_DIR,
    "save_figures": True,

    "filenames": {
        "figure1": "ConstantRate_RandomPressure_FullScenarioComparison_WithClasses.png",
        "figure2": "RandomPressure_Sensitivity_FinalEnergy_5to500psi.png",
        "figure3": "RandomPressure_Class2_Class3_Sensitivity.png",
    },

    # SCENARIO SETTINGS
    "random_seed": 42,
    "D_hmean": 0.01,
    "pressure_limits": np.arange(5, 505, 5),
    "show_profiles": [20],
    "elapsed_time_xlim": (0, 600),

    # PREDICTION TIME SHIFT
    "prediction_shift_days": 30,     # + = shift prediction later/right

    # COLORS
    "colors": {
        "actual_energy": "#D32F2F",
        "actual_volume": "#D32F2F",
        "constant_volume": "#F57C00",
        "scenario_25": "#F57C00",
        "scenario_20": "#F57C00",
        "scenario_5": "#F57C00",
        "scenario_400": "#F57C00",
        "sensitivity_energy": "#F57C00",
        "class2": "#1F77B4",
        "class3": "#2CA02C",
    },

    # FIGURE 1
    "figure1": {
        "title": "Forecasted Seismic Response for Constant-Rate Injection With Controlled Daily Injection Pressure Variation ±20 psi",
        "x_label": "Elapsed Time (Days)",
        "volume_y_label": "Cumulative Injected Volume (bbl)",
        "energy_y_label": "Cumulative Seismic Energy Released (J)",
        "actual_volume_legend": "Actual Cumulative Injected Volume — Second Injection Cycle",
        "constant_volume_legend": "Constant-Rate Cumulative Injected Volume",
        "actual_energy_legend": "Actual Seismic Energy Release — Second Injection Cycle",
        "scenario_energy_legend": "Forecasted Seismic Energy Release For Daily Injection Pressure Variation ±{P} psi (Shifted)",
        "actual_pressure_label": "Actual Daily Injection\nPressure Variation (psi)",
        "scenario_pressure_label": "Controlled Injection\nPressure Variation (psi)",
        "actual_class_label": "Actual Class\nSecond Injection Cycle",
        "predicted_class_label": "Predicted Class\nControlled Injection",
        "legend_location": "upper left",
        "legend_fontsize": 8,
        "legend_frame": True,
        "width": 12,
        "top_panel_height": 2.0,
        "pressure_panel_height": 0.75,
        "class_panel_height": 0.75,
    },

    # FIGURE 2
    "figure2": {
        "title": "Sensitivity of Forecasted Seismic Energy to Daily Injection Pressure Variation",
        "x_label": "Daily Injection Pressure Variation (±psi)",
        "y_label": "End-of-Cycle Cumulative Seismic Energy (J)",
        "forecast_legend": "Forecasted End of Cycle Cumulative Seismic Energy",
        "actual_legend": "Actual End of Second Injection Cycle Cumulative Seismic Energy",
        "figsize": (9.5, 5.8),
        "legend_location": "best",
    },

    # FIGURE 3
    "figure3": {
        "title": "Forecasted Class 2 and Class 3 Occurrence Under Increasing Pressure Variation",
        "x_label": "Daily Injection Pressure Variation (±psi)",
        "y_label": "Number of Forecasted Days",
        "class2_legend": "Forecasted Class 2 Days",
        "class3_legend": "Forecasted Class 3 Days",
        "figsize": (9.5, 5.8),
        "legend_location": "best",
    },

    "table_labels": {
        "pressure": "Pressure Variation (±psi)",
        "class0": "Class 0",
        "class1": "Class 1",
        "class2": "Class 2",
        "class3": "Class 3",
        "energy": "Final Cumulative Energy (J)",
    },

    "style": {
        "title_fontsize": 13,
        "label_fontsize": 11,
        "tick_fontsize": 9,
        "actual_energy_lw": 2.5,
        "scenario_energy_lw": 2.1,
        "volume_lw": 2.0,
        "pressure_lw": 1.0,
        "class_lw": 1.1,
        "grid_alpha": 0.35,
        "pressure_grid_alpha": 0.40,
        "energy_padding": 1.08,
        "pressure_padding": 1.10,
        "class_padding": 1.10,
        "sensitivity_xlim": (0, 505),
        "sensitivity_xtick_step": 25,
        "dpi": FIGURE_DPI,
    }
}

# =============================================================================
# SETUP
# =============================================================================

FIGURE_DIR = CONFIG["figure_dir"]
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

PRESSURE_LIMITS = np.asarray(CONFIG["pressure_limits"])
SHOW_PROFILES = CONFIG["show_profiles"]
PREDICTION_SHIFT_DAYS = CONFIG["prediction_shift_days"]
STYLE, F1, F2, F3 = CONFIG["style"], CONFIG["figure1"], CONFIG["figure2"], CONFIG["figure3"]
COLORS, TABLE = CONFIG["colors"], CONFIG["table_labels"]

def get_scenario_color(P):
    return COLORS.get(f"scenario_{P}", "#F57C00")

# =============================================================================
# ACTUAL CYCLE-2 INFORMATION
# =============================================================================

elapsed_time = testing_data["Elapsed Time"].values
prediction_time = elapsed_time + PREDICTION_SHIFT_DAYS

actual_cumulative_volume = testing_data["Cumulative Injection Volume"].astype(float).values
actual_dp = testing_data["Daily Injection Pressure Delta"].astype(float).values
actual_cum_energy = testing_data["seismic_energy"].cumsum().values
actual_final_energy = testing_data["seismic_energy"].sum()
n_total_days = len(testing_data)

initial_volume = actual_cumulative_volume[0]
target_volume = actual_cumulative_volume.max()
active_end_idx = np.where(np.isclose(actual_cumulative_volume, target_volume))[0][0]

if "y_test_classes" in globals():
    actual_classes = np.asarray(y_test_classes)
else:
    actual_classes = bin_targets(testing_data[output].values)

# =============================================================================
# CONSTANT-RATE PLANNED INJECTION SCENARIO
# =============================================================================

scenario_cumulative_volume = np.full(n_total_days, target_volume, dtype=float)
scenario_cumulative_volume[:active_end_idx+1] = np.linspace(initial_volume, target_volume, active_end_idx+1)

scenario_daily_volume = np.diff(scenario_cumulative_volume, prepend=initial_volume)
scenario_active = scenario_daily_volume > 0
n_active_scenario_days = scenario_active.sum()
constant_daily_rate = (target_volume-initial_volume)/active_end_idx

print()
print(f"Initial cumulative volume : {initial_volume:,.1f} bbl")
print(f"Final cumulative volume   : {target_volume:,.1f} bbl")
print(f"Injection duration        : {active_end_idx} days")
print(f"Constant injection rate   : {constant_daily_rate:,.2f} bbl/day")
print(f"Active scenario days      : {n_active_scenario_days}")
print(f"Prediction time shift     : {PREDICTION_SHIFT_DAYS} days")

# =============================================================================
# RANDOM PRESSURE PATTERN
# =============================================================================

rng = np.random.default_rng(CONFIG["random_seed"])
base_random_pattern = rng.uniform(-1, 1, size=n_active_scenario_days)
base_pressure_pattern = np.zeros(n_total_days, dtype=float)
base_pressure_pattern[scenario_active] = base_random_pattern

# =============================================================================
# RUN SCENARIOS
# =============================================================================

forecasting_dfs, forecast_classes, forecast_cum_energy = {}, {}, {}
final_energy = []
class0_counts, class1_counts, class2_counts, class3_counts = [], [], [], []

for P in PRESSURE_LIMITS:
    df = testing_data.copy().reset_index(drop=True)

    df["Cumulative Injection Volume"] = scenario_cumulative_volume

    if "daily_volume" in df.columns or "daily_volume" in input_cols:
        df["daily_volume"] = scenario_daily_volume

    df["Daily Injection Pressure Delta"] = base_pressure_pattern * P

    if "Rc_hmean_vol" in input_cols:
        df["Rc_hmean_vol"] = (
            np.sqrt(4*np.pi*CONFIG["D_hmean"]*df["Elapsed Time"]*86400) *
            np.sqrt(df["Cumulative Injection Volume"]/target_volume)
        )

    if "Volumetric_Weighted_Elapsed_Time" in input_cols:
        df["Volumetric_Weighted_Elapsed_Time"] = (
            df["Elapsed Time"]*(df["Cumulative Injection Volume"]/target_volume)
        )

    if "Injection_Active" in input_cols:
        df["Injection_Active"] = (scenario_daily_volume > 0).astype(int)

    y_pred = cycle1_model.predict(df[input_cols])
    pred_energy = np.where(y_pred >= 1, calculate_equivalent_energy_from_class(y_pred), 0)
    
    forecasting_dfs[P] = df
    forecast_classes[P] = y_pred
    forecast_cum_energy[P] = np.cumsum(pred_energy)

    final_energy.append(pred_energy.sum())
    class0_counts.append(int(np.sum(y_pred == 0)))
    class1_counts.append(int(np.sum(y_pred == 1)))
    class2_counts.append(int(np.sum(y_pred == 2)))
    class3_counts.append(int(np.sum(y_pred == 3)))

final_energy = np.asarray(final_energy)

# =============================================================================
# SUMMARY TABLE
# =============================================================================

pressure_table = pd.DataFrame({
    TABLE["pressure"]: PRESSURE_LIMITS,
    TABLE["class0"]: class0_counts,
    TABLE["class1"]: class1_counts,
    TABLE["class2"]: class2_counts,
    TABLE["class3"]: class3_counts,
    TABLE["energy"]: final_energy
})

pressure_table_display = pressure_table.copy()
pressure_table_display[TABLE["energy"]] = pressure_table_display[TABLE["energy"]].map(lambda x: f"{x:.3e}")

# =============================================================================
# FIGURE 1
# =============================================================================

nrows = 3 + 2*len(SHOW_PROFILES)
height_ratios = (
    [F1["top_panel_height"], F1["pressure_panel_height"], F1["class_panel_height"]] +
    [x for P in SHOW_PROFILES for x in (F1["pressure_panel_height"], F1["class_panel_height"])]
)

fig, axes = plt.subplots(
    nrows, 1, figsize=(F1["width"], 5+1.8*nrows), sharex=True,
    gridspec_kw={"height_ratios": height_ratios}
)

ax_main, ax_actual_pressure, ax_actual_class = axes[0], axes[1], axes[2]

scenario_pressure_axes, scenario_class_axes = [], []
for i, P in enumerate(SHOW_PROFILES):
    scenario_pressure_axes.append(axes[3+2*i])
    scenario_class_axes.append(axes[4+2*i])

# ── (a) Cumulative volume + seismic energy ────────────────────────────────────

ax_main.plot(
    elapsed_time, actual_cumulative_volume,
    color=COLORS["actual_volume"], linestyle="--",
    linewidth=STYLE["volume_lw"], label=F1["actual_volume_legend"]
)

ax_main.plot(
    elapsed_time, scenario_cumulative_volume,
    color=COLORS["constant_volume"], linestyle="--",
    linewidth=STYLE["volume_lw"], label=F1["constant_volume_legend"]
)

ax_main.set_ylabel(F1["volume_y_label"], fontsize=STYLE["label_fontsize"], fontweight="bold")
ax_main.grid(True, linestyle="--", alpha=STYLE["grid_alpha"])

ax_energy = ax_main.twinx()

ax_energy.plot(
    elapsed_time, actual_cum_energy,
    color=COLORS["actual_energy"], linewidth=STYLE["actual_energy_lw"],
    label=F1["actual_energy_legend"]
)

# SHIFTED FORECASTED ENERGY
for P in SHOW_PROFILES:
    ax_energy.plot(
        prediction_time, forecast_cum_energy[P],
        color=get_scenario_color(P),
        linewidth=STYLE["scenario_energy_lw"],
        label=F1["scenario_energy_legend"].format(P=P)
    )

ax_energy.set_ylabel(F1["energy_y_label"], fontsize=STYLE["label_fontsize"], fontweight="bold")

energy_max = max(actual_final_energy, max(forecast_cum_energy[P][-1] for P in SHOW_PROFILES))
ax_energy.set_ylim(0, energy_max*STYLE["energy_padding"])

lines1, labels1 = ax_main.get_legend_handles_labels()
lines2, labels2 = ax_energy.get_legend_handles_labels()

ax_main.legend(
    lines1+lines2, labels1+labels2,
    loc=F1["legend_location"], fontsize=F1["legend_fontsize"],
    frameon=F1["legend_frame"]
)

ax_main.set_title(
    F1["title"], fontsize=STYLE["title_fontsize"],
    fontweight="bold", pad=12
)

# ── (b) Actual pressure ───────────────────────────────────────────────────────

ax_actual_pressure.plot(
    elapsed_time, actual_dp,
    color=COLORS["actual_energy"], linewidth=STYLE["pressure_lw"]
)

ax_actual_pressure.axhline(0, color="black", linestyle="--", linewidth=0.7, alpha=0.5)
ax_actual_pressure.set_ylabel(F1["actual_pressure_label"], fontsize=STYLE["label_fontsize"], fontweight="bold")

actual_pmax = np.max(np.abs(actual_dp))
ax_actual_pressure.set_ylim(
    -STYLE["pressure_padding"]*actual_pmax,
    STYLE["pressure_padding"]*actual_pmax
)

ax_actual_pressure.grid(True, linestyle=":", alpha=STYLE["pressure_grid_alpha"])

# ── (c) Actual classes ────────────────────────────────────────────────────────

ax_actual_class.step(
    elapsed_time, actual_classes, where="post",
    color=COLORS["actual_energy"], linewidth=STYLE["class_lw"]
)

ax_actual_class.set_ylabel(F1["actual_class_label"], fontsize=STYLE["label_fontsize"], fontweight="bold")
ax_actual_class.set_yticks([0,1,2,3])
ax_actual_class.set_ylim(-0.5,3.5)
ax_actual_class.grid(True, linestyle=":", alpha=STYLE["pressure_grid_alpha"])

# ── Scenario pressure + shifted predicted classes ─────────────────────────────

for ax_p, ax_c, P in zip(scenario_pressure_axes, scenario_class_axes, SHOW_PROFILES):

    pressure_profile = forecasting_dfs[P]["Daily Injection Pressure Delta"].values
    pred_classes = forecast_classes[P]

    ax_p.plot(
        elapsed_time, pressure_profile,
        color=get_scenario_color(P), linewidth=STYLE["pressure_lw"]
    )

    ax_p.axhline(0, color="black", linestyle="--", linewidth=0.7, alpha=0.5)
    ax_p.set_ylabel(
        F1["scenario_pressure_label"].format(P=P),
        fontsize=STYLE["label_fontsize"], fontweight="bold"
    )
    ax_p.set_ylim(-STYLE["pressure_padding"]*P, STYLE["pressure_padding"]*P)
    ax_p.grid(True, linestyle=":", alpha=STYLE["pressure_grid_alpha"])

    # SHIFTED PREDICTED CLASSES
    ax_c.step(
        prediction_time, pred_classes, where="post",
        color=get_scenario_color(P), linewidth=STYLE["class_lw"]
    )

    ax_c.set_ylabel(
        F1["predicted_class_label"].format(P=P),
        fontsize=STYLE["label_fontsize"], fontweight="bold"
    )
    ax_c.set_yticks([0,1,2,3])
    ax_c.set_ylim(-0.5,3.5)
    ax_c.grid(True, linestyle=":", alpha=STYLE["pressure_grid_alpha"])

# X axis
ax_main.set_xlim(*CONFIG["elapsed_time_xlim"])
axes[-1].set_xlabel(F1["x_label"], fontsize=STYLE["label_fontsize"], fontweight="bold")

# Panel labels
for i, ax in enumerate(axes):
    y_pos = 0.825 if i == 0 else 0.94
    ax.text(
        0.01, y_pos, f"({chr(97+i)})",
        transform=ax.transAxes, fontsize=11,
        fontweight="bold", va="top"
    )

plt.tight_layout()

if CONFIG["save_figures"]:
    plt.savefig(
        FIGURE_DIR/CONFIG["filenames"]["figure1"],
        dpi=STYLE["dpi"], bbox_inches="tight"
    )

plt.show()

# =============================================================================
# FIGURE 2 — FINAL ENERGY VS PRESSURE VARIATION
# =============================================================================

fig, ax = plt.subplots(figsize=F2["figsize"])

ax.plot(
    PRESSURE_LIMITS, final_energy,
    marker="o", markersize=4.3, linewidth=2.2,
    color=COLORS["sensitivity_energy"], label=F2["forecast_legend"]
)

ax.axhline(
    actual_final_energy,
    linestyle="--", linewidth=1.8,
    color=COLORS["actual_energy"], label=F2["actual_legend"]
)

ax.set_xlabel(F2["x_label"], fontsize=STYLE["label_fontsize"], fontweight="bold")
ax.set_ylabel(F2["y_label"], fontsize=STYLE["label_fontsize"], fontweight="bold")
ax.set_title(F2["title"], fontsize=STYLE["title_fontsize"], fontweight="bold", pad=12)

ax.set_xlim(*STYLE["sensitivity_xlim"])
ax.set_xticks(np.arange(
    STYLE["sensitivity_xlim"][0],
    STYLE["sensitivity_xlim"][1],
    STYLE["sensitivity_xtick_step"]
))

ax.set_ylim(0, max(final_energy.max(),actual_final_energy)*STYLE["energy_padding"])
ax.tick_params(axis="both", labelsize=STYLE["tick_fontsize"])
ax.grid(True, linestyle="--", linewidth=0.7, alpha=STYLE["grid_alpha"])
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc=F2["legend_location"])

plt.tight_layout()

if CONFIG["save_figures"]:
    plt.savefig(
        FIGURE_DIR/CONFIG["filenames"]["figure2"],
        dpi=STYLE["dpi"], bbox_inches="tight"
    )

plt.show()

# =============================================================================
# FIGURE 3 — CLASS 2 + CLASS 3 COUNTS
# =============================================================================

fig, ax = plt.subplots(figsize=F3["figsize"])

ax.plot(
    PRESSURE_LIMITS, class2_counts,
    marker="o", markersize=4.5, linewidth=2.2,
    color=COLORS["class2"], label=F3["class2_legend"]
)

ax.plot(
    PRESSURE_LIMITS, class3_counts,
    marker="^", markersize=4.8, linewidth=2.2,
    color=COLORS["class3"], label=F3["class3_legend"]
)

ax.set_xlabel(F3["x_label"], fontsize=STYLE["label_fontsize"], fontweight="bold")
ax.set_ylabel(F3["y_label"], fontsize=STYLE["label_fontsize"], fontweight="bold")
ax.set_title(F3["title"], fontsize=STYLE["title_fontsize"], fontweight="bold", pad=12)

ax.set_xlim(*STYLE["sensitivity_xlim"])
ax.set_xticks(np.arange(
    STYLE["sensitivity_xlim"][0],
    STYLE["sensitivity_xlim"][1],
    STYLE["sensitivity_xtick_step"]
))

ax.set_ylim(
    0,
    max(max(class2_counts),max(class3_counts))*STYLE["class_padding"]
)

ax.grid(True, linestyle="--", linewidth=0.7, alpha=STYLE["grid_alpha"])
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, fontsize=10, loc=F3["legend_location"])

plt.tight_layout()

if CONFIG["save_figures"]:
    plt.savefig(
        FIGURE_DIR/CONFIG["filenames"]["figure3"],
        dpi=STYLE["dpi"], bbox_inches="tight"
    )

plt.show()

# =============================================================================
# DISPLAY SUMMARY TABLE
# =============================================================================

display(pressure_table_display)

# Export the unrounded sensitivity results for reproducibility.
pressure_table.to_csv(OUTPUT_DIR / "pressure_sensitivity.csv", index=False)


# %% [markdown]
# ## 15. Training-window sensitivity
# 
# Reuses the voting weights selected in Section 7, with models refitted on each Cycle 2 training window; distinct from independent holdout validation.

# %%
if RUN_EXTENDED:
    import numpy as np
    import matplotlib.pyplot as plt
    
    from sklearn.ensemble import (
        AdaBoostClassifier,
        RandomForestClassifier,
        VotingClassifier
    )
    
    from lightgbm import LGBMClassifier
    from sklearn.utils.class_weight import compute_sample_weight
    from sklearn.metrics import classification_report, confusion_matrix
    
    
    # =============================================================================
    # CONFIGURATION
    # =============================================================================
    
    SCENARIOS = [150, 200, 250]
    GAP_DAYS = 0
    
    TEST_SHUTIN_DAY = 320
    
    # Reuse weights selected exclusively on Cycle 1.
    MODEL_WEIGHTS = list(selected_weights)
    
    COLOR_ACTUAL = '#D32F2F'
    COLOR_VOLUME = '#D32F2F'
    
    SCENARIO_COLORS = {
        SCENARIOS[0]: '#1976D2',
        SCENARIOS[1]: '#388E3C',
        SCENARIOS[2]: '#F57C00'
    }
    
    
    # =============================================================================
    # BIN TARGETS
    # =============================================================================
    
    def bin_targets(y):
    
        y = np.asarray(y)
    
        bins = np.zeros_like(
            y,
            dtype=int
        )
    
        bins[
            (y >= 1.8) &
            (y < 2.5)
        ] = 1
    
        bins[
            (y >= 2.5) &
            (y < 3.0)
        ] = 2
    
        bins[
            y >= 3.0
        ] = 3
    
        return bins
    
    
    # =============================================================================
    # CURRENT MODEL: ADABOOST + RANDOM FOREST + LIGHTGBM
    # =============================================================================
    
    def build_current_model():
    
        # -------------------------------------------------------------------------
        # AdaBoost
        # -------------------------------------------------------------------------
        ada_clf = AdaBoostClassifier(
            n_estimators=200,
            learning_rate=0.05,
            random_state=42
        )
    
        # -------------------------------------------------------------------------
        # Random Forest
        #
        # class_weight=None because balanced sample weights are passed during fit.
        # -------------------------------------------------------------------------
        rf_clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight=None,
            random_state=42,
            n_jobs=N_JOBS
        )
    
        # -------------------------------------------------------------------------
        # LightGBM
        #
        # class_weight=None because balanced sample weights are passed during fit.
        # -------------------------------------------------------------------------
        lgb_clf = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=10,
            class_weight=None,
            random_state=42,
            n_jobs=N_JOBS,
            verbose=-1
        )
    
        # -------------------------------------------------------------------------
        # Soft-voting ensemble
        # ADA : RF : LGB weights selected in Section 7
        # -------------------------------------------------------------------------
        voting_clf = VotingClassifier(
            estimators=[
                ('ada', ada_clf),
                ('rf', rf_clf),
                ('lgb', lgb_clf)
            ],
            voting='soft',
            weights=MODEL_WEIGHTS,
            n_jobs=N_JOBS
        )
    
        return voting_clf
    
    
    # =============================================================================
    # PHASE-SPECIFIC BALANCED SAMPLE WEIGHTS
    # =============================================================================
    
    def get_phase_specific_weights(y, elapsed_time):
    
        y = np.asarray(y)
        elapsed_time = np.asarray(elapsed_time)
    
        sample_weights = np.ones(
            len(y),
            dtype=float
        )
    
        during = elapsed_time <= TEST_SHUTIN_DAY
        post = elapsed_time > TEST_SHUTIN_DAY
    
        # -------------------------------------------------------------------------
        # During injection
        # -------------------------------------------------------------------------
        if np.any(during):
    
            sample_weights[during] = compute_sample_weight(
                class_weight='balanced',
                y=y[during]
            )
    
        # -------------------------------------------------------------------------
        # Post injection
        # -------------------------------------------------------------------------
        if np.any(post):
    
            sample_weights[post] = compute_sample_weight(
                class_weight='balanced',
                y=y[post]
            )
    
        return sample_weights
    
    
    # =============================================================================
    # RUN ONE TRAINING-WINDOW SCENARIO
    # =============================================================================
    
    def run_scenario(train_days):
    
        elapsed = testing_data[
            'Elapsed Time'
        ].values
    
        # -------------------------------------------------------------------------
        # First N days of Cycle 2 used for training
        # -------------------------------------------------------------------------
        train_mask = (
            elapsed <=
            (elapsed[0] + train_days)
        )
    
        # -------------------------------------------------------------------------
        # Remaining Cycle 2 used for prediction
        # -------------------------------------------------------------------------
        predict_mask = (
            elapsed >
            (elapsed[0] + train_days + GAP_DAYS)
        )
    
        rt_train = testing_data[
            train_mask
        ].copy()
    
        rt_predict = testing_data[
            predict_mask
        ].copy()
    
    
        # =========================================================================
        # TRAINING DATA
        # =========================================================================
    
        X_tr = rt_train[
            input_cols
        ].values
    
        y_tr = bin_targets(
            rt_train[
                output
            ].values
        )
    
        train_elapsed = rt_train[
            'Elapsed Time'
        ].values
    
    
        # =========================================================================
        # PHASE-SPECIFIC BALANCING
        # =========================================================================
    
        sample_weights = get_phase_specific_weights(
            y_tr,
            train_elapsed
        )
    
    
        # =========================================================================
        # PREDICTION DATA
        # =========================================================================
    
        X_pr = rt_predict[
            input_cols
        ].values
    
        y_true = bin_targets(
            rt_predict[
                output
            ].values
        )
    
    
        # =========================================================================
        # SHOW TRAINING DISTRIBUTION + WEIGHTS
        # =========================================================================
    
        uniq, cnt = np.unique(
            y_tr,
            return_counts=True
        )
    
        print(
            f"\n{'='*65}"
        )
    
        print(
            f"TRAINING WINDOW = {train_days} DAYS"
        )
    
        print(
            "Class distribution:",
            dict(
                zip(
                    uniq.tolist(),
                    cnt.tolist()
                )
            )
        )
    
    
        # -------------------------------------------------------------------------
        # Print class weights represented by sample_weight
        # -------------------------------------------------------------------------
    
        during = train_elapsed <= TEST_SHUTIN_DAY
        post = train_elapsed > TEST_SHUTIN_DAY
    
        if np.any(during):
    
            print("\nDuring-injection weights:")
    
            for c in np.unique(y_tr[during]):
    
                m = during & (y_tr == c)
    
                print(
                    f"  Class {c}: "
                    f"n={m.sum():3d}, "
                    f"weight={sample_weights[m][0]:.3f}"
                )
    
        if np.any(post):
    
            print("\nPost-injection weights:")
    
            for c in np.unique(y_tr[post]):
    
                m = post & (y_tr == c)
    
                print(
                    f"  Class {c}: "
                    f"n={m.sum():3d}, "
                    f"weight={sample_weights[m][0]:.3f}"
                )
    
    
        # =========================================================================
        # FRESH MODEL FOR EACH SCENARIO
        # =========================================================================
    
        model = build_current_model()
    
    
        # =========================================================================
        # TRAIN FROM SCRATCH USING ONLY AVAILABLE CYCLE-2 DATA
        # =========================================================================
    
        model.fit(
            X_tr,
            y_tr,
            sample_weight=sample_weights
        )
    
    
        # =========================================================================
        # FORECAST REMAINING CYCLE 2
        # =========================================================================
    
        y_pred = model.predict(
            X_pr
        )
    
    
        # =========================================================================
        # DISTRIBUTIONS
        # =========================================================================
    
        print(
            "\nActual distribution:",
            dict(
                zip(
                    *np.unique(
                        y_true,
                        return_counts=True
                    )
                )
            )
        )
    
        print(
            "Predicted distribution:",
            dict(
                zip(
                    *np.unique(
                        y_pred,
                        return_counts=True
                    )
                )
            )
        )
    
    
        # =========================================================================
        # OPTIONAL EVALUATION
        # =========================================================================
    
        # print(
        #     classification_report(
        #         y_true,
        #         y_pred,
        #         labels=[0,1,2,3],
        #         zero_division=0
        #     )
        # )
        #
        # print(
        #     "Confusion Matrix:\n",
        #     confusion_matrix(
        #         y_true,
        #         y_pred,
        #         labels=[0,1,2,3]
        #     )
        # )
    
    
        # =========================================================================
        # CUMULATIVE SEISMIC ENERGY
        # =========================================================================
    
        # Actual energy already accumulated during training period
        train_offset = testing_data.loc[
            train_mask,
            'seismic_energy'
        ].sum()
    
    
        # Predicted energy after training period
        pred_energy = np.where(
            y_pred >= 1,
            calculate_equivalent_energy_from_class(
                y_pred
            ),
            0
        )
    
    
        # =========================================================================
        # RETURN RESULTS
        # =========================================================================
    
        return {
    
            'train_days':
                train_days,
    
            'predict_time':
                rt_predict[
                    'Elapsed Time'
                ].values,
    
            'y_pred':
                y_pred,
    
            'y_true':
                y_true,
    
            'cum_energy':
                pred_energy.cumsum()
                + train_offset,
    
            'train_end':
                elapsed[
                    train_mask
                ][-1],
    
            'model':
                model
        }
    
    
    # =============================================================================
    # RUN ALL SCENARIOS
    # =============================================================================
    
    results = [
        run_scenario(d)
        for d in SCENARIOS
    ]
    
    
    # =============================================================================
    # FULL ACTUAL CLASS SERIES
    # =============================================================================
    
    y_full_true = bin_targets(
        testing_data[
            output
        ].values
    )
    
    
    # =============================================================================
    # PLOT SETUP
    # =============================================================================
    
    n_scen = len(
        SCENARIOS
    )
    
    fig, axes = plt.subplots(
        nrows=3 + n_scen,
        ncols=1,
        figsize=(
            12,
            14 + 2*n_scen
        ),
        sharex=True,
        gridspec_kw={
            'height_ratios':
                [1.5, 0.5, 0.5]
                + [0.5]*n_scen
        }
    )
    
    ax_energy = axes[0]
    ax_pres   = axes[1]
    ax_true   = axes[2]
    
    ax_preds = axes[3:]
    
    
    # =============================================================================
    # PANEL (a): VOLUME + ACTUAL & FORECASTED ENERGY
    # =============================================================================
    
    ax_energy.plot(
        testing_data[
            'Elapsed Time'
        ],
    
        testing_data[
            'Cumulative Injection Volume'
        ],
    
        label='Cumulative Injection Volume',
    
        color=COLOR_VOLUME,
        linestyle='--',
        linewidth=1.8,
        zorder=2
    )
    
    ax_energy.set_ylabel(
        'Cumulative Injected Volume (bbl)',
        fontweight='bold',
        color='black'
    )
    
    ax_energy.tick_params(
        axis='y',
        labelcolor='black'
    )
    
    
    # Secondary y-axis
    ax_vol = ax_energy.twinx()
    
    
    # -----------------------------------------------------------------------------
    # Actual cumulative seismic energy
    # -----------------------------------------------------------------------------
    
    ax_vol.plot(
        testing_data[
            'Elapsed Time'
        ],
    
        testing_data[
            'seismic_energy'
        ].cumsum(),
    
        label='Actual Seismic Energy Release',
    
        color=COLOR_ACTUAL,
        linewidth=2.5,
        zorder=3
    )
    
    
    # -----------------------------------------------------------------------------
    # Forecasted seismic energy for each training scenario
    # -----------------------------------------------------------------------------
    
    for r in results:
    
        c = SCENARIO_COLORS[
            r['train_days']
        ]
    
        ax_vol.plot(
            r['predict_time'],
            r['cum_energy'],
    
            color=c,
            linewidth=2.5,
            zorder=4,
    
            label=(
                f"Forecasted Seismic Energy Release "
                f"After Training for {r['train_days']}d"
            )
        )
    
        # End of training period
        ax_vol.axvline(
            r['train_end'],
    
            color=c,
            linestyle=':',
            linewidth=1.2,
            alpha=0.7
        )
    
    
    ax_vol.set_ylabel(
        'Cumulative Seismic Energy Released (J)',
        fontweight='bold',
        color='black'
    )
    
    ax_vol.tick_params(
        axis='y',
        labelcolor='black'
    )
    
    ax_vol.set_ylim(
        0,
        9e10
    )
    
    
    # -----------------------------------------------------------------------------
    # Combined legend
    # -----------------------------------------------------------------------------
    
    lines, labels = (
        ax_energy.get_legend_handles_labels()
    )
    
    lines2, labels2 = (
        ax_vol.get_legend_handles_labels()
    )
    
    ax_energy.legend(
        lines + lines2,
        labels + labels2,
    
        loc='upper left',
        frameon=True,
        fontsize=9
    )
    
    ax_energy.set_title(
        'Sensitivity of Seismic Energy Forecasts to Training Window\n'
        'AdaBoost + Random Forest + LightGBM',
        fontsize=13,
        fontweight='bold',
        pad=20
    )
    
    ax_energy.grid(
        True,
        linestyle='--',
        alpha=0.6
    )
    
    ax_energy.set_xlim(
        0,
        600
    )
    
    
    # =============================================================================
    # PANEL (b): PRESSURE
    # =============================================================================
    
    ax_pres.plot(
        testing_data[
            'Elapsed Time'
        ],
    
        testing_data[
            'Daily Injection Pressure Delta'
        ],
    
        color=COLOR_ACTUAL,
        linewidth=1.0,
        alpha=0.85
    )
    
    ax_pres.axhline(
        0,
        color='black',
        linewidth=0.7,
        linestyle='--',
        alpha=0.4
    )
    
    ax_pres.set_ylabel(
        'Daily Injection\nPressure Variation (psi)',
        fontweight='bold',
        color='black'
    )
    
    ax_pres.tick_params(
        axis='y',
        labelcolor='black'
    )
    
    ax_pres.grid(
        True,
        linestyle=':',
        alpha=0.5
    )
    
    
    # =============================================================================
    # PANEL (c): ACTUAL CLASSES
    # =============================================================================
    
    ax_true.step(
        testing_data[
            'Elapsed Time'
        ],
    
        y_full_true,
    
        where='post',
    
        color=COLOR_ACTUAL,
        linewidth=1.2
    )
    
    ax_true.set_ylabel(
        'Actual Class',
        fontweight='bold',
        color='black'
    )
    
    ax_true.set_yticks(
        [0,1,2,3]
    )
    
    ax_true.set_ylim(
        -0.5,
        3.5
    )
    
    ax_true.tick_params(
        axis='y',
        labelcolor='black'
    )
    
    ax_true.grid(
        True,
        which='both',
        linestyle=':',
        alpha=0.5
    )
    
    
    # =============================================================================
    # PANELS (d...): PREDICTED CLASSES FOR EACH TRAINING WINDOW
    # =============================================================================
    
    for ax, r in zip(
        ax_preds,
        results
    ):
    
        c = SCENARIO_COLORS[
            r['train_days']
        ]
    
        ax.step(
            r['predict_time'],
            r['y_pred'],
    
            where='post',
    
            color=c,
            linewidth=1.2
        )
    
        # End of training period
        ax.axvline(
            r['train_end'],
    
            color=c,
            linestyle=':',
            linewidth=1.2,
            alpha=0.7
        )
    
        ax.set_ylabel(
            f'Predicted Class\n'
            f'Train {r["train_days"]}d',
    
            fontweight='bold',
            color='black'
        )
    
        ax.set_yticks(
            [0,1,2,3]
        )
    
        ax.set_ylim(
            -0.5,
            3.5
        )
    
        ax.tick_params(
            axis='y',
            labelcolor='black'
        )
    
        ax.grid(
            True,
            which='both',
            linestyle=':',
            alpha=0.5
        )
    
    
    ax_preds[-1].set_xlabel(
        'Elapsed Time (Days)',
        fontweight='bold',
        color='black'
    )
    
    
    # =============================================================================
    # PANEL LABELS
    # =============================================================================
    
    all_axes = (
        [ax_energy, ax_pres, ax_true]
        + list(ax_preds)
    )
    
    for i, ax in enumerate(
        all_axes
    ):
    
        yv = (
            0.84
            if i == 0
            else 0.95
        )
    
        ax.text(
            0.01,
            yv,
    
            f'({chr(ord("a") + i)})',
    
            transform=ax.transAxes,
    
            fontsize=11,
            fontweight='bold',
    
            va='top',
            ha='left'
        )
    
    
    # =============================================================================
    # SAVE / SHOW
    # =============================================================================
    
    plt.tight_layout()
    
    plt.savefig(
        FIGURE_DIR/f"Realtime_Scenarios_150_200_250_Gap{GAP_DAYS}d_ADA_RF_LGB.png",
        dpi=FIGURE_DPI,
        bbox_inches="tight"
    )
    
    plt.show()
    
    model = best_voting
    input_cols = list(X_train.columns)

# %% [markdown]
# ## 16. Completion
# The files written to `outputs/` are reproducibility artifacts, not proof that the manuscript numbers match until tested with the original CSV.

# %%
print('Saved figures:', sorted(p.name for p in FIGURE_DIR.glob('*.png')))
print('Output folder:', OUTPUT_DIR.resolve())
