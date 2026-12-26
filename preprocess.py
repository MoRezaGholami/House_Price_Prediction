"""Feature engineering for Divar price prediction (pandas / numpy only).

Nothing in this file is a learned model: it is row-wise parsing, group-by
statistics (smoothed target encodings) and standardisation.

Why it looks the way it does (see EXPERIMENT_LOG.md, v3):
  * ~24% of test rows are in cities that never appear in train, and half of the
    test rows are in cities with <=320 train ads. A plain city target-encoding
    falls back to the (Tehran-dominated) global mean for those rows.
  * So location is described hierarchically: lat/lon grid cells
    (1 deg -> 0.25 deg) -> city -> neighbourhood / fine grid cells, every level
    smoothed towards its parent. An unseen city still gets the price level of
    its surrounding region.
  * No calendar feature is fed to the network: test is ~22 months after train,
    and a network cannot extrapolate along a feature it only saw in a 9-month
    window. Building age is measured relative to the ad date instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SEED = 42

CAT3 = ("apartment-sell", "house-villa-sell", "plot-old")
PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

ROOM_MAP = {"بدون اتاق": 0.0, "یک": 1.0, "دو": 2.0, "سه": 3.0, "چهار": 4.0, "پنج یا بیشتر": 5.0}

# Tri-state amenities: +1 True, -1 False, 0 not stated.
BOOL_COLS = ("has_elevator", "has_parking", "has_warehouse", "has_balcony", "has_pool", "has_jacuzzi", "has_sauna")

ONEHOT_COLS = (
    "deed_type",
    "has_warm_water_provider",
    "has_heating_system",
    "has_cooling_system",
    "has_restroom",
    "building_direction",
    "floor_material",
)

# Location hierarchy used by the target encodings (coarse -> fine).
# Grid cells: name -> (cell size in degrees, grid offset in degrees, needs the ad's own map pin)
GRID = {
    "g1": (1.0, 0.0, False),
    "g2": (0.25, 0.0, False),
    "g3": (0.05, 0.0, True),
    "g4": (0.01, 0.0, True),
}
LEVELS = ["g1", "g2", "city", "nb", "g3", "g4"]
PARENT = {"g1": None, "g2": "g1", "city": "g2", "nb": "city", "g3": "city", "g4": "g3"}
ALPHA = {"g1": 30.0, "g2": 20.0, "city": 10.0, "nb": 8.0, "g3": 10.0, "g4": 8.0}

N_MAJOR_CITIES = 8
MIN_PRICE, MAX_PRICE = 1e7, 5e11


# --------------------------------------------------------------------------- #
# Row-wise parsing (identical for train and test)
# --------------------------------------------------------------------------- #
def _text(s: pd.Series) -> pd.Series:
    return s.astype("object").where(s.notna(), "").astype(str).str.strip().str.translate(PERSIAN_DIGITS)


def _tri_state(s: pd.Series) -> np.ndarray:
    t = _text(s).str.lower()
    return np.where(t.eq("true"), 1.0, np.where(t.eq("false"), -1.0, 0.0))


def _number(s: pd.Series) -> pd.Series:
    t = _text(s).replace({"30+": "31", "more_than_8": "9"})
    return pd.to_numeric(t, errors="coerce")


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return df[name]
    return pd.Series(np.nan, index=df.index)


def parse_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Raw Divar columns -> clean numeric / categorical columns. No fitting."""
    out = pd.DataFrame(index=df.index)

    cat = _text(_col(df, "cat3_slug"))
    out["cat"] = cat.map({c: i for i, c in enumerate(CAT3)}).fillna(0).astype(np.int64)
    out["city"] = _text(_col(df, "city_slug")).replace("", "__NA__")
    out["nb"] = _text(_col(df, "neighborhood_slug"))

    # Jalali year of the ad (Farvardin starts ~21 March).
    ts = pd.to_datetime(_col(df, "created_at_month"), errors="coerce")
    jalali_year = ts.dt.year - 621 - (ts.dt.month <= 3).astype(float)

    b = pd.to_numeric(_col(df, "building_size"), errors="coerce")
    land = pd.to_numeric(_col(df, "land_size"), errors="coerce")
    b = b.where(b > 0)
    land = land.where(land > 0)
    out["building_size"] = b
    out["land_size"] = land
    # Area that the price scales with. Plots store their land area in building_size.
    main = b.fillna(land)
    is_house = out["cat"].eq(1)
    geo_mean = np.sqrt(b.fillna(land) * land.fillna(b))
    main = main.where(~is_house, geo_mean)
    out["size_main"] = main
    out["log_size_main"] = np.log(main.clip(10.0, 1e6))
    out["log_building"] = np.log(b.clip(10.0, 1e6))
    out["log_land"] = np.log(land.clip(10.0, 1e6))
    out["has_land"] = land.notna().astype(float)
    out["land_building_ratio"] = (out["log_land"] - out["log_building"]).clip(-4, 6)

    out["rooms"] = _text(_col(df, "rooms_count")).map(ROOM_MAP)
    out["floor"] = _number(_col(df, "floor")).clip(-1, 31)
    out["total_floors"] = _number(_col(df, "total_floors_count")).clip(1, 31)
    out["unit_per_floor"] = _number(_col(df, "unit_per_floor")).clip(1, 9)
    out["floor_ratio"] = (out["floor"] / out["total_floors"]).clip(-1, 1.5)
    out["total_floors_na"] = out["total_floors"].isna().astype(float)
    out["unit_per_floor_na"] = out["unit_per_floor"].isna().astype(float)

    # Building age relative to the ad date, so "brand new" means the same thing
    # in 1403 (train) and 1405 (test).
    cy_text = _text(_col(df, "construction_year"))
    pre1370 = cy_text.str.contains("قبل")
    cy = pd.to_numeric(cy_text, errors="coerce")
    cy = cy.where(cy.between(1300, 1500))
    age = (jalali_year - cy).clip(0, 32)
    age = age.where(~pre1370, 36.0)
    out["age"] = age
    out["is_new"] = (age <= 0).astype(float)
    out["pre1370"] = pre1370.astype(float)

    for c in BOOL_COLS:
        out[c] = _tri_state(_col(df, c))

    for c in ONEHOT_COLS:
        out[c] = _text(_col(df, c)).replace({"": "__NA__", "unselect": "__NA__"})

    lat = pd.to_numeric(_col(df, "location_latitude"), errors="coerce")
    lon = pd.to_numeric(_col(df, "location_longitude"), errors="coerce")
    ok = lat.between(24.0, 40.5) & lon.between(43.5, 64.0)
    out["lat"] = lat.where(ok)
    out["lon"] = lon.where(ok)
    return out


def is_placeholder_price(price: pd.Series | np.ndarray) -> np.ndarray:
    """Prices typed as a filler instead of a real amount (111111111, 123456789, 1212121212, ...).

    ~1.6% of train labels. They carry no information about the property, and are
    typically 3-5 log units away from its real price, so they are not used for fitting.
    """
    p = pd.Series(np.asarray(price, dtype=float)).fillna(0).round().astype(np.int64)
    digits = p.astype(str).str.rstrip("0")
    n = digits.str.len()
    repeated = digits.str.fullmatch(r"(\d)\1{3,}")  # 1111, 22222, ...
    sequence = (n >= 6) & digits.str.startswith(("123456", "987654", "654321"))
    alternating = digits.str.fullmatch(r"(\d\d)\1{2,}\d?")  # 121212, 1010101
    too_precise = n >= 8  # 111222333, 1999999999: nobody prices a house to 8 significant digits
    return (repeated | sequence | alternating | too_precise).to_numpy()


def clean_train(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose label or area is obviously not a real sale listing."""
    price = pd.to_numeric(raw["price_value"], errors="coerce")
    b = pd.to_numeric(raw["building_size"], errors="coerce")
    land = pd.to_numeric(raw["land_size"], errors="coerce") if "land_size" in raw.columns else np.nan
    size = b.fillna(land)
    is_plot = raw["cat3_slug"].eq("plot-old")
    keep = price.gt(MIN_PRICE) & price.lt(MAX_PRICE) & size.ge(15)
    keep &= np.where(is_plot, size.le(1e6), size.le(5000))
    keep &= raw["cat3_slug"].isin(CAT3)
    return raw.loc[keep].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Label-free geography: city centroids, grid keys, distance to major cities
# --------------------------------------------------------------------------- #
def _cell(lat: np.ndarray, lon: np.ndarray, res: float, offset: float = 0.0) -> np.ndarray:
    ok = np.isfinite(lat) & np.isfinite(lon)
    a = np.floor((np.where(ok, lat, 20.0) - 20.0 + offset) / res).astype(np.int64)
    o = np.floor((np.where(ok, lon, 40.0) - 40.0 + offset) / res).astype(np.int64)
    return np.where(ok, a * 100_000 + o, -1)


def add_grid_keys(frame: pd.DataFrame) -> pd.DataFrame:
    """Integer cell id per grid level. Coarse cells fall back to the city centroid
    when the ad has no map pin; fine cells need a real pin (-1 otherwise)."""
    lat_f = frame["lat_f"].to_numpy(dtype=float)
    lon_f = frame["lon_f"].to_numpy(dtype=float)
    lat_o = frame["lat"].to_numpy(dtype=float)
    lon_o = frame["lon"].to_numpy(dtype=float)
    for name, (res, offset, own_pin) in GRID.items():
        frame[f"k_{name}"] = _cell(lat_o, lon_o, res, offset) if own_pin else _cell(lat_f, lon_f, res, offset)
    return frame


@dataclass
class GeoContext:
    """City centroids and integer keys. Uses ad features only (never prices)."""

    city_code: dict = field(default_factory=dict)
    nb_code: dict = field(default_factory=dict)
    centroid: dict = field(default_factory=dict)
    major: list = field(default_factory=list)  # [(lat, lon)] of the biggest train cities

    def fit(self, train_base: pd.DataFrame, test_base: pd.DataFrame) -> GeoContext:
        both = pd.concat([train_base[["city", "nb", "lat", "lon"]], test_base[["city", "nb", "lat", "lon"]]])
        self.city_code = {c: i for i, c in enumerate(sorted(both["city"].unique()))}
        pairs = both.loc[both["nb"].ne(""), ["city", "nb"]].drop_duplicates()
        self.nb_code = {k: i for i, k in enumerate(sorted(zip(pairs["city"], pairs["nb"])))}
        geo = both.dropna(subset=["lat", "lon"]).groupby("city")[["lat", "lon"]].median()
        self.centroid = {c: (float(r.lat), float(r.lon)) for c, r in geo.iterrows()}
        top = train_base["city"].value_counts().head(N_MAJOR_CITIES).index
        self.major = [self.centroid[c] for c in top if c in self.centroid]
        return self

    def transform(self, base: pd.DataFrame) -> pd.DataFrame:
        out = base.copy()
        cen_lat = out["city"].map(lambda c: self.centroid.get(c, (np.nan, np.nan))[0]).astype(float)
        cen_lon = out["city"].map(lambda c: self.centroid.get(c, (np.nan, np.nan))[1]).astype(float)
        own = out["lat"].notna()
        out["geo_own"] = own.astype(float)
        out["lat_f"] = out["lat"].fillna(cen_lat)
        out["lon_f"] = out["lon"].fillna(cen_lon)
        out["has_nb"] = out["nb"].ne("").astype(float)

        lat_f = out["lat_f"].to_numpy(dtype=float)
        lon_f = out["lon_f"].to_numpy(dtype=float)
        add_grid_keys(out)
        out["k_city"] = out["city"].map(self.city_code).fillna(-1).astype(np.int64)
        nb_keys = pd.Series(list(zip(out["city"], out["nb"])), index=out.index).map(self.nb_code)
        out["k_nb"] = nb_keys.fillna(-1).astype(np.int64)

        # Distance (km) to the nearest major city and to the biggest one.
        dists = []
        for la, lo in self.major:
            dy = (lat_f - la) * 110.57
            dx = (lon_f - lo) * 111.32 * np.cos(np.deg2rad(la))
            dists.append(np.sqrt(dx * dx + dy * dy))
        if dists:
            d = np.vstack(dists)
            out["log_dist_major"] = np.log1p(np.min(d, axis=0))
            out["log_dist_top1"] = np.log1p(d[0])
        else:
            out["log_dist_major"] = np.nan
            out["log_dist_top1"] = np.nan
        return out


# --------------------------------------------------------------------------- #
# Hierarchical smoothed target encoding
# --------------------------------------------------------------------------- #
class _GroupStats:
    """Per-key count and sums, looked up with searchsorted."""

    def __init__(self, keys: np.ndarray, values: np.ndarray):
        valid = keys >= 0
        self.keys, inv = np.unique(keys[valid], return_inverse=True)
        self.n = np.bincount(inv, minlength=len(self.keys)).astype(np.float64)
        self.sums = np.stack(
            [np.bincount(inv, weights=values[valid, j], minlength=len(self.keys)) for j in range(values.shape[1])],
            axis=1,
        )

    def lookup(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(self.keys) == 0:
            return np.zeros(len(keys)), np.zeros((len(keys), self.sums.shape[1]))
        pos = np.clip(np.searchsorted(self.keys, keys), 0, len(self.keys) - 1)
        hit = self.keys[pos] == keys
        return np.where(hit, self.n[pos], 0.0), np.where(hit[:, None], self.sums[pos], 0.0)


class TargetEncoder:
    """Smoothed means of log-price and log-price-per-m2 over the location hierarchy.

    Two families per level:
      * category-specific (apartment / house / plot separately)
      * pooled over categories after removing each category's global mean, so a
        city with only apartment ads still informs the level of its plots.
    Each level is shrunk towards its parent level: (sum + alpha*parent) / (n + alpha).
    """

    def fit(self, base: pd.DataFrame, log_price: np.ndarray) -> TargetEncoder:
        cat = base["cat"].to_numpy()
        t = np.column_stack([log_price, log_price - base["log_size_main"].to_numpy()])
        self.global_mean = np.vstack([t[cat == c].mean(axis=0) if (cat == c).any() else t.mean(axis=0) for c in range(len(CAT3))])
        pooled = t - self.global_mean[cat]
        self.cat_stats, self.pool_stats = {}, {}
        for lv in LEVELS:
            k = base[f"k_{lv}"].to_numpy()
            self.cat_stats[lv] = _GroupStats(np.where(k >= 0, k * len(CAT3) + cat, -1), t)
            self.pool_stats[lv] = _GroupStats(k, pooled)
        return self

    def transform(self, base: pd.DataFrame) -> pd.DataFrame:
        cat = base["cat"].to_numpy()
        n_rows = len(base)
        cat_val: dict = {None: self.global_mean[cat]}
        pool_val: dict = {None: np.zeros((n_rows, 2))}
        cols: dict[str, np.ndarray] = {}
        for lv in LEVELS:
            k = base[f"k_{lv}"].to_numpy()
            a = ALPHA[lv]
            n_c, s_c = self.cat_stats[lv].lookup(np.where(k >= 0, k * len(CAT3) + cat, -1))
            n_p, s_p = self.pool_stats[lv].lookup(k)
            cat_val[lv] = (s_c + a * cat_val[PARENT[lv]]) / (n_c + a)[:, None]
            pool_val[lv] = (s_p + a * pool_val[PARENT[lv]]) / (n_p + a)[:, None]
            cols[f"te_lp_{lv}"] = cat_val[lv][:, 0]
            cols[f"te_ppm_{lv}"] = cat_val[lv][:, 1]
            cols[f"tp_lp_{lv}"] = pool_val[lv][:, 0]
            cols[f"tp_ppm_{lv}"] = pool_val[lv][:, 1]
            cols[f"n_{lv}"] = np.log1p(n_c)
            cols[f"pn_{lv}"] = np.log1p(n_p)
        return pd.DataFrame(cols, index=base.index)


def oof_target_features(
    base: pd.DataFrame,
    log_price: np.ndarray,
    folds: np.ndarray,
    rows: np.ndarray | None = None,
) -> pd.DataFrame:
    """Out-of-fold encodings: rows of fold f are encoded with tables fitted without fold f.

    With row-wise folds this is the usual leakage-free encoding ("seen city").
    With city-wise folds every row is encoded as if its whole city were absent
    from train ("unseen city") - exactly the situation of 24% of the test set.
    `rows` restricts which rows are returned (the tables still use all rows).
    """
    rows = np.arange(len(base)) if rows is None else rows
    parts = []
    for f in np.unique(folds[rows]):
        target = rows[folds[rows] == f]
        fit_mask = folds != f
        enc = TargetEncoder().fit(base.iloc[fit_mask], log_price[fit_mask])
        parts.append(enc.transform(base.iloc[target]))
    return pd.concat(parts).loc[base.index[rows]]


# --------------------------------------------------------------------------- #
# Final numeric matrix
# --------------------------------------------------------------------------- #
BASIC_NUMERIC = (
    "log_size_main",
    "log_building",
    "log_land",
    "has_land",
    "land_building_ratio",
    "rooms",
    "floor",
    "total_floors",
    "unit_per_floor",
    "floor_ratio",
    "total_floors_na",
    "unit_per_floor_na",
    "age",
    "is_new",
    "pre1370",
    *BOOL_COLS,
    "lat_f",
    "lon_f",
    "geo_own",
    "has_nb",
    "log_dist_major",
    "log_dist_top1",
)


@dataclass
class FeatureBuilder:
    """One-hot vocabularies + median imputation + standardisation (fit on train)."""

    onehot: dict = field(default_factory=dict)
    numeric: list = field(default_factory=list)
    median: dict = field(default_factory=dict)
    mean: dict = field(default_factory=dict)
    std: dict = field(default_factory=dict)
    names: list = field(default_factory=list)

    def _frame(self, base: pd.DataFrame, te: pd.DataFrame) -> pd.DataFrame:
        num = pd.concat([base[list(BASIC_NUMERIC)], te], axis=1)
        # Explicit "price implied by local price-per-m2" helpers.
        for lv in ("g2", "city", "nb", "g3"):
            if f"te_ppm_{lv}" in te.columns:
                num[f"implied_{lv}"] = te[f"te_ppm_{lv}"] + base["log_size_main"]
        return num

    def fit(self, base: pd.DataFrame, te: pd.DataFrame) -> FeatureBuilder:
        num = self._frame(base, te)
        self.numeric = list(num.columns)
        for c in self.numeric:
            v = num[c].to_numpy(dtype=float)
            med = float(np.nanmedian(v)) if np.isfinite(v).any() else 0.0
            v = np.where(np.isfinite(v), v, med)
            sd = float(v.std())
            self.median[c], self.mean[c], self.std[c] = med, float(v.mean()), sd if sd > 1e-6 else 1.0
        for c in ONEHOT_COLS:
            freq = base[c].value_counts(normalize=True)
            self.onehot[c] = [v for v in freq.index[freq >= 0.005] if v != "__NA__"]
        self.names = (
            [f"cat__{c}" for c in CAT3]
            + [f"{c}__{v}" for c in ONEHOT_COLS for v in self.onehot[c]]
            + self.numeric
        )
        return self

    def transform(self, base: pd.DataFrame, te: pd.DataFrame) -> np.ndarray:
        num = self._frame(base, te)
        parts = [(base["cat"].to_numpy()[:, None] == np.arange(len(CAT3))[None, :]).astype(np.float32)]
        for c in ONEHOT_COLS:
            s = base[c].to_numpy()
            for v in self.onehot[c]:
                parts.append((s == v).astype(np.float32)[:, None])
        for c in self.numeric:
            v = num[c].to_numpy(dtype=float)
            v = np.where(np.isfinite(v), v, self.median[c])
            v = np.clip((v - self.mean[c]) / self.std[c], -6.0, 6.0)
            parts.append(v.astype(np.float32)[:, None])
        return np.hstack(parts).astype(np.float32)
