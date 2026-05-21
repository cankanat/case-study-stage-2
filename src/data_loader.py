from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

AYLAR_TR = {
    "Ocak": 1, "Şubat": 2, "Mart": 3, "Nisan": 4,
    "Mayıs": 5, "Haziran": 6, "Temmuz": 7, "Ağustos": 8,
    "Eylül": 9, "Ekim": 10, "Kasım": 11, "Aralık": 12,
}

METRIK_KOLONLARI = {
    "Brüt Kutu": "brut_kutu",
    "MF Oran": "mf_oran",
    "Net TL": "net_tl",
}


def load_long(path: str | Path) -> pd.DataFrame:
    raw = pd.read_excel(path, header=None)

    yil_row = raw.iloc[1, 3:].to_numpy()
    ay_row = raw.iloc[2, 3:].to_numpy()
    metrik_row = raw.iloc[3, 3:].to_numpy()

    ay_no = np.array([AYLAR_TR.get(str(a).strip(), np.nan) for a in ay_row])
    metrik_std = np.array([METRIK_KOLONLARI.get(str(m).strip(), None) for m in metrik_row])

    data = raw.iloc[4:, :].reset_index(drop=True)
    ids = data.iloc[:, :3].copy()
    ids.columns = ["pazar", "sirket", "urun"]
    ids["pazar"] = ids["pazar"].astype(str).str.strip()
    ids["sirket"] = ids["sirket"].astype(str).str.strip()
    ids["urun"] = ids["urun"].astype(str).str.strip()

    values = data.iloc[:, 3:].copy()
    values.columns = pd.MultiIndex.from_arrays(
        [yil_row.astype(int), ay_no.astype(int), metrik_std],
        names=["yil", "ay", "metrik"],
    )

    long = (
        values.set_index(pd.MultiIndex.from_frame(ids))
        .stack(level=["yil", "ay"], future_stack=True)
        .reset_index()
    )
    long.columns.name = None
    long = long.rename(columns={c: c for c in long.columns})

    long = long[["pazar", "sirket", "urun", "yil", "ay", "brut_kutu", "mf_oran", "net_tl"]]
    long["tarih"] = pd.to_datetime(
        dict(year=long["yil"], month=long["ay"], day=1)
    )

    for c in ["brut_kutu", "mf_oran", "net_tl"]:
        long[c] = pd.to_numeric(long[c], errors="coerce")

    long["net_kutu"] = long["brut_kutu"] * (1.0 - long["mf_oran"])
    long["birim_fiyat"] = np.where(
        long["net_kutu"] > 0,
        long["net_tl"] / long["net_kutu"],
        np.nan,
    )

    return long.sort_values(["pazar", "sirket", "urun", "tarih"]).reset_index(drop=True)


def sirket1(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["sirket"] == "Şirket 1"].copy()


def pazar_aylik(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(["pazar", "sirket", "tarih"], as_index=False)
        .agg(brut_kutu=("brut_kutu", "sum"), net_tl=("net_tl", "sum"))
    )
