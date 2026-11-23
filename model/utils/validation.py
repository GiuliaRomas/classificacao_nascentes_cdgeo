import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.model_selection import StratifiedGroupKFold

def create_logo_folds(
    samples,
    spatial_groups,
    group_col="ugrhi_id",
    id_col="fid"
):
    """
    Create Leave-One-Group-Out (LOGO) spatial folds.
    """

    samples_aux = samples.copy()
    groups_aux = spatial_groups[[id_col, group_col]].copy()

    # Normalize FIDs for matching
    samples_aux["_join_id"] = pd.to_numeric(
        samples_aux[id_col].astype(str).str.replace(
            r"^fid_", "", regex=True
        ),
        errors="coerce"
    )

    groups_aux["_join_id"] = pd.to_numeric(
        groups_aux[id_col],
        errors="coerce"
    )

    if samples_aux["_join_id"].isna().any():
        raise ValueError("Invalid FIDs in samples.")

    if groups_aux["_join_id"].isna().any():
        raise ValueError("Invalid FIDs in spatial groups.")

    # Merge spatial groups
    samples_with_groups = samples_aux.merge(
        groups_aux[["_join_id", group_col]],
        on="_join_id",
        how="left",
        validate="many_to_one"
    )

    # Check missing spatial groups
    if samples_with_groups[group_col].isna().any():
        missing = samples_with_groups.loc[
            samples_with_groups[group_col].isna(), id_col
        ].tolist()

        raise ValueError(
            f"{len(missing)} samples have no spatial group. "
            f"Examples: {missing[:10]}"
        )

    # Create LOGO folds
    groups = sorted(samples_with_groups[group_col].unique())

    folds = []

    for i, group in enumerate(groups, start=1):

        val_mask = samples_with_groups[group_col] == group

        folds.append({
            "fold": i,
            "held_out_group": group,
            "train_idx": np.flatnonzero(~val_mask.to_numpy()),
            "val_idx": np.flatnonzero(val_mask.to_numpy())
        })

    return samples_with_groups, folds

def _attach_coords(samples, gdf, id_col="fid", metric_crs="EPSG:5880"):
    """Adiciona colunas x, y (metros) às amostras, casando pelo FID."""

    if gdf.crs is None:
        raise ValueError("O shapefile precisa ter CRS definido.")

    geo = gdf[[id_col, "geometry"]].to_crs(metric_crs).copy()
    pts = geo.geometry.centroid  # para pontos, é o próprio ponto
    geo["x"] = pts.x
    geo["y"] = pts.y

    samples_aux = samples.copy()
    samples_aux["_join_id"] = pd.to_numeric(
        samples_aux[id_col].astype(str).str.replace(r"^fid_", "", regex=True),
        errors="coerce"
    )
    geo["_join_id"] = pd.to_numeric(geo[id_col], errors="coerce")

    if samples_aux["_join_id"].isna().any():
        raise ValueError("Invalid FIDs in samples.")

    out = samples_aux.merge(
        pd.DataFrame(geo[["_join_id", "x", "y"]]),
        on="_join_id",
        how="left",
        validate="many_to_one"
    )

    if out[["x", "y"]].isna().any().any():
        raise ValueError("Some samples have no coordinates.")

    return out


def create_spatial_block_folds(
    samples,
    gdf,
    block_size=50_000,      # metros
    n_splits=5,
    random_state=42,
    label_col="label",
    id_col="fid"
):
    """
    Spatial Block CV: grade regular de blocos quadrados; blocos inteiros
    vão para treino ou validação (estratificado por classe quando possível).
    """

    df = _attach_coords(samples, gdf, id_col=id_col)

    bx = np.floor((df["x"] - df["x"].min()) / block_size).astype(int)
    by = np.floor((df["y"] - df["y"].min()) / block_size).astype(int)
    df["block_id"] = by * (bx.max() + 1) + bx

    if df["block_id"].nunique() < n_splits:
        raise ValueError(
            f"Only {df['block_id'].nunique()} blocks for {n_splits} folds. "
            f"Reduce block_size."
        )

    sgkf = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )

    folds = []

    for i, (train_idx, val_idx) in enumerate(
        sgkf.split(X=np.zeros(len(df)), y=df[label_col], groups=df["block_id"]),
        start=1
    ):
        folds.append({
            "fold": i,
            "train_idx": train_idx,
            "val_idx": val_idx,
            "val_blocks": sorted(df["block_id"].iloc[val_idx].unique())
        })

    return df, folds


def create_buffered_spatial_folds(
    samples,
    gdf,
    buffer_size=10_000,     # metros
    block_size=50_000,      # metros
    n_splits=5,
    random_state=42,
    label_col="label",
    id_col="fid"
):
    """
    Buffered Spatial CV: mesmos folds do Spatial Block, mas remove do treino
    toda amostra a menos de `buffer_size` metros de qualquer amostra de validação.
    """

    df, folds = create_spatial_block_folds(
        samples, gdf,
        block_size=block_size,
        n_splits=n_splits,
        random_state=random_state,
        label_col=label_col,
        id_col=id_col
    )

    xy = df[["x", "y"]].to_numpy()

    for fold in folds:
        train_idx = fold["train_idx"]
        val_idx = fold["val_idx"]

        dist, _ = cKDTree(xy[val_idx]).query(xy[train_idx])
        keep = dist > buffer_size

        fold["train_idx"] = train_idx[keep]
        fold["removed_idx"] = train_idx[~keep]
        fold["n_removed"] = int((~keep).sum())

    return df, folds