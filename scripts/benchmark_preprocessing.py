"""Benchmark data preparation and shared split generation."""

import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import StratifiedKFold, train_test_split


VERSION = "1.1.0"
DATE = "2026-11-06"
BASE_SEED = 2026
SPECS = [
    ("wdbc", "WDBC", 1510, "Santé", "Observé", "Native"),
    (
        "autouniv_au1_1000",
        "AutoUniv-au1-1000",
        1547,
        "Génération artificielle",
        "Simulé",
        "Native",
    ),
    ("qsar_biodeg", "QSAR Biodegradation", 1494, "Chimie", "Observé", "Native"),
    ("kc1_clean", "KC1 D\u2033", "KC1", "Défauts logiciels", "Observé", "Native"),
    ("hill_valley", "Hill-Valley", 1479, "Génération artificielle", "Simulé", "Native"),
    ("pc5_clean", "PC5 DefectData", "PC5", "Défauts logiciels", "Observé", "Native"),
    (
        "hazelnut_10ghz",
        "Hazelnut 10 GHz",
        46930,
        "Contrôle alimentaire",
        "Expérimental",
        "Native",
    ),
    ("ada", "Ada", 41156, "Challenge anonymisé", "Anonymisé", "Native"),
    ("spambase", "Spambase", 44, "Courriels indésirables", "Observé", "Native"),
    ("sylvine", "Sylvine", 41146, "Challenge anonymisé", "Anonymisé", "Native"),
    (
        "taiwan_bankruptcy",
        "Taiwanese Bankruptcy",
        "UCI572",
        "Finance",
        "Observé",
        "Native",
    ),
    ("ringnorm", "Ringnorm", 1496, "Génération artificielle", "Simulé", "Native"),
    ("twonorm", "Twonorm", 1507, "Génération artificielle", "Simulé", "Native"),
    (
        "naticusdroid",
        "NATICUSdroid",
        46969,
        "Cybersécurité Android",
        "Observé",
        "Native",
    ),
    ("jm1_clean", "JM1 DefectData", "JM1", "Défauts logiciels", "Observé", "Native"),
    ("glioma", "Glioma Grading", 46846, "Santé", "Observé", "Native"),
    ("tokyo1", "Tokyo1", 40705, "Performance informatique", "Observé", "Native"),
    ("sick", "Sick", 45059, "Santé", "Observé", "Native"),
    ("kr_vs_kp", "Kr-vs-kp (35 binaires)", 3, "Jeu d’échecs", "Construit", "Native"),
    (
        "phishing",
        "Phishing Legitimate",
        46868,
        "Cybersécurité Web",
        "Observé",
        "Native",
    ),
    (
        "authorship",
        "Authorship",
        970,
        "Attribution de textes",
        "Observé",
        "Multiclasse binarisée",
    ),
    (
        "date_fruit",
        "Date Fruit",
        "DATEFRUIT",
        "Food and agriculture",
        "Observed",
        "Binarised multiclass",
    ),
    (
        "steel_plates",
        "Steel Plates Fault",
        1504,
        "Contrôle industriel",
        "Observé",
        "Multiclasse binarisée",
    ),
    (
        "mfeat_fourier",
        "Mfeat Fourier",
        971,
        "Reconnaissance de chiffres",
        "Observé",
        "Multiclasse binarisée",
    ),
    (
        "waveform",
        "Waveform",
        979,
        "Génération artificielle",
        "Simulé",
        "Multiclasse binarisée",
    ),
    (
        "optdigits",
        "Optdigits",
        980,
        "Reconnaissance de chiffres",
        "Observé",
        "Multiclasse binarisée",
    ),
    (
        "cpu_act",
        "CPU Act",
        761,
        "Performance informatique",
        "Observé",
        "Régression binarisée",
    ),
    (
        "bank32nh",
        "Bank32nh",
        833,
        "Simulation bancaire",
        "Simulé",
        "Régression binarisée",
    ),
    ("puma32h", "Puma32H", 752, "Robotique simulée", "Simulé", "Régression binarisée"),
    (
        "pistachio",
        "Pistachio (28 variables)",
        "PISTACHIO",
        "Vision et agroalimentaire",
        "Observé",
        "Native",
    ),
    ("voice_gender", "Voice Gender", "VOICE", "Acoustique vocale", "Observé", "Native"),
]
DROPS = {
    46846: ["Race"],
    45059: ["referral_source"],
    3: ["katri"],
    46868: [
        "SubdomainLevelRT",
        "UrlLengthRT",
        "PctExtResourceUrlsRT",
        "AbnormalExtFormActionR",
        "ExtMetaScriptLinkRT",
        "PctExtNullSelfRedirectHyperlinksRT",
    ],
    1504: ["V28", "V29", "V30", "V31", "V32", "V33", "V21"],
}
NOTES = {
    "hazelnut_10ghz": "Une seule fréquence (10 GHz). Les 2 400 lignes sont des mesures ; l’indépendance des contenants physiques n’est pas établie par les identifiants fournis.",
    "tokyo1": "Mesures serveur successives (environ cinq secondes). Les partitions livrées sont stratifiées aléatoires, sans blocage temporel.",
    "cpu_act": "Cible de régression binarisée à la moyenne dans la version OpenML publiée. Mesures de fonctionnement d’un ordinateur.",
    "bank32nh": "Simulation. Cible de régression binarisée à la moyenne dans la version OpenML publiée.",
    "puma32h": "Simulation robotique. Cible de régression binarisée à la moyenne dans la version OpenML publiée.",
    "authorship": "Version OpenML publiée : classe majoritaire originale contre les autres auteurs.",
    "date_fruit": "Each row describes one fruit. Sukkary (DOKOL) is the positive class. Batch identifiers are unavailable.",
    "mfeat_fourier": "Une seule représentation de Multiple Features. Version OpenML publiée : un chiffre contre les autres.",
    "optdigits": "Version OpenML publiée : chiffre de la classe majoritaire originale contre les autres.",
    "waveform": "Simulation. Version OpenML publiée : classe majoritaire originale contre les autres.",
    "steel_plates": "Other_Faults contre les autres défauts. Les six autres indicateurs de classe V28-V33 sont exclus (fuite de cible). V21, indice à trois états, est aussi exclu.",
    "pistachio": "Version originale à 28 caractéristiques d’images, deux variétés : Kirmizi et Siirt. La représentation à 16 variables n’est pas utilisée. Source auteur : Ozkan, Koklu et Saracoglu (2021), DOI 10.23751/pn.v23i2.9686.",
    "voice_gender": "20 mesures acoustiques d’enregistrements, étiquetés female/male dans la source. Deux doublons exacts retirés. Les identifiants de locuteurs ne sont pas fournis. Certains descripteurs sont redondants ; aucune suppression de colonnes corrélées n’est appliquée.",
    "kr_vs_kp": "La variable nominale katri (trois modalités) est exclue. Des états initialement distincts peuvent alors avoir les mêmes prédicteurs restants.",
    "glioma": "La variable Race est exclue. Âge, sexe binaire et 20 indicateurs de mutation sont conservés.",
    "sick": "Version OpenML 45059 déjà préparée sans NA. Referral_source, nominale à plusieurs modalités, est exclue.",
    "taiwan_bankruptcy": "Source UCI 572 complète (95 prédicteurs avant exclusion de la constante). Les échelles déjà présentes dans la source sont conservées.",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_arff(path, features=None):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    try:
        data, meta = arff.loadarff(io.StringIO(text))
        df = pd.DataFrame(data)
        types = {c: meta[c][0] for c in df.columns}
    except NotImplementedError:
        names = []
        types = {}
        for line in text.splitlines():
            m = re.match(
                r"(?i)^\s*@attribute\s+(?:\"([^\"]+)\"|\x27([^\x27]+)\x27|(\S+))\s+(.+)",
                line,
            )
            if m:
                name = next(v for v in m.groups()[:3] if v is not None)
                names.append(name)
                typ = m.group(4).strip().lower()
                types[name] = (
                    "numeric" if typ in ("real", "integer", "numeric") else "nominal"
                )
        body = re.split(r"(?im)^\s*@data\s*$", text, maxsplit=1)[1]
        df = pd.read_csv(
            io.StringIO(body),
            header=None,
            names=names,
            na_values=["?"],
            skipinitialspace=True,
        )
    for c in df.columns:
        if df[c].dtype == "object":
            df[c] = (
                df[c]
                .map(lambda v: v.decode() if isinstance(v, bytes) else v)
                .replace("?", np.nan)
            )
    if features:
        for f in features:
            if f["data_type"] == "numeric":
                types[f["name"]] = "numeric"
            elif f["data_type"] in ("nominal", "string"):
                types[f["name"]] = "nominal"
    return df, types


def prepare_one(spec, raw_root, out, *, entry):
    slug, name, sid, domain, origin, target_kind = spec
    if isinstance(sid, int):
        desc = json.load(open(raw_root / f"{sid}.json"))
        features = json.load(open(raw_root / f"{sid}_features.json"))
        raw_file = raw_root / f"{sid}.arff"
        df, types = load_arff(raw_file, features)
        target = desc["default_target_attribute"]
        source = f'OpenML {sid} v{desc["version"]}'
        source_url = f"https://www.openml.org/d/{sid}"
        download_url = desc["url"]
        license = desc.get("licence", "Non précisée par la source")
        if sid == 46846:
            license = "CC BY 4.0 (fiche officielle UCI 759 ; le champ OpenML mentionne le fournisseur TCGA)."
    elif sid == "UCI572":
        raw_file = raw_root / "taiwanese_uci572.zip"
        with zipfile.ZipFile(raw_file) as z:
            df = pd.read_csv(z.open("data.csv"))
        df.columns = df.columns.str.strip()
        types = {c: "numeric" for c in df.columns}
        target = "Bankrupt?"
        source = "UCI 572"
        source_url = (
            "https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction"
        )
        download_url = "https://archive.ics.uci.edu/static/public/572/taiwanese+bankruptcy+prediction.zip"
        license = "CC BY 4.0 (UCI)"
    elif sid == "VOICE":
        raw_file = raw_root / "voice.csv"
        df = pd.read_csv(raw_file, float_precision="round_trip")
        types = {c: "numeric" for c in df.columns}
        target = "label"
        desc = json.load(open(raw_root / "voice_source.json"))
        source = "Primary Objects / Voice Gender"
        source_url = desc["source_url"]
        download_url = desc["download_url"]
        license = desc["license"]
    elif sid == "PISTACHIO":
        raw_file = raw_root / "pistachio_28.arff"
        df, types = load_arff(raw_file)
        target = "Class"
        desc = json.load(open(raw_root / "pistachio_source.json"))
        source = "Koklu et al. / Pistachio 28"
        source_url = desc["source_url"]
        download_url = desc["download_url"]
        license = desc["license"]
    elif sid == "DATEFRUIT":
        raw_file = raw_root / entry["raw_file"]
        df, types = load_arff(raw_file)
        target = "Class"
        source = entry["source"]
        source_url = entry["source_url"]
        download_url = entry["download_url"]
        license = entry["license"]
    else:
        raw_file = raw_root / f"{sid}.arff"
        df, types = load_arff(raw_file)
        target = df.columns[-1]
        desc = json.load(open(raw_root / f"{sid}_source.json"))
        download_url = desc["url"]
        if sid == "KC1":
            source = f"NASA MDP {sid} D\u2033"
            source_url = "https://github.com/klainfo/NASADefectDataset/tree/9a25ad697a4f3177ea541392e9ed21005d5f7aa1/CleanedData/MDP"
            license = "Voir les conditions du fournisseur NASA MDP et du dépôt source (pas de licence uniforme attribuée ici)."
        else:
            source = f"DefectData {sid}"
            source_url = "https://github.com/klainfo/DefectData/tree/e65993d4bf3de34960a80cf1cc98c07224608789/inst/extdata/terapromise/mccabe"
            license = "MIT (paquet DefectData) ; conserver les attributions du corpus NASA/tera-PROMISE."
    n_source = len(df)
    p_source = len(df.columns) - 1
    # Deduplicate complete source rows BEFORE dropping predictors: no deletion of
    # legitimate projection collisions caused by removing a categorical column.
    keep = ~df.duplicated(keep="first")
    source_rows = np.flatnonzero(keep.to_numpy()).astype(np.int64)
    df = df.loc[keep].reset_index(drop=True)
    labels = sorted(df[target].dropna().astype(str).unique().tolist())
    if sid == "DATEFRUIT":
        label_map = entry["target_mapping"]
        if set(labels) != set(label_map) or set(label_map.values()) != {0, 1}:
            raise ValueError(f"{name}: source classes do not match the binary target mapping")
    else:
        assert len(labels) == 2, (name, labels)
        label_map = {v: i for i, v in enumerate(labels)}
    assert df[target].notna().all(), (name, labels)
    y = df[target].astype(str).map(label_map).to_numpy(np.uint8)
    x = df.drop(columns=[target] + DROPS.get(sid, [])).copy()
    numeric_sentinels = {}
    binary_maps = {}
    for c in x:
        if types[c] == "numeric":
            x[c] = pd.to_numeric(x[c], errors="raise").astype(float)
            x[c] = x[c].replace([np.inf, -np.inf], np.nan)
        else:
            vals = sorted(x[c].dropna().astype(str).unique().tolist())
            assert len(vals) <= 2, (slug, c, vals)
            mapping = {v: i for i, v in enumerate(vals)}
            binary_maps[c] = mapping
            x[c] = x[c].map(mapping).astype(float)
    constants = x.columns[x.nunique(dropna=True) <= 1].tolist()
    x = x.drop(columns=constants)
    binary_maps = {k: v for k, v in binary_maps.items() if k in x.columns}
    X = x.to_numpy(np.float64)
    names = x.columns.to_numpy(dtype=str)
    counts = np.bincount(y, minlength=2)
    n, p = X.shape
    missing = int(np.isnan(X).sum())
    n_binary = sum(set(x[c].dropna().unique()).issubset({0.0, 1.0}) for c in x)
    assert 500 <= n <= 10000 and 20 <= p <= 100 and counts.min() >= 200, (
        slug,
        n,
        p,
        counts.tolist(),
    )
    assert missing == 0, (
        slug,
        "The zero-missing benchmark must not contain missing predictors",
    )
    assert not np.isinf(X).any()
    pd.DataFrame(X, columns=names).assign(target=y).to_csv(
        out / "data/csv" / f"{slug}.csv", index=False, float_format="%.17g", na_rep=""
    )
    np.savez_compressed(
        out / "data/npz" / f"{slug}.npz",
        X=X,
        y=y,
        feature_names=names,
        source_row=source_rows,
    )
    # Source-row numbers are zero-based data-record positions, not ARFF line numbers.
    varrows = []
    for c in x:
        valid = x[c].dropna()
        binary = set(valid.unique()).issubset({0.0, 1.0})
        varrows.append(
            {
                "variable": c,
                "type": "binaire" if binary else "quantitative",
                "n_missing": int(x[c].isna().sum()),
                "n_distinct": int(valid.nunique()),
                "minimum": float(valid.min()),
                "maximum": float(valid.max()),
                "binary_mapping": binary_maps.get(c, {}),
            }
        )
    pd.DataFrame(
        [
            {**r, "binary_mapping": json.dumps(r["binary_mapping"], ensure_ascii=False)}
            for r in varrows
        ]
    ).to_csv(out / "metadata/variables" / f"{slug}.csv", index=False)
    fold_archive = {}
    split_records = []
    for repeat in range(10):
        seed = BASE_SEED + repeat
        idx = np.arange(n)
        trainval, test = train_test_split(
            idx, test_size=0.2, stratify=y, random_state=seed
        )
        train, val = train_test_split(
            trainval, test_size=0.25, stratify=y[trainval], random_state=seed + 1000
        )
        for part, ind in [("train", train), ("validation", val), ("test", test)]:
            fold_archive[f"r{repeat:02d}_{part}"] = ind.astype(np.int32)
        cv = StratifiedKFold(5, shuffle=True, random_state=seed + 2000)
        for f, (fit, score) in enumerate(cv.split(X[train], y[train])):
            fold_archive[f"r{repeat:02d}_cv{f}_fit"] = train[fit].astype(np.int32)
            fold_archive[f"r{repeat:02d}_cv{f}_score"] = train[score].astype(np.int32)
        split_records.append(
            {
                "repeat": repeat,
                "seed": seed,
                "n_train": len(train),
                "n_validation": len(val),
                "n_test": len(test),
                "n0_train": int((y[train] == 0).sum()),
                "n1_train": int((y[train] == 1).sum()),
                "n0_validation": int((y[val] == 0).sum()),
                "n1_validation": int((y[val] == 1).sum()),
                "n0_test": int((y[test] == 0).sum()),
                "n1_test": int((y[test] == 1).sum()),
            }
        )
    np.savez_compressed(out / "splits" / f"{slug}.npz", **fold_archive)
    pd.DataFrame(split_records).to_csv(
        out / "splits" / f"{slug}_summary.csv", index=False
    )
    # These are descriptive diagnostics; identical predictor vectors with different
    # labels are retained, as are collisions introduced by categorical exclusion.
    check = x.copy()
    check["__target__"] = y
    same_x = int(x.duplicated().sum())
    groups = check.groupby(list(x.columns), dropna=False)["__target__"].nunique()
    conflicting = int((groups > 1).sum())
    info = {
        "id": slug,
        "name": name,
        "source_id": str(sid),
        "source": source,
        "source_url": source_url,
        "download_url": download_url,
        "raw_file": str(raw_file.relative_to(raw_root)),
        "raw_sha256": sha(raw_file),
        "license": license,
        "domain": domain,
        "origin": origin,
        "target_kind": target_kind,
        "target_source": target,
        "target_mapping": label_map,
        "n_source": n_source,
        "p_source": p_source,
        "n": n,
        "p": p,
        "n0": int(counts[0]),
        "n1": int(counts[1]),
        "minority_count": int(counts.min()),
        "majority_fraction": float(counts.max() / n),
        "imbalance_ratio": float(counts.max() / counts.min()),
        "p_over_n": p / n,
        "n_binary": int(n_binary),
        "n_quantitative": p - int(n_binary),
        "n_missing": missing,
        "missing_fraction": missing / (n * p),
        "source_duplicates_removed": n_source - n,
        "constant_columns_removed": constants,
        "excluded_columns": DROPS.get(sid, []),
        "special_codes_recoded": numeric_sentinels,
        "predictor_duplicate_rows": same_x,
        "conflicting_predictor_groups": conflicting,
        "notes": NOTES.get(slug, ""),
        "feature_names": names.tolist(),
        "binary_predictor_mappings": binary_maps,
        "variables": varrows,
    }
    (out / "metadata/datasets" / f"{slug}.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False)
    )
    return info
